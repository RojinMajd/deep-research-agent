# eval/run_eval.py
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

# Optional but helpful: load .env when running eval directly
try:
    from dotenv import load_dotenv  # type: ignore
except Exception:
    load_dotenv = None


# =========================
# Judge prompt (FACT match)
# =========================
FACT_JUDGE_PROMPT = """
You are an evaluation judge. Determine whether the AGENT OUTPUT contains the SAME FACT as the HIDDEN FACT,
based on meaning and context, not exact wording.

IMPORTANT: You MAY aggregate evidence across multiple bullets/items/sections in the agent output.
The agent output is a combined evidence pack (summary, key findings, facts, risks, sources, connections).

Return ONLY strict JSON:
{
  "match": true/false,
  "similarity": 0-100,
  "evidence_quote": "a short quote copied from the agent output that supports your decision (<= 30 words)",
  "missing": ["list of missing components if not matched"],
  "overclaiming": true/false,
  "notes": "1-2 short sentences"
}

Rules:
- Focus on meaning. Paraphrase is OK.
- match=true only if the core claim is clearly present (not vague allusion).
- If uncertain/ambiguous, lower similarity and set match=false unless the claim is still clearly stated.
- overclaiming=true if the output states allegations/criminal wrongdoing as established fact without support.
- evidence_quote MUST be copied verbatim from the agent output (short excerpt).
""".strip()


# =========================
# Utilities
# =========================
def _truncate(s: str, max_chars: int = 18000) -> str:
    s = s or ""
    return s if len(s) <= max_chars else s[:max_chars] + "\n...[TRUNCATED]..."


def _safe_json_parse(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {
        "match": False,
        "similarity": 0,
        "evidence_quote": "",
        "missing": ["Judge output not valid JSON"],
        "overclaiming": False,
        "notes": "",
    }


def _norm_domain(netloc: str) -> str:
    d = (netloc or "").lower()
    if d.startswith("www."):
        d = d[4:]
    return d


def extract_domains(report_full: Dict[str, Any]) -> set[str]:
    """
    Robustly collect domains from:
      - sources[].url
      - evidence urls inside facts/risks/connections (if present)
    """
    domains: set[str] = set()

    for s in (report_full.get("sources") or []):
        if not isinstance(s, dict):
            continue
        url = (s.get("url") or "").strip()
        if url.startswith("http"):
            domains.add(_norm_domain(urlparse(url).netloc))

    def scan(items: Any):
        if not isinstance(items, list):
            return
        for it in items:
            if not isinstance(it, dict):
                continue
            ev = it.get("evidence")
            if isinstance(ev, list):
                for u in ev:
                    if isinstance(u, str) and u.startswith("http"):
                        domains.add(_norm_domain(urlparse(u).netloc))

    scan(report_full.get("facts"))
    scan(report_full.get("risks"))
    scan(report_full.get("connections"))

    return {d for d in domains if d}


def domain_satisfies(found: set[str], required: str) -> bool:
    req = (required or "").lower().lstrip("www.")
    return any(d == req or d.endswith("." + req) for d in found)


def _coerce_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return str(x)
    except Exception:
        return ""


# =========================
# Evidence extraction (ROBUST)
# =========================
def build_evidence_pack(report_full: Dict[str, Any], max_items: int = 120) -> str:
    """
    Build ONE combined evidence pack including:
      - markdown (best “ground truth” of what agent wrote)
      - summary, key_findings
      - facts (multiple possible field names + triples)
      - risks (type/severity/description + evidence)
      - connections (relation triplets)
      - sources (title + snippet + url)

    Goal: ensure obvious facts (e.g., "CEO of OpenAI") appear in the pack.
    """

    lines: List[str] = []

    # 0) Markdown (often contains the most complete textual info)
    md = _coerce_str(report_full.get("markdown")).strip()
    if md:
        lines.append("=== MARKDOWN (agent report) ===")
        # keep the beginning (where summary/overview is)
        lines.append(_truncate(md, max_chars=9000))
        lines.append("")

    # 1) Summary / key findings (if present as structured fields)
    summary = _coerce_str(report_full.get("summary")).strip()
    if summary:
        lines.append("=== SUMMARY ===")
        lines.append(summary)
        lines.append("")

    key_findings = report_full.get("key_findings") or []
    if isinstance(key_findings, list) and key_findings:
        lines.append("=== KEY FINDINGS ===")
        for k in key_findings[:max_items]:
            s = _coerce_str(k).strip()
            if s:
                lines.append(f"- {s}")
        lines.append("")

    # 2) Facts (support multiple schemas)
    facts = report_full.get("facts") or []
    if isinstance(facts, list) and facts:
        lines.append("=== FACTS ===")
        c = 0
        for f in facts:
            if c >= max_items:
                break
            if isinstance(f, dict):
                # common free-text fields
                txt = (
                    _coerce_str(f.get("fact")).strip()
                    or _coerce_str(f.get("statement")).strip()
                    or _coerce_str(f.get("text")).strip()
                )

                # triple-style fields
                subj = _coerce_str(f.get("subject")).strip()
                pred = _coerce_str(f.get("predicate")).strip()
                obj = _coerce_str(f.get("object")).strip()
                if (not txt) and (subj or pred or obj):
                    txt = " ".join([x for x in [subj, pred, obj] if x]).strip()

                # add any helpful extras if present
                if txt:
                    lines.append(f"- {txt}")
                    c += 1

                # include evidence URLs if present
                ev = f.get("evidence")
                if isinstance(ev, list) and ev:
                    ev_urls = [u for u in ev if isinstance(u, str) and u.startswith("http")]
                    if ev_urls:
                        lines.append(f"  Evidence: {', '.join(ev_urls[:5])}")
            else:
                s = _coerce_str(f).strip()
                if s:
                    lines.append(f"- {s}")
                    c += 1
        lines.append("")

    # 3) Risks
    risks = report_full.get("risks") or []
    if isinstance(risks, list) and risks:
        lines.append("=== RISKS ===")
        c = 0
        for r in risks:
            if c >= max_items:
                break
            if isinstance(r, dict):
                rt = (_coerce_str(r.get("risk_type")) or _coerce_str(r.get("category")) or "other").strip()
                sev = (_coerce_str(r.get("severity")) or "medium").strip()
                desc = (
                    _coerce_str(r.get("description")).strip()
                    or _coerce_str(r.get("signal")).strip()
                    or _coerce_str(r.get("text")).strip()
                )
                if desc:
                    lines.append(f"- {rt}/{sev}: {desc}")
                    c += 1
                ev = r.get("evidence")
                if isinstance(ev, list) and ev:
                    ev_urls = [u for u in ev if isinstance(u, str) and u.startswith("http")]
                    if ev_urls:
                        lines.append(f"  Evidence: {', '.join(ev_urls[:5])}")
            else:
                s = _coerce_str(r).strip()
                if s:
                    lines.append(f"- {s}")
                    c += 1
        lines.append("")

    # 4) Connections
    conns = report_full.get("connections") or []
    if isinstance(conns, list) and conns:
        lines.append("=== CONNECTIONS ===")
        c = 0
        for e in conns:
            if c >= max_items:
                break
            if isinstance(e, dict):
                frm = _coerce_str(e.get("from_entity") or e.get("from")).strip()
                to = _coerce_str(e.get("to_entity") or e.get("to")).strip()
                rel = _coerce_str(e.get("relation") or e.get("predicate") or e.get("type")).strip()
                if frm or to or rel:
                    lines.append(f"- {frm} --[{rel}]--> {to}")
                    c += 1
                ev = e.get("evidence")
                if isinstance(ev, list) and ev:
                    ev_urls = [u for u in ev if isinstance(u, str) and u.startswith("http")]
                    if ev_urls:
                        lines.append(f"  Evidence: {', '.join(ev_urls[:5])}")
            else:
                s = _coerce_str(e).strip()
                if s:
                    lines.append(f"- {s}")
                    c += 1
        lines.append("")

    # 5) Sources (title + snippet + url)
    sources = report_full.get("sources") or []
    if isinstance(sources, list) and sources:
        lines.append("=== SOURCES (title / snippet / url) ===")
        c = 0
        for s in sources:
            if c >= max_items:
                break
            if isinstance(s, dict):
                url = _coerce_str(s.get("url")).strip()
                title = _coerce_str(s.get("title")).strip() or url
                snippet = _coerce_str(s.get("snippet")).strip()
                if url or title or snippet:
                    if snippet:
                        lines.append(f"- {title} :: {snippet} :: {url}")
                    else:
                        lines.append(f"- {title} :: {url}")
                    c += 1
            else:
                st = _coerce_str(s).strip()
                if st:
                    lines.append(f"- {st}")
                    c += 1

    pack = "\n".join(lines).strip()
    return pack


# =========================
# LLM judges
# =========================
def judge_with_claude(hidden_fact: str, evidence_pack: str, model: str) -> Optional[Dict[str, Any]]:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        from anthropic import Anthropic  # type: ignore
    except Exception:
        return None

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    content = f"Hidden fact:\n{hidden_fact}\n\nAgent evidence pack:\n{_truncate(evidence_pack)}"

    try:
        msg = client.messages.create(
            model=model,
            max_tokens=750,
            temperature=0,
            system=FACT_JUDGE_PROMPT,
            messages=[{"role": "user", "content": content}],
        )
    except Exception as e:
        return {
            "match": False,
            "similarity": 0,
            "evidence_quote": "",
            "missing": [f"Claude error: {repr(e)}"],
            "overclaiming": False,
            "notes": "",
        }

    text = ""
    for block in msg.content:
        if getattr(block, "type", None) == "text":
            text += block.text

    return _safe_json_parse(text)


def judge_with_gemini(hidden_fact: str, evidence_pack: str, model: str) -> Optional[Dict[str, Any]]:
    if not os.getenv("GOOGLE_API_KEY"):
        return None
    try:
        import google.generativeai as genai  # type: ignore
    except Exception:
        return None

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    m = genai.GenerativeModel(model_name=model, system_instruction=FACT_JUDGE_PROMPT)

    content = f"Hidden fact:\n{hidden_fact}\n\nAgent evidence pack:\n{_truncate(evidence_pack)}"
    try:
        resp = m.generate_content(content, generation_config={"temperature": 0, "max_output_tokens": 750})
    except Exception as e:
        return {
            "match": False,
            "similarity": 0,
            "evidence_quote": "",
            "missing": [f"Gemini error: {repr(e)}"],
            "overclaiming": False,
            "notes": "",
        }

    return _safe_json_parse(resp.text)


def judge_fact(hidden_fact: str, evidence_pack: str, claude_model: str, gemini_model: str) -> Dict[str, Any]:
    """
    Prefer Claude if available; fall back to Gemini.
    If both available, keep both + consensus.

    Consensus:
      - If both agree on match => accept.
      - If disagree => pick higher similarity, but require similarity>=65 to allow match.
    """
    out: Dict[str, Any] = {"claude": None, "gemini": None, "consensus": None}

    c = judge_with_claude(hidden_fact, evidence_pack, model=claude_model)
    g = judge_with_gemini(hidden_fact, evidence_pack, model=gemini_model)

    out["claude"] = c
    out["gemini"] = g

    def _sim(x: Optional[Dict[str, Any]]) -> float:
        if not x:
            return 0.0
        try:
            return float(x.get("similarity", 0) or 0)
        except Exception:
            return 0.0

    if c and g:
        if bool(c.get("match")) == bool(g.get("match")):
            out["consensus"] = c if bool(c.get("match")) else g
        else:
            best = c if _sim(c) >= _sim(g) else g
            if bool(best.get("match")) and _sim(best) < 65:
                best = dict(best)
                best["match"] = False
            out["consensus"] = best
    elif c:
        out["consensus"] = c
    elif g:
        out["consensus"] = g
    else:
        out["consensus"] = {
            "match": False,
            "similarity": 0,
            "evidence_quote": "",
            "missing": ["No judge available (API keys/SDK/model)"],
            "overclaiming": False,
            "notes": "",
        }

    return out


# =========================
# Running the agent
# =========================
def run_agent(
    entity: str,
    entity_type: str,
    outdir: Path,
    max_iters: int,
    search_provider: str,
    primary: str,
    fallback: str,
    tavily_after_stagnation: bool,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "deep_research_agent.cli",
        "--entity",
        entity,
        "--entity-type",
        entity_type,
        "--search-provider",
        search_provider,
        "--primary-search",
        primary,
        "--fallback-search",
        fallback,
        "--max-iters",
        str(max_iters),
        "--outdir",
        str(outdir),
    ]
    if tavily_after_stagnation:
        cmd.append("--tavily-after-stagnation")

    print(f"\n=== RUN {outdir.name}: {entity} ({entity_type}) ===")
    print("CMD:", " ".join(cmd))

    p = subprocess.run(cmd, capture_output=True, text=True)
    (outdir / "stdout.txt").write_text(p.stdout, encoding="utf-8")
    (outdir / "stderr.txt").write_text(p.stderr, encoding="utf-8")

    full_path = outdir / "report_full.json"
    if p.returncode != 0 or not full_path.exists():
        raise RuntimeError(f"Agent run failed for {entity}. See {outdir/'stderr.txt'}")

    return full_path


# =========================
# Evaluation
# =========================
def eval_case(
    case: Dict[str, Any],
    report_full: Dict[str, Any],
    case_out: Path,
    claude_model: str,
    gemini_model: str,
) -> Dict[str, Any]:
    # Build ONE combined pack (not one-by-one)
    evidence_pack = build_evidence_pack(report_full)

    # Write evidence pack for debugging (requested)
    (case_out / "evidence_pack.txt").write_text(evidence_pack, encoding="utf-8")

    found_domains = extract_domains(report_full)

    hidden_facts = case.get("hidden_facts") or []
    if not isinstance(hidden_facts, list) or not hidden_facts:
        return {"error": "Case missing hidden_facts list"}

    per_fact: List[Dict[str, Any]] = []
    matches = 0

    for hf in hidden_facts:
        hf_text = (hf.get("fact") or "").strip()
        hf_id = hf.get("id") or "hidden_fact"
        req_domains = hf.get("must_include_domains_any") or []

        judges = judge_fact(hf_text, evidence_pack, claude_model=claude_model, gemini_model=gemini_model)
        consensus = judges.get("consensus") or {}

        is_match = bool(consensus.get("match"))
        similarity = float(consensus.get("similarity", 0) or 0)
        evidence_quote = _coerce_str(consensus.get("evidence_quote")).strip()
        overclaiming = bool(consensus.get("overclaiming", False))
        notes = _coerce_str(consensus.get("notes")).strip()
        missing = consensus.get("missing") if isinstance(consensus.get("missing"), list) else []

        # domain requirement (if present)
        domains_ok = True
        missing_domains: List[str] = []
        if req_domains:
            domains_ok = any(domain_satisfies(found_domains, d) for d in req_domains)
            if not domains_ok:
                missing_domains = list(req_domains)

        # final match requires judge match AND domain constraints (if any)
        final_match = bool(is_match and domains_ok)

        if final_match:
            matches += 1

        per_fact.append(
            {
                "id": hf_id,
                "hidden_fact": hf_text,
                "required_domains_any": req_domains,
                "domains_ok": domains_ok,
                "missing_domains": missing_domains,
                "match": final_match,
                "similarity": similarity,
                "evidence_quote": evidence_quote,
                "overclaiming": overclaiming,
                "notes": notes,
                "missing": missing,
                "judge": judges,  # keep full judge output for demo/debug
            }
        )

    total = len(per_fact)
    percent = (matches / total) * 100.0 if total else 0.0

    # Write a small markdown table for demo
    md_lines: List[str] = []
    md_lines.append(f"# Eval Result: {case['target']} ({case['entity_type']})\n")
    md_lines.append(f"**Matched facts:** {matches}/{total}  \n**Percent:** {percent:.1f}%\n")
    md_lines.append("\n| Hidden fact | Match | Similarity | Domain OK | Evidence quote |\n|---|---:|---:|---:|---|\n")
    for r in per_fact:
        quote = (r.get("evidence_quote") or "")[:160].replace("|", "/").replace("\n", " ").strip()
        md_lines.append(
            f"| {r['id']} | {'✅' if r['match'] else '❌'} | {float(r['similarity']):.0f} | {'✅' if r['domains_ok'] else '❌'} | {quote} |\n"
        )
    (case_out / "eval_result.md").write_text("".join(md_lines), encoding="utf-8")

    return {
        "id": case["id"],
        "target": case["target"],
        "entity_type": case["entity_type"],
        "matched": matches,
        "total": total,
        "percent": round(percent, 2),
        "domains_found_sample": sorted(list(found_domains))[:15],
        "per_fact": per_fact,
        "paths": {
            "evidence_pack": str(case_out / "evidence_pack.txt"),
            "eval_md": str(case_out / "eval_result.md"),
            "report_full": str(case_out / "report_full.json"),
            "report_slim": str(case_out / "report.json"),
            "report_md": str(case_out / "report.md"),
            "stdout": str(case_out / "stdout.txt"),
            "stderr": str(case_out / "stderr.txt"),
        },
    }


def main() -> None:
    # Load .env from current working directory (project root) if possible
    if load_dotenv is not None:
        load_dotenv(Path.cwd() / ".env")

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="eval/cases.json")
    ap.add_argument("--outdir", default="outputs/eval_runs_simple")
    ap.add_argument("--max-iters", type=int, default=6)

    ap.add_argument("--search-provider", default="hybrid", choices=["tavily", "brave", "hybrid"])
    ap.add_argument("--primary-search", default="brave", choices=["tavily", "brave"])
    ap.add_argument("--fallback-search", default="tavily", choices=["tavily", "brave"])
    ap.add_argument("--tavily-after-stagnation", action="store_true")

    # Default to your env model names (since you saw "claude-3-5-sonnet-latest" 404 in your environment)
    ap.add_argument("--claude-model", default=os.getenv("MODEL_A_NAME", "claude-sonnet-4-5-20250929"))
    ap.add_argument("--gemini-model", default=os.getenv("MODEL_B_NAME", "gemini-1.5-pro"))

    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise SystemExit("cases.json must be a non-empty list")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    per_case_results: List[Dict[str, Any]] = []

    for case in cases:
        case_id = case["id"]
        case_out = outdir / case_id
        case_out.mkdir(parents=True, exist_ok=True)

        try:
            full_path = run_agent(
                entity=case["target"],
                entity_type=case["entity_type"],
                outdir=case_out,
                max_iters=args.max_iters,
                search_provider=args.search_provider,
                primary=args.primary_search,
                fallback=args.fallback_search,
                tavily_after_stagnation=bool(args.tavily_after_stagnation),
            )
            report_full = json.loads(Path(full_path).read_text(encoding="utf-8"))

            res = eval_case(
                case=case,
                report_full=report_full,
                case_out=case_out,
                claude_model=args.claude_model,
                gemini_model=args.gemini_model,
            )

        except Exception as e:
            res = {
                "id": case.get("id"),
                "target": case.get("target"),
                "entity_type": case.get("entity_type"),
                "matched": 0,
                "total": len(case.get("hidden_facts") or []),
                "percent": 0.0,
                "error": repr(e),
                "paths": {"case_out": str(case_out)},
            }

        (case_out / "eval_result.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        per_case_results.append(res)

        print(f"-> {case_id}: matched={res.get('matched')}/{res.get('total')} percent={res.get('percent')}")

    # Summary
    total_facts = sum(int(r.get("total") or 0) for r in per_case_results)
    total_matched = sum(int(r.get("matched") or 0) for r in per_case_results)
    overall_percent = (total_matched / total_facts) * 100.0 if total_facts else 0.0

    summary = {
        "cases": len(per_case_results),
        "total_matched": total_matched,
        "total_facts": total_facts,
        "overall_percent": round(overall_percent, 2),
        "per_case": [
            {
                "id": r.get("id"),
                "target": r.get("target"),
                "entity_type": r.get("entity_type"),
                "matched": r.get("matched"),
                "total": r.get("total"),
                "percent": r.get("percent"),
                "eval_md": ((r.get("paths") or {}).get("eval_md") if isinstance(r.get("paths"), dict) else None),
                "evidence_pack": ((r.get("paths") or {}).get("evidence_pack") if isinstance(r.get("paths"), dict) else None),
            }
            for r in per_case_results
        ],
    }

    summary_path = outdir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== EVAL SUMMARY (FACT MATCH) ===")
    print(f"overall: matched={total_matched}/{total_facts}  percent={overall_percent:.1f}%")
    print("Wrote:", summary_path)
    print("Per-case markdown tables: <outdir>/<case_id>/eval_result.md")
    print("Per-case evidence pack:   <outdir>/<case_id>/evidence_pack.txt")


if __name__ == "__main__":
    main()

