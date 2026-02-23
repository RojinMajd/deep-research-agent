# deep_research_agent/graph/workflow.py
from __future__ import annotations

import json
import re
import uuid
import unicodedata
import hashlib
from pathlib import Path
from typing import TypedDict, List, Dict, Any

from datetime import datetime, date
from copy import deepcopy
from pydantic import BaseModel

from langgraph.graph import StateGraph, END

from ..schemas.types import EntityType, Source, Fact, RiskFlag, Edge, Lead
from ..llm.registry import get_model_a, get_model_b
from ..search.async_search import run_search_queries_sync
from ..search.fetch import fetch_source_text

from ..validation.source_scoring import score_source
from ..validation.crossref import cross_reference_facts, cross_reference_risks
from ..validation.contradiction import detect_contradiction
from ..extract.prompts import PLAN_QUERIES_PROMPT, EXTRACT_PROMPT, JUDGE_PROMPT, REPORT_PROMPT
from ..scoring.voi import should_continue

from ..memory.visited import VisitedMemory, canonicalize_url
from ..leads.queue import extract_leads, pick_top_leads
from ..planning.templates import filing_query_templates

from deep_research_agent.graph_builder.build_graph import build_relationship_graph
from deep_research_agent.enrichers.wikidata import bootstrap_entity



print("USING WORKFLOW FROM:", __file__)
# ----------------------------
# Risk taxonomy (assessment-aligned)
# ----------------------------
# INTERNAL taxonomy used during extraction/judging (can be granular).
# FINAL Report schema expects a smaller set (see _REPORT_RISK_TYPES below).
RISK_TYPES = [
    "legal_litigation",
    "regulatory_compliance",
    "financial_integrity",
    "governance_ethics",
    "reputation_conduct",
    "information_quality",
    "security_privacy",
    "other",
]

# INTERNAL severities (can be granular). FINAL Report schema typically expects low|medium|high.
RISK_SEVERITIES = ["low", "medium", "high", "critical"]

# FINAL / Pydantic Report schema enums
_REPORT_RISK_TYPES = {
    "legal",
    "regulatory",
    "financial",
    "reputational",
    "governance",
    "operational",
    "security",
    "other",
}
_REPORT_SEVERITIES = {"low", "medium", "high"}
_REPORT_OVERALL_LEVELS = {"low", "medium", "high", "unknown"}

# Fallback prompt for risk-only extraction (kept here so workflow works
# even if you don't add a dedicated prompt in prompts.py).
RISK_ONLY_PROMPT = """
You are a due diligence risk analyst.

Goal: Identify potential RISK FLAGS about the target entity from the provided documents.

Return ONLY strict JSON with this schema:
{
  "risk_flags": [
    {
      "risk_id": "optional string",
      "category": "one of: legal_litigation | regulatory_compliance | financial_integrity | governance_ethics | reputation_conduct | information_quality | security_privacy | other",
      "severity": "low|medium|high|critical",
      "signal": "short description of the concerning signal",
      "confidence": 0.0-1.0,
      "source_url": "url of the document that supports this"
    }
  ]
}

Rules:
- If there is no credible risk signal, return {"risk_flags": []}.
- Do NOT invent allegations. Only flag what is supported by the given text.
- Keep each signal short and specific.
- Use "information_quality" for inconsistencies, unverifiable claims, identity ambiguity, contradictions, etc.
- Use "security_privacy" for privacy breaches, credential leaks, cyber incidents, data issues.
- Use "governance_ethics" for conflicts of interest, nepotism, corruption concerns, ethics issues.
- Use "financial_integrity" for fraud/scams/bankruptcy/payment issues.
- Use "legal_litigation" for lawsuits/criminal proceedings.
- Use "regulatory_compliance" for sanctions, compliance violations, regulatory actions.

Target entity: {target_entity}
Entity type: {entity_type}
Evidence id: {evidence_id}

Documents JSON:
{documents}
""".strip()


# ----------------------------
# State
# ----------------------------
class AgentState(TypedDict, total=False):
    entity: str
    entity_type: EntityType
    iteration: int
    max_iters: int

    # Controls
    use_rag_cache: bool
    use_reranker: bool
    max_queries_per_iter: int
    max_search_results_per_query: int
    max_pages_per_iter: int
    max_chars_per_page: int

    # Search selection
    search_provider: str
    primary_search: str
    fallback_search: str
    tavily_after_stagnation: bool

    # Extraction controls
    # If True, do Gemini extraction + risk second-pass per source.
    use_dual_model_risk: bool
    max_risks_per_source: int

    # IO
    subject: str
    queries: List[str]
    sources: List[Source]
    facts: List[Any]   # dicts
    edges: List[Any]   # dicts
    risks: List[Any]   # dicts
    report: Dict[str, Any]
    report_full: Dict[str, Any]
    metrics: Dict[str, Any]

    # Memory
    visited: Dict[str, Any]

    # leads / loop
    leads: List[Lead]

    # wikidata
    wikidata_bootstrap: Dict[str, Any]
    entity_aliases: List[str]

    # per-iter filtered sources
    relevant_sources: List[Source]
    stagnation_count: int


# ----------------------------
# Helpers
# ----------------------------
_PLACEHOLDER_RE = re.compile(r"{([a-zA-Z_][a-zA-Z0-9_]*)}")


def safe_format(template: str, **kwargs: Any) -> str:
    """
    Replace only {simple_identifiers} like {subject}, {state_summary}.
    Leave JSON braces { ... } untouched so prompt schemas don't crash.
    """
    def repl(m: re.Match) -> str:
        key = m.group(1)
        val = kwargs.get(key, "")
        return "" if val is None else str(val)
    return _PLACEHOLDER_RE.sub(repl, template)


def call_llm_text(model: Any, prompt: str) -> str:
    if hasattr(model, "invoke"):
        out = model.invoke(prompt)
    elif callable(model):
        out = model(prompt)
    else:
        raise TypeError(f"Model object has no invoke() and is not callable: {type(model)}")

    if hasattr(out, "content"):
        content = out.content
        if isinstance(content, list):
            parts = []
            for x in content:
                if isinstance(x, str):
                    parts.append(x)
                elif isinstance(x, dict):
                    parts.append(json.dumps(x, ensure_ascii=False))
                else:
                    parts.append(str(x))
            return "\n".join(parts)
        return str(content)

    if isinstance(out, (dict, list)):
        return json.dumps(out, ensure_ascii=False)
    return str(out)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _extract_json_candidate(s: str) -> str | None:
    if not s:
        return None
    i = s.find("{")
    j = s.rfind("}")
    if i != -1 and j != -1 and j > i:
        return s[i: j + 1].strip()
    i = s.find("[")
    j = s.rfind("]")
    if i != -1 and j != -1 and j > i:
        return s[i: j + 1].strip()
    return None


def parse_json_loose(text: Any, fallback: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text

    s = (str(text) if text is not None else "").strip()
    if not s:
        return fallback

    m = _JSON_FENCE_RE.search(s)
    if m:
        block = (m.group(1) or "").strip()
        cand = _extract_json_candidate(block)
        if cand:
            try:
                return json.loads(cand)
            except Exception:
                pass

    try:
        return json.loads(s)
    except Exception:
        pass

    cand = _extract_json_candidate(s)
    if cand:
        try:
            return json.loads(cand)
        except Exception:
            pass

    return fallback


def build_state_summary(state: AgentState) -> str:
    it = int(state.get("iteration", 0))
    facts = state.get("facts") or []
    edges = state.get("edges") or []
    risks = state.get("risks") or []
    srcs = state.get("sources") or []
    rel = state.get("relevant_sources") or []
    return (
        f"iteration={it}; sources={len(srcs)}; relevant_sources={len(rel)}; "
        f"facts={len(facts)}; edges={len(edges)}; risks={len(risks)}"
    )


def _dedupe_sources(sources: List[Source]) -> List[Source]:
    seen = set()
    out: List[Source] = []
    for s in sources:
        try:
            key = canonicalize_url(s.url)
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _merge_sources_by_url(existing: List[Source], incoming: List[Source]) -> List[Source]:
    """
    Merge sources by canonical URL, preferring the version that has retrieved_text.
    Keeps title/snippet if missing.
    """
    by_url: Dict[str, Source] = {}
    order: List[str] = []

    def _put(src: Source) -> None:
        try:
            k = canonicalize_url(src.url)
        except Exception:
            return
        if k not in by_url:
            by_url[k] = src
            order.append(k)
            return

        cur = by_url[k]
        cur_txt = getattr(cur, "retrieved_text", None) or ""
        new_txt = getattr(src, "retrieved_text", None) or ""

        better = src if (len(new_txt) > len(cur_txt)) else cur
        if not getattr(better, "title", None):
            better.title = getattr(cur, "title", None) or getattr(src, "title", None)
        if not getattr(better, "snippet", None):
            better.snippet = getattr(cur, "snippet", None) or getattr(src, "snippet", None)
        by_url[k] = better

    for s in existing or []:
        _put(s)
    for s in incoming or []:
        _put(s)

    return [by_url[k] for k in order if k in by_url]


def _rank_sources(sources: List[Source]) -> List[Source]:
    def key(s: Source) -> float:
        try:
            return float(score_source(s.url))
        except Exception:
            return 0.0
    return sorted(sources, key=key, reverse=True)


def _get_visited(state: AgentState) -> VisitedMemory:
    raw = state.get("visited")
    mem = VisitedMemory()
    if isinstance(raw, dict) and hasattr(VisitedMemory, "from_dict"):
        try:
            return VisitedMemory.from_dict(raw)  # type: ignore
        except Exception:
            return mem
    if isinstance(raw, (list, set, tuple)):
        for u in raw:
            try:
                mem.add(str(u))
            except Exception:
                pass
    return mem


def _set_visited(state: AgentState, mem: VisitedMemory) -> None:
    if hasattr(mem, "to_dict"):
        try:
            state["visited"] = mem.to_dict()  # type: ignore
            return
        except Exception:
            pass
    for attr in ("urls", "seen_urls", "_seen", "_urls", "visited"):
        if hasattr(mem, attr):
            val = getattr(mem, attr)
            if isinstance(val, (set, list, tuple)):
                state["visited"] = list(val)
                return
    state["visited"] = []


def _visited_has(mem: Any, url: str) -> bool:
    if mem is None:
        return False
    for name in ("seen", "has", "contains", "is_visited"):
        fn = getattr(mem, name, None)
        if callable(fn):
            try:
                return bool(fn(url))
            except Exception:
                pass
    try:
        return url in mem  # type: ignore
    except Exception:
        pass
    for attr in ("urls", "seen_urls", "_seen", "_urls", "visited"):
        v = getattr(mem, attr, None)
        if isinstance(v, (set, list, tuple)):
            return url in v
    return False


def _detect_contradictions_safe(model: Any, facts: Any, edges: Any, risks: Any) -> list:
    import inspect
    try:
        sig = inspect.signature(detect_contradiction)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        n = len(params)
        if n >= 4:
            return detect_contradiction(model, facts, edges, risks)  # type: ignore
        if n == 3:
            return detect_contradiction(model, facts, edges)  # type: ignore
        if n == 2:
            return detect_contradiction(model, facts)  # type: ignore
        return detect_contradiction(model, facts, edges, risks)  # type: ignore
    except Exception:
        return []


def _dedupe_dict_items(items: list, key_fields: list[str]) -> list:
    seen = set()
    out = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        parts = []
        for f in key_fields:
            v = it.get(f)
            if isinstance(v, str):
                parts.append(v.strip().lower())
            elif v is None:
                parts.append("")
            else:
                parts.append(str(v))
        k = "|".join(parts).strip()
        if not k:
            try:
                k = json.dumps(it, sort_keys=True, ensure_ascii=False)[:500]
            except Exception:
                k = str(it)[:500]
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def _coerce_citations(obj: dict) -> list[str]:
    for k in ("citations", "sources", "evidence", "urls", "evidence_urls", "corroboration_urls"):
        v = obj.get(k)
        if isinstance(v, list):
            out = []
            for u in v:
                if isinstance(u, str) and u.strip():
                    out.append(u.strip())
            return out
        if isinstance(v, str) and v.strip():
            return [v.strip()]
    sup = obj.get("support")
    if isinstance(sup, list):
        out = []
        for it in sup:
            if isinstance(it, dict) and isinstance(it.get("source_url"), str):
                out.append(it["source_url"])
        return [u for u in out if u]
    return []


def enforce_triangulation(facts: list, risks: list) -> tuple[list, list]:
    def _apply(items: list) -> list:
        out = []
        for it in items or []:
            if not isinstance(it, dict):
                continue
            cites = _coerce_citations(it)
            uniq = []
            seen = set()
            for u in cites:
                try:
                    cu = canonicalize_url(u)
                except Exception:
                    cu = u.strip()
                if cu and cu not in seen:
                    seen.add(cu)
                    uniq.append(u)
            it["citations"] = uniq
            it["source_count"] = len(uniq)
            if len(uniq) >= 2:
                it["reliability"] = it.get("reliability") or "high"
            elif len(uniq) == 1:
                it["reliability"] = it.get("reliability") or "medium"
            else:
                it["reliability"] = it.get("reliability") or "low"
            out.append(it)
        return out
    return _apply(facts), _apply(risks)


# ----------------------------
# Report-schema normalizers for risks
# ----------------------------
def _normalize_report_risk_type(rt: Any) -> str:
    x = (str(rt or "").strip().lower()) if rt is not None else ""
    if x in _REPORT_RISK_TYPES:
        return x

    granular_to_allowed = {
        "legal_litigation": "legal",
        "regulatory_compliance": "regulatory",
        "financial_integrity": "financial",
        "reputation_conduct": "reputational",
        "information_quality": "other",
        "governance_ethics": "governance",
        "security_privacy": "security",
    }
    if x in granular_to_allowed:
        return granular_to_allowed[x]

    legacy = {
        "lawsuit": "legal",
        "crime": "legal",
        "sanctions": "regulatory",
        "regulatory": "regulatory",
        "fraud": "financial",
        "scam": "financial",
        "bankruptcy": "financial",
        "harassment": "reputational",
        "misinfo": "reputational",
        "privacy": "security",
        "security": "security",
        "other": "other",
    }
    return legacy.get(x, "other")


def _normalize_report_severity(sev: Any) -> str:
    x = (str(sev or "").strip().lower()) if sev is not None else ""
    if x in _REPORT_SEVERITIES:
        return x
    if x in ("critical", "severe", "major"):
        return "high"
    if x in ("moderate", "med"):
        return "medium"
    if x in ("minor",):
        return "low"
    return "medium"


def _risk_by_category(risks: list) -> Dict[str, str]:
    """
    Highest severity per FINAL report risk_type category.
    Output severities are clamped to low|medium|high.
    """
    rank = {"low": 1, "medium": 2, "high": 3}
    out: Dict[str, str] = {}
    for r in risks or []:
        if not isinstance(r, dict):
            continue
        cat = _normalize_report_risk_type(r.get("risk_type") or r.get("category") or "other")
        sev = _normalize_report_severity(r.get("severity") or r.get("level") or "medium")
        prev = out.get(cat)
        if not prev or rank[sev] > rank.get(prev, 0):
            out[cat] = sev

    # If no risks at all, default everything to "low" but overall becomes "unknown".
    for rt in sorted(_REPORT_RISK_TYPES):
        out.setdefault(rt, "low")
    return out


def _overall_risk_from_risks(risks: list) -> str:
    if not risks:
        return "unknown"

    CORE_RISK_TYPES = {"legal", "regulatory", "financial", "governance", "security"}

    def _norm_type(x: object) -> str:
        s = (str(x or "").strip().lower()) if x is not None else ""
        return s or "other"

    def _norm_sev(x: object) -> str:
        s = (str(x or "").strip().lower()) if x is not None else "medium"
        if s in ("critical", "severe", "major"):
            return "high"
        if s in ("moderate", "med"):
            return "medium"
        if s in ("minor", "low"):
            return "low"
        if s in ("high", "medium", "low"):
            return s
        return "medium"

    def _clamp01(x: object, default: float = 0.6) -> float:
        try:
            v = float(x)
            if v != v:
                return default
            return max(0.0, min(1.0, v))
        except Exception:
            return default

    def _risk_points(sev: str, conf: float) -> float:
        base = {"low": 0.5, "medium": 1.0, "high": 2.0}.get(sev, 1.0)
        mult = 0.6 + 0.5 * conf
        return base * mult

    core_high = 0
    core_med = 0
    nonblock_high = 0
    nonblock_med = 0

    total_points = 0.0
    for r in risks or []:
        if not isinstance(r, dict):
            continue
        rtype = _norm_type(r.get("risk_type") or r.get("category") or r.get("type") or "other")
        sev = _norm_sev(r.get("severity") or r.get("level") or r.get("risk_level") or "medium")
        conf = _clamp01(r.get("confidence"), 0.6)
        pts = _risk_points(sev, conf)
        total_points += pts

        if rtype in CORE_RISK_TYPES:
            if sev == "high":
                core_high += 1
            elif sev == "medium":
                core_med += 1
        else:
            if sev == "high":
                nonblock_high += 1
            elif sev == "medium":
                nonblock_med += 1

    if total_points <= 0.0:
        return "unknown"

    if core_high >= 1:
        return "high"
    if core_med >= 2:
        return "high"
    if nonblock_high >= 2:
        return "medium"
    if nonblock_med >= 3:
        return "medium"
    if core_med >= 1:
        return "medium"
    if total_points >= 3.0:
        return "medium"
    return "low"


# ----------------------------
# identity/disambiguation
# ----------------------------
def _normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_context_anchors_from_wikidata(state: AgentState) -> List[str]:
    info = state.get("wikidata_bootstrap") or {}
    top = info.get("top") or {}
    desc = (top.get("description") or "") if isinstance(top, dict) else ""
    label = (top.get("label") or "") if isinstance(top, dict) else ""
    blob = " ".join([label, desc])
    toks = [t for t in _normalize_text(blob).split() if len(t) >= 4]
    return toks[:8]


def _source_mentions_identity(subject: str, entity_type: str, aliases: List[str], anchors: List[str], text: str) -> bool:
    t = _normalize_text(text)
    if not t:
        return False

    subj_n = _normalize_text(subject)
    if subj_n and subj_n in t:
        return True

    alias_norms = [_normalize_text(a) for a in aliases if a and len(a) >= 4]
    if any(a in t for a in alias_norms):
        return True

    if entity_type == "person":
        parts = subject.split()
        last = parts[-1] if len(parts) >= 2 else ""
        last_n = _normalize_text(last)
        if last_n and last_n in t:
            hit = 0
            for a in anchors:
                if a and a in t:
                    hit += 1
                    if hit >= 2:
                        return True
    return False


def _select_relevant_sources(state: AgentState) -> List[Source]:
    subject = (state.get("subject") or state.get("entity") or "").strip()
    entity_type = state.get("entity_type", "person")
    aliases = state.get("entity_aliases", []) or []
    anchors = _build_context_anchors_from_wikidata(state)

    max_pages = int(state.get("max_pages_per_iter", 8))
    max_chars = int(state.get("max_chars_per_page", 18000))

    pool = _rank_sources(_dedupe_sources(state.get("sources", []) or []))

    keep: List[Source] = []
    for s in pool:
        txt = (getattr(s, "retrieved_text", None) or getattr(s, "snippet", None) or "").strip()
        if not txt:
            continue
        if len(txt) >= 300:
            if not _source_mentions_identity(subject, entity_type, aliases, anchors, txt):
                continue
        keep.append(s)
        if len(keep) >= max_pages:
            break

    if not keep:
        for s in pool:
            txt = (getattr(s, "retrieved_text", None) or getattr(s, "snippet", None) or "").strip()
            if not txt:
                continue
            keep.append(s)
            if len(keep) >= max_pages:
                break

    for s in keep:
        if getattr(s, "retrieved_text", None):
            s.retrieved_text = (s.retrieved_text or "")[:max_chars]

    return keep


# ----------------------------
# schema helpers
# ----------------------------
def _pyd_to_dict(obj: Any) -> dict | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()  # type: ignore
        except Exception:
            pass
    if hasattr(obj, "dict"):
        try:
            return obj.dict()  # type: ignore
        except Exception:
            pass
    return None


def _model_list_to_dicts(items: Any) -> list[dict]:
    out: list[dict] = []
    if not isinstance(items, list):
        return out
    for x in items:
        if isinstance(x, dict):
            out.append(x)
            continue
        d = _pyd_to_dict(x)
        if isinstance(d, dict):
            out.append(d)
    return out


def _stable_source_id(url: str) -> str:
    return hashlib.sha1((url or "").encode("utf-8")).hexdigest()[:16]


def _url_to_source_id(state: AgentState, url: str) -> str:
    url = (url or "").strip()
    if not url:
        return _stable_source_id("")

    sources = state.get("sources") or []
    for s in sources:
        try:
            if getattr(s, "url", None) == url and getattr(s, "source_id", None):
                return str(s.source_id)
        except Exception:
            pass

    sid = _stable_source_id(url)
    try:
        src = Source(source_id=sid, url=url, title=None, snippet=None, retrieved_text=None)
        sources.append(src)
        state["sources"] = sources
    except Exception:
        pass
    return sid


_KIND_MAP = {
    "bio": "bio",
    "timeline": "event",
    "news": "event",
    "event": "event",
    "affiliation": "role",
    "ownership": "financial",
    "finance": "financial",
    "legal": "event",
    "regulatory": "event",
    "other": "other",
}

_RISK_MAP = {
    "lawsuit": "legal_litigation",
    "crime": "legal_litigation",
    "regulatory": "regulatory_compliance",
    "sanctions": "regulatory_compliance",
    "compliance": "regulatory_compliance",
    "fraud": "financial_integrity",
    "scam": "financial_integrity",
    "bankruptcy": "financial_integrity",
    "conflict_of_interest": "governance_ethics",
    "corruption": "governance_ethics",
    "ethics": "governance_ethics",
    "harassment": "reputation_conduct",
    "abuse": "reputation_conduct",
    "misconduct": "reputation_conduct",
    "misinfo": "information_quality",
    "inconsistency": "information_quality",
    "contradiction": "information_quality",
    "privacy": "security_privacy",
    "security": "security_privacy",
    "cyber": "security_privacy",
    "data_breach": "security_privacy",
    "other": "other",
}


def _clamp01(x: Any, default: float = 0.5) -> float:
    try:
        v = float(x)
        if v != v:
            return default
        return max(0.0, min(1.0, v))
    except Exception:
        return default


def _normalize_risk_type(x: Any) -> str:
    s = (str(x or "").strip().lower()) if x is not None else ""
    if not s:
        return "other"
    if s in RISK_TYPES:
        return s
    return _RISK_MAP.get(s, "other")


def _normalize_severity(x: Any) -> str:
    s = (str(x or "").strip().lower()) if x is not None else "medium"
    if s in RISK_SEVERITIES:
        return s
    if s in ("minor", "low"):
        return "low"
    if s in ("moderate", "med"):
        return "medium"
    if s in ("severe", "major"):
        return "high"
    return "medium"


def _norm_fact(ex: dict, state: AgentState) -> dict:
    obj = ex.get("object") or ex.get("obj") or ""
    kind_in = (ex.get("type") or ex.get("kind") or "other").strip().lower()
    kind = _KIND_MAP.get(kind_in, "other")

    url = ex.get("source_url") or ex.get("url") or ""
    sid = _url_to_source_id(state, url)

    return {
        "fact_id": ex.get("fact_id") or uuid.uuid4().hex[:16],
        "kind": kind,
        "subject": ex.get("subject") or state.get("subject") or "",
        "predicate": ex.get("predicate") or ex.get("relation") or "",
        "obj": obj,
        "start_date": ex.get("start_date") or ex.get("date") or None,
        "end_date": ex.get("end_date") or None,
        "evidence": [sid] if sid else [],
        "confidence": _clamp01(ex.get("confidence"), 0.5),
    }


def _norm_edge(ex: dict, state: AgentState) -> dict:
    url = ex.get("source_url") or ex.get("url") or ""
    sid = _url_to_source_id(state, url)

    frm = ex.get("from_entity") or ex.get("from") or ""
    to = ex.get("to_entity") or ex.get("to") or ""

    return {
        "from_entity": frm,
        "to_entity": to,
        "relation": ex.get("relation") or ex.get("predicate") or "",
        "evidence": [sid] if sid else [],
        "confidence": _clamp01(ex.get("confidence") or ex.get("strength"), 0.5),
        "from": frm,
        "to": to,
    }


def _norm_risk(ex: dict, state: AgentState) -> dict:
    cat = ex.get("category") or ex.get("risk_type") or "other"
    rtype = _normalize_risk_type(cat)
    url = ex.get("source_url") or ex.get("url") or ""
    sid = _url_to_source_id(state, url)
    desc = ex.get("signal") or ex.get("description") or ex.get("summary") or ""

    return {
        "risk_id": ex.get("risk_id") or uuid.uuid4().hex[:16],
        "risk_type": rtype,  # INTERNAL here
        "severity": _normalize_severity(ex.get("severity")),
        "description": desc,
        "evidence": [sid] if sid else [],
        "confidence": _clamp01(ex.get("confidence"), 0.5),
        "model": ex.get("model"),
    }


def _finalize_fact(d: dict, state: AgentState) -> dict:
    d = dict(d)

    if not d.get("kind"):
        kind_in = (d.get("type") or d.get("kind") or "other")
        d["kind"] = _KIND_MAP.get(str(kind_in).strip().lower(), "other")

    if not d.get("obj"):
        if d.get("object") is not None:
            d["obj"] = d.get("object")
        elif d.get("value") is not None:
            d["obj"] = d.get("value")
        else:
            d["obj"] = ""

    if not d.get("subject"):
        d["subject"] = state.get("subject") or state.get("entity") or ""
    if not d.get("predicate"):
        d["predicate"] = d.get("relation") or d.get("predicate") or ""

    ev = d.get("evidence")
    if not isinstance(ev, list):
        cites = _coerce_citations(d)
        d["evidence"] = [_url_to_source_id(state, u) for u in cites[:6]] if cites else []
    else:
        d["evidence"] = [str(x) for x in ev if str(x).strip()]

    d["confidence"] = _clamp01(d.get("confidence"), 0.5)

    if not d.get("fact_id"):
        d["fact_id"] = uuid.uuid4().hex[:16]

    if "start_date" not in d and "date" in d:
        d["start_date"] = d.get("date")

    return d


def _finalize_risk(d: dict, state: AgentState) -> dict:
    d = dict(d)

    d["risk_type"] = _normalize_risk_type(d.get("risk_type") or d.get("category") or "other")
    if not d.get("description"):
        d["description"] = d.get("signal") or d.get("summary") or ""
    d["severity"] = _normalize_severity(d.get("severity"))

    ev = d.get("evidence")
    if not isinstance(ev, list):
        cites = _coerce_citations(d)
        d["evidence"] = [_url_to_source_id(state, u) for u in cites[:6]] if cites else []
    else:
        d["evidence"] = [str(x) for x in ev if str(x).strip()]

    d["confidence"] = _clamp01(d.get("confidence"), 0.5)

    if not d.get("risk_id"):
        d["risk_id"] = uuid.uuid4().hex[:16]

    return d


def _coerce_report_key_findings(kf: Any) -> list[str]:
    if not isinstance(kf, list):
        return []
    out: list[str] = []
    for x in kf:
        if isinstance(x, str) and x.strip():
            out.append(x.strip())
        elif isinstance(x, dict):
            v = x.get("finding") or x.get("text") or x.get("item")
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
    return out


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, BaseModel):
        return _to_jsonable(x.model_dump())

    if hasattr(x, "__fspath__"):
        try:
            return str(x)
        except Exception:
            pass

    if isinstance(x, (datetime, date)):
        return x.isoformat()

    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}

    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]

    if isinstance(x, set):
        return [_to_jsonable(v) for v in sorted(list(x), key=lambda z: str(z))]

    if isinstance(x, (str, int, float, bool)) or x is None:
        return x

    return str(x)


def _coerce_connections_to_edge_schema(conns: Any) -> list[dict]:
    if not conns:
        return []
    if not isinstance(conns, list):
        conns = [conns]

    def _as_list(v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, list):
            out = []
            for it in v:
                if it is None:
                    continue
                s = str(it).strip()
                if s:
                    out.append(s)
            return out
        s = str(v).strip()
        return [s] if s else []

    out: list[dict] = []
    for c in conns:
        if isinstance(c, BaseModel):
            try:
                c = c.model_dump()
            except Exception:
                continue
        if not isinstance(c, dict):
            continue

        frm = c.get("from_entity") or c.get("from")
        to = c.get("to_entity") or c.get("to")
        rel = c.get("relation") or c.get("predicate") or c.get("type") or ""

        if not frm or not to:
            continue

        evidence = (
            c.get("evidence")
            or c.get("evidence_urls")
            or c.get("citations")
            or c.get("sources")
            or c.get("urls")
            or []
        )

        conf = _clamp01(c.get("confidence", 0.5), 0.5)

        out.append(
            {
                "from_entity": str(frm),
                "to_entity": str(to),
                "relation": str(rel) if rel is not None else "",
                "evidence": _as_list(evidence),
                "confidence": conf,
            }
        )

    return out


def _entity_reliability(state: AgentState) -> float:
    facts = state.get("facts") or []
    if not facts:
        return 0.0

    total = 0.0
    weight = 0.0

    for f in facts:
        if not isinstance(f, dict):
            continue
        c = _clamp01(f.get("confidence"), 0.5)
        n_sources = len(f.get("evidence") or [])
        w = min(1.0, 0.5 + 0.25 * n_sources)
        total += c * w
        weight += w

    return round(total / max(weight, 1e-6), 3)


def _build_risk_breakdown(risks: list[dict]) -> dict:
    buckets: dict[str, list[dict]] = {rt: [] for rt in RISK_TYPES}
    for r in risks or []:
        if not isinstance(r, dict):
            continue
        rt = _normalize_risk_type(r.get("risk_type") or r.get("category") or "other")
        buckets.setdefault(rt, []).append(r)

    def sev_rank(s: str) -> int:
        s = _normalize_severity(s)
        return {"low": 1, "medium": 2, "high": 3, "critical": 4}.get(s, 2)

    breakdown = {}
    for rt, items in buckets.items():
        if not items:
            breakdown[rt] = {"count": 0, "top_severity": None, "avg_confidence": 0.0}
            continue
        top = max((i.get("severity") for i in items), key=lambda x: sev_rank(str(x)))
        avgc = sum(_clamp01(i.get("confidence"), 0.5) for i in items) / max(1, len(items))
        breakdown[rt] = {
            "count": len(items),
            "top_severity": _normalize_severity(top),
            "avg_confidence": round(avgc, 3),
        }

    for rt in list(buckets.keys()):
        buckets[rt] = sorted(
            buckets[rt],
            key=lambda x: (sev_rank(x.get("severity")), _clamp01(x.get("confidence"), 0.5)),
            reverse=True,
        )

    return {"risk_breakdown": breakdown, "risks_by_type": buckets}


def _coerce_risks_to_report_schema(risks: Any) -> list[dict]:
    """
    Ensure each risk matches FINAL Report schema:
      risk_type in allowed literals
      severity in allowed literals
    Keep minimal keys so we don't risk Report(extra="forbid") explosions.
    """
    if not isinstance(risks, list):
        return []

    allowed_keys = {"risk_id", "risk_type", "severity", "description", "evidence", "confidence"}

    out: list[dict] = []
    for r in risks:
        if not isinstance(r, dict):
            continue

        rr = {k: r.get(k) for k in allowed_keys if k in r}
        rr["risk_id"] = rr.get("risk_id") or uuid.uuid4().hex[:16]
        rr["risk_type"] = _normalize_report_risk_type(r.get("risk_type") or r.get("category") or "other")
        rr["severity"] = _normalize_report_severity(r.get("severity") or "medium")
        rr["description"] = (r.get("description") or r.get("signal") or r.get("summary") or "").strip()
        rr["confidence"] = _clamp01(r.get("confidence"), 0.5)

        ev = r.get("evidence")
        if isinstance(ev, list):
            rr["evidence"] = [str(x) for x in ev if str(x).strip()][:6]
        else:
            rr["evidence"] = []
        out.append(rr)

    return out


def _category_risk_summary(risks: list[dict]) -> dict:
    if not risks:
        return {}

    sev_val = {"low": 1.0, "medium": 2.0, "high": 3.0}
    rel_mult = {"high": 1.0, "medium": 0.75, "low": 0.5}

    buckets: dict[str, list[dict]] = {}
    for r in risks:
        if not isinstance(r, dict):
            continue
        cat = (r.get("risk_type") or "other").strip()
        buckets.setdefault(cat, []).append(r)

    out: dict[str, dict] = {}
    for cat, items in buckets.items():
        w_sum = 0.0
        sev_sum = 0.0
        conf_sum = 0.0
        w_low = 0.0
        w_medplus = 0.0

        sources_total = 0
        n = 0

        for r in items:
            sev = (r.get("severity") or "medium").lower().strip()
            if sev not in sev_val:
                sev = "medium"

            conf = _clamp01(r.get("confidence"), 0.5)
            sc = int(r.get("source_count") or 0)
            sources_total += sc

            rel = (r.get("reliability") or "medium").lower().strip()
            rm = rel_mult.get(rel, 0.75)

            src_boost = 1.0 + min(2.0, 0.5 * sc)
            w = conf * src_boost * rm

            w_sum += w
            sev_sum += w * sev_val[sev]
            conf_sum += w * conf
            n += 1

            if sev == "low":
                w_low += w
            else:
                w_medplus += w

        if w_sum <= 1e-9:
            out[cat] = {
                "level": "unknown",
                "score": 0.0,
                "signals": n,
                "sources_total": sources_total,
                "confidence_avg": 0.0,
                "tradeoff": "Insufficient weighted evidence.",
            }
            continue

        score = sev_sum / w_sum
        conf_avg = conf_sum / w_sum
        medplus_ratio = w_medplus / (w_low + w_medplus + 1e-9)

        if medplus_ratio >= 0.65 and score >= 2.4:
            level = "high"
            tradeoff = "Most corroborated signals are medium/high; weighted average is high."
        elif medplus_ratio >= 0.55 or score >= 2.0:
            level = "medium"
            tradeoff = "Mixed signals; majority weight supports at least medium concerns."
        else:
            level = "low"
            tradeoff = "Signals are mostly low severity or low-weight (weakly supported)."

        out[cat] = {
            "level": level,
            "score": round(score, 3),
            "signals": n,
            "sources_total": sources_total,
            "confidence_avg": round(conf_avg, 3),
            "tradeoff": tradeoff,
        }

    return out


def ensure_report_schema(subject: str, report_obj: dict, state: AgentState) -> dict:
    # Kept for compatibility, but we will NOT rely on LLM for core arrays.
    report_obj = report_obj if isinstance(report_obj, dict) else {}

    report_obj.setdefault("entity", subject)
    report_obj.setdefault("entity_type", state.get("entity_type", "person"))
    report_obj.setdefault("subject", report_obj.get("subject") or subject)
    report_obj.setdefault("summary", report_obj.get("summary") or "")

    report_obj["key_findings"] = _coerce_report_key_findings(report_obj.get("key_findings"))

    report_obj.setdefault("limitations", report_obj.get("limitations") or [])
    report_obj.setdefault("connection_map", report_obj.get("connection_map") or {})
    report_obj.setdefault("contradictions", report_obj.get("contradictions") or {})

    return report_obj


def _strip_key_recursive(x: Any, key: str) -> Any:
    if isinstance(x, dict):
        x.pop(key, None)
        for k, v in list(x.items()):
            x[k] = _strip_key_recursive(v, key)
        return x
    if isinstance(x, list):
        return [_strip_key_recursive(v, key) for v in x]
    return x


def _strip_keys_recursive(x: Any, keys: list[str]) -> Any:
    for k in keys:
        x = _strip_key_recursive(x, k)
    return x


def slim_report_for_humans(report_obj: Dict[str, Any], quote_max_chars: int = 160) -> Dict[str, Any]:
    r = deepcopy(report_obj)

    sources = r.get("sources") or []
    slim_sources = []

    for s in sources[:30]:
        if not isinstance(s, dict):
            d = _pyd_to_dict(s)
            if not isinstance(d, dict):
                continue
            s = d

        s = dict(s)
        s.pop("retrieved_text", None)
        s.pop("raw_text", None)
        s.pop("text", None)
        s.pop("content", None)
        s.pop("domain", None)

        slim_sources.append(
            {
                "source_id": s.get("source_id"),
                "url": s.get("url"),
                "title": s.get("title"),
                "reliability": s.get("reliability", "medium"),
                "reliability_reason": s.get("reliability_reason"),
                "snippet": (s.get("snippet") or "")[:quote_max_chars]
                if isinstance(s.get("snippet"), str)
                else s.get("snippet"),
            }
        )

    r["sources"] = slim_sources

    def _slim_items(items: List[dict], evidence_key: str = "evidence") -> List[dict]:
        out = []
        for it in items or []:
            if not isinstance(it, dict):
                continue
            it2 = dict(it)
            for k in ("quote", "support", "supporting_quotes", "raw_text", "retrieved_text", "domain"):
                it2.pop(k, None)
            ev = it2.get(evidence_key) or []
            if isinstance(ev, list):
                it2[evidence_key] = ev[:6]
            out.append(it2)
        return out

    r["facts"] = _slim_items(r.get("facts") or [], "evidence")
    r["risks"] = _slim_items(r.get("risks") or [], "evidence")
    r["connections"] = _slim_items(r.get("connections") or [], "evidence")

    # hard recursive strip too
    r = _strip_keys_recursive(r, ["retrieved_text", "domain", "raw_text", "text", "content"])
    return r


def _extract_risks_with_second_model(
    model: Any,
    subject: str,
    entity_type: str,
    evidence_id: str,
    url: str,
    text: str,
) -> list[dict]:
    try:
        documents = json.dumps([{"url": url or "unknown", "text": (text or "")[:18000]}], ensure_ascii=False)
        prompt = safe_format(
            RISK_ONLY_PROMPT,
            target_entity=subject,
            entity_type=entity_type,
            evidence_id=evidence_id,
            documents=documents,
        )
        raw = call_llm_text(model, prompt)
        resp = parse_json_loose(raw, fallback={"risk_flags": []})
        if isinstance(resp, dict) and isinstance(resp.get("risk_flags"), list):
            out = []
            for r in resp.get("risk_flags") or []:
                if not isinstance(r, dict):
                    continue
                if not (r.get("source_url") or r.get("url")):
                    r["source_url"] = url
                r["model"] = r.get("model") or "model_a_risk_pass"
                out.append(r)
            return out
    except Exception:
        pass
    return []


# ----------------------------
# Markdown helpers (heatmap + drivers)
# ----------------------------
def _sev_rank_final(sev: str) -> int:
    sev = (sev or "").strip().lower()
    return {"low": 1, "medium": 2, "high": 3}.get(sev, 2)


def _make_risk_heatmap_table(overall: str, risk_by_category: dict) -> str:
    overall = (overall or "unknown").strip().lower()
    risk_by_category = risk_by_category or {}

    ordered = ["legal", "regulatory", "financial", "governance", "security", "reputational", "operational", "other"]

    def fmt(x: str) -> str:
        x = (x or "unknown").strip().lower()
        return x.upper()

    rows = []
    rows.append("## Risk Overview (Top-line)")
    rows.append(f"- **Overall**: **{fmt(overall)}**")
    rows.append("")
    rows.append("| Category | Level |")
    rows.append("|---|---|")

    for cat in ordered:
        lvl = (risk_by_category.get(cat) or "low").strip().lower()
        rows.append(f"| **{cat}** | **{fmt(lvl)}** |")

    return "\n".join(rows).strip()


def _top_drivers_by_category(risks: list[dict], per_cat: int = 2, max_len: int = 160) -> dict[str, list[str]]:
    if not isinstance(risks, list):
        return {}

    buckets: dict[str, list[dict]] = {}
    for r in risks:
        if not isinstance(r, dict):
            continue
        cat = (r.get("risk_type") or "other").strip().lower()
        buckets.setdefault(cat, []).append(r)

    out: dict[str, list[str]] = {}
    for cat, items in buckets.items():
        items_sorted = sorted(
            items,
            key=lambda x: (
                _sev_rank_final(str(x.get("severity") or "medium")),
                float(x.get("confidence") or 0.0),
            ),
            reverse=True,
        )[: max(1, int(per_cat))]

        lines: list[str] = []
        for r in items_sorted:
            sev = (r.get("severity") or "medium").strip().lower()
            desc = (r.get("description") or "").strip().replace("\n", " ")
            if len(desc) > max_len:
                desc = desc[: max_len - 1].rstrip() + "…"
            conf_txt = ""
            try:
                conf_txt = f" (conf {float(r.get('confidence')):.2f})"
            except Exception:
                conf_txt = ""
            lines.append(f"- **{sev.upper()}**{conf_txt} — {desc}")
        if lines:
            out[cat] = lines

    return out


def _make_top_drivers_section(risks: list[dict], risk_by_category: dict, per_cat: int = 2) -> str:
    risk_by_category = risk_by_category or {}
    drivers = _top_drivers_by_category(risks or [], per_cat=per_cat)

    ordered = ["legal", "regulatory", "financial", "governance", "security", "reputational", "operational", "other"]
    lines = ["## Top Drivers by Category"]

    any_added = False
    for cat in ordered:
        lvl = (risk_by_category.get(cat) or "low").strip().lower()
        cat_drivers = drivers.get(cat) or []
        if not cat_drivers:
            continue
        any_added = True
        lines.append(f"### {cat} (**{lvl.upper()}**)")
        lines.extend(cat_drivers)

    if not any_added:
        lines.append("- No specific drivers were extracted.")

    return "\n".join(lines).strip()


# ----------------------------
# Nodes (unchanged except write_report)
# ----------------------------
def node_wikidata_bootstrap(state: AgentState) -> AgentState:
    try:
        subject = (state.get("subject") or state.get("entity") or "").strip()
        if not subject:
            return state
        state["subject"] = subject

        info = bootstrap_entity(subject)
        state["wikidata_bootstrap"] = info

        aliases: List[str] = []
        if info.get("found") and info.get("top"):
            top = info["top"]
            aliases = (top.get("aliases") or [])[:20]
            if top.get("label") and top["label"] != subject:
                aliases = [top["label"]] + aliases

        state["entity_aliases"] = sorted({a for a in aliases if a and len(a) <= 80})
    except Exception as e:
        state["wikidata_bootstrap_error"] = str(e)
    return state


def node_plan_queries(state: AgentState) -> AgentState:
    model = get_model_a()
    subject = (state.get("subject") or state.get("entity") or "").strip()
    if not subject:
        return state

    state["subject"] = subject
    entity_type = state.get("entity_type", "person")
    facts = state.get("facts") or []
    edges = state.get("edges") or []

    templates = filing_query_templates(subject, entity_type, facts, edges)

    aliases = state.get("entity_aliases", []) or []
    if aliases:
        subject_or = " OR ".join([f"\"{subject}\""] + [f"\"{a}\"" for a in aliases[:5]])
    else:
        subject_or = f"\"{subject}\""

    prompt = safe_format(
        PLAN_QUERIES_PROMPT,
        subject=subject_or,
        entity_type=entity_type,
        filing_templates="\n".join(templates),
        state_summary=build_state_summary(state),
    )

    raw = call_llm_text(model, prompt)
    resp = parse_json_loose(raw, fallback={"queries": []})
    qs = resp.get("queries", []) if isinstance(resp, dict) else []
    qs = [q.strip() for q in qs if isinstance(q, str) and q.strip()]

    if not qs:
        qs = [
            f"{subject_or} biography",
            f"{subject_or} profile",
            f"{subject_or} controversy OR lawsuit OR litigation",
            f"{subject_or} funding OR investors OR board OR acquisition",
            f"{subject_or} news",
        ]

    state["queries"] = qs[: int(state.get("max_queries_per_iter", 6))]
    return state


def node_search(state: AgentState) -> AgentState:
    visited = _get_visited(state)
    all_sources: List[Source] = state.get("sources", []) or []

    primary = (state.get("primary_search") or "tavily").lower().strip()
    fallback = (state.get("fallback_search") or "brave").lower().strip()
    if primary not in ("tavily", "brave"):
        primary = "tavily"
    if fallback not in ("tavily", "brave"):
        fallback = "brave"

    topk = int(state.get("max_search_results_per_query", 12))
    stg = int(state.get("stagnation_count", 0) or 0)
    if stg >= 2:
        topk = max(topk, 20)

    conc = 3
    qs = state.get("queries", [])[: int(state.get("max_queries_per_iter", 6))]

    def _run(provider: str) -> List[Source]:
        results = run_search_queries_sync(provider, qs, topk, conc)
        flat: List[Source] = []
        if isinstance(results, list):
            for r in results:
                if isinstance(r, list):
                    flat.extend([x for x in r if isinstance(x, Source)])
                elif isinstance(r, Source):
                    flat.append(r)
        return flat

    def _score(s: Source) -> float:
        try:
            return float(score_source(s.url))
        except Exception:
            return 0.0

    flat_primary = _run(primary)
    primary_scores = [_score(s) for s in flat_primary]
    avg_primary = sum(primary_scores) / max(1, len(primary_scores))

    too_few = len(flat_primary) < max(4, int(0.25 * topk))
    too_low_quality = avg_primary < 0.35
    use_fallback = bool(state.get("tavily_after_stagnation", True)) and (too_few or too_low_quality)

    flat = list(flat_primary)
    flat_fallback: List[Source] = []
    if use_fallback and fallback and fallback != primary:
        flat_fallback = _run(fallback)
        flat.extend(flat_fallback)

    new_sources: List[Source] = []
    for src in flat:
        try:
            cu = canonicalize_url(src.url)
        except Exception:
            continue
        if _visited_has(visited, cu):
            continue
        new_sources.append(src)

    new_sources = _rank_sources(_dedupe_sources(new_sources))
    state["sources"] = _merge_sources_by_url(all_sources, new_sources)

    state.setdefault("metrics", {})
    state["metrics"]["search_queries"] = qs
    state["metrics"]["primary_provider"] = primary
    state["metrics"]["fallback_provider"] = fallback if use_fallback else None
    state["metrics"]["fallback_used"] = bool(use_fallback)
    state["metrics"]["primary_results"] = len(flat_primary)
    state["metrics"]["fallback_results"] = len(flat_fallback)
    state["metrics"]["search_results_added"] = len(new_sources)
    state["metrics"]["avg_primary_source_score"] = avg_primary
    state["metrics"]["topk_per_query"] = topk
    return state


def node_fetch_pages(state: AgentState) -> AgentState:
    import os

    visited = _get_visited(state)

    max_pages = int(state.get("max_pages_per_iter", 8))
    stg = int(state.get("stagnation_count", 0) or 0)
    if stg >= 2:
        max_pages = max(max_pages, 12)

    max_chars = int(state.get("max_chars_per_page", 18000))
    pool = state.get("sources", []) or []
    ranked = _rank_sources(_dedupe_sources(pool))[:max_pages]

    fetched: List[Source] = []
    dup_hits = 0

    for src in ranked:
        try:
            cu = canonicalize_url(src.url)
        except Exception:
            continue

        if _visited_has(visited, cu):
            dup_hits += 1
            continue

        try:
            src2 = fetch_source_text(src, max_chars=max_chars, log_path=os.getenv("FETCH_LOG"))
            if not getattr(src2, "title", None):
                src2.title = src.title
            if not getattr(src2, "snippet", None):
                src2.snippet = src.snippet
            visited.add(cu)
            fetched.append(src2)
        except Exception:
            fetched.append(src)

    _set_visited(state, visited)
    state["sources"] = _merge_sources_by_url(pool, fetched)

    # Apply reliability + force domain=None everywhere
    def _apply_source_reliability(src: Source) -> None:
        try:
            sc = float(score_source(src.url))
        except Exception:
            sc = 0.0
        if sc >= 0.75:
            src.reliability = "high"
        elif sc >= 0.45:
            src.reliability = "medium"
        else:
            src.reliability = "low"
        src.reliability_reason = f"score_source={sc:.2f}"
        if hasattr(src, "domain"):
            try:
                src.domain = None
            except Exception:
                pass

    for s in state.get("sources") or []:
        try:
            _apply_source_reliability(s)
        except Exception:
            pass

    state["relevant_sources"] = _select_relevant_sources(state)

    state.setdefault("metrics", {})
    state["metrics"]["duplicate_ratio"] = float(dup_hits) / max(1.0, float(len(ranked)))
    state["metrics"]["pages_fetched_this_iter"] = len(fetched)
    state["metrics"]["sources_total"] = len(state.get("sources") or [])
    state["metrics"]["relevant_sources_this_iter"] = len(state.get("relevant_sources") or [])
    state["metrics"]["relevant_sources_with_text"] = sum(
        1 for s in (state.get("relevant_sources") or [])
        if (getattr(s, "retrieved_text", None) or getattr(s, "snippet", None))
    )
    return state


# node_extract_facts, node_validate_and_merge, node_wikidata_enrich,
# node_build_graph, node_update_leads, node_judge, node_bump_iter
# are unchanged from your version and omitted here for brevity in this paste.



def node_extract_facts(state: AgentState) -> AgentState:
    import json as _json
    import uuid as _uuid

    model_extract = get_model_b()
    model_risk2 = get_model_a()

    subject = (state.get("subject") or state.get("entity") or "").strip()
    if not subject:
        return state

    entity_type = state.get("entity_type", "person")
    sources = state.get("relevant_sources") or state.get("sources", []) or []

    use_dual_risk = bool(state.get("use_dual_model_risk", True))
    max_risks_per_source = int(state.get("max_risks_per_source", 12))

    if not sources:
        sources = _rank_sources(_dedupe_sources(state.get("sources") or []))[: int(state.get("max_pages_per_iter", 8))]

    all_facts: list = []
    all_edges: list = []
    all_risks: list = []

    docs_sent = 0
    sources_with_text = 0
    risk2_calls = 0
    risk2_risks = 0

    for s in sources:
        if isinstance(s, dict):
            url = (s.get("url") or "").strip()
            text = (s.get("retrieved_text") or s.get("snippet") or "").strip()
        else:
            url = (getattr(s, "url", "") or "").strip()
            text = (getattr(s, "retrieved_text", None) or getattr(s, "snippet", None) or "").strip()

        if not text:
            continue

        sources_with_text += 1
        evidence_id = f"{subject.replace(' ', '_')}_iter{state.get('iteration', 0)}_{_uuid.uuid4().hex[:8]}"

        documents = _json.dumps([{"url": url or "unknown", "text": text[:18000]}], ensure_ascii=False)

        prompt = safe_format(
            EXTRACT_PROMPT,
            target_entity=subject,
            entity_type=entity_type,
            evidence_id=evidence_id,
            documents=documents,
        )

        raw = call_llm_text(model_extract, prompt)
        resp = parse_json_loose(raw, fallback={"facts": [], "edges": [], "risk_flags": []})
        docs_sent += 1

        if isinstance(resp, dict):
            facts_chunk = resp.get("facts", []) or []
            edges_chunk = resp.get("edges", []) or []
            risks_chunk = resp.get("risk_flags", []) or []

            if isinstance(facts_chunk, list):
                for f in facts_chunk:
                    if isinstance(f, dict) and not (f.get("source_url") or f.get("url")):
                        f["source_url"] = url

            if isinstance(edges_chunk, list):
                for e in edges_chunk:
                    if isinstance(e, dict) and not (e.get("source_url") or e.get("url")):
                        e["source_url"] = url

            if isinstance(risks_chunk, list):
                for r in risks_chunk:
                    if isinstance(r, dict) and not (r.get("source_url") or r.get("url")):
                        r["source_url"] = url
                    if isinstance(r, dict):
                        r["model"] = r.get("model") or "model_b_extract"

            all_facts.extend(facts_chunk if isinstance(facts_chunk, list) else [])
            all_edges.extend(edges_chunk if isinstance(edges_chunk, list) else [])
            all_risks.extend(risks_chunk if isinstance(risks_chunk, list) else [])

        if use_dual_risk:
            risk2_calls += 1
            extra_risks = _extract_risks_with_second_model(
                model=model_risk2,
                subject=subject,
                entity_type=entity_type,
                evidence_id=evidence_id + "_risk2",
                url=url,
                text=text,
            )
            if extra_risks:
                extra_risks = extra_risks[:max_risks_per_source]
                risk2_risks += len(extra_risks)
                all_risks.extend(extra_risks)

    facts_norm: list[dict] = []
    for f in all_facts:
        if isinstance(f, dict):
            facts_norm.append(_norm_fact(f, state))

    edges_norm: list[dict] = []
    for e in all_edges:
        if isinstance(e, dict):
            edges_norm.append(_norm_edge(e, state))

    risks_norm: list[dict] = []
    for r in all_risks:
        if isinstance(r, dict):
            risks_norm.append(_norm_risk(r, state))

    state["facts"] = facts_norm
    state["edges"] = edges_norm
    state["risks"] = risks_norm

    state.setdefault("metrics", {})
    state["metrics"]["sources_total_for_extraction"] = len(sources)
    state["metrics"]["sources_with_text_for_extraction"] = sources_with_text
    state["metrics"]["documents_sent_to_extractor"] = docs_sent
    state["metrics"]["extracted_facts"] = len(facts_norm)
    state["metrics"]["extracted_edges"] = len(edges_norm)
    state["metrics"]["extracted_risks"] = len(risks_norm)
    state["metrics"]["risk2_calls"] = risk2_calls
    state["metrics"]["risk2_risks_added"] = risk2_risks
    state["metrics"]["dual_model_risk_enabled"] = use_dual_risk

    return state


def node_validate_and_merge(state: AgentState) -> AgentState:
    model = get_model_a()
    subject = (state.get("subject") or state.get("entity") or "").strip()

    facts_raw = state.get("facts", []) or []
    edges_raw = state.get("edges", []) or []
    risks_raw = state.get("risks", []) or []
    sources = state.get("relevant_sources") or state.get("sources", []) or []

    prompt = safe_format(
        JUDGE_PROMPT,
        subject=subject,
        facts=json.dumps(facts_raw, ensure_ascii=False)[:180000],
        edges=json.dumps(edges_raw, ensure_ascii=False)[:180000],
        risks=json.dumps(risks_raw, ensure_ascii=False)[:120000],
        sources=json.dumps(
            [
                {
                    "url": getattr(s, "url", None) if not isinstance(s, dict) else s.get("url"),
                    "title": getattr(s, "title", None) if not isinstance(s, dict) else s.get("title"),
                    "snippet": getattr(s, "snippet", None) if not isinstance(s, dict) else s.get("snippet"),
                }
                for s in sources
            ],
            ensure_ascii=False,
        )[:90000],
        state_summary=build_state_summary(state),
    )

    raw = call_llm_text(model, prompt)
    resp = parse_json_loose(raw, fallback={"facts": facts_raw, "edges": edges_raw, "risks": risks_raw})

    merged_facts = resp.get("facts", []) if isinstance(resp, dict) else facts_raw
    merged_edges = resp.get("edges", []) if isinstance(resp, dict) else edges_raw
    merged_risks = resp.get("risks", []) if isinstance(resp, dict) else risks_raw

    merged_facts = merged_facts if isinstance(merged_facts, list) else []
    merged_edges = merged_edges if isinstance(merged_edges, list) else []
    merged_risks = merged_risks if isinstance(merged_risks, list) else []

    facts_norm: list[dict] = []
    for f in merged_facts:
        if not isinstance(f, dict):
            continue
        if "fact_id" in f and "kind" in f and ("obj" in f or "object" in f):
            ff = dict(f)
            if "obj" not in ff and "object" in ff:
                ff["obj"] = ff.pop("object")
            facts_norm.append(ff)
        else:
            facts_norm.append(_norm_fact(f, state))

    edges_norm: list[dict] = []
    for e in merged_edges:
        if not isinstance(e, dict):
            continue
        if "from_entity" in e and "to_entity" in e:
            edges_norm.append(dict(e))
        else:
            edges_norm.append(_norm_edge(e, state))

    risks_norm: list[dict] = []
    for r in merged_risks:
        if not isinstance(r, dict):
            continue
        if "risk_id" in r and "risk_type" in r and "description" in r:
            risks_norm.append(dict(r))
        else:
            risks_norm.append(_norm_risk(r, state))

    facts_objs = []
    for x in facts_norm:
        try:
            facts_objs.append(Fact.model_validate(x))  # type: ignore
        except Exception:
            try:
                facts_objs.append(Fact(**x))  # type: ignore
            except Exception:
                pass

    risks_objs = []
    for x in risks_norm:
        try:
            risks_objs.append(RiskFlag.model_validate(x))  # type: ignore
        except Exception:
            try:
                risks_objs.append(RiskFlag(**x))  # type: ignore
            except Exception:
                pass

    try:
        facts_objs = cross_reference_facts(facts_objs, sources)
    except TypeError:
        facts_objs = cross_reference_facts(facts_objs)  # type: ignore
    except Exception:
        pass

    try:
        risks_objs = cross_reference_risks(risks_objs, sources)
    except TypeError:
        risks_objs = cross_reference_risks(risks_objs)  # type: ignore
    except Exception:
        pass

    facts_dicts = _model_list_to_dicts(facts_objs) or facts_norm
    risks_dicts = _model_list_to_dicts(risks_objs) or risks_norm

    facts_dicts, risks_dicts = enforce_triangulation(facts_dicts, risks_dicts)
    facts_dicts = [_finalize_fact(x, state) for x in facts_dicts if isinstance(x, dict)]
    risks_dicts = [_finalize_risk(x, state) for x in risks_dicts if isinstance(x, dict)]

    facts_dicts = _dedupe_dict_items(facts_dicts, key_fields=["subject", "predicate", "obj", "start_date", "kind"])
    edges_norm = _dedupe_dict_items(edges_norm, key_fields=["from_entity", "to_entity", "relation"])
    risks_dicts = _dedupe_dict_items(risks_dicts, key_fields=["risk_type", "description", "severity"])

    contradictions = _detect_contradictions_safe(model, facts_dicts, edges_norm, risks_dicts)

    prev_total = int((state.get("metrics") or {}).get("validated_facts_total", 0) or 0)
    cur_total = len(facts_dicts)
    if cur_total <= prev_total:
        state["stagnation_count"] = int(state.get("stagnation_count", 0) or 0) + 1
    else:
        state["stagnation_count"] = 0

    state["facts"] = facts_dicts
    state["edges"] = edges_norm
    state["risks"] = risks_dicts

    state.setdefault("metrics", {})
    state["metrics"]["validated_facts_total"] = len(facts_dicts)
    state["metrics"]["validated_edges_total"] = len(edges_norm)
    state["metrics"]["validated_risks_total"] = len(risks_dicts)
    state["metrics"]["contradictions"] = len(contradictions) if isinstance(contradictions, list) else 0
    state["metrics"]["stagnation_count"] = int(state.get("stagnation_count", 0) or 0)

    if contradictions:
        state.setdefault("report", {})
        state["report"]["contradictions"] = contradictions
        state["report"]["force_more_iteration"] = True

    return state


def node_wikidata_enrich(state: AgentState) -> AgentState:
    try:
        info = state.get("wikidata_bootstrap") or {}
        if not info or not info.get("found"):
            return state
        top = info.get("top") or {}
        state.setdefault("report", {})
        state["report"]["wikidata"] = {
            "qid": top.get("qid"),
            "label": top.get("label"),
            "description": top.get("description"),
            "wikipedia_url": top.get("wikipedia_url"),
            "wikidata_url": top.get("wikidata_url"),
            "aliases": (top.get("aliases") or [])[:20],
        }
    except Exception as e:
        state["wikidata_enrich_error"] = str(e)
    return state


def node_build_graph(state: AgentState) -> AgentState:
    import os

    outdir = Path(os.environ.get("OUTPUT_DIR", "outputs/run1"))
    facts = state.get("facts", []) or []
    edges = state.get("edges", []) or []
    risks = state.get("risks", []) or []

    def _to_fact(x):
        if isinstance(x, Fact):
            return x
        if isinstance(x, dict):
            try:
                return Fact.model_validate(x)  # type: ignore
            except Exception:
                try:
                    return Fact(**x)  # type: ignore
                except Exception:
                    return None
        return None

    def _to_edge(x):
        if isinstance(x, Edge):
            return x
        if isinstance(x, dict):
            try:
                return Edge.model_validate(x)  # type: ignore
            except Exception:
                try:
                    return Edge(**x)  # type: ignore
                except Exception:
                    return None
        return None

    def _to_risk(x):
        if isinstance(x, RiskFlag):
            return x
        if isinstance(x, dict):
            try:
                return RiskFlag.model_validate(x)  # type: ignore
            except Exception:
                try:
                    return RiskFlag(**x)  # type: ignore
                except Exception:
                    return None
        return None

    facts_objs = [f for f in (_to_fact(x) for x in facts) if f is not None]
    edges_objs = [e for e in (_to_edge(x) for x in edges) if e is not None]
    risks_objs = [r for r in (_to_risk(x) for x in risks) if r is not None]

    try:
        graph_obj, artifacts = build_relationship_graph(
            facts=facts_objs,
            edges=edges_objs,
            risks=risks_objs,
            outdir=outdir,
        )
        state.setdefault("metrics", {})
        state["metrics"]["graph"] = {
            "num_nodes": graph_obj.get("stats", {}).get("num_nodes", 0),
            "num_edges": graph_obj.get("stats", {}).get("num_edges", 0),
            "graph_json": str(artifacts.graph_json_path),
            "graph_gml": str(artifacts.graph_gml_path) if artifacts.graph_gml_path else None,
        }
        state.setdefault("report", {})
        state["report"]["connection_map"] = {
            "top_edges": sorted(
                graph_obj.get("edges", []),
                key=lambda e: (e.get("confidence", 0.0) if isinstance(e, dict) else 0.0),
                reverse=True
            )[:12]
        }
    except Exception as e:
        state.setdefault("metrics", {})
        state["metrics"]["graph_error"] = str(e)

    return state


def node_update_leads(state: AgentState) -> AgentState:
    facts = state.get("facts", []) or []
    edges = state.get("edges", []) or []
    risks = state.get("risks", []) or []

    leads = extract_leads(facts, edges, risks)

    uniq: List[Lead] = []
    seen = set()
    for ld in leads:
        q = (ld.query or "").strip()
        if not q:
            continue
        if q in seen:
            continue
        seen.add(q)
        uniq.append(ld)

    picked = pick_top_leads(uniq, k=6)
    state["leads"] = picked
    state.setdefault("metrics", {})
    state["metrics"]["new_leads"] = len(picked)
    return state


def node_judge(state: AgentState) -> AgentState:
    report = state.get("report", {}) or {}
    force_more = bool(report.get("force_more_iteration", False))

    it = int(state.get("iteration", 0))
    mx = int(state.get("max_iters", 4))

    voi = should_continue(state, it, mx)
    if not isinstance(voi, dict):
        voi = {"should_continue": False, "score": 0.0, "reason": "VOI returned None/invalid."}

    if force_more:
        voi["should_continue"] = True
        voi["reason"] = "Contradiction detected; forcing one more iteration to resolve."
        voi["score"] = max(float(voi.get("score", 0.0) or 0.0), 0.7)

    stg = int(state.get("stagnation_count", 0) or 0)
    if stg >= 2 and it < mx:
        voi["should_continue"] = True
        voi["reason"] = f"Stagnation detected ({stg}); expanding search and evidence."
        voi["score"] = max(float(voi.get("score", 0.0) or 0.0), 0.6)

    state.setdefault("report", {})
    state["report"]["voi"] = voi
    return state


def node_bump_iter(state: AgentState) -> AgentState:
    it = int(state.get("iteration", 0))
    state["iteration"] = it + 1

    leads = state.get("leads", []) or []
    qs: List[str] = []
    for ld in leads:
        q = getattr(ld, "query", None)
        if isinstance(q, str) and q.strip():
            qs.append(q.strip())

    if qs:
        state["queries"] = qs[: int(state.get("max_queries_per_iter", 6))]

    return state

def _valid_final_risk_dict(r: Any) -> bool:
    """
    Validate FINAL report risk objects (post-coercion).
    """
    if not isinstance(r, dict):
        return False
    rt = (r.get("risk_type") or "").strip().lower()
    sev = (r.get("severity") or "").strip().lower()
    desc = (r.get("description") or "").strip()
    if rt not in _REPORT_RISK_TYPES:
        return False
    if sev not in _REPORT_SEVERITIES:
        return False
    if not desc:
        return False
    return True


def _merge_nonempty(dst: dict, src: dict, keys: list[str]) -> dict:
    """
    Copy src[k] into dst[k] only if it's non-empty (string/list/dict).
    """
    for k in keys:
        if k not in src:
            continue
        v = src.get(k)
        if v is None:
            continue
        if isinstance(v, str) and v.strip():
            dst[k] = v.strip()
        elif isinstance(v, list) and len(v) > 0:
            dst[k] = v
        elif isinstance(v, dict) and len(v) > 0:
            dst[k] = v
    return dst


def node_write_report(state: AgentState) -> AgentState:
    """
    Deterministic writer (single source of truth):
    - Build FULL report deterministically (incl. overall_risk_level, risk_by_category, confidence_overall).
    - Build markdown = Risk Overview table + top drivers + body.
    - Strip domain/retrieved_text (and other large raw fields) from BOTH full + slim recursively.
    - Derive SLIM from FULL and force top-line fields + markdown from FULL.
    - Write report.md from FULL.markdown (never from LLM directly).
    """
    import os
    import json
    from pathlib import Path

    model = get_model_a()
    subject = (state.get("subject") or state.get("entity") or "").strip()
    if not subject:
        return state
    state["subject"] = subject

    outdir = Path(os.environ.get("OUTPUT_DIR", "outputs/run1"))
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------- Build deterministic base report from STATE ----------
    facts_state = state.get("facts") or []
    edges_state = state.get("edges") or []
    risks_state_internal = state.get("risks") or []
    sources_state = state.get("sources") or []

    # Final risks used for table/overall must be coerced to FINAL schema.
    risks_final = _coerce_risks_to_report_schema(_model_list_to_dicts(risks_state_internal) or risks_state_internal)
    risks_final = [r for r in risks_final if _valid_final_risk_dict(r)]

    # Connections in final schema
    conns_final = _coerce_connections_to_edge_schema(_model_list_to_dicts(edges_state) or edges_state)

    # Sources: ensure dicts
    src_dicts = []
    for s in sources_state:
        if isinstance(s, dict):
            src_dicts.append(s)
        else:
            d = _pyd_to_dict(s)
            if isinstance(d, dict):
                src_dicts.append(d)

    overall = _overall_risk_from_risks(risks_final)
    rbcat = _risk_by_category(risks_final)
    internal_breakdown = _build_risk_breakdown(_model_list_to_dicts(risks_state_internal) or risks_state_internal)

    base_report = {
        "entity": subject,
        "subject": subject,
        "entity_type": state.get("entity_type", "person"),
        
        # ---- top-line fields (must exist in FULL and be copied into SLIM) ----
        "overall_risk_level": overall if overall in _REPORT_OVERALL_LEVELS else "unknown",
        "risk_by_category": rbcat,
        "confidence_overall": float(_entity_reliability(state) or 0.0),

        "summary": "",
        "key_findings": [],
        "facts": _model_list_to_dicts(facts_state) or facts_state,
        "risks": risks_final,
        "connections": conns_final,
        "sources": src_dicts,

        

        # placeholder; set after we build md
        "markdown": "",

        "risk_taxonomy": {"risk_types": RISK_TYPES, "severities": RISK_SEVERITIES},
        "risk_breakdown": internal_breakdown["risk_breakdown"],
        "risks_by_type": internal_breakdown["risks_by_type"],
        "category_risk_summary": _category_risk_summary(_model_list_to_dicts(risks_state_internal) or risks_state_internal),
        "contradictions": (state.get("report") or {}).get("contradictions") or {},
        "connection_map": (state.get("report") or {}).get("connection_map") or {},
        "limitations": [],
    }

    # ---------- Ask LLM only for narrative / prose ----------
    extras = {
        "risk_breakdown": base_report["risk_breakdown"],
        "risk_by_category": base_report["risk_by_category"],
        "overall_risk_level": base_report["overall_risk_level"],
        "confidence_overall": base_report["confidence_overall"],
        "state_summary": build_state_summary(state),
    }

    prompt = safe_format(
        REPORT_PROMPT,
        subject=subject,
        entity_type=state.get("entity_type", "person"),
        facts=json.dumps(base_report["facts"], ensure_ascii=False)[:160000],
        risks=json.dumps(_model_list_to_dicts(risks_state_internal) or risks_state_internal, ensure_ascii=False)[:120000],
        edges=json.dumps(base_report["connections"], ensure_ascii=False)[:120000],
        extras=json.dumps(extras, ensure_ascii=False)[:60000],
    )

    raw = call_llm_text(model, prompt)
    llm_obj = parse_json_loose(raw, fallback={})
    if not isinstance(llm_obj, dict):
        llm_obj = {}

    llm_obj = ensure_report_schema(subject, llm_obj, state)

    # Merge only non-empty narrative fields; never let LLM wipe arrays.
    base_report = _merge_nonempty(
        base_report,
        llm_obj,
        keys=["summary", "key_findings", "limitations", "connection_map", "contradictions"],
    )

    # ---------- Build markdown body (ALWAYS prepend risk overview + drivers) ----------
    if isinstance(llm_obj.get("markdown"), str) and llm_obj["markdown"].strip():
        md_body = llm_obj["markdown"].strip()
    else:
        md_body = f"# Deep Research Report\n\n**Entity:** {subject} ({base_report['entity_type']})\n\n"
        if base_report.get("summary"):
            md_body += f"## Summary\n{base_report['summary']}\n\n"
        if base_report.get("key_findings"):
            md_body += "## Key findings\n" + "\n".join(f"- {x}" for x in base_report["key_findings"]) + "\n"

    heatmap_md = _make_risk_heatmap_table(base_report["overall_risk_level"], base_report["risk_by_category"])
    drivers_md = _make_top_drivers_section(risks_final, base_report["risk_by_category"], per_cat=2)

    md = (heatmap_md + "\n\n" + drivers_md + "\n\n" + md_body).strip() + "\n"
    base_report["markdown"] = md

    # ---------- Strip big/raw fields from BOTH full and slim ----------
    STRIP_KEYS = ["retrieved_text", "raw_text", "text", "content", "domain"]

    # FULL object (jsonable + stripped)
    report_full = _to_jsonable(base_report)
    report_full = _strip_keys_recursive(report_full, STRIP_KEYS)

    # ---------- Write FULL ----------
    print("WRITE_FULL",
          "overall=", report_full.get("overall_risk_level"),
          "rbcat_keys=", sorted((report_full.get("risk_by_category") or {}).keys()),
          "conf=", report_full.get("confidence_overall"),
          "md_starts=", (report_full.get("markdown") or "").lstrip()[:25])

    (outdir / "report_full.json").write_text(
        json.dumps(report_full, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---------- Derive SLIM from FULL ----------
    slim = slim_report_for_humans(report_full)
    slim = _strip_keys_recursive(slim, STRIP_KEYS)

    if isinstance(slim, dict):
        # Force top-line fields from FULL (single source of truth)
        slim["overall_risk_level"] = report_full.get("overall_risk_level", "unknown")
        slim["risk_by_category"] = report_full.get("risk_by_category") or {}
        slim["confidence_overall"] = float(report_full.get("confidence_overall") or 0.0)
        slim["markdown"] = report_full.get("markdown") or ""

    print("WRITE_SLIM",
          "overall=", (slim or {}).get("overall_risk_level") if isinstance(slim, dict) else None,
          "rbcat_keys=", sorted(((slim or {}).get("risk_by_category") or {}).keys()) if isinstance(slim, dict) else None,
          "conf=", (slim or {}).get("confidence_overall") if isinstance(slim, dict) else None,
          "md_starts=", ((slim or {}).get("markdown") or "").lstrip()[:25] if isinstance(slim, dict) else None)

    (outdir / "report.json").write_text(
        json.dumps(slim, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---------- Write MD (FROM FULL.markdown) ----------
    print("WRITE_MD", "md_starts=", (report_full.get("markdown") or "").lstrip()[:25])

    (outdir / "report.md").write_text(report_full.get("markdown") or "", encoding="utf-8")

    state["report_full"] = report_full
    state["report"] = slim
    return state

# ----------------------------
# Graph wiring
# ----------------------------
def build_graph():
    g = StateGraph(AgentState)

    g.add_node("wikidata_bootstrap", node_wikidata_bootstrap)
    g.add_node("plan_queries", node_plan_queries)
    g.add_node("search", node_search)
    g.add_node("fetch_pages", node_fetch_pages)
    g.add_node("extract_facts", node_extract_facts)
    g.add_node("validate_and_merge", node_validate_and_merge)
    g.add_node("wikidata_enrich", node_wikidata_enrich)
    g.add_node("build_graph", node_build_graph)
    g.add_node("update_leads", node_update_leads)
    g.add_node("judge", node_judge)
    g.add_node("bump_iter", node_bump_iter)
    g.add_node("write_report", node_write_report)

    g.set_entry_point("wikidata_bootstrap")

    g.add_edge("wikidata_bootstrap", "plan_queries")
    g.add_edge("plan_queries", "search")
    g.add_edge("search", "fetch_pages")
    g.add_edge("fetch_pages", "extract_facts")
    g.add_edge("extract_facts", "validate_and_merge")
    g.add_edge("validate_and_merge", "wikidata_enrich")
    g.add_edge("wikidata_enrich", "build_graph")
    g.add_edge("build_graph", "update_leads")
    g.add_edge("update_leads", "judge")

    def _route(state: AgentState):
        voi = (state.get("report") or {}).get("voi") or {}
        should = bool(voi.get("should_continue", False))
        it = int(state.get("iteration", 0))
        mx = int(state.get("max_iters", 4))
        if should and it < mx:
            return "bump_iter"
        return "write_report"

    g.add_conditional_edges(
        "judge",
        _route,
        {"bump_iter": "bump_iter", "write_report": "write_report"},
    )
    g.add_edge("bump_iter", "plan_queries")
    g.add_edge("write_report", END)

    return g.compile()