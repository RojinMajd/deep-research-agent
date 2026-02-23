from __future__ import annotations

import os
import json
import argparse
from pathlib import Path

from dotenv import load_dotenv


from deep_research_agent.graph.workflow import build_graph

# Load .env from project root
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH)






def _coerce_connections_to_edge_schema(conns: object) -> list[dict]:
    """
    Convert report 'connections' items to match Edge schema expected by Report:
    - from_entity, to_entity, relation, evidence, confidence
    Accepts either:
      - {"from": ..., "to": ...} (LLM style)
      - {"from_entity": ..., "to_entity": ...} (already correct)
    """
    if not isinstance(conns, list):
        return []

    out: list[dict] = []
    for c in conns:
        if isinstance(c, BaseModel):
            c = c.model_dump()

        if not isinstance(c, dict):
            continue

        frm = c.get("from_entity") or c.get("from")
        to = c.get("to_entity") or c.get("to")
        rel = c.get("relation") or c.get("predicate") or c.get("type") or ""

        if not frm or not to:
            continue

        evidence = c.get("evidence") or c.get("evidence_urls") or c.get("citations") or []
        if isinstance(evidence, str):
            evidence = [evidence]
        if not isinstance(evidence, list):
            evidence = []

        out.append(
            {
                "from_entity": str(frm),
                "to_entity": str(to),
                "relation": str(rel) if rel is not None else "",
                "evidence": [str(x) for x in evidence if x is not None],
                "confidence": float(c.get("confidence", 0.5) or 0.5),
            }
        )

    return out


def _to_jsonable(x: object) -> object:
    """Recursively convert Pydantic models and other objects into JSON-serializable Python types."""
    if isinstance(x, BaseModel):
        return x.model_dump()
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_to_jsonable(v) for v in x]
    return x


def main() -> None:
    # (Optional) reload env if user runs from a different cwd
    load_dotenv(dotenv_path=ENV_PATH)

    print("dotenv loaded from:", ENV_PATH)
    print("ANTHROPIC_API_KEY?", bool(os.getenv("ANTHROPIC_API_KEY")))
    print("GOOGLE_API_KEY?", bool(os.getenv("GOOGLE_API_KEY")))
    print("MODEL_A_NAME:", os.getenv("MODEL_A_NAME"))
    print("MODEL_B_NAME:", os.getenv("MODEL_B_NAME"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--entity", required=True)
    ap.add_argument("--entity-type", choices=["person", "company"], required=True)
    ap.add_argument(
        "--max-iters",
        type=int,
        default=5,
        help="Max research iterations (increase for 3–4 hop breadcrumb demos).",
    )
    ap.add_argument("--outdir", type=str, default="outputs/run1")

    # Retrieval/agent tuning
    ap.add_argument("--max-queries-per-iter", type=int, default=6)
    ap.add_argument("--max-search-results-per-query", type=int, default=12)

    ap.add_argument("--primary-search", default="tavily", choices=["tavily", "brave"])
    ap.add_argument("--fallback-search", default="brave", choices=["tavily", "brave"])
    ap.add_argument(
        "--search-provider",
        choices=["tavily", "brave", "hybrid"],
        default="hybrid",
        help="Search backend. 'hybrid' uses tavily first and escalates to brave on stagnation.",
    )
    ap.add_argument(
        "--tavily-after-stagnation",
        action="store_true",
        help="(Hybrid only) Use Tavily when progress stalls (low new leads/facts + high duplicates).",
    )

    ap.add_argument(
        "--search-concurrency",
        type=int,
        default=int(os.getenv("SEARCH_CONCURRENCY", "3")),
        help="Parallel search concurrency (bounded).",
    )

    # Optional enhancements
    ap.add_argument(
        "--use-rag-cache",
        action="store_true",
        help="Enable lightweight semantic evidence memory (FAISS if installed; otherwise falls back to hash-only).",
    )
    ap.add_argument(
        "--use-reranker",
        action="store_true",
        help="Enable optional Cohere rerank (requires COHERE_API_KEY + `pip install cohere`).",
    )
    ap.add_argument(
        "--faiss-dim",
        type=int,
        default=512,
        help="Vector dimension for hashing-embedding evidence cache (if FAISS installed).",
    )

    args = ap.parse_args()

    os.environ["SEARCH_CONCURRENCY"] = str(args.search_concurrency)
    os.environ.setdefault("PRIMARY_SEARCH", args.primary_search)
    os.environ.setdefault("FALLBACK_SEARCH", args.fallback_search)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OUTPUT_DIR", str(outdir))

    graph = build_graph()
    state = {
        "subject": args.entity,
        "entity": args.entity,
        "entity_type": args.entity_type,
        "iteration": 0,
        "max_iters": args.max_iters,
        "max_queries_per_iter": args.max_queries_per_iter,
        "max_search_results_per_query": args.max_search_results_per_query,
        "search_provider": args.search_provider,
        "tavily_after_stagnation": bool(args.tavily_after_stagnation),
        "metrics": {},
        "use_rag_cache": bool(args.use_rag_cache),
        "use_reranker": bool(args.use_reranker),
        "faiss_dim": int(args.faiss_dim),
        "sources": [],
        "facts": [],
        "risks": [],
        "edges": [],
        "leads": [],
        "visited": {"visited_urls": [], "visited_text_hashes": []},
    }

    final_state = graph.invoke(state)

    print("EXTRACT METRICS:", final_state.get("metrics", {}))
    print("facts:", len(final_state.get("facts") or []))
    print("risks:", len(final_state.get("risks") or []))
    print("edges:", len(final_state.get("edges") or []))
    print("sources:", len(final_state.get("sources") or []))

    # The workflow (node_write_report) is the ONLY writer for report_full.json/report.json/report.md
    # So the CLI should NOT rewrite those files.

    full_path = outdir / "report_full.json"
    slim_path = outdir / "report.json"
    md_path = outdir / "report.md"

    print("\n--- OUTPUT FILES (written by workflow) ---")
    print("report_full.json exists?:", full_path.exists(), "size:", full_path.stat().st_size if full_path.exists() else None)
    print("report.json exists?:     ", slim_path.exists(), "size:", slim_path.stat().st_size if slim_path.exists() else None)
    print("report.md exists?:       ", md_path.exists(), "size:", md_path.stat().st_size if md_path.exists() else None)

    # Optional: quick sanity check (does NOT write anything)
    try:
        if full_path.exists():
            d = json.loads(full_path.read_text(encoding="utf-8"))
            md = (d.get("markdown") or "")
            print("\n--- SANITY (from report_full.json) ---")
            print("overall:", d.get("overall_risk_level"))
            print("rbcat:", d.get("risk_by_category"))
            print("confidence_overall:", d.get("confidence_overall"))
            print("md startswith Risk Overview?:", md.lstrip().startswith("## Risk Overview"))
    except Exception as e:
        print("Sanity check failed:", repr(e))

    print("\nWrote:")
    print(" -", full_path)
    print(" -", slim_path)
    print(" -", md_path)


if __name__ == "__main__":
    main()