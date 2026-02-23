from __future__ import annotations
import json
from typing import List, Dict, Any
from ..schemas.types import Fact, Source

CONTRADICTION_PROMPT = """You are checking whether new verification evidence contradicts earlier extracted facts.
Return strict JSON with keys:
- contradiction: true/false
- reason: short string
- suggested_queries: list of up to 4 focused follow-up searches

Facts:
{facts}

Verification snippets (may be partial):
{snippets}
"""

def detect_contradiction(model, facts: List[Fact], new_sources: List[Source]) -> Dict[str, Any]:
    facts_txt = "\n".join([
        f"- {f.kind}: {f.subject} | {f.predicate} | {f.obj} | {f.start_date or ''}-{f.end_date or ''} (conf={f.confidence:.2f})"
        for f in facts[:12]
    ]) or "NONE"

    snips = []
    for s in new_sources[:8]:
        t = (s.snippet or "") or (s.retrieved_text or "")
        if t:
            snips.append(f"[{s.source_id}] {t[:450]}")
    snippets_txt = "\n".join(snips) if snips else "NONE"

    prompt = CONTRADICTION_PROMPT.format(facts=facts_txt, snippets=snippets_txt)
    resp = model.invoke(prompt)
    raw = resp.content if hasattr(resp, "content") else resp
    try:
        return json.loads(raw)
    except Exception:
        return {"contradiction": False, "reason": "parse_failed", "suggested_queries": []}
