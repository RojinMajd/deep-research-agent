from __future__ import annotations
from typing import List, Dict, Any
import re
import hashlib
import math

# Simple stopwords for lead extraction; keep conservative
_STOP = {"the","and","of","for","inc","llc","ltd","corp","co","company","group"}

def _lead_id(entity: str) -> str:
    return "lead_" + hashlib.sha1(entity.strip().lower().encode("utf-8")).hexdigest()[:12]

def extract_leads(entity: str, facts: List[dict], edges: List[dict]) -> List[dict]:
    """Derive candidate leads from extracted facts/edges.

    Leads are potential next-hop entities: companies, orgs, events, people names.
    This is intentionally lightweight; the planner will decide what to chase.
    """
    leads: Dict[str, dict] = {}

    def add(ent: str, score: float, reason: str, evidence: List[str]):
        ent = (ent or "").strip()
        if not ent or ent.lower() == entity.lower():
            return
        # filter very short/noisy tokens
        if len(ent) < 3:
            return
        # avoid single stopwords
        if ent.lower() in _STOP:
            return
        lid = _lead_id(ent)
        if lid not in leads:
            leads[lid] = {"lead_id": lid, "entity": ent, "score": score, "reason": reason, "evidence": list(evidence or [])}
        else:
            # merge evidence, bump score slightly
            for ev in (evidence or []):
                if ev not in leads[lid]["evidence"]:
                    leads[lid]["evidence"].append(ev)
            leads[lid]["score"] = min(1.0, leads[lid]["score"] + 0.05)

    # From edges: from/to entities are strong leads
    for e in edges[:200]:
        add(e.get("from_entity",""), 0.6, f"appears in relationship ({e.get('relation','')})", e.get("evidence",[]))
        add(e.get("to_entity",""), 0.7, f"appears in relationship ({e.get('relation','')})", e.get("evidence",[]))

    # From facts: obj often contains org/event names
    for f in facts[:300]:
        pred = (f.get("predicate","") or "").lower()
        obj = f.get("obj","") or ""
        ev = f.get("evidence",[])
        base = 0.45
        # increase score for breadcrumby predicates
        if any(k in pred for k in ["worked at","employed","director","board","subsidiary","acquired","merger","lawsuit","sanction","bankrupt","filed"]):
            base = 0.65
        # crude split on separators
        candidates = re.split(r"[;|,/()\n]", obj)
        for c in candidates:
            c = c.strip()
            if len(c) < 3:
                continue
            # avoid purely numeric/date
            if re.fullmatch(r"[0-9\-\s:]+", c):
                continue
            add(c, base, f"mentioned in fact ({f.get('kind','')})", ev)

    # return sorted list
    out = list(leads.values())
    out.sort(key=lambda x: x["score"], reverse=True)
    return out

def pick_top_leads(leads: List[dict], k: int = 5) -> List[dict]:
    return sorted(leads, key=lambda x: x.get("score",0), reverse=True)[:k]
