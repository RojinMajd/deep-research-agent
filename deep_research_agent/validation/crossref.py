
from __future__ import annotations
from typing import Dict, List, Tuple
from ..schemas.types import Fact, RiskFlag, Edge, Source

def _boost(conf: float, delta: float) -> float:
    return max(0.0, min(1.0, conf + delta))

def cross_reference_facts(facts: List[Fact], sources: List[Source]) -> List[Fact]:
    # naive merge by (kind, subject, predicate, obj, start, end)
    idx: Dict[Tuple, Fact] = {}
    for f in facts:
        key = (f.kind, f.subject.lower(), f.predicate.lower(), f.obj.lower(), f.start_date or "", f.end_date or "")
        if key not in idx:
            idx[key] = f
        else:
            # merge evidence
            existing = idx[key]
            for e in f.evidence:
                if e not in existing.evidence:
                    existing.evidence.append(e)
            existing.confidence = _boost(existing.confidence, 0.15)
    # boost if evidence includes any high reliability
    src_map = {s.source_id: s for s in sources}
    for f in idx.values():
        if any(src_map.get(e) and src_map[e].reliability == "high" for e in f.evidence):
            f.confidence = _boost(f.confidence, 0.15)
        elif len(f.evidence) >= 2:
            f.confidence = _boost(f.confidence, 0.1)
    return list(idx.values())

def cross_reference_risks(risks: List[RiskFlag], sources: List[Source]) -> List[RiskFlag]:
    idx: Dict[Tuple, RiskFlag] = {}
    for r in risks:
        key = (r.risk_type, r.description.lower())
        if key not in idx:
            idx[key] = r
        else:
            ex = idx[key]
            for e in r.evidence:
                if e not in ex.evidence:
                    ex.evidence.append(e)
            ex.confidence = _boost(ex.confidence, 0.15)
    src_map = {s.source_id: s for s in sources}
    for r in idx.values():
        if any(src_map.get(e) and src_map[e].reliability == "high" for e in r.evidence):
            r.confidence = _boost(r.confidence, 0.15)
        elif len(r.evidence) >= 2:
            r.confidence = _boost(r.confidence, 0.1)
    return list(idx.values())
