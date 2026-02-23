from __future__ import annotations
from typing import List

def verification_queries(target: str, entity_type: str, risk_signals: List[str]) -> List[str]:
    qs: List[str] = []
    for s in risk_signals[:6]:
        qs.append(f'"{target}" "{s}"')
        qs.append(f'"{target}" {s} lawsuit')
        qs.append(f'"{target}" {s} resignation')
        qs.append(f'"{target}" {s} investigation')
    if entity_type == "company":
        qs.append(f'site:sec.gov "{target}" litigation')
        qs.append(f'site:sec.gov "{target}" "related party"')
        qs.append(f'site:home.treasury.gov "{target}" OFAC')
    else:
        qs.append(f'site:sec.gov "{target}" director')
        qs.append(f'site:home.treasury.gov "{target}" OFAC')
    seen = set()
    out = []
    for q in qs:
        if q not in seen:
            out.append(q); seen.add(q)
    return out[:10]
