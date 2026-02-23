from __future__ import annotations
from typing import List, Dict, Any

SEC_TRIGGER_KEYWORDS = {
    "10-k","8-k","s-1","def 14a","proxy","edgar","sec filing","exhibit 21","subsidiaries",
    "related party","item 404","beneficial owner","affiliate","principal shareholder"
}

def filing_query_templates(entity: str, entity_type: str, facts: List[dict], edges: List[dict]) -> List[str]:
    """Return jurisdiction/filing-aware query templates based on current state.

    For this assessment we focus on SEC/EDGAR templates; can be extended later.
    The function is intentionally conservative: it only triggers when there are
    signals the entity is a US public company or filings are relevant.
    """
    if entity_type != "company":
        return []

    # Heuristic signals for a public company or filings relevance
    text_blob = " ".join([
        entity,
        " ".join([f.get("predicate","") + " " + f.get("obj","") for f in facts[:50]]),
        " ".join([e.get("relation","") for e in edges[:50]]),
    ]).lower()

    public_signals = any(k in text_blob for k in ["nasdaq","nyse","ticker","sec.gov","edgar","10-k","8-k","form s-1","def 14a"])
    filings_signals = any(k in text_blob for k in SEC_TRIGGER_KEYWORDS)

    if not (public_signals or filings_signals):
        return []

    company = entity.replace('"','').strip()

    # Core SEC queries (broad)
    q = [
        f'site:sec.gov "{company}" 10-K',
        f'site:sec.gov "{company}" 8-K',
        f'site:sec.gov "{company}" DEF 14A',
        f'site:sec.gov "{company}" S-1',
        # Related party / ownership breadcrumbs
        f'site:sec.gov "{company}" "related party"',
        f'site:sec.gov "{company}" "Certain Relationships and Related Transactions"',
        f'site:sec.gov "{company}" "Item 404"',
        f'site:sec.gov "{company}" "beneficial owner"',
        f'site:sec.gov "{company}" "principal shareholder"',
        # Subsidiaries breadcrumbs
        f'site:sec.gov "{company}" "Exhibit 21"',
        f'site:sec.gov "{company}" subsidiaries "Exhibit 21"',
        f'site:sec.gov "{company}" "formerly known as"',
        f'site:sec.gov "{company}" "changed its name"',
    ]
    # De-dup while keeping order
    seen=set(); out=[]
    for s in q:
        if s not in seen:
            out.append(s); seen.add(s)
    return out
