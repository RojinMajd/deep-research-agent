from __future__ import annotations
import requests
from typing import Any, Dict, List, Optional, Tuple

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_ENTITY = "https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"

def wikidata_search(label: str, limit: int = 5, language: str = "en") -> List[Dict[str, Any]]:
    """
    Search Wikidata entities by label. Returns a list of hits with qid, label, description.
    """
    params = {
        "action": "wbsearchentities",
        "search": label,
        "language": language,
        "format": "json",
        "limit": limit,
    }
    r = requests.get(WIKIDATA_API, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    out = []
    for hit in data.get("search", []):
        out.append({
            "qid": hit.get("id"),
            "label": hit.get("label"),
            "description": hit.get("description"),
            "url": hit.get("concepturi"),
        })
    return out

def wikidata_get_entity(qid: str) -> Dict[str, Any]:
    """
    Fetch entity data JSON for a QID and extract aliases + sitelinks.
    """
    url = WIKIDATA_ENTITY.format(qid=qid)
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    data = r.json()
    ent = data.get("entities", {}).get(qid, {})
    labels = ent.get("labels", {})
    aliases = ent.get("aliases", {})
    sitelinks = ent.get("sitelinks", {})

    def _best(d: Dict[str, Any]) -> Optional[str]:
        if not d: return None
        if "en" in d and isinstance(d["en"], dict):
            return d["en"].get("value")
        # fallback any
        for v in d.values():
            if isinstance(v, dict) and "value" in v:
                return v["value"]
        return None

    label = _best(labels) or qid
    desc = _best(ent.get("descriptions", {}))
    alias_list: List[str] = []
    if "en" in aliases:
        alias_list = [a.get("value") for a in aliases["en"] if isinstance(a, dict)]
    # wikipedia page if present
    wiki = sitelinks.get("enwiki", {})
    wiki_title = wiki.get("title")
    wiki_url = f"https://en.wikipedia.org/wiki/{wiki_title.replace(' ', '_')}" if wiki_title else None

    return {
        "qid": qid,
        "label": label,
        "description": desc,
        "aliases": [a for a in alias_list if a],
        "wikipedia_url": wiki_url,
        "wikidata_url": f"https://www.wikidata.org/wiki/{qid}",
    }

def bootstrap_entity(name: str) -> Dict[str, Any]:
    """
    Bootstrap entity info: search -> pick top hit -> fetch details.
    Conservative: uses only top-1.
    """
    hits = wikidata_search(name, limit=5)
    if not hits:
        return {"found": False, "query": name, "hits": []}
    top = hits[0]
    try:
        details = wikidata_get_entity(top["qid"])
    except Exception:
        details = {"qid": top.get("qid"), "label": top.get("label"), "description": top.get("description")}
        details["aliases"] = []
        details["wikipedia_url"] = top.get("url")
        details["wikidata_url"] = top.get("url")
    return {"found": True, "query": name, "hits": hits, "top": details}
