import re
import unicodedata
from rapidfuzz import fuzz

STOPWORDS = {"mr","mrs","ms","dr","prof","sir","jr","sr","ii","iii","iv"}

def normalize_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"[^\w\s-]", " ", s)
    parts = [p for p in re.split(r"\s+", s) if p and p not in STOPWORDS]
    return " ".join(parts)

def name_match_score(a: str, b: str) -> int:
    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return 0
    return fuzz.token_sort_ratio(na, nb)

def disambiguation_guard(context_text: str, anchors: list[str], min_hits: int = 2) -> bool:
    """
    anchors = things like ["openai", "ceo", "y combinator", "chatgpt"]
    Returns True if context supports the identity.
    """
    t = (context_text or "").lower()
    hits = sum(1 for x in anchors if x and x.lower() in t)
    return hits >= min_hits

def is_same_entity(mention: str, canonical: str, aliases: list[str], context_text: str = "", anchors: list[str] = None) -> bool:
    aliases = aliases or []
    anchors = anchors or []

    # strong match
    if name_match_score(mention, canonical) >= 92:
        return True
    for a in aliases:
        if name_match_score(mention, a) >= 92:
            return True

    # weak/short mention -> require context anchors
    nm = normalize_name(mention)
    if nm in {"sam", "altman"} or len(nm) <= 6:
        return disambiguation_guard(context_text, anchors, min_hits=2)

    return False