# deep_research_agent/validation/source_scoring.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse
 
# from deep_research_agent.schemas.types import Source

@dataclass
class _SourceLike:
    url: str
    domain: Optional[str] = None


def _normalize_src(src_or_url: Any) -> _SourceLike:
    """
    Accepts:
      - Source-like object with .url (and optionally .domain)
      - URL string
      - dict with 'url'/'domain'
    Returns a normalized object with .url and .domain.
    """
    if src_or_url is None:
      return _SourceLike(url="", domain="")

    # URL string
    if isinstance(src_or_url, str):
        u = src_or_url.strip()
        return _SourceLike(url=u, domain=urlparse(u).netloc.lower() if u else "")

    # dict
    if isinstance(src_or_url, dict):
        u = str(src_or_url.get("url", "") or "").strip()
        d = str(src_or_url.get("domain", "") or "").strip().lower()
        if not d and u:
            d = urlparse(u).netloc.lower()
        return _SourceLike(url=u, domain=d)

    # object with url attr
    u = getattr(src_or_url, "url", "") or ""
    u = str(u).strip()
    d = getattr(src_or_url, "domain", None)
    d = (str(d).strip().lower() if d else "")
    if not d and u:
        d = urlparse(u).netloc.lower()
    return _SourceLike(url=u, domain=d)


def score_source(src_or_url: Any) -> float:
    """
    Returns a reliability/quality score in [0,1].
    Now accepts either a Source object OR a URL string.
    """
    src = _normalize_src(src_or_url)

    if not src.url:
        return 0.0

    dom = (src.domain or urlparse(src.url).netloc).lower()

    # ---- your existing scoring logic below ----
    # Example skeleton; keep/merge with whatever you already have:
    high = {
        "sec.gov", "justice.gov", "whitehouse.gov", "europa.eu",
        "wikipedia.org", "wikidata.org",
        "reuters.com", "apnews.com", "bbc.co.uk", "bbc.com",
        "ft.com", "wsj.com", "nytimes.com",
    }
    medium = {
        "bloomberg.com", "theverge.com", "techcrunch.com", "wired.com",
        "github.com", "medium.com",
    }

    # quick examples; replace with your real weights
    if any(dom == d or dom.endswith("." + d) for d in high):
        return 0.9
    if any(dom == d or dom.endswith("." + d) for d in medium):
        return 0.6

    # default
    return 0.35