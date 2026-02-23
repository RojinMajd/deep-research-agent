from __future__ import annotations
from dataclasses import dataclass, field
from typing import Set, Optional
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

TRACKING_PARAMS_PREFIXES = ("utm_", "fbclid", "gclid", "igshid")

def canonicalize_url(url: str) -> str:
    """Normalize URL for robust visited tracking."""
    try:
        p = urlparse(url)
        # drop fragments
        fragment = ""
        # remove common tracking query params
        q = [(k,v) for k,v in parse_qsl(p.query, keep_blank_values=True)
             if not (k.lower().startswith("utm_") or k.lower() in {"fbclid","gclid","igshid"})]
        query = urlencode(q, doseq=True)
        netloc = p.netloc.lower()
        scheme = p.scheme.lower() if p.scheme else "https"
        path = p.path or "/"
        # normalize trailing slash (keep root)
        if path != "/" and path.endswith("/"):
            path = path[:-1]
        return urlunparse((scheme, netloc, path, p.params, query, fragment))
    except Exception:
        return url

@dataclass
class VisitedMemory:
    visited_urls: Set[str] = field(default_factory=set)
    visited_text_hashes: Set[str] = field(default_factory=set)

    def has_url(self, url: str) -> bool:
        return canonicalize_url(url) in self.visited_urls

    def add_url(self, url: str) -> None:
        self.visited_urls.add(canonicalize_url(url))

    def has_text_hash(self, h: str) -> bool:
        return h in self.visited_text_hashes

    def add_text_hash(self, h: str) -> None:
        self.visited_text_hashes.add(h)
