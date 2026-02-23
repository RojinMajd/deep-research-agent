
from __future__ import annotations
import os, requests, re
from bs4 import BeautifulSoup
from ..enrichers.wayback import find_wayback_snapshot
from typing import Optional
from ..schemas.types import Source
from ..utils.logging import log_jsonl
from pathlib import Path

def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    # remove scripts/styles/nav
    for tag in soup(["script","style","noscript","header","footer","nav","aside"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def fetch_source_text(src: Source, log_path: Path | None = None, max_chars: int = 12000) -> Source:
    ua = os.getenv("USER_AGENT","DeepResearchAgent/1.0")
    try:
        r = requests.get(src.url, headers={"User-Agent": ua}, timeout=25)
        r.raise_for_status()
        ctype = r.headers.get("Content-Type","")
        if "text/html" in ctype or ctype.startswith("text/"):
            text = _html_to_text(r.text)
        else:
            # Keep it simple: store snippet only for non-html
            text = src.snippet or ""
        src.retrieved_text = text[:max_chars]
        if log_path:
            log_jsonl(log_path, {"event":"fetch", "url": src.url, "chars": len(src.retrieved_text or "")})
    except Exception as e:
        # Try Wayback Machine snapshot as a fallback for vanished/blocked pages
        try:
            snap = find_wayback_snapshot(src.url)
            if snap:
                r2 = requests.get(snap, headers={"User-Agent": ua}, timeout=25)
                r2.raise_for_status()
                ctype2 = r2.headers.get("Content-Type", "")
                if "text/html" in ctype2 or ctype2.startswith("text/"):
                    text2 = _html_to_text(r2.text)
                else:
                    text2 = src.snippet or ""
                src.retrieved_text = text2[:max_chars]
                if log_path:
                    log_jsonl(log_path, {"event":"fetch_wayback", "url": src.url, "snapshot": snap, "chars": len(src.retrieved_text or "")})
                return src
        except Exception as e2:
            if log_path:
                log_jsonl(log_path, {"event":"fetch_wayback_error", "url": src.url, "error": str(e2)})
        # fall back to snippet only
        src.retrieved_text = (src.snippet or "")[:max_chars]
        if log_path:
            log_jsonl(log_path, {"event":"fetch_error", "url": src.url, "error": str(e)})
    return src
