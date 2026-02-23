from __future__ import annotations
import re, requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from datetime import datetime
from ..schemas.types import SourceDoc

def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

def _extract_public_meta(html: str) -> str:
    """Public-only, shallow extraction for LinkedIn pages.
    We avoid any login-gated scraping; we only use OpenGraph/meta tags when available.
    """
    soup = BeautifulSoup(html, "lxml")

    def meta(prop: str) -> str:
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            return str(tag.get("content")).strip()
        return ""

    title = meta("og:title") or (soup.title.get_text(strip=True) if soup.title else "")
    desc = meta("og:description") or meta("description")
    canonical = meta("og:url") or ""

    parts = []
    if title:
        parts.append(f"TITLE: {title}")
    if desc:
        parts.append(f"DESCRIPTION: {desc}")
    if canonical:
        parts.append(f"CANONICAL_URL: {canonical}")
    kw = meta("keywords")
    if kw:
        parts.append(f"KEYWORDS: {kw}")

    return "\n".join(parts).strip()

def fetch_linkedin_public(url: str, source_id: str, user_agent: str, timeout_s: int = 20) -> SourceDoc:
    headers = {"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.9"}
    r = requests.get(url, headers=headers, timeout=timeout_s)
    r.raise_for_status()
    html = r.text or ""
    text = _extract_public_meta(html)

    if not text:
        m = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.I|re.S)
        if m:
            t = re.sub(r"\s+", " ", m.group(1)).strip()
            text = f"TITLE: {t}"
        else:
            text = "LinkedIn content not accessible (public meta not found)."

    return SourceDoc(
        source_id=source_id,
        url=url,
        domain=_domain(url),
        retrieved_at=datetime.utcnow().isoformat() + "Z",
        title="",
        text=text,
        chunks=[text] if text else []
    )
