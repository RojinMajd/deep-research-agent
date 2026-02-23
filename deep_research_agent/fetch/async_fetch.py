from __future__ import annotations
import asyncio, re
from typing import List, Optional, Tuple
from urllib.parse import urlparse
from datetime import datetime

import aiohttp
from bs4 import BeautifulSoup

from ..schemas.types import SourceDoc
from ..memory.visited import content_hash

def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

def _clean_html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script","style","noscript","header","footer","nav","aside"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

def chunk_text(text: str, max_chars: int = 5000) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for para in text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if cur_len + len(p) + 2 > max_chars:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks[:30]

async def _fetch_one(session: aiohttp.ClientSession, url: str, timeout_s: int) -> Tuple[str, Optional[str], Optional[str]]:
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            ct = (resp.headers.get("Content-Type") or "").lower()
            text = await resp.text(errors="ignore")
            return url, ct, text
    except Exception:
        return url, None, None

async def fetch_urls_async(urls: List[str], source_prefix: str, user_agent: str, timeout_s: int = 20, concurrency: int = 6) -> List[SourceDoc]:
    connector = aiohttp.TCPConnector(limit=concurrency, ssl=False)
    headers = {"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.9"}
    out: List[SourceDoc] = []
    sem = asyncio.Semaphore(concurrency)

    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        async def bound(u: str):
            async with sem:
                return await _fetch_one(session, u, timeout_s)
        results = await asyncio.gather(*[bound(u) for u in urls], return_exceptions=False)

    for idx, (url, ct, body) in enumerate(results):
        if not body:
            continue
        cleaned = _clean_html_to_text(body) if (ct and "html" in ct) or "<html" in body[:800].lower() else body
        chunks = chunk_text(cleaned)
        out.append(SourceDoc(
            source_id=f"{source_prefix}{idx}",
            url=url,
            domain=_domain(url),
            retrieved_at=datetime.utcnow().isoformat() + "Z",
            title="",
            text=cleaned,
            chunks=chunks
        ))
    return out

def fetch_urls(urls: List[str], source_prefix: str, user_agent: str, timeout_s: int = 20, concurrency: int = 6) -> List[SourceDoc]:
    return asyncio.run(fetch_urls_async(urls, source_prefix, user_agent, timeout_s, concurrency))
