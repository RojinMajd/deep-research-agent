
from __future__ import annotations
import os, requests, urllib.parse
from typing import List, Dict, Any
from pydantic import BaseModel
from ..schemas.types import Source
from ..utils.logging import log_jsonl
from pathlib import Path

class BingResult(BaseModel):
    url: str
    title: str | None = None
    snippet: str | None = None

def bing_search(query: str, topk: int = 8, log_path: Path | None = None) -> List[Source]:
    api_key = os.getenv("BING_API_KEY")
    endpoint = os.getenv("BING_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search")
    if not api_key:
        raise RuntimeError("Missing BING_API_KEY. Set it in your .env")

    params = {"q": query, "count": topk, "textDecorations": False, "textFormat": "Raw"}
    headers = {"Ocp-Apim-Subscription-Key": api_key}

    r = requests.get(endpoint, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()

    items = []
    web_pages = (data.get("webPages") or {}).get("value") or []
    for i, it in enumerate(web_pages):
        url = it.get("url")
        if not url:
            continue
        title = it.get("name")
        snippet = it.get("snippet")
        sid = f"src_{abs(hash(url)) % 10_000_000}"
        domain = urllib.parse.urlparse(url).netloc
        items.append(Source(source_id=sid, url=url, title=title, snippet=snippet, domain=domain))

    if log_path:
        log_jsonl(log_path, {"event":"bing_search", "query": query, "returned": len(items)})
    return items
