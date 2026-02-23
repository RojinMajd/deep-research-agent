from __future__ import annotations
import os
import requests
from typing import List
import hashlib

from ..schemas.types import Source


 

def make_source_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"

def brave_search(query: str, topk: int = 5) -> List[Source]:
    key = os.getenv("BRAVE_API_KEY")
    if not key:
        raise RuntimeError("Missing BRAVE_API_KEY")

    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": key,
    }

    params = {
        "q": query,
        "count": int(topk),
    }

    r = requests.get(BRAVE_URL, headers=headers, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    # Brave responses can have different buckets depending on filters / API behavior.
    buckets = ("web", "news", "discussions", "videos")
    items: List[Source] = []

    for b in buckets:
        block = data.get(b) or {}
        results = block.get("results") or []
        for it in results:
            url = it.get("url") or it.get("link")
            if not url:
                continue
            title = it.get("title") or ""
            snippet = it.get("description") or it.get("snippet") or ""
            
            sid = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
            items.append(Source(

                source_id=make_source_id(url),
                url=url,
                title=title,
                snippet=snippet,
                retrieved_text=""
            ))
             

             

    # If the API returns results at the top-level differently, fall back safely
    if not items and isinstance(data.get("results"), list):
        for it in data["results"]:
            url = it.get("url") or it.get("link")
            if not url:
                continue
            title = it.get("title") or ""
            snippet = it.get("description") or it.get("snippet") or ""
            items.append(Source(url=url, title=title, snippet=snippet, retrieved_text=""))

    return items[:topk]
