from __future__ import annotations
import os, urllib.parse, hashlib
from typing import List
from pathlib import Path

from ..schemas.types import Source
from ..utils.logging import log_jsonl

def make_source_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]

def tavily_search(query: str, topk: int = 8, log_path: Path | None = None) -> List[Source]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("Missing TAVILY_API_KEY")

    from tavily import TavilyClient
    client = TavilyClient(api_key=api_key)

    resp = client.search(
        query=query,
        search_depth="advanced",
        max_results=topk,
        include_answer=False,
        include_raw_content=False,
    )

    results = resp.get("results") or []
    items: List[Source] = []

    for it in results:
        url = it.get("url")
        if not url:
            continue

        items.append(Source(
            source_id=make_source_id(url),
            url=url,
            title=it.get("title", ""),
            snippet=it.get("content") or it.get("snippet") or "",
            retrieved_text=""
        ))

    if log_path:
        log_jsonl(log_path, {
            "event": "tavily_search",
            "query": query,
            "returned": len(items)
        })

    return items