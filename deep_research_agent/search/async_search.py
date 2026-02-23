from __future__ import annotations
import asyncio
from typing import List, Literal, Callable

from .tavily import tavily_search
from .brave import brave_search

Provider = Literal["tavily","brave"]

async def _to_thread(fn: Callable, *args, **kwargs):
    return await asyncio.to_thread(fn, *args, **kwargs)

async def run_search_queries(provider: Provider, queries: List[str], topk: int, concurrency: int = 3):
    sem = asyncio.Semaphore(concurrency)

    async def one(q: str):
        async with sem:
            if provider == "brave":
                return await _to_thread(brave_search, q, topk)
            return await _to_thread(tavily_search, q, topk=topk, log_path=None)

    results = await asyncio.gather(*[one(q) for q in queries], return_exceptions=True)

    out = []
    for r in results:
        if isinstance(r, Exception):
            print("[search error]", r)
            out.append([])   # keep bucket shape
        else:
            out.append(r)

    return out

def run_search_queries_sync(provider: Provider, queries: List[str], topk: int, concurrency: int = 3):
    return asyncio.run(run_search_queries(provider, queries, topk=topk, concurrency=concurrency))
