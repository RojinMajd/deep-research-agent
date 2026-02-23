from __future__ import annotations
from typing import List, Dict, Any, Optional
import os

try:
    import cohere  # type: ignore
except Exception:  # pragma: no cover
    cohere = None

def cohere_rerank(query: str, docs: List[Dict[str, Any]], topk: int = 10, model: str = "rerank-english-v3.0") -> List[Dict[str, Any]]:
    """Optional reranking of candidate sources using Cohere Rerank.

    docs are dicts with at least: {"text": ..., "source": ...}
    Returns docs sorted by relevance, truncated to topk.
    """
    if cohere is None:
        raise RuntimeError("cohere is not installed. Install with: pip install cohere")
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY not set")
    client = cohere.Client(api_key)
    texts = [d.get("text","")[:2000] for d in docs]
    resp = client.rerank(model=model, query=query, documents=texts, top_n=min(topk, len(texts)))
    # resp.results has index + relevance_score
    ranked=[]
    for r in resp.results:
        d = docs[r.index].copy()
        d["_rerank_score"] = float(r.relevance_score)
        ranked.append(d)
    return ranked
