from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import hashlib

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

import numpy as np

def _hash_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

@dataclass
class FaissMemory:
    dim: int
    index: Any = field(default=None)
    ids: List[str] = field(default_factory=list)
    meta: Dict[str, dict] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return faiss is not None

    def _ensure(self):
        if not self.enabled:
            raise RuntimeError("faiss is not installed. Install with: pip install faiss-cpu")
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dim)

    def add(self, vec: List[float], meta: dict) -> str:
        self._ensure()
        v = np.array([vec], dtype="float32")
        # normalize to unit for cosine via IP
        faiss.normalize_L2(v)
        _id = meta.get("chunk_id") or _hash_id(meta.get("text","")[:2000])
        self.index.add(v)
        self.ids.append(_id)
        self.meta[_id] = meta
        return _id

    def search(self, vec: List[float], topk: int = 5) -> List[Tuple[str, float, dict]]:
        self._ensure()
        v = np.array([vec], dtype="float32")
        faiss.normalize_L2(v)
        D,I = self.index.search(v, topk)
        out=[]
        for idx, score in zip(I[0], D[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            _id = self.ids[idx]
            out.append((_id, float(score), self.meta.get(_id,{})))
        return out
