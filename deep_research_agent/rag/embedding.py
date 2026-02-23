from __future__ import annotations
from typing import List
import re
import math
import hashlib

def hashing_embedding(text: str, dim: int = 512) -> List[float]:
    """Cheap local embedding using hashing trick (no external API).

    Not as strong as real embeddings, but good enough for near-duplicate detection
    and evidence-memory retrieval in this assessment package.
    """
    vec = [0.0] * dim
    tokens = re.findall(r"[A-Za-z0-9]{2,}", (text or "").lower())
    if not tokens:
        return vec
    for t in tokens[:5000]:
        h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 8) & 1 else -1.0
        vec[idx] += sign
    # L2 normalize
    norm = math.sqrt(sum(v*v for v in vec)) or 1.0
    return [v / norm for v in vec]
