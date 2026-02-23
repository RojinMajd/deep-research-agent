# deep_research_agent/scoring/voi.py

from __future__ import annotations
from typing import Any, Dict


def _get(j: Any, key: str, default: float = 0.0) -> float:
    """
    Read numeric fields from either:
    - a dict (j[key])
    - an object with attributes (j.key)
    Always returns a float.
    """
    try:
        if isinstance(j, dict):
            v = j.get(key, default)
        else:
            v = getattr(j, key, default)
        return float(v)
    except Exception:
        return float(default)


def should_continue(
    state: Dict[str, Any],
    iteration: int,
    max_iters: int,
) -> Dict[str, Any]:
    """
    Decide whether the agent should continue iterating.

    Expects judge-style metrics to live in ONE of these places:
      - state["report"]["judge"]
      - state["metrics"]["judge"]

    The judge object may be a dict or an object.
    """

    # --- locate judge
