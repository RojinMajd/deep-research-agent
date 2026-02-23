from __future__ import annotations
import requests
from typing import Optional, Dict, Any

CDX_API = "https://web.archive.org/cdx/search/cdx"

def find_wayback_snapshot(url: str) -> Optional[str]:
    """
    Return the closest archived snapshot URL for a given URL, if available.
    Uses CDX API; returns a https://web.archive.org/web/<timestamp>/<url> link.
    """
    params = {
        "url": url,
        "output": "json",
        "fl": "timestamp,original,statuscode,mimetype",
        "filter": "statuscode:200",
        "limit": 1,
        "from": "1996",
        "to": "2099",
        "collapse": "digest",
        "sort": "closest"
    }
    r = requests.get(CDX_API, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, list) or len(data) < 2:
        return None
    # data[0] header, data[1] row
    row = data[1]
    ts = row[0]
    orig = row[1]
    return f"https://web.archive.org/web/{ts}/{orig}"

def fetch_text(url: str, user_agent: str, timeout: int = 25) -> str:
    r = requests.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
    r.raise_for_status()
    return r.text
