"""Crypto Signal Bot - whole-market discovery (Hyperliquid universe).

Route: GET /api/market

Returns EVERY live market on Hyperliquid's perpetuals exchange (~180
markets, the full Hyperliquid crypto universe), sorted by 24h USD volume.
All fields are real-time exchange data from Hyperliquid's public info API
(see api/hyperliquid.py): mark price, previous-day price for the 24h
change, 24h notional volume, funding rate and open interest. Newly listed
markets appear automatically - no code change needed.

The `quote` query parameter is accepted for backward compatibility but
ignored: every Hyperliquid perp is USD-quoted. The list is cached for 60
seconds so prices stay close to live while keeping request volume low.
"""

import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query

try:
    import hyperliquid
except ImportError:  # local dev: `uvicorn market:app --app-dir api`
    from api import hyperliquid

app = FastAPI(title="Hypersignal - market discovery (Hyperliquid)")

_MARKET_CACHE: dict = {}
_MARKET_CACHE_TTL_SECONDS = 60
_cache_lock = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _build_market() -> dict:
    """Build the symbol list from the live Hyperliquid asset contexts."""
    rows = []
    for r in hyperliquid.market_rows():
        rows.append(
            {
                "symbol": r["name"],
                "base": r["name"],
                "name": r["name"] + "-USD",
                "last": r["mark_px"],
                "change_pct": round(r["day_change_pct"], 2),
                "quote_volume": r["quote_volume"],
                "funding": r["funding"],
                "open_interest": r["open_interest"],
                "max_leverage": r["max_leverage"],
            }
        )
    return {
        "source": "hyperliquid",
        "quote": "USD",
        "count": len(rows),
        "updated_at": _utc_now_iso(),
        "symbols": rows,
    }


@app.get("/api/market")
def market(
    quote: str = Query(default="", description="Ignored; kept for backward compatibility"),
):
    now = time.time()
    cached = _MARKET_CACHE.get("hl")
    if cached and now - cached[0] < _MARKET_CACHE_TTL_SECONDS:
        return cached[1]

    with _cache_lock:
        # Re-check inside the lock so parallel cold calls build only once.
        cached = _MARKET_CACHE.get("hl")
        if cached and time.time() - cached[0] < _MARKET_CACHE_TTL_SECONDS:
            return cached[1]
        try:
            payload = _build_market()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Market data error: {exc}")
        _MARKET_CACHE["hl"] = (time.time(), payload)
        return payload
