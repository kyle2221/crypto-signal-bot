"""Crypto Signal Bot - on-demand signal API.

Route: GET /api/signals?symbol=BTC&interval=1h[&refresh=true]

Symbols are Hyperliquid perp names (BTC, ETH, HYPE, kPEPE, ...); anything
Hyperliquid does not list falls back to Binance spot automatically inside
the engine.

Performance strategy:
- Startup warmup: popular pairs are computed in background threads as soon
  as the server boots, so the dashboard's default view is already cached.
- Stale-while-revalidate: an expired cache entry is served instantly while
  a background thread recomputes it; only a cache miss blocks on training.
- Market data comes from Hyperliquid's public API with Binance fallback.

Deployment note: Vercel turns every module in /api into a serverless
function. The module is named signals.py (not signal.py) so it can never
shadow Python's standard-library `signal` module at import time.
"""

import re
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

try:
    import engine
except ImportError:  # local dev: `uvicorn signals:app --app-dir api`
    from api import engine

# Pairs pre-computed at startup (background, non-blocking). Hyperliquid perps.
WARM_PAIRS = (
    ("BTC", "1h"),
    ("ETH", "1h"),
    ("SOL", "1h"),
    ("HYPE", "1h"),
)

# In-memory cache keyed by (symbol, interval). Survives warm invocations and
# keeps repeat dashboard refreshes cheap. Cold containers retrain on demand.
_CACHE: dict = {}
_CACHE_TTL_SECONDS = 300

# Cache lifetime scales with candle size: a 1m signal is stale after one
# candle, weekly candles barely move within an hour.
_CACHE_TTL_BY_INTERVAL = {
    "1m": 60,
    "5m": 120,
    "15m": 300,
    "30m": 600,
    "1h": 900,
    "2h": 1200,
    "4h": 1800,
    "8h": 3600,
    "12h": 3600,
    "1d": 3600,
    "1w": 7200,
}


def _ttl_for(interval: str) -> int:
    return _CACHE_TTL_BY_INTERVAL.get(interval, _CACHE_TTL_SECONDS)

# One recompute lock per cache key so concurrent requests / background
# refreshes never train the same pair twice at once (single-flight).
_locks_guard = threading.Lock()
_key_locks: dict = {}


def _key_lock(key):
    with _locks_guard:
        if key not in _key_locks:
            _key_locks[key] = threading.Lock()
        return _key_locks[key]


def _compute(key):
    """Run the full pipeline and refresh the cache entry."""
    symbol, interval = key
    payload = engine.generate_signal(symbol, interval)
    _CACHE[key] = (time.time(), payload)
    return payload


def _refresh_async(key):
    """Kick off a background recompute if one is not already running."""
    lock = _key_lock(key)
    if not lock.acquire(blocking=False):
        return False

    def run():
        try:
            _compute(key)
        except Exception:
            pass  # keep serving stale data; the next request retries
        finally:
            lock.release()

    threading.Thread(target=run, daemon=True, name=f"refresh-{key[0]}-{key[1]}").start()
    return True


@asynccontextmanager
async def lifespan(_app):
    # Warm the popular pairs in the background; startup is not blocked.
    for pair in WARM_PAIRS:
        _refresh_async(pair)
    yield


app = FastAPI(
    title="Hypersignal",
    description="RSI + Bollinger Bands + Smart Money Concepts + neural network signals on live Hyperliquid perp data (Binance spot fallback).",
    version="1.3.0",
    lifespan=lifespan,
)

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]{1,20}$")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "time": engine.utc_now_iso(),
        "cached_pairs": len(_CACHE),
    }


@app.get("/api/signals")
def signals(
    symbol: str = Query(default="BTC", description="Hyperliquid perp coin, e.g. BTC, ETH, HYPE"),
    interval: str = Query(default="1h", description="1m | 5m | 15m | 30m | 1h | 2h | 4h | 8h | 12h | 1d | 1w"),
    refresh: bool = Query(default=False, description="Bypass the cache and retrain"),
):
    symbol = symbol.strip().upper()
    if not SYMBOL_PATTERN.match(symbol):
        raise HTTPException(status_code=400, detail="Invalid symbol format. Example: BTC")
    if interval not in engine.SUPPORTED_INTERVALS:
        raise HTTPException(
            status_code=400,
            detail=f"interval must be one of {', '.join(engine.SUPPORTED_INTERVALS)}",
        )

    key = (symbol, interval)
    now = time.time()
    cached = _CACHE.get(key)

    # Fresh cache: return immediately.
    if cached and not refresh and now - cached[0] < _ttl_for(interval):
        payload = cached[1]
        payload["cache"] = {"hit": True, "age_seconds": int(now - cached[0])}
        return payload

    # Expired but present: serve the stale payload instantly and recompute
    # in the background (stale-while-revalidate).
    if cached and not refresh:
        started = _refresh_async(key)
        payload = cached[1]
        payload["cache"] = {
            "hit": True,
            "age_seconds": int(now - cached[0]),
            "stale": True,
            "refreshing": started,
        }
        return payload

    # Cold miss (or forced refresh): compute synchronously, single-flight.
    lock = _key_lock(key)
    with lock:
        recheck = _CACHE.get(key)
        if recheck and not refresh and time.time() - recheck[0] < _ttl_for(interval):
            payload = recheck[1]
            payload["cache"] = {"hit": True, "age_seconds": int(time.time() - recheck[0])}
            return payload
        try:
            payload = _compute(key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # upstream / network failure
            text = str(exc)
            if "-1121" in text or "Invalid symbol" in text:
                raise HTTPException(
                    status_code=404,
                    detail=f"{symbol} is not listed on Hyperliquid perps or Binance spot. "
                           f"See /api/market for every live market.",
                )
            raise HTTPException(status_code=502, detail=f"Market data error: {text[:200]}")

    payload["cache"] = {"hit": False, "ttl_seconds": _ttl_for(interval)}
    return payload
