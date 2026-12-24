"""Crypto Signal Bot - Hyperliquid public market-data client.

Hyperliquid (perp DEX) exposes a keyless public REST info endpoint that
covers its ENTIRE perpetuals universe (~180 live markets). This module is
the primary data source for the bot; Binance spot (engine.py) stays as an
automatic fallback for symbols Hyperliquid does not list.

Two live payloads power the app - both real exchange data, nothing mocked:

- {"type": "metaAndAssetCtxs"}
    Every perp listing with real-time mark price, previous-day price,
    24h notional volume, funding rate, open interest and oracle price.
    Used by /api/market for market discovery and by the engine for the
    24h statistics block.
- {"type": "candleSnapshot", "req": {"coin", "interval", "startTime"}}
    Real OHLCV candles. Up to 5000 candles per call; we request 1000 to
    match the Binance KLINE_LIMIT.

This module is intentionally free of any web-framework imports.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import requests

HL_INFO_URL = "https://api.hyperliquid.xyz/info"

# Intervals accepted by candleSnapshot, keyed by the bot's intervals.
INTERVAL_MS = {
    "1m": 60 * 1000,
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "30m": 30 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "8h": 8 * 60 * 60 * 1000,
    "12h": 12 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
    "1w": 7 * 24 * 60 * 60 * 1000,
}

_UNIVERSE_TTL_SECONDS = 60   # mark prices move; discovery refreshes fast
_universe_cache: dict = {"ts": 0.0, "rows": [], "by_upper": {}}
_universe_lock = threading.Lock()


def _post(payload: dict, timeout: float = 15.0):
    """POST one info request and return the decoded JSON body."""
    resp = requests.post(HL_INFO_URL, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Hyperliquid HTTP {resp.status_code}: {resp.text[:120]}")
    return resp.json()


def _f(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def universe(force: bool = False) -> list:
    """Return live (non-delisted) perp listings with real-time context.

    Each row: name, sz_decimals, max_leverage, mark_px, prev_day_px,
    day_change_pct, quote_volume (24h USD notional), funding (1h rate),
    open_interest, oracle_px. Cached for 60 seconds.
    """
    now = time.time()
    if not force and _universe_cache["rows"] and now - _universe_cache["ts"] < _UNIVERSE_TTL_SECONDS:
        return _universe_cache["rows"]

    with _universe_lock:
        # Re-check inside the lock so parallel cold calls fetch only once.
        now = time.time()
        if not force and _universe_cache["rows"] and now - _universe_cache["ts"] < _UNIVERSE_TTL_SECONDS:
            return _universe_cache["rows"]

        meta, ctxs = _post({"type": "metaAndAssetCtxs"})
        rows = []
        for m, c in zip(meta.get("universe", []), ctxs):
            if m.get("isDelisted"):
                continue  # skip delisted markets so users never hit dead symbols
            mark = _f(c.get("markPx"))
            prev = _f(c.get("prevDayPx"))
            rows.append(
                {
                    "name": m["name"],
                    "sz_decimals": m.get("szDecimals"),
                    "max_leverage": m.get("maxLeverage"),
                    "mark_px": mark,
                    "prev_day_px": prev,
                    "day_change_pct": (mark / prev - 1.0) * 100.0
                    if mark > 0.0 and prev > 0.0
                    else 0.0,
                    "quote_volume": _f(c.get("dayNtlVlm")),
                    "funding": _f(c.get("funding")),
                    "open_interest": _f(c.get("openInterest")),
                    "oracle_px": _f(c.get("oraclePx")),
                }
            )
        rows.sort(key=lambda r: r["quote_volume"], reverse=True)
        _universe_cache["ts"] = time.time()
        _universe_cache["rows"] = rows
        # keyed by upper(): Hyperliquid names are case-sensitive (kPEPE, ...)
        # and callers may pass any casing
        _universe_cache["by_upper"] = {r["name"].upper(): r for r in rows}
        return rows


def market_rows() -> list:
    """Live universe sorted by 24h volume desc (same order as the UI)."""
    return universe()


def resolve_coin(name: str):
    """Map any casing ('kpepe') to the canonical Hyperliquid name ('kPEPE').

    Returns None when the name is not a live perp or the universe cannot be
    fetched (caller then falls back to Binance).
    """
    try:
        universe()
    except Exception:
        return None
    row = _universe_cache["by_upper"].get(name.upper())
    return row["name"] if row else None


def is_perp(name: str) -> bool:
    """True when `name` is a live Hyperliquid perp market (e.g. 'BTC')."""
    return resolve_coin(name) is not None


def fetch_candles(coin: str, interval: str, limit: int = 1000):
    """Return (open_time_ms, open, high, low, close, volume) numpy arrays.

    Real OHLCV candles from Hyperliquid's candleSnapshot; the request
    window is computed so `limit` candles fit inside it.
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval '{interval}' for Hyperliquid candles.")
    start_ms = int(time.time() * 1000) - INTERVAL_MS[interval] * limit
    raw = _post(
        {
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": interval, "startTime": start_ms},
        }
    )
    if not isinstance(raw, list) or not raw:
        raise RuntimeError(f"Hyperliquid returned no candles for {coin} {interval}.")

    rows = sorted(raw, key=lambda r: int(r["t"]))  # chronological order
    open_time = np.array([int(r["t"]) for r in rows], dtype=np.int64)
    open_ = np.array([_f(r.get("o")) for r in rows], dtype=float)
    high = np.array([_f(r.get("h")) for r in rows], dtype=float)
    low = np.array([_f(r.get("l")) for r in rows], dtype=float)
    close = np.array([_f(r.get("c")) for r in rows], dtype=float)
    volume = np.array([_f(r.get("v")) for r in rows], dtype=float)
    return open_time, open_, high, low, close, volume


def fetch_24h_stats(coin: str) -> dict:
    """24h statistics block for one market, shaped like engine.fetch_24h_ticker.

    change/volume/funding/OI come from the live asset context; the 24h
    high/low is computed from the last ~24 real 1h candles.
    """
    universe()
    row = _universe_cache["by_upper"].get(coin.upper())
    if row is None:
        raise ValueError(f"{coin.upper()} is not listed on Hyperliquid perps.")

    high_24 = row["mark_px"]
    low_24 = row["mark_px"]
    try:
        _, _, h24, l24, _, _ = fetch_candles(row["name"], "1h", 25)
        recent_h = h24[-24:]
        recent_l = l24[-24:]
        if recent_h.size:
            high_24 = float(recent_h.max())
            low_24 = float(recent_l.min())
    except Exception:
        pass  # fall back to mark price for both ends rather than failing

    return {
        "price_change_pct": row["day_change_pct"],
        "high": high_24,
        "low": low_24,
        "quote_volume": row["quote_volume"],
        "mark_px": row["mark_px"],
        "funding": row["funding"],
        "open_interest": row["open_interest"],
        "oracle_px": row["oracle_px"],
    }
