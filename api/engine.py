"""Crypto Signal Bot - core signal engine.

Primary data source is the Hyperliquid public API (real-time perp market
data for the entire Hyperliquid universe - see api/hyperliquid.py); symbols
Hyperliquid does not list fall back to real Binance Spot REST data. From
the live candles the engine computes technical indicators (Wilder RSI,
Bollinger Bands) and Smart Money Concepts (market structure BOS/CHoCH,
order blocks, fair value gaps, premium/discount zones - see api/smc.py),
builds a feature matrix, trains a small neural network (scikit-learn
MLPClassifier) on the most recent candles, and synthesizes a composite
BUY / SELL / HOLD signal.

This module is intentionally free of any web-framework imports so it can be
unit-tested on its own.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import requests

try:
    import hyperliquid
    import smc
except ImportError:  # package-style import (Vercel / `from api import engine`)
    from api import hyperliquid
    from api import smc

# Binance public market-data hosts. data-api.binance.vision is Binance's
# official market-data-only mirror and works from regions where the main API
# is geo-restricted; the others are used as failover.
BINANCE_BASES = (
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
)

# Per-host timeout for the racing fetch below. Slow hosts lose the race and
# are abandoned; the winner is typically the fastest healthy host (<0.3s).
_HOST_TIMEOUT = 8.0

SUPPORTED_INTERVALS = ("1m", "5m", "15m", "30m", "1h", "2h", "4h", "8h", "12h", "1d", "1w")

RSI_PERIOD = 14
BB_PERIOD = 20
BB_NUM_STD = 2.0
LABEL_HORIZON = 3          # candles ahead used to build the ML label
KLINE_LIMIT = 1000         # historical candles fetched per request
MIN_ROWS_FOR_ML = 300      # minimum feature rows required to train the model
SERIES_POINTS = 150        # recent candles returned for charting
MIN_CANDLES = 30           # fewest candles the technical pipeline accepts
BINANCE_QUOTE = "USDC"     # fallback symbol suffix for non-Binance-style input

FEATURE_NAMES = (
    "rsi",
    "percent_b",
    "bandwidth",
    "return_1",
    "return_3",
    "return_5",
    "volume_ratio",
    "high_low_range",
    "smc_swing_bias",
    "smc_internal_bias",
    "smc_range_position",
    "smc_ob_proximity",
    "smc_fvg_bias",
)


# --------------------------------------------------------------------------
# Market data
# --------------------------------------------------------------------------

def _http_get(path: str, params: dict):
    """Race every Binance host in parallel and return the first valid JSON.

    Sequential failover made worst-case latency the SUM of every slow or
    timing-out host (observed 10-20s+). Racing caps it at the fastest
    healthy host regardless of which one it is, and still tolerates
    geo-restrictions because every host is always tried simultaneously.
    """
    errors: list[str] = []

    def try_host(base: str):
        try:
            resp = requests.get(base + path, params=params, timeout=_HOST_TIMEOUT)
            if resp.status_code == 200:
                return base, resp.json()
            return base, RuntimeError(f"HTTP {resp.status_code}: {resp.text[:120]}")
        except requests.RequestException as exc:
            return base, exc

    pool = ThreadPoolExecutor(max_workers=len(BINANCE_BASES))
    futures = [pool.submit(try_host, base) for base in BINANCE_BASES]
    try:
        for fut in as_completed(futures):
            base, result = fut.result()
            if isinstance(result, Exception):
                errors.append(f"{base} -> {result}")
            else:
                return result
    finally:
        # Don't wait for the losing (still-running) requests; cancel whatever
        # hasn't started yet so the winner is returned immediately.
        pool.shutdown(wait=False, cancel_futures=True)
    raise RuntimeError(f"All Binance endpoints failed ({'; '.join(errors) or 'no response'})")


def fetch_klines(symbol: str, interval: str, limit: int = KLINE_LIMIT):
    """Return (open_time_ms, open, high, low, close, volume) numpy arrays."""
    raw = _http_get(
        "/api/v3/klines",
        {"symbol": symbol, "interval": interval, "limit": limit},
    )
    open_time = [int(row[0]) for row in raw]
    open_ = np.array([float(row[1]) for row in raw], dtype=float)
    high = np.array([float(row[2]) for row in raw], dtype=float)
    low = np.array([float(row[3]) for row in raw], dtype=float)
    close = np.array([float(row[4]) for row in raw], dtype=float)
    volume = np.array([float(row[5]) for row in raw], dtype=float)
    return open_time, open_, high, low, close, volume


def fetch_24h_ticker(symbol: str) -> dict:
    data = _http_get("/api/v3/ticker/24hr", {"symbol": symbol})
    return {
        "price_change_pct": float(data["priceChangePercent"]),
        "high": float(data["highPrice"]),
        "low": float(data["lowPrice"]),
        "quote_volume": float(data["quoteVolume"]),
    }


# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------

def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape[0], np.nan)
    if values.shape[0] >= window:
        cumulative = np.cumsum(np.insert(values, 0, 0.0))
        out[window - 1:] = (cumulative[window:] - cumulative[:-window]) / window
    return out


def rsi(close: np.ndarray, period: int = RSI_PERIOD) -> np.ndarray:
    """Wilder-smoothed Relative Strength Index."""
    n = close.shape[0]
    out = np.full(n, np.nan)
    if n < period + 1:
        return out
    deltas = np.diff(close)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)
    avg_gain = float(gains[:period].mean())
    avg_loss = float(losses[:period].mean())
    out[period] = 100.0 if avg_loss == 0.0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(period, n - 1):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period
        out[i + 1] = 100.0 if avg_loss == 0.0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def bollinger(close: np.ndarray, period: int = BB_PERIOD, num_std: float = BB_NUM_STD):
    """Simple moving average +/- num_std standard deviations."""
    n = close.shape[0]
    middle = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    for i in range(period - 1, n):
        window = close[i - period + 1: i + 1]
        mean = float(window.mean())
        std = float(window.std())
        middle[i] = mean
        upper[i] = mean + num_std * std
        lower[i] = mean - num_std * std
    return middle, upper, lower


# --------------------------------------------------------------------------
# Feature / label construction
# --------------------------------------------------------------------------

def _pct_change(values: np.ndarray, k: int) -> np.ndarray:
    out = np.full(values.shape[0], np.nan)
    if values.shape[0] > k:
        out[k:] = values[k:] / values[:-k] - 1.0
    return out


def _future_return(values: np.ndarray, horizon: int) -> np.ndarray:
    """close[t + horizon] / close[t] - 1 aligned at index t."""
    out = np.full(values.shape[0], np.nan)
    out[:-horizon] = values[horizon:] / values[:-horizon] - 1.0
    return out


def build_features(high, low, close, volume, smc_features=None):
    """Build the ML feature matrix, labels, and indicator series.

    smc_features is the dict of per-bar Smart Money Concepts arrays
    returned by smc.analyze(); when omitted, neutral values are used.

    Returns (features, labels, series) where labels are 1 when price is
    higher LABEL_HORIZON candles later, and series holds raw indicator
    arrays aligned with the input arrays.
    """
    rsi_vals = rsi(close)
    middle, upper, lower = bollinger(close)
    width = upper - lower
    with np.errstate(divide="ignore", invalid="ignore"):
        percent_b = (close - lower) / width
        bandwidth = width / middle

    if smc_features is None:
        smc_features = smc.neutral_features(close.shape[0])

    matrix = np.column_stack(
        [
            rsi_vals,
            percent_b,
            bandwidth,
            _pct_change(close, 1),
            _pct_change(close, 3),
            _pct_change(close, 5),
            volume / rolling_mean(volume, BB_PERIOD),
            (high - low) / close,
        ]
        + [smc_features[key] for key in smc.FEATURE_KEYS]
    )
    future = _future_return(close, LABEL_HORIZON)
    labels = (future > 0.0).astype(int)

    finite = np.isfinite(matrix).all(axis=1)
    valid = finite & np.isfinite(future)
    series = {
        "rsi": rsi_vals,
        "middle": middle,
        "upper": upper,
        "lower": lower,
        "percent_b": percent_b,
        "bandwidth": bandwidth,
    }
    return matrix[valid], labels[valid], series


# --------------------------------------------------------------------------
# Neural network
# --------------------------------------------------------------------------

def train_neural_network(features, labels):
    """Train an MLP on a chronological split and return (model, prob_up, accuracy, sizes).

    The last 20% of rows (most recent candles) are held out for validation.
    prob_up is the model's probability that the latest candle leads to a
    higher close LABEL_HORIZON candles ahead.
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    split = int(features.shape[0] * 0.8)
    if split < 50 or features.shape[0] - split < 20:
        raise ValueError("Not enough samples to train and validate the model.")

    x_train, x_test = features[:split], features[split:]
    y_train, y_test = labels[:split], labels[split:]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    learning_rate_init=1e-3,
                    max_iter=300,
                    shuffle=False,
                    random_state=42,
                ),
            ),
        ]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(x_train, y_train)
    accuracy = float(model.score(x_test, y_test))
    prob_up = float(model.predict_proba(features[-1].reshape(1, -1))[0][1])
    sizes = {"train_samples": int(split), "test_samples": int(features.shape[0] - split)}
    return model, prob_up, accuracy, sizes


# --------------------------------------------------------------------------
# Signal synthesis
# --------------------------------------------------------------------------

def technical_score(rsi_now: float, percent_b_now: float):
    """Rule-based score from RSI and Bollinger %B. Range: [-2, +2]."""
    if rsi_now <= 30.0:
        rsi_component, rsi_state = 1.0, "oversold"
    elif rsi_now <= 45.0:
        rsi_component, rsi_state = 0.5, "weak"
    elif rsi_now >= 70.0:
        rsi_component, rsi_state = -1.0, "overbought"
    elif rsi_now >= 55.0:
        rsi_component, rsi_state = -0.5, "strong"
    else:
        rsi_component, rsi_state = 0.0, "neutral"

    if percent_b_now <= 0.0:
        bb_component, bb_state = 1.0, "below lower band"
    elif percent_b_now <= 0.2:
        bb_component, bb_state = 0.5, "near lower band"
    elif percent_b_now >= 1.0:
        bb_component, bb_state = -1.0, "above upper band"
    elif percent_b_now >= 0.8:
        bb_component, bb_state = -0.5, "near upper band"
    else:
        bb_component, bb_state = 0.0, "mid band"

    return rsi_component + bb_component, {
        "rsi_state": rsi_state,
        "bb_state": bb_state,
    }


def synthesize_signal(ta_score: float, prob_up, ml_available: bool,
                      smc_score: float = 0.0, smc_available: bool = False):
    """Blend ML probability, technical score, and SMC score.

    All inputs are normalized to [-1, 1]. Weights: ML 50% / technical 30% /
    SMC 20% when all three are available; 60/40 ML/technical when SMC is
    unavailable; technical+SMC (65/35) when there is not enough history to
    train the network.
    """
    ta_normalized = ta_score / 2.0  # [-2, 2] -> [-1, 1]
    smc_normalized = max(-1.0, min(1.0, float(smc_score)))
    ml_score = None
    if ml_available and prob_up is not None:
        ml_score = (prob_up - 0.5) * 2.0  # [0, 1] -> [-1, 1]

    if ml_score is not None and smc_available:
        composite = 0.5 * ml_score + 0.3 * ta_normalized + 0.2 * smc_normalized
    elif ml_score is not None:
        composite = 0.6 * ml_score + 0.4 * ta_normalized
    elif smc_available:
        composite = 0.65 * ta_normalized + 0.35 * smc_normalized
    else:
        composite = ta_normalized

    if composite >= 0.15:
        action = "BUY"
    elif composite <= -0.15:
        action = "SELL"
    else:
        action = "HOLD"
    strength = int(round(min(abs(composite), 1.0) * 100))
    return float(composite), action, strength


# --------------------------------------------------------------------------
# Payload
# --------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _clean(value, digits: int = 6):
    value = float(value)
    return None if not np.isfinite(value) else round(value, digits)


def generate_signal(symbol: str, interval: str) -> dict:
    """End-to-end: market data -> indicators -> ML -> composite signal payload.

    Data routing: Hyperliquid perp first (real-time data for the whole
    Hyperliquid universe), Binance spot as fallback for anything
    Hyperliquid does not list. The payload reports the source used.
    """
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(
            f"Unsupported interval '{interval}'. Choose from: {', '.join(SUPPORTED_INTERVALS)}."
        )
    symbol = symbol.upper()

    # Resolve against the live Hyperliquid universe first; names are
    # case-sensitive there (e.g. 'kPEPE'), so any user casing is mapped to
    # the canonical name before requesting data.
    hl_name = hyperliquid.resolve_coin(symbol)

    # Fetch candles and the 24h stats concurrently; both complete in
    # roughly the time of the slower single call.
    if hl_name:
        source = {"market": "hyperliquid_perp", "label": "Hyperliquid perp"}
        symbol = hl_name
        with ThreadPoolExecutor(max_workers=2) as pool:
            candles_fut = pool.submit(hyperliquid.fetch_candles, symbol, interval)
            stats_fut = pool.submit(hyperliquid.fetch_24h_stats, symbol)
            open_time, open_, high, low, close, volume = candles_fut.result()
            ticker = stats_fut.result()
        extra_stats = {
            "mark_px": ticker.get("mark_px"),
            "funding": ticker.get("funding"),
            "open_interest": ticker.get("open_interest"),
            "oracle_px": ticker.get("oracle_px"),
        }
    else:
        source = {"market": "binance_spot", "label": "Binance spot"}
        binance_symbol = (
            symbol if symbol.endswith(("USDC", "USDT")) else symbol + BINANCE_QUOTE
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            klines_fut = pool.submit(fetch_klines, binance_symbol, interval)
            ticker_fut = pool.submit(fetch_24h_ticker, binance_symbol)
            open_time, open_, high, low, close, volume = klines_fut.result()
            ticker = ticker_fut.result()
        extra_stats = {}
    if close.shape[0] < MIN_CANDLES:
        raise ValueError(
            f"Not enough market history for {symbol} {interval} "
            f"({close.shape[0]} candles; needs at least {MIN_CANDLES})."
        )

    smc_features = smc.neutral_features(close.shape[0])
    smc_payload = {
        "available": False,
        "reason": "SMC analysis unavailable for this dataset",
        "score": {"total": 0, "components": {}},
    }
    try:
        smc_result = smc.analyze(open_time, open_, high, low, close)
        smc_features = smc_result["features"]
        smc_payload = smc_result["payload"]
    except Exception:
        smc_payload = {
            "available": False,
            "reason": "SMC analysis failed; composite falls back to ML + technical",
            "score": {"total": 0, "components": {}},
        }

    features, labels, series = build_features(high, low, close, volume, smc_features)

    ml_block = {
        "available": False,
        "model": "StandardScaler -> MLPClassifier(hidden=(32, 16))",
        "features": list(FEATURE_NAMES),
        "label": f"1 if close is higher {LABEL_HORIZON} candles later else 0",
        "prob_up": None,
        "test_accuracy": None,
        "train_samples": None,
        "test_samples": None,
    }
    prob_up = None
    if features.shape[0] >= MIN_ROWS_FOR_ML:
        _, prob_up, accuracy, sizes = train_neural_network(features, labels)
        ml_block.update(
            {
                "available": True,
                "prob_up": round(prob_up, 4),
                "test_accuracy": round(accuracy, 4),
                "train_samples": sizes["train_samples"],
                "test_samples": sizes["test_samples"],
            }
        )

    rsi_now = float(series["rsi"][-1])
    percent_b_now = float(series["percent_b"][-1])
    ta_score, states = technical_score(rsi_now, percent_b_now)
    smc_score_norm = float(smc_payload.get("score", {}).get("total", 0)) / 100.0
    composite, action, strength = synthesize_signal(
        ta_score,
        prob_up,
        ml_block["available"],
        smc_score=smc_score_norm,
        smc_available=bool(smc_payload.get("available")),
    )

    window = min(SERIES_POINTS, close.shape[0])
    idx = slice(close.shape[0] - window, close.shape[0])
    payload = {
        "symbol": symbol,
        "interval": interval,
        "source": source,
        "generated_at": utc_now_iso(),
        "price": round(float(close[-1]), 6),
        "stats_24h": {
            "change_pct": round(ticker["price_change_pct"], 2),
            "high": round(ticker["high"], 6),
            "low": round(ticker["low"], 6),
            "quote_volume": round(ticker["quote_volume"], 2),
        },
        "hyperliquid": extra_stats if extra_stats else None,
        "indicators": {
            "rsi": round(rsi_now, 2),
            "bollinger": {
                "upper": _clean(series["upper"][-1]),
                "middle": _clean(series["middle"][-1]),
                "lower": _clean(series["lower"][-1]),
                "percent_b": round(percent_b_now, 4),
                "bandwidth": _clean(series["bandwidth"][-1], 4),
            },
        },
        "technical": {
            "score": round(ta_score, 2),
            "rsi_state": states["rsi_state"],
            "bb_state": states["bb_state"],
            "summary": (
                f"RSI {rsi_now:.1f} ({states['rsi_state']}); price {states['bb_state']} "
                f"(percent B {percent_b_now:.2f})"
            ),
        },
        "ml": ml_block,
        "smc": smc_payload,
        "signal": {
            "action": action,
            "score": round(composite, 4),
            "strength": strength,
            "disclaimer": "Educational example only - not financial advice.",
        },
        "series": {
            "time": [ms_to_iso(t) for t in open_time[idx]],
            "open": [round(float(v), 6) for v in open_[idx]],
            "high": [round(float(v), 6) for v in high[idx]],
            "low": [round(float(v), 6) for v in low[idx]],
            "close": [round(float(v), 6) for v in close[idx]],
            "volume": [round(float(v), 2) for v in volume[idx]],
            "bb_upper": [_clean(v) for v in series["upper"][idx]],
            "bb_middle": [_clean(v) for v in series["middle"][idx]],
            "bb_lower": [_clean(v) for v in series["lower"][idx]],
            "rsi": [_clean(v) for v in series["rsi"][idx]],
        },
    }
    return payload
