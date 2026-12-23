"""Crypto Signal Bot - Smart Money Concepts (SMC) module.

Server-side port of the core concepts from LuxAlgo's "Smart Money
Concepts" TradingView indicator (provided as the reference Pine script):
swing/internal market structure with BOS and CHoCH breaks, order blocks,
equal highs / lows, fair value gaps, trailing strong/weak high-low, and
premium / equilibrium / discount zones.

The original is a chart overlay; this port keeps only the detection state
machine, rebuilt from scratch on numpy arrays so it can run inside a
serverless function on Binance kline data. It is a simplified, causal
port: no plotting, no multi-timeframe requests, no repainting - every
per-bar value only uses data up to that bar.

Outputs
-------
* per-bar feature columns (no lookahead) for the ML model,
* a JSON snapshot for the API and the dashboard,
* an integer score in [-100, 100] consumed by the composite signal.

Concept attribution: "Smart Money Concepts [LuxAlgo]" indicator.
Concepts only - no source code copied. Not affiliated with LuxAlgo.
"""

from __future__ import annotations

import numpy as np

BULLISH = 1
BEARISH = -1

SWING_SIZE = 50        # 'Swings Length' input of the original indicator
INTERNAL_SIZE = 5      # internal (real-time) structure lookback
EQUAL_SIZE = 3         # equal high/low bars confirmation
EQUAL_THRESHOLD = 0.1  # equal H/L sensitivity (fraction of ATR)
ATR_PERIOD = 200       # volatility measure for the OB filter + equal H/L
OB_MAX = 100           # max stored order blocks per list (as in indicator)
FVG_MAX = 100
FRESH_EVENT_BARS = 10  # window for the "fresh CHoCH/BOS" score component
NEAR_PCT = 0.05        # a zone edge within 5% of price counts as "near"
MAX_OB_OUT = 6
MAX_FVG_OUT = 4
MAX_EVENTS_OUT = 8

FEATURE_KEYS = (
    "smc_swing_bias",
    "smc_internal_bias",
    "smc_range_position",
    "smc_ob_proximity",
    "smc_fvg_bias",
)


def _ms_to_iso(ms: int) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M"
    )


def _bias_word(trend: int) -> str:
    if trend == BULLISH:
        return "bullish"
    if trend == BEARISH:
        return "bearish"
    return "range"


# --------------------------------------------------------------------------
# State containers
# --------------------------------------------------------------------------

class _LegTracker:
    """Replicates the indicator's leg() swing detection for one lookback size.

    leg flips to bearish (0) when the bar `size` bars ago made a new high
    over the last `size` bars, and to bullish (1) on the mirror condition.
    A swing high is confirmed when the leg flips bullish -> bearish, and a
    swing low on the opposite flip.
    """

    __slots__ = ("size", "leg")

    def __init__(self, size: int):
        self.size = int(size)
        self.leg = 0  # indicator default (0 = bearish leg)

    def update(self, i: int, high, low):
        """Return (swing_high_idx, swing_low_idx) confirmed at bar i."""
        size = self.size
        if i < size:
            return None, None
        new_leg_high = high[i - size] > high[i - size + 1: i + 1].max()
        new_leg_low = low[i - size] < low[i - size + 1: i + 1].min()
        prev = self.leg
        if new_leg_high:
            self.leg = 0
        elif new_leg_low:
            self.leg = 1
        if self.leg != prev:
            if prev == 1 and self.leg == 0:  # start of bearish leg
                return i - size, None
            if prev == 0 and self.leg == 1:  # start of bullish leg
                return None, i - size
        return None, None


class _Pivot:
    __slots__ = ("current_level", "last_level", "crossed", "bar_time", "bar_index")

    def __init__(self):
        self.current_level = None
        self.last_level = None
        self.crossed = False
        self.bar_time = None
        self.bar_index = 0


class _OrderBlock:
    __slots__ = ("top", "bottom", "time", "bias")

    def __init__(self, top, bottom, time, bias):
        self.top = float(top)
        self.bottom = float(bottom)
        self.time = int(time)
        self.bias = bias


class _FVG:
    __slots__ = ("bias", "lo", "hi", "time", "edge")

    def __init__(self, bias, lo, hi, time, edge):
        self.bias = bias
        self.lo = float(lo)
        self.hi = float(hi)
        self.time = int(time)
        self.edge = float(edge)  # mitigation threshold (as in the indicator)


# --------------------------------------------------------------------------
# Detection helpers
# --------------------------------------------------------------------------

def _confirm_pivot(pivot: _Pivot, source, idx: int, times):
    pivot.last_level = pivot.current_level
    pivot.current_level = float(source[idx])
    pivot.crossed = False
    pivot.bar_time = times[idx]
    pivot.bar_index = int(idx)


def _store_order_block(pivot: _Pivot, i: int, bias, parsed_highs, parsed_lows, times, obs):
    """Store the order block behind a structure break (indicator logic:
    bullish OB = bar with the lowest parsed low between pivot and break;
    bearish OB = bar with the highest parsed high)."""
    lo = pivot.bar_index
    if lo is None or lo < 0 or i - lo < 1:
        return
    seg_high = parsed_highs[lo:i]
    seg_low = parsed_lows[lo:i]
    if bias == BEARISH:
        idx = lo + int(np.argmax(seg_high))
    else:
        idx = lo + int(np.argmin(seg_low))
    obs.insert(0, _OrderBlock(parsed_highs[idx], parsed_lows[idx], times[idx], bias))
    if len(obs) > OB_MAX:
        obs.pop()


def _mitigate_order_blocks(obs, bar_high: float, bar_low: float):
    """High/Low mitigation (indicator default): a bearish OB is mitigated
    when price trades above its top, a bullish OB when price trades below
    its bottom."""
    kept = []
    for ob in obs:
        if ob.bias == BEARISH and bar_high > ob.top:
            continue
        if ob.bias == BULLISH and bar_low < ob.bottom:
            continue
        kept.append(ob)
    obs[:] = kept


def _check_breaks(i, close, p_high, p_low, trend, label,
                  parsed_highs, parsed_lows, times, obs, events):
    """BOS / CHoCH detection for one structure group (indicator's
    displayStructure). Returns the updated trend bias."""
    if i < 1:
        return trend

    level = p_high.current_level
    if level is not None and not p_high.crossed and close[i] > level and close[i - 1] <= level:
        tag = "CHoCH" if trend == BEARISH else "BOS"
        p_high.crossed = True
        trend = BULLISH
        events.append(
            {
                "structure": label,
                "type": tag,
                "direction": "bullish",
                "level": round(float(level), 6),
                "time": _ms_to_iso(times[i]),
                "bar": i,
            }
        )
        _store_order_block(p_high, i, BULLISH, parsed_highs, parsed_lows, times, obs)

    level = p_low.current_level
    if level is not None and not p_low.crossed and close[i] < level and close[i - 1] >= level:
        tag = "CHoCH" if trend == BULLISH else "BOS"
        p_low.crossed = True
        trend = BEARISH
        events.append(
            {
                "structure": label,
                "type": tag,
                "direction": "bearish",
                "level": round(float(level), 6),
                "time": _ms_to_iso(times[i]),
                "bar": i,
            }
        )
        _store_order_block(p_low, i, BEARISH, parsed_highs, parsed_lows, times, obs)

    return trend


def _ob_proximity(price: float, ob_lists) -> float:
    """Signed closeness of active order blocks, in [-1, 1].
    Bullish (demand) OBs below/around price push positive, bearish
    (supply) OBs above/around price push negative."""
    score = 0.0
    for obs in ob_lists:
        for ob in obs:
            if ob.bias == BULLISH:
                if ob.bottom <= price <= ob.top:
                    score += 0.5
                elif ob.top < price:
                    dist = (price - ob.top) / price
                    if dist < NEAR_PCT:
                        score += 1.0 - dist / NEAR_PCT
            else:
                if ob.bottom <= price <= ob.top:
                    score -= 0.5
                elif ob.bottom > price:
                    dist = (ob.bottom - price) / price
                    if dist < NEAR_PCT:
                        score -= 1.0 - dist / NEAR_PCT
    return max(-1.0, min(1.0, score))


def _fvg_bias(fvgs) -> float:
    bull = sum(1 for g in fvgs if g.bias == BULLISH)
    bear = sum(1 for g in fvgs if g.bias == BEARISH)
    return max(-1.0, min(1.0, (bull - bear) / 2.0))


def _last(events, structure):
    for ev in reversed(events):
        if ev["structure"] == structure:
            return ev
    return None


def _pub(event):
    if event is None:
        return None
    return {k: v for k, v in event.items() if k != "bar"}


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def neutral_features(n: int) -> dict:
    """Neutral SMC feature columns (used when the analysis is unavailable)."""
    return {
        "smc_swing_bias": np.zeros(n, dtype=float),
        "smc_internal_bias": np.zeros(n, dtype=float),
        "smc_range_position": np.full(n, 0.5, dtype=float),
        "smc_ob_proximity": np.zeros(n, dtype=float),
        "smc_fvg_bias": np.zeros(n, dtype=float),
    }


def analyze(open_time, open_, high, low, close) -> dict:
    """Run the full SMC state machine over OHLC arrays.

    Returns {"features": {key: per-bar array}, "payload": JSON snapshot}.
    """
    n = int(close.shape[0])
    if n < 10:
        raise ValueError("not enough bars for SMC analysis")
    times = [int(t) for t in open_time]

    # True range (Wilder ATR seeded like ta.atr(200)).
    tr = np.empty(n, dtype=float)
    tr[0] = float(high[0] - low[0])
    for i in range(1, n):
        tr[i] = max(
            float(high[i] - low[i]),
            abs(float(high[i]) - float(close[i - 1])),
            abs(float(low[i]) - float(close[i - 1])),
        )

    swing_leg = _LegTracker(SWING_SIZE)
    internal_leg = _LegTracker(INTERNAL_SIZE)
    equal_leg = _LegTracker(EQUAL_SIZE)

    swing_high, swing_low = _Pivot(), _Pivot()
    internal_high, internal_low = _Pivot(), _Pivot()
    equal_high, equal_low = _Pivot(), _Pivot()

    swing_trend = 0
    internal_trend = 0

    swing_obs: list = []
    internal_obs: list = []
    fvgs: list = []
    events: list = []
    eqh = None
    eql = None

    trailing_top = float(high[0])
    trailing_top_time = times[0]
    trailing_bottom = float(low[0])
    trailing_bottom_time = times[0]

    parsed_highs: list = []
    parsed_lows: list = []

    feat = {key: np.full(n, np.nan, dtype=float) for key in FEATURE_KEYS}

    atr = None
    cum_abs_delta = 0.0

    for i in range(n):
        # 1. volatility measure
        if i == ATR_PERIOD - 1:
            atr = float(tr[:ATR_PERIOD].mean())
        elif i >= ATR_PERIOD and atr is not None:
            atr = (atr * (ATR_PERIOD - 1) + tr[i]) / ATR_PERIOD
        atr_ready = atr is not None

        # 2. volatility-parsed highs/lows (order-block filter)
        volatile = bool(atr_ready and (high[i] - low[i]) >= 2.0 * atr)
        parsed_highs.append(float(low[i]) if volatile else float(high[i]))
        parsed_lows.append(float(high[i]) if volatile else float(low[i]))

        # 3. trailing extremes
        if high[i] >= trailing_top:
            trailing_top = float(high[i])
            trailing_top_time = times[i]
        if low[i] <= trailing_bottom:
            trailing_bottom = float(low[i])
            trailing_bottom_time = times[i]

        # 4. swing pivot confirmations (swing resets the trailing range,
        #    exactly like the indicator's trailingExtremes handling)
        ph, pl = swing_leg.update(i, high, low)
        if ph is not None:
            _confirm_pivot(swing_high, high, ph, times)
            trailing_top = float(high[ph])
            trailing_top_time = times[ph]
        if pl is not None:
            _confirm_pivot(swing_low, low, pl, times)
            trailing_bottom = float(low[pl])
            trailing_bottom_time = times[pl]

        ih, il = internal_leg.update(i, high, low)
        if ih is not None:
            _confirm_pivot(internal_high, high, ih, times)
        if il is not None:
            _confirm_pivot(internal_low, low, il, times)

        eh, el = equal_leg.update(i, high, low)
        if eh is not None:
            if (
                equal_high.current_level is not None
                and atr_ready
                and abs(equal_high.current_level - high[eh]) < EQUAL_THRESHOLD * atr
            ):
                eqh = {"level": round(float(high[eh]), 6), "time": _ms_to_iso(times[eh])}
                events.append(
                    {"structure": "liquidity", "type": "EQH", "direction": "neutral",
                     "level": eqh["level"], "time": eqh["time"], "bar": i}
                )
            _confirm_pivot(equal_high, high, eh, times)
        if el is not None:
            if (
                equal_low.current_level is not None
                and atr_ready
                and abs(equal_low.current_level - low[el]) < EQUAL_THRESHOLD * atr
            ):
                eql = {"level": round(float(low[el]), 6), "time": _ms_to_iso(times[el])}
                events.append(
                    {"structure": "liquidity", "type": "EQL", "direction": "neutral",
                     "level": eql["level"], "time": eql["time"], "bar": i}
                )
            _confirm_pivot(equal_low, low, el, times)

        # 5. structure breaks -> BOS/CHoCH events + order blocks
        internal_trend = _check_breaks(
            i, close, internal_high, internal_low, internal_trend, "internal",
            parsed_highs, parsed_lows, times, internal_obs, events,
        )
        swing_trend = _check_breaks(
            i, close, swing_high, swing_low, swing_trend, "swing",
            parsed_highs, parsed_lows, times, swing_obs, events,
        )

        # 6. order block mitigation
        _mitigate_order_blocks(internal_obs, float(high[i]), float(low[i]))
        _mitigate_order_blocks(swing_obs, float(high[i]), float(low[i]))

        # 7. fair value gaps (same timeframe, auto threshold)
        fvgs = [
            g
            for g in fvgs
            if not (g.bias == BULLISH and low[i] < g.edge)
            and not (g.bias == BEARISH and high[i] > g.edge)
        ]
        if i >= 2:
            last_open = float(open_[i - 1])
            last_close = float(close[i - 1])
            delta = (last_close - last_open) / (last_open * 100.0) if last_open != 0 else 0.0
            cum_abs_delta += abs(delta)
            threshold = (cum_abs_delta / i) * 2.0
            if low[i] > high[i - 2] and last_close > high[i - 2] and delta > threshold:
                fvgs.insert(0, _FVG(BULLISH, float(high[i - 2]), float(low[i]), times[i],
                                    float(high[i - 2])))
            elif high[i] < low[i - 2] and last_close < low[i - 2] and -delta > threshold:
                fvgs.insert(0, _FVG(BEARISH, float(high[i]), float(low[i - 2]), times[i],
                                    float(high[i])))
            if len(fvgs) > FVG_MAX:
                fvgs.pop()

        # 8. causal per-bar features
        rng = trailing_top - trailing_bottom
        pos = (float(close[i]) - trailing_bottom) / rng if rng > 0 else 0.5
        feat["smc_swing_bias"][i] = float(swing_trend)
        feat["smc_internal_bias"][i] = float(internal_trend)
        feat["smc_range_position"][i] = min(1.0, max(0.0, pos))
        feat["smc_ob_proximity"][i] = _ob_proximity(float(close[i]), (swing_obs, internal_obs))
        feat["smc_fvg_bias"][i] = _fvg_bias(fvgs)

    # ---------------- score ----------------
    price = float(close[-1])
    comps = {}
    if swing_trend != 0:
        comps["swing_structure"] = 25 * swing_trend
    if internal_trend != 0:
        comps["internal_structure"] = 12 * internal_trend
    last_swing = _last(events, "swing")
    if last_swing is not None and last_swing["bar"] >= n - 1 - FRESH_EVENT_BARS:
        weight = 8 if last_swing["type"] == "CHoCH" else 5
        comps["fresh_event"] = weight if last_swing["direction"] == "bullish" else -weight
    pos_now = float(feat["smc_range_position"][-1])
    comps["premium_discount"] = int(round((0.5 - pos_now) * 40))
    comps["order_blocks"] = int(round(float(feat["smc_ob_proximity"][-1]) * 8))
    comps["fair_value_gaps"] = int(round(float(feat["smc_fvg_bias"][-1]) * 5))
    total = int(max(-100, min(100, sum(comps.values()))))

    # ---------------- zones ----------------
    top = trailing_top
    bottom = trailing_bottom
    eq_lo = 0.525 * bottom + 0.475 * top
    eq_hi = 0.525 * top + 0.475 * bottom
    premium_lo = 0.95 * top + 0.05 * bottom
    discount_hi = 0.95 * bottom + 0.05 * top
    if price > eq_hi:
        zone_name = "premium"
    elif price < eq_lo:
        zone_name = "discount"
    else:
        zone_name = "equilibrium"

    # ---------------- payload ----------------
    ob_out = []
    for ob in (swing_obs + internal_obs)[:MAX_OB_OUT]:
        if ob.bottom > price:
            position, dist = "above", (ob.bottom - price) / price * 100.0
        elif ob.top < price:
            position, dist = "below", (price - ob.top) / price * 100.0
        else:
            position, dist = "at price", 0.0
        ob_out.append(
            {
                "side": "bullish" if ob.bias == BULLISH else "bearish",
                "top": round(ob.top, 6),
                "bottom": round(ob.bottom, 6),
                "time": _ms_to_iso(ob.time),
                "position": position,
                "distance_pct": round(dist, 2),
            }
        )

    fvg_out = []
    for g in fvgs[:MAX_FVG_OUT]:
        if g.lo > price:
            position, dist = "above", (g.lo - price) / price * 100.0
        elif g.hi < price:
            position, dist = "below", (price - g.hi) / price * 100.0
        else:
            position, dist = "at price", 0.0
        fvg_out.append(
            {
                "side": "bullish" if g.bias == BULLISH else "bearish",
                "top": round(g.hi, 6),
                "bottom": round(g.lo, 6),
                "time": _ms_to_iso(g.time),
                "position": position,
                "distance_pct": round(dist, 2),
            }
        )

    parts = [f"swing {_bias_word(swing_trend)}"]
    if last_swing is not None:
        parts.append(
            f"last swing {last_swing['type']} @ {last_swing['level']:.2f} ({last_swing['time']})"
        )
    parts.append(f"internal {_bias_word(internal_trend)}")
    parts.append(f"price in {zone_name}, {pos_now * 100.0:.0f}% of range")
    parts.append(f"{len(swing_obs) + len(internal_obs)} active OBs, {len(fvgs)} active FVGs")
    summary = "; ".join(parts)

    payload = {
        "available": True,
        "concepts": [
            "market structure BOS/CHoCH (swing 50, internal 5)",
            "order blocks (ATR-filtered, high/low mitigation)",
            "equal highs / lows (3 bars, 0.1 ATR)",
            "fair value gaps (auto threshold)",
            "strong/weak high-low (trailing extremes)",
            "premium / equilibrium / discount zones",
        ],
        "swing": {"bias": _bias_word(swing_trend), "last_event": _pub(last_swing)},
        "internal": {"bias": _bias_word(internal_trend), "last_event": _pub(_last(events, "internal"))},
        "events": [_pub(ev) for ev in events[-MAX_EVENTS_OUT:]],
        "order_blocks": ob_out,
        "fair_value_gaps": fvg_out,
        "counts": {"order_blocks": len(swing_obs) + len(internal_obs), "fair_value_gaps": len(fvgs)},
        "equal": {"eqh": eqh, "eql": eql},
        "high_low": {
            "high": {
                "price": round(top, 6),
                "time": _ms_to_iso(trailing_top_time),
                "label": "Strong High" if swing_trend == BEARISH else "Weak High",
            },
            "low": {
                "price": round(bottom, 6),
                "time": _ms_to_iso(trailing_bottom_time),
                "label": "Strong Low" if swing_trend == BULLISH else "Weak Low",
            },
        },
        "zones": {
            "top": round(top, 6),
            "bottom": round(bottom, 6),
            "position_pct": round(pos_now * 100.0, 1),
            "zone": zone_name,
            "premium": [round(premium_lo, 6), round(top, 6)],
            "equilibrium": [round(eq_lo, 6), round(eq_hi, 6)],
            "discount": [round(bottom, 6), round(discount_hi, 6)],
        },
        "score": {"total": total, "components": comps},
        "summary": summary,
    }
    return {"features": feat, "payload": payload}
