# Hypersignal

Live crypto trading signals that blend classic technical analysis (RSI, Bollinger Bands), **Smart Money Concepts** (market structure, order blocks, fair value gaps, premium/discount zones) and a small neural network (scikit-learn MLP), computed on **real market data** from the **Hyperliquid public API** (the entire Hyperliquid perp universe, ~180 live markets) with automatic **Binance Spot** fallback for anything Hyperliquid does not list. Ships with a Hyperliquid-style trading terminal (dark UI with a searchable market sidebar covering every Hyperliquid market, green/red candlestick charts), a JSON API, and a scheduled scanner - zero-config deployable to Vercel.

Inspired by:

- [CryptoSignal/Crypto-Signal](https://github.com/CryptoSignal/Crypto-Signal) - technical-analysis signal framework
- [asavinov/intelligent-trading-bot](https://github.com/asavinov/intelligent-trading-bot) - ML-driven signal generation
- [Smart Money Concepts [LuxAlgo]](https://www.tradingview.com/scripts/smartmoneyconcepts/) - the SMC Pine indicator whose concepts are ported server-side to `api/smc.py` (concepts only, no code copied; not affiliated with LuxAlgo)

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2Fkyle2221%2Fcrypto-signal-bot)

## Features

- **Real market data (Hyperliquid first)** - `POST https://api.hyperliquid.xyz/info` gives real-time mark prices, 24h stats, funding, open interest (`metaAndAssetCtxs`) and real OHLCV history (`candleSnapshot`, up to 5000 candles/call) for **every live Hyperliquid perp** - no API key, nothing mocked. Symbols outside Hyperliquid fall back to real Binance Spot data (`/api/v3/klines` + `/api/v3/ticker/24hr`) with automatic failover across four Binance hosts. Every API response carries a `source` block (`hyperliquid_perp` / `binance_spot`) so you can always see where the numbers came from.
- **Technical indicators** - Wilder-smoothed RSI(14), Bollinger Bands (SMA20 +/- 2 std), percent B, bandwidth.
- **Smart Money Concepts** (`api/smc.py`) - causal Python port of the LuxAlgo indicator's detection logic: swing (50) + internal (5) structure with BOS/CHoCH, ATR-filtered order blocks with high/low mitigation, equal highs/lows, fair value gaps with auto threshold, trailing strong/weak high-low, and premium/equilibrium/discount zones.
- **Neural network** - `StandardScaler -> MLPClassifier(32-16)` (scikit-learn) trained **on the fly** from the latest 1000 candles; 13 features (8 technical + 5 SMC); chronological 80/20 split with holdout accuracy reported.
- **Composite signal** - ensemble of ML probability (50%), rule-based technical score (30%) and SMC score (20%) mapped to BUY / SELL / HOLD with a 0-100 strength meter.
- **Dashboard** - dependency-free vanilla JS/CSS terminal UI styled after Hyperliquid: left market sidebar covering the whole Hyperliquid universe with instant search (`/` shortcut, arrow-key navigation) and filter chips (All / Gainers / Losers / Volatile); pair header stat strip including live funding rate and data-source badge; green/red candlestick chart with volume histogram, Bollinger bands, premium/discount zone shading, in-chart OHLC legend, crosshair tooltip (O/H/L/C + per-candle change % + volume) and midnight-aligned axis; RSI subchart; order-form-style signal panel with strength slider and Signal/Model/Structure tabs; Hyperliquid-style bottom tabs (signal components with score bars, structure events, order blocks, FV gaps, session log); floating announcements card. All percentages render green (up) / red (down). Canvas rendering, zero external CDNs.
- **JSON API** - FastAPI endpoints with a 5-minute in-memory cache for warm serverless invocations.
- **Scheduled scanner** - Vercel Cron hits `/api/scan` daily; optional Discord / Telegram push via environment variables.
- **No keys required** - read-only public market data; the bot never places orders.

## Architecture

```
Hyperliquid info API                Binance Spot REST (fallback)
      |                                     |
      +--------------> api/engine.py <------+
                        |
                        +--> indicators (RSI, Bollinger)
                        |                \
                        |                 +--> 13-feature matrix --> MLPClassifier --> p(up)
                        |                 +--> rule score (RSI + %B states)
                        |                 +--> api/smc.py --> structure / OB / FVG / zones --> SMC score
                        |                         |
                        |                         v
                        |             ensemble: 0.5*ml + 0.3*ta + 0.2*smc --> BUY / SELL / HOLD + strength
                        |
                        +--> api/signals.py  --> GET /api/signals (JSON) --> public/index.html dashboard
                        +--> api/market.py   --> GET /api/market (whole Hyperliquid universe)
                        +--> api/scan.py     --> GET /api/scan    (Vercel Cron) --> optional Discord/Telegram
```

## How the signal is made

1. **Data** - last 1000 candles for the selected symbol/interval, fetched live from Hyperliquid (Binance fallback).
2. **Features (13)** - `rsi`, `percent_b`, `bandwidth`, `return_1/3/5`, `volume_ratio` (volume / 20-candle MA), `high_low_range`, plus 5 SMC features: `smc_swing_bias`, `smc_internal_bias`, `smc_range_position`, `smc_ob_proximity`, `smc_fvg_bias`.
3. **Label** - `1` if the close is higher 3 candles later, else `0`.
4. **Model** - `MLPClassifier(hidden_layer_sizes=(32,16), alpha=1e-3, max_iter=300)` behind a `StandardScaler`, trained on the first 80% of rows, validated on the most recent 20% (chronological split - no lookahead).
5. **Technical score** - RSI: `<=30 +1`, `<=45 +0.5`, `>=55 -0.5`, `>=70 -1`; percent B: `<=0 +1`, `<=0.2 +0.5`, `>=0.8 -0.5`, `>=1 -1` (range -2..+2, normalized to -1..+1).
6. **SMC score** (-100..+100) - swing structure bias +/-25, internal bias +/-12, fresh swing CHoCH +/-8 (BOS +/-5 within 10 bars), range position vs premium/discount +/-40, order-block proximity +/-8, FVG bias +/-5.
7. **Composite** - `0.5 * (2*(p_up - 0.5)) + 0.3 * (ta/2) + 0.2 * (smc/100)`; `>= +0.15 BUY`, `<= -0.15 SELL`, otherwise `HOLD`. Strength = |composite| * 100. Fallbacks: no ML -> 65% technical / 35% SMC; no SMC -> 60% ML / 40% technical.

If there is not enough history to train (fewer than 300 feature rows), the model is skipped and the composite falls back to the technical + SMC blend (`ml.available = false`). If SMC analysis fails, it falls back to the original ML + technical blend (`smc.available = false`).

## API

| Endpoint | Description |
| --- | --- |
| `GET /api/signals?symbol=BTC&interval=1h[&refresh=true]` | Full signal payload: price, 24h stats, funding, RSI, Bollinger, ML block, SMC block, composite signal, OHLCV chart series, data `source` |
| `GET /api/market` | Every live Hyperliquid perp market (~180) with real mark price, 24h change/volume, funding and open interest, sorted by 24h volume |
| `GET /api/scan?symbols=BTC,ETH,HYPE&interval=1h` | Watchlist scan used by cron; optional webhook notifications |
| `GET /api/health` | Liveness probe |

```bash
curl "https://<your-deployment>/api/signals?symbol=BTC&interval=1h"
```

Response (trimmed):

```json
{
  "symbol": "BTC",
  "interval": "1h",
  "source": {"market": "hyperliquid_perp", "label": "Hyperliquid perp"},
  "price": 67321.4,
  "indicators": {"rsi": 56.31, "bollinger": {"upper": 67904.2, "middle": 66890.1, "lower": 65875.9, "percent_b": 0.63, "bandwidth": 0.0303}},
  "technical": {"score": -0.5, "rsi_state": "strong", "bb_state": "mid band"},
  "ml": {"available": true, "prob_up": 0.5123, "test_accuracy": 0.5412, "train_samples": 747, "test_samples": 187},
  "smc": {
    "available": true,
    "swing": {"bias": "bullish", "last_event": {"structure": "swing", "type": "BOS", "direction": "bullish", "level": 66120.5, "time": "2026-12-23 06:00"}},
    "internal": {"bias": "bearish", "last_event": {"structure": "internal", "type": "CHoCH", "direction": "bearish", "level": 67210.0, "time": "2026-12-23 09:00"}},
    "order_blocks": [{"side": "bullish", "top": 66540.1, "bottom": 66210.8, "position": "below", "distance_pct": 1.16}],
    "fair_value_gaps": [{"side": "bullish", "bottom": 66380.0, "top": 66710.4, "position": "at price"}],
    "equal": {"eqh": {"level": 68150.2, "time": "2026-12-22 18:00"}, "eql": null},
    "high_low": {"high": {"price": 68210.9, "label": "Weak High"}, "low": {"price": 64805.3, "label": "Strong Low"}},
    "zones": {"position_pct": 55.2, "zone": "equilibrium"},
    "score": {"total": 21, "components": {"swing_structure": 25, "internal_structure": -12, "premium_discount": -2, "order_blocks": 8, "fair_value_gaps": 2}},
    "summary": "swing bullish; last swing BOS @ 66120.50 (2026-12-23 06:00); internal bearish; price in equilibrium, 55% of range; 7 active OBs, 2 active FVGs"
  },
  "signal": {"action": "HOLD", "score": -0.04, "strength": 4},
  "series": {"time": ["2026-12-23 09:00", "..."], "open": ["..."], "high": ["..."], "low": ["..."], "close": ["..."], "bb_upper": ["..."], "bb_lower": ["..."], "rsi": ["..."]}
}
```

`symbol` accepts any Hyperliquid perp name (`BTC`, `ETH`, `HYPE`, `kPEPE`, ... - see `/api/market` for the full live list); symbols outside Hyperliquid automatically fall back to Binance spot. `interval` accepts `5m | 15m | 1h | 4h | 1d`. Newly listed Hyperliquid markets appear automatically.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn local_server:app --host 0.0.0.0 --port 3000
# Dashboard + API on one port: http://localhost:3000
# API only:                    http://localhost:3000/api/signals?symbol=ETH&interval=1h
```

`local_server.py` mounts the `public/` dashboard and the API routes behind a single origin (API routes take priority over static files). On Vercel this wiring is automatic.

## Deploy to Vercel

### One click

Press the **Deploy with Vercel** button above; Vercel clones the repo and deploys with zero configuration.

### From your own GitHub repo

1. Push this project to GitHub.
2. Vercel Dashboard -> **Add New... -> Project** -> import the repo.
3. No build settings needed: `api/*.py` become Python serverless functions, `public/` is served as the static site, and `vercel.json` sets `maxDuration = 60` and the daily cron.
4. (Optional) add environment variables: `DISCORD_WEBHOOK_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.

### CLI alternative

```bash
npm i -g vercel
vercel            # preview deployment
vercel --prod     # production deployment
```

## Cron + notifications

`vercel.json` schedules `GET /api/scan` once per day at 08:00 UTC (the Hobby plan allows daily crons only; on Pro you can tighten the schedule, e.g. `0 */2 * * *`). When notification env vars are set, each scan pushes a summary like:

```
Crypto Signal Bot scan - 1h candles:
- BTC: HOLD (score -0.04, strength 4/100) | RSI 56.3 (strong) | p(up)=0.51 | SMC +12 (equilibrium, swing bullish)
- ETH: BUY (score +0.27, strength 27/100) | RSI 34.1 (weak) | p(up)=0.64 | SMC -8 (premium, swing bearish)
Educational example only - not financial advice.
```

## Project layout

```
api/engine.py        core engine: Hyperliquid candles (Binance fallback), indicators, features, MLP, signal synthesis
api/hyperliquid.py   Hyperliquid public API client: full universe, 24h stats, candle snapshots
api/smc.py           Smart Money Concepts port: structure, order blocks, FVGs, zones, score
api/market.py        FastAPI app: /api/market (whole Hyperliquid universe, 60s cache)
api/signals.py       FastAPI app: /api/signals, /api/health (5-min cache)
api/scan.py        FastAPI app: /api/scan cron endpoint + Discord/Telegram push
public/index.html  dashboard (vanilla JS + canvas charts, no CDNs)
vercel.json        function duration + daily cron
requirements.txt   fastapi, uvicorn, requests, numpy, scikit-learn
.env.example       optional notification variables
```

## Limitations and disclaimer

- Read-only: public market-data endpoints only (Hyperliquid info API + Binance spot); no API keys, no order execution, no position sizing, no stop-losses.
- The MLP is intentionally small and retrained per request; holdout accuracy typically hovers near 50-60% - treat outputs as research artifacts, not trading advice.
- `api/smc.py` is a simplified single-timeframe port of the LuxAlgo indicator (no plotting, no multi-timeframe requests); the SMC score weights are heuristics, not optimized parameters.
- Crypto markets are highly volatile. Nothing here is financial advice; do not trade with money you cannot afford to lose.

## License

MIT
