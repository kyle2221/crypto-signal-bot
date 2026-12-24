"""Crypto Signal Bot - scheduled watchlist scanner.

Route: GET /api/scan?symbols=BTCUSDC,ETHUSDC&interval=1h

Vercel Cron hits this endpoint on a schedule (see vercel.json). For each
symbol it regenerates the full signal (indicators + Smart Money Concepts +
freshly trained neural network) and, when notification environment
variables are configured, pushes a plain-text summary to Discord and/or
Telegram.
"""

import os

from fastapi import FastAPI, HTTPException, Query
import requests as http

try:
    import engine
except ImportError:  # local dev: `uvicorn scan:app --app-dir api`
    from api import engine

app = FastAPI(title="Hypersignal - scheduled scanner")

DEFAULT_WATCHLIST = ("BTC", "ETH", "SOL", "HYPE", "DOGE")
MAX_SYMBOLS = 10


@app.get("/api/scan")
def scan(
    symbols: str = Query(default="", description="Comma-separated pairs; defaults to the watchlist"),
    interval: str = Query(default="1h", description="1m | 5m | 15m | 30m | 1h | 2h | 4h | 8h | 12h | 1d | 1w"),
):
    interval = interval.strip()
    if interval not in engine.SUPPORTED_INTERVALS:
        raise HTTPException(
            status_code=400,
            detail=f"interval must be one of {', '.join(engine.SUPPORTED_INTERVALS)}",
        )

    requested = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    watchlist = (requested or list(DEFAULT_WATCHLIST))[:MAX_SYMBOLS]

    results = []
    failures = []
    for sym in watchlist:
        try:
            payload = engine.generate_signal(sym, interval)
            results.append(
                {
                    "symbol": payload["symbol"],
                    "price": payload["price"],
                    "change_pct_24h": payload["stats_24h"]["change_pct"],
                    "rsi": payload["indicators"]["rsi"],
                    "technical": payload["technical"],
                    "ml": payload["ml"],
                    "smc": payload.get("smc"),
                    "signal": payload["signal"],
                }
            )
        except Exception as exc:
            failures.append({"symbol": sym, "error": str(exc)[:200]})

    summary = _format_summary(results, interval)
    notifications = _notify(summary)

    return {
        "generated_at": engine.utc_now_iso(),
        "interval": interval,
        "watchlist": watchlist,
        "results": results,
        "failures": failures,
        "notifications": notifications,
        "summary": summary,
    }


def _format_summary(results, interval: str) -> str:
    if not results:
        return "Crypto Signal Bot scan: no symbols could be evaluated."
    lines = [f"Crypto Signal Bot scan - {interval} candles:"]
    for r in results:
        ml = r["ml"]
        prob = f"p(up)={ml['prob_up']:.2f}" if ml.get("available") else "ML unavailable"
        smc = r.get("smc") or {}
        smc_txt = ""
        if smc.get("available"):
            smc_txt = (
                f" | SMC {smc['score']['total']:+d} "
                f"({smc.get('zones', {}).get('zone', '-')}, "
                f"swing {smc.get('swing', {}).get('bias', '-')})"
            )
        lines.append(
            f"- {r['symbol']}: {r['signal']['action']} "
            f"(score {r['signal']['score']:+.2f}, strength {r['signal']['strength']}/100) | "
            f"RSI {r['rsi']:.1f} ({r['technical']['rsi_state']}) | {prob}{smc_txt}"
        )
    lines.append("Educational example only - not financial advice.")
    return "\n".join(lines)


def _notify(text: str) -> dict:
    """Push the summary to optional Discord / Telegram webhooks. Never raises."""
    delivered = []
    errors = []

    discord_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if discord_url:
        try:
            resp = http.post(discord_url, json={"content": text}, timeout=10)
            delivered.append("discord" if resp.status_code in (200, 204) else f"discord HTTP {resp.status_code}")
        except Exception as exc:
            errors.append(f"discord: {exc}")

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if token and chat_id:
        try:
            resp = http.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=10,
            )
            delivered.append("telegram" if resp.status_code == 200 else f"telegram HTTP {resp.status_code}")
        except Exception as exc:
            errors.append(f"telegram: {exc}")

    return {"delivered": delivered, "errors": errors}
