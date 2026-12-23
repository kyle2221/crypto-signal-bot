"""Local preview entrypoint (NOT used on Vercel).

Serves the static dashboard from public/ and the FastAPI routes from
api/signals.py on a single port, so the whole app runs behind one origin:

    uvicorn local_server:app --host 0.0.0.0 --port 3000

API routes are registered on the app before the static mount, so /api/*
always wins over the catch-all file server.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "api"))

from fastapi.staticfiles import StaticFiles  # noqa: E402

import market as market_module  # noqa: E402
import scan as scan_module  # noqa: E402
from signals import app  # noqa: E402

# Vercel turns every api/*.py module into its own serverless function;
# locally we replicate that routing by registering the extra endpoints
# on the same app so one process serves everything.
app.add_api_route("/api/market", market_module.market, methods=["GET"])
app.add_api_route("/api/scan", scan_module.scan, methods=["GET"])

PUBLIC_DIR = ROOT / "public"


class HTTPOnlyStatic(StaticFiles):
    """StaticFiles that politely closes WebSocket probes instead of raising.

    The preview gateway opens websocket connections to `/`; the plain mount
    would raise an AssertionError on non-http scopes.
    """

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            return
        await super().__call__(scope, receive, send)


if PUBLIC_DIR.is_dir():
    app.mount("/", HTTPOnlyStatic(directory=str(PUBLIC_DIR), html=True), name="dashboard")
