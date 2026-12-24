"""Vercel entrypoint: one FastAPI app serving every backend route.

Vercel's Python runtime builds the whole backend as a single serverless
function from the resolved entrypoint (pyproject.toml:
[tool.vercel] entrypoint = "api.main:app"). This module reuses the
signals app - which owns /api/signals and /api/health - and registers
the market-discovery and scanner routes on it, the same wiring
local_server.py uses for local preview. Static files in public/ are
served by Vercel's CDN automatically.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API_DIR = Path(__file__).resolve().parent

for _p in (str(ROOT), str(API_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # deployed: entrypoint imported as package module `api.main`
    from api import market as market_module
    from api import scan as scan_module
    from api.signals import app
except ImportError:  # local dev: `uvicorn api.main:app --app-dir .`
    import market as market_module
    import scan as scan_module
    from signals import app

# Register the extra endpoints on the shared app so one function
# serves /api/market, /api/signals, /api/scan and /api/health.
app.add_api_route("/api/market", market_module.market, methods=["GET"])
app.add_api_route("/api/scan", scan_module.scan, methods=["GET"])
