"""
Production ASGI entrypoint for the KIITMate FastAPI server.

Uses uvloop (when available) as the asyncio event loop implementation for
lower request latency on CPU-bound deployments; falls back transparently to
the default event loop otherwise.
"""

from __future__ import annotations

import logging
import os

from fastapi_server import app

logger = logging.getLogger("kiitmate.entrypoint")

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))

    try:
        import uvloop  # noqa: F401

        loop = "uvloop"
    except ImportError:
        loop = "asyncio"

    logger.info("Starting KIITMate API on port %d (loop=%s)", port, loop)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        loop=loop,
    )
