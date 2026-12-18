"""FastAPI application factory and uvicorn entrypoint."""

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn

# Third-party
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Local
from esdc.configs import Config
from esdc.phoenix import setup_phoenix_tracing
from esdc.server.limits import GenerationMiddleware, ServeLimits
from esdc.server.logging_config import queued_logging, setup_server_logging
from esdc.server.routes import router

# Logger
logger = logging.getLogger("esdc.server")


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own loop-bound resources in the worker that serves requests."""
    from esdc.server.runtime import ServerRuntime

    runtime = ServerRuntime()
    app.state.runtime = runtime
    loop = asyncio.get_running_loop()

    def sample_lag(expected: float) -> None:
        nonlocal sample
        now = loop.time()
        app.state.event_loop_lag_ms = max(0.0, (now - expected) * 1000)
        if app.state.event_loop_lag_ms >= 100:
            logger.warning("event_loop_lag_ms=%.2f", app.state.event_loop_lag_ms)
        sample = loop.call_later(1, sample_lag, now + 1)

    sample = loop.call_later(1, sample_lag, loop.time() + 1)
    try:
        if os.getenv("ESDC_SERVE_WARM_PROVIDERS", "").lower() in {"1", "true", "yes"}:
            from esdc.server.execution import warmup_providers

            started = time.monotonic()
            await warmup_providers(runtime, app.state.limits.max_output_tokens)
            logger.info("provider_warmup_ms=%.2f", 1000 * (time.monotonic() - started))
        if os.getenv("ESDC_SERVE_WARM_EMBEDDINGS", "").lower() in {"1", "true", "yes"}:
            from esdc.embedders import warmup_embeddings

            started = time.monotonic()
            await asyncio.to_thread(warmup_embeddings)
            logger.info("embedding_warmup_ms=%.2f", 1000 * (time.monotonic() - started))
        yield
    finally:
        sample.cancel()
        app.state.runtime = None
        await runtime.aclose()


def create_app(*, limits: ServeLimits | None = None) -> FastAPI:
    """Create FastAPI application with CORS middleware.

    Returns:
        Configured FastAPI application
    """
    app = FastAPI(
        title="ESDC API",
        description="OpenAI-compatible API for ESDC agent",
        version="0.4.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_lifespan,
    )
    app.state.runtime = None
    app.state.event_loop_lag_ms = 0.0
    app.state.limits = limits or ServeLimits.from_env()
    app.add_middleware(GenerationMiddleware, limits=app.state.limits)

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    # Include routes with /v1 prefix
    app.include_router(router, prefix="/v1")

    @app.exception_handler(Exception)
    async def generic_exception_handler(request, exc):
        """Keep raw provider exceptions out of public responses."""
        logger.exception("Unhandled exception: %s", type(exc).__name__)

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": "Internal server error",
                    "type": type(exc).__name__,
                    "detail": "Check server logs for full traceback",
                }
            },
        )

    return app


def run_server(
    host: str = "0.0.0.0", port: int = 3334, log_level: str | None = None
) -> None:
    """Run the web server.

    Args:
        host: Server host address
        port: Server port
        log_level: Optional override for Uvicorn and application logs
    """
    # Initialize configuration
    if not Config.get_config_file().exists():
        Config.init_config()
    configured = setup_server_logging(level=log_level)
    setup_phoenix_tracing()
    app = create_app()
    uvicorn_level: str | int = logging.getLevelName(configured.level).lower()
    if configured.level > logging.CRITICAL:
        uvicorn_level = configured.level
    elif log_level and log_level.lower() == "trace":
        uvicorn_level = "trace"
    with queued_logging(configured):
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level=uvicorn_level,
        )
