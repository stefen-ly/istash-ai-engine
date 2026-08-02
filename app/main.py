# app/main.py
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv(override=True)  # must run before any app/service imports that read env vars

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.db import engine
from app import models

from app.api.receipt import router as receipt_router
from app.api.voice_to_text import router as voice_router
from app.api.assistant_router import router as assistant_router
from app.api.category_router import router as category_router
from app.api import recommendation_router

logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup ---
    logger.info("Starting up %s v%s", app.title, app.version)

    # NOTE: create_all is fine for local/dev. In staging/prod, use Alembic
    # migrations instead so schema changes are versioned and reviewable.
    if settings.ENV != "production":
        async with engine.begin() as conn:
            await conn.run_sync(models.Base.metadata.create_all)

    yield

    # --- shutdown ---
    logger.info("Shutting down, disposing DB engine")
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Receipt OCR API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    @app.get("/health", tags=["health"])
    async def health_check():
        return {"status": "ok"}

    api_prefix = "/api/v1"
    app.include_router(receipt_router, prefix=api_prefix, tags=["receipts"])
    app.include_router(voice_router, prefix=api_prefix, tags=["voice"])
    app.include_router(category_router, prefix=api_prefix, tags=["categories"])
    app.include_router(assistant_router, prefix=api_prefix, tags=["assistant"])
    app.include_router(recommendation_router.router, prefix=api_prefix, tags=["recommendations"])

    return app


app = create_app()