import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv

# Load environment variables BEFORE importing services
# that may read them during initialization.
load_dotenv(override=True)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.pdf import router as pdf_router
from app.api.receipt import router as receipt_router
from app.api.voice_to_text import router as voice_router
from app.api.assistant_router import router as assistant_router
from app.api.category_router import router as category_router
from app.api import recommendation_router

from app.core.config import settings
from app.db import engine
from app import models


logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):

    # --------------------------------------------------------
    # STARTUP
    # --------------------------------------------------------

    logger.info(
        "Starting up %s v%s",
        app.title,
        app.version,
    )

    # Local/dev database initialization.
    # Production should use Alembic migrations.
    if settings.ENV != "production":

        async with engine.begin() as conn:

            await conn.run_sync(
                models.Base.metadata.create_all
            )

    yield

    # --------------------------------------------------------
    # SHUTDOWN
    # --------------------------------------------------------

    logger.info(
        "Shutting down, disposing DB engine"
    )

    await engine.dispose()


def create_app() -> FastAPI:

    app = FastAPI(
        title="Receipt OCR API",
        version="1.0.0",
        lifespan=lifespan,
    )

    # --------------------------------------------------------
    # CORS
    # --------------------------------------------------------

    # Browsers reject a wildcard origin combined with credentialed requests,
    # so only allow credentials when CORS_ORIGINS names specific origins.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=settings.CORS_ORIGINS != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --------------------------------------------------------
    # GLOBAL EXCEPTION HANDLER
    # --------------------------------------------------------

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ):

        logger.exception(
            "Unhandled error on %s %s",
            request.method,
            request.url.path,
        )

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error"
            },
        )

    # --------------------------------------------------------
    # API PREFIX
    # --------------------------------------------------------

    api_prefix = "/api/v1"

    # --------------------------------------------------------
    # ROUTERS
    # --------------------------------------------------------

    app.include_router(
        receipt_router,
        prefix=api_prefix,
    )

    app.include_router(
        voice_router,
        prefix=api_prefix,
    )

    app.include_router(
        category_router,
        prefix=api_prefix,
    )

    app.include_router(
        assistant_router,
    )

    app.include_router(
        recommendation_router.router,
        prefix=api_prefix,
    )

    app.include_router(
        pdf_router,
        prefix=api_prefix,
    )

    return app


app = create_app()
