import secrets
from typing import Annotated

from fastapi import Header, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings


async def verify_internal_api_key(x_api_key: str = Header(...)):
    expected_key = settings.INTERNAL_API_KEY
    if (
        not expected_key
        or not secrets.compare_digest(x_api_key, expected_key)
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


internal_ai_api_key_header = APIKeyHeader(
    name="X-Internal-Api-Key",
    auto_error=False,
)


async def verify_internal_ai_api_key(
    x_internal_api_key: Annotated[
        str | None,
        Security(internal_ai_api_key_header),
    ],
) -> None:
    """Authenticate Spring-to-FastAPI AI requests with a shared secret."""
    expected_key = settings.INTERNAL_AI_API_KEY
    if (
        not expected_key
        or not x_internal_api_key
        or not secrets.compare_digest(x_internal_api_key, expected_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal API key",
        )
