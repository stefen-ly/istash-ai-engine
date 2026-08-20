import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import verify_internal_ai_api_key
from app.schemas.assistant import AiGenerationRequest, AiGenerationResponse
from app.services.assistant_service import (
    AiConfigurationError,
    AiGenerationError,
    AiInvalidResponseError,
    AiModelTimeoutError,
    AiModelUnavailableError,
    AssistantService,
)


logger = logging.getLogger("app.ai")
router = APIRouter(prefix="/internal/v1/ai", tags=["Internal AI"])
assistant_service = AssistantService()


def get_assistant_service() -> AssistantService:
    return assistant_service


@router.post("/generate", response_model=AiGenerationResponse)
async def generate_ai(
    request: AiGenerationRequest,
    service: Annotated[AssistantService, Depends(get_assistant_service)],
    _: Annotated[None, Depends(verify_internal_ai_api_key)],
) -> AiGenerationResponse:
    try:
        return await service.generate(request)
    except AiConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AiModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI model is unavailable",
        ) from exc
    except AiModelTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="AI model request timed out",
        ) from exc
    except AiInvalidResponseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI model returned an invalid response",
        ) from exc
    except AiGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI generation failed",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected AI generation failure")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal AI generation error",
        ) from exc
