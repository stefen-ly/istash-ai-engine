from fastapi import APIRouter, HTTPException

from app.schemas import AssistantQueryRequest, AssistantQueryResponse
from app.services.assistant_service import AssistantService

router = APIRouter(
    prefix="/ai/assistant",
    tags=["AI Financial Assistant"]
)

assistant_service = AssistantService()


@router.post("/query", response_model=AssistantQueryResponse)
async def query_assistant(payload: AssistantQueryRequest):
    try:
        result = await assistant_service.explain_finances(
            question=payload.question,
            summary=payload.financialSummary,
            lang=payload.lang,
        )

        return AssistantQueryResponse(**result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print("ASSISTANT QUERY ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))