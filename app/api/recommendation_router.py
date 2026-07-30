from fastapi import APIRouter, HTTPException

from app.schemas import RecommendationRequest
from app.services.recommendation_service import (
    RecommendationService,
    NoTransactionDataError,
)

router = APIRouter()
recommendation_service = RecommendationService()


@router.post("/recommendation")
async def get_recommendation(payload: RecommendationRequest):
    transactions = [tx.model_dump() for tx in payload.transactions]

    try:
        result = await recommendation_service.get_recommendation(
            transactions, language=payload.language
        )
    except NoTransactionDataError as e:
        # Not enough data — expected outcome, not a server error.
        return {
            "success": False,
            "user_id": payload.user_id,
            "error": e.reason_code,
            "message": e.user_message,
        }
    except ValueError:
        # Model returned malformed JSON / bad output — this IS a real error.
        raise HTTPException(
            status_code=502,
            detail={
                "error": "model_error",
                "message": "Sorry, couldn't generate a recommendation right now.",
            },
        )

    return {"success": True, "user_id": payload.user_id, **result}