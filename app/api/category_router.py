from fastapi import APIRouter, HTTPException

from app.schemas import CategoryPredictionRequest, CategoryPredictionResponse
from app.services.category_service import CategoryService

router = APIRouter(
    prefix="/ai/category-predictions",
    tags=["Category Prediction"]
)

category_service = CategoryService()


@router.post("", response_model=CategoryPredictionResponse)
async def predict_category(payload: CategoryPredictionRequest):
    try:
        result = await category_service.predict_category(
            transaction_type=payload.transactionType,
            title=payload.title,
            merchant_name=payload.merchantName,
            description=payload.description,
            allowed_categories=payload.allowedCategories,  # <-- pass Pydantic objects directly, no .model_dump()
        )

        return CategoryPredictionResponse(**result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print("CATEGORY PREDICTION ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))