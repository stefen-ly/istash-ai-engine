import os
import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas import ReceiptResponse
from app.services.ollama_service import OllamaService

router = APIRouter(
    prefix="/receipt",
    tags=["Receipt OCR"]
)

ollama_service = OllamaService()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/scan", response_model=ReceiptResponse)
async def scan_receipt(file: UploadFile = File(...)):

    file_path = None

    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="Only image files are supported."
            )

        # Save upload to disk with a unique name so concurrent requests don't collide
        ext = os.path.splitext(file.filename)[1] or ".jpg"
        file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")

        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)

        data = await ollama_service.extract_receipt(file_path)

        return ReceiptResponse(
            success=True,
            data=data
        )

    except Exception as e:
        print("RECEIPT EXTRACTION ERROR:", e)

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        # Clean up the saved file after processing (comment out if you want to keep receipts)
        if file_path and os.path.exists(file_path):
            os.remove(file_path)