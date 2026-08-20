import os
import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas import ReceiptResponse
from app.services.ocr_service import NotAReceiptError, OcrService   # <-- changed

router = APIRouter(
    prefix="/receipt",
    tags=["Receipt OCR"]
)

ocr_service = OcrService()   # <-- changed

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/scan", response_model=ReceiptResponse)
async def scan_receipt(file: UploadFile = File(...)):

    file_path = None

    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only image files are supported.")

        ext = os.path.splitext(file.filename)[1] or ".jpg"
        file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")

        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)

        data = await ocr_service.extract_receipt(file_path)   # <-- changed

        return ReceiptResponse(success=True, data=data)

    except NotAReceiptError as e:
        # Expected outcome for a bad/unclear photo, not a server failure --
        # a distinct status lets callers tell "retake the photo" apart from
        # "the server broke" instead of getting a 500 either way.
        print("RECEIPT EXTRACTION REJECTED:", e)
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        print("RECEIPT EXTRACTION ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)