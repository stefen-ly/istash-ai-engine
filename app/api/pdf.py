from fastapi import APIRouter

from fastapi.responses import FileResponse

import uuid
import os


from app.schemas.pdf_schema import PdfReportRequest

from app.services.pdf_service import PdfService



router = APIRouter(
    prefix="/pdf",
    tags=["PDF"]
)


pdf_service = PdfService()



@router.post("/generate")
async def generate_pdf(
    request: PdfReportRequest
):


    os.makedirs(
        "generated_pdfs",
        exist_ok=True
    )


    filename = (
        f"generated_pdfs/{uuid.uuid4()}.pdf"
    )


    pdf_service.generate(
        request,
        filename
    )


    return FileResponse(
        filename,
        media_type="application/pdf",
        filename="istash-report.pdf"
    )