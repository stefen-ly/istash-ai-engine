import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.schemas.pdf_schema import ReportRequest
from app.services.pdf_service import PdfService


router = APIRouter(
    prefix="/pdf",
    tags=["PDF"],
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

# Project root:
# fast-api-basic-project-ocr/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

GENERATED_DIR = PROJECT_ROOT / "generated_pdfs"

MEDIA_TYPE = "application/pdf"


# ============================================================
# HELPERS
# ============================================================

def _validate_pdf_filename(filename: str) -> Path:
    """
    Safely resolve a generated PDF path.

    Prevents filenames such as:
        ../../some-file
    from escaping generated_pdfs/.
    """

    file_path = (GENERATED_DIR / filename).resolve()
    generated_root = GENERATED_DIR.resolve()

    if generated_root not in file_path.parents:
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF filename",
        )

    if file_path.suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed",
        )

    return file_path


# ============================================================
# PREVIEW PDF
# ============================================================

@router.get(
    "/preview/{filename}",
    summary="Preview generated PDF",
)
async def preview_pdf(filename: str):

    filepath = _validate_pdf_filename(filename)

    if not filepath.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"PDF file not found: {filename}",
        )

    return FileResponse(
        path=str(filepath),
        media_type=MEDIA_TYPE,
        headers={
            "Content-Disposition": (
                f'inline; filename="{filepath.name}"'
            ),
            "Cache-Control": "no-cache",
        },
    )


# ============================================================
# PREVIEW LATEST PDF
# ============================================================

@router.get(
    "/preview-latest",
    summary="Preview latest generated PDF",
)
async def preview_latest_pdf():

    if not GENERATED_DIR.exists():
        raise HTTPException(
            status_code=404,
            detail="No generated PDF directory found",
        )

    pdf_files = [
        file
        for file in GENERATED_DIR.glob("*.pdf")
        if file.is_file()
    ]

    if not pdf_files:
        raise HTTPException(
            status_code=404,
            detail="No generated PDF found",
        )

    latest_file = max(
        pdf_files,
        key=lambda file: file.stat().st_mtime,
    )

    return FileResponse(
        path=str(latest_file),
        media_type=MEDIA_TYPE,
        headers={
            "Content-Disposition": (
                f'inline; filename="{latest_file.name}"'
            ),
            "Cache-Control": "no-cache",
        },
    )


# ============================================================
# GENERATE PDF
# ============================================================

@router.post(
    "/generate",
    summary="Generate iStash financial PDF",
)
async def generate_pdf(
    report: ReportRequest,
):

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if not report.user_name:
        raise HTTPException(
            status_code=422,
            detail="user_name is required",
        )

    if not report.report_title:
        raise HTTPException(
            status_code=422,
            detail="report_title is required",
        )

    # --------------------------------------------------------
    # Ensure output directory exists
    # --------------------------------------------------------

    GENERATED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Generate unique PDF filename
    # --------------------------------------------------------

    filename = f"{uuid.uuid4().hex}.pdf"

    filepath = GENERATED_DIR / filename

    # --------------------------------------------------------
    # Generate PDF
    # --------------------------------------------------------

    try:

        await PdfService.generate_report(
            report,
            str(filepath),
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=f"Invalid report data: {exc}",
        ) from exc

    except RuntimeError as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        # Keep traceback in server logs.
        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"PDF generation failed: {exc}",
        ) from exc

    # --------------------------------------------------------
    # Verify generated file
    # --------------------------------------------------------

    if not filepath.is_file():

        raise HTTPException(
            status_code=500,
            detail="PDF file was not created",
        )

    # --------------------------------------------------------
    # Return PDF
    # --------------------------------------------------------

    return FileResponse(
        path=str(filepath),
        media_type=MEDIA_TYPE,
        filename="istash-report.pdf",
        headers={
            "Content-Disposition": (
                'inline; filename="istash-report.pdf"'
            ),
            "Cache-Control": "no-cache",
        },
    )