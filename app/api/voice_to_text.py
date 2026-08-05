import os
import tempfile
from typing import Literal

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from app.services.whisper_service import whisper_service
from app.services.voice_service import (
    VoiceService,
    NotATransactionError,
    TransactionValidationError,
)

router = APIRouter()

voice_service = VoiceService()


@router.post("/voice-to-json")
async def voice_to_json(
    file: UploadFile = File(...),
    language: Literal["km", "en"] = Form(...),
):
    """
    Transcribe a voice recording and extract transaction data.

    `language` is REQUIRED and must be "km" (Khmer) or "en" (English) —
    the caller must know which language was spoken (e.g. from a toggle/
    button the user selected before recording) and send it explicitly.
    There is no automatic language detection: several detection approaches
    were tried (top-1 language guess, confidence-racing two specialized
    models, a dedicated language-ID model) and all proved unreliable on
    real short/accented voice-memo audio. Requiring the caller to specify
    the language directly trades a small UX requirement for full
    transcription accuracy and lower compute cost (only one model runs
    per request).

    FastAPI will automatically reject requests with any other value for
    `language` with a 422 Unprocessable Entity, since it's typed as
    Literal["km", "en"].
    """
    audio_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as temp:
            temp.write(await file.read())
            audio_path = temp.name

        transcript = whisper_service.transcribe(audio_path, language=language)

        if transcript.get("likely_mismatch"):
            return {
                "success": False,
                "transcript": transcript["text"],
                "error": "language_mismatch",
                "message": (
                    f"This doesn't sound like {language} speech, or the "
                    "audio was unclear. Please check your language "
                    "selection and try again."
                ),
            }

        try:
            transaction = await voice_service.extract_transaction(
                transcript["text"]
            )
        except NotATransactionError as e:
            return {
                "success": False,
                "transcript": transcript["text"],
                "error": "out_of_scope",
                "message": e.user_message,
                "reason_code": e.reason_code,
            }
        except (TransactionValidationError, ValueError) as e:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "model_error",
                    "message": "Sorry, something went wrong understanding that recording.",
                },
            )

        return {
            "success": True,
            "transcript": transcript["text"],
            "transaction": transaction,
        }

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)