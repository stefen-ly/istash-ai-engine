import os
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException
from sqlalchemy import text

from app.services.whisper_service import whisper_service
from app.services.voice_service import (
    VoiceService,
    NotATransactionError,
    TransactionValidationError,
)

router = APIRouter()

voice_service = VoiceService()


@router.post("/voice-to-json")
async def voice_to_json(file: UploadFile = File(...)):
    result = await voice_service.extract_transaction(text)
    print("ROUTER RECEIVED:", result)  # <-- temp debug
    audio_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as temp:
            temp.write(await file.read())
            audio_path = temp.name

        transcript = whisper_service.transcribe(audio_path)

        try:
            transaction = await voice_service.extract_transaction(
                transcript["text"]
            )
        except NotATransactionError as e:
            # Out of scope: not an expense/income transaction.
            # Return 200 with success:False so the client can show the
            # message inline (e.g. re-prompt the user to speak again)
            # instead of treating it as a hard error.
            return {
                "success": False,
                "transcript": transcript["text"],
                "error": "out_of_scope",
                "message": e.user_message,
                "reason_code": e.reason_code,
            }
        except (TransactionValidationError, ValueError) as e:
            # Model returned malformed/unusable JSON — this IS a real error.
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