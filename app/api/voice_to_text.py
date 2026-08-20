import os
import tempfile
import traceback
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

    `language` must be "km" or "en" — invalid values are automatically
    rejected by FastAPI with 422 before this function even runs, since the
    parameter is typed as Literal["km", "en"].

    FULL ERROR MATRIX (every expected failure point and its response):

      400 empty_file        — uploaded file has 0 bytes
      400 invalid_audio     — file isn't readable/valid audio data
      200 success:false,
          error:no_speech       — valid audio, but no speech detected (silence)
      200 success:false,
          error:language_mismatch — speech detected, but doesn't match
                                     selected language (or was too unclear)
      200 success:false,
          error:out_of_scope    — clear speech, but not a valid transaction
                                    (see reason_code for why)
      502 model_error        — LLM extraction failed (bad/malformed output,
                                 or the LLM service itself is unreachable)
      500 internal_error     — anything unexpected/unhandled (bug, disk
                                 issue, etc.) — logged server-side, generic
                                 message returned to the caller
    """
    audio_path = None

    try:
        content = await file.read()

        if len(content) == 0:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "empty_file",
                    "message": "The uploaded file is empty. Please record again.",
                },
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as temp:
            temp.write(content)
            audio_path = temp.name

        try:
            transcript = await whisper_service.transcribe(audio_path, language=language)
        except HTTPException:
            raise
        except Exception as e:
            # Covers faster_whisper failing to even read/decode the file
            # (corrupted upload, wrong format, truncated audio, etc.) —
            # distinct from a genuine server bug, so it's a 400 (bad input)
            # rather than a 500.
            print(f"[voice_to_text] Audio decode failed: {e}")
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "invalid_audio",
                    "message": "Could not read this file as audio. Please "
                                "check the recording and try again.",
                },
            )

        if transcript.get("no_speech_detected"):
            return {
                "success": False,
                "transcript": "",
                "error": "no_speech",
                "message": "I didn't hear anything in that recording. "
                            "Please try again.",
            }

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
                "mismatch_reason": transcript.get("mismatch_reason"),
                "_debug_lid": transcript.get("_debug_lid"),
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
            print(f"[voice_to_text] Extraction failed: {e}")
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "model_error",
                    "message": "Sorry, something went wrong understanding "
                                "that recording. Please try again.",
                },
            )

        return {
            "success": True,
            "transcript": transcript["text"],
            "transaction": transaction,
        }

    except HTTPException:
        # Already a deliberate, well-formed error response — re-raise as-is.
        raise
    except Exception as e:
        # Genuinely unexpected failure (disk full, unrelated bug, etc.).
        # Log the full traceback server-side, but never leak internals to
        # the caller.
        print(f"[voice_to_text] UNEXPECTED ERROR: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail={
                "error": "internal_error",
                "message": "Something went wrong on our end. Please try "
                            "again in a moment.",
            },
        )

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)