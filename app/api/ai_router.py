import os
import tempfile

from fastapi import APIRouter, UploadFile, File

from app.services.whisper_service import whisper_service
from app.services.ollama_service import OllamaService

router = APIRouter()

ollama = OllamaService()


@router.post("/voice-to-json")
async def voice_to_json(file: UploadFile = File(...)):

    audio_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as temp:
            temp.write(await file.read())
            audio_path = temp.name

        transcript = whisper_service.transcribe(audio_path)

        transaction = await ollama.extract_transaction(
            transcript["text"]
        )

        return {
            "success": True,
            "transcript": transcript["text"],
            "transaction": transaction
        }

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)