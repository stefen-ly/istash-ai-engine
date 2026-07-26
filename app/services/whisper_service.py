from faster_whisper import WhisperModel


class WhisperService:

    def __init__(
        self,
        model_size: str = "whisper-small-khmer-v2-ct2",
        device: str = "cpu",
        compute_type: str = "int8"
    ):
        """
        model_size: path to a local CTranslate2-converted model, OR a stock
        Whisper size string ("tiny", "base", "small", "medium", "large-v3").

        Default is the Khmer-finetuned model (seanghay/whisper-small-khmer-v2,
        converted locally), which should meaningfully outperform stock Whisper
        on Khmer audio. Pass a stock size string instead if you want to compare
        against generic Whisper, e.g. WhisperService(model_size="medium").

        compute_type options on CPU:
            "int8"         -> fastest, least accurate
            "int8_float16" -> middle ground
            "float32"      -> slowest, most accurate

        Note: faster_whisper only accelerates on CUDA GPUs. On Apple
        Silicon there is no Metal backend, so device="cpu" is correct
        here regardless of your machine's GPU.
        """
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type
        )

    def transcribe(self, audio_path: str, language: str | None = "km") -> dict:
        """
        language: ISO 639-1 code, e.g. "km" for Khmer, "en" for English.
        Pass None to let Whisper auto-detect (less reliable on short/
        accented clips, and Khmer can get misdetected as a visually or
        phonetically related language). Hardcode it if you know the
        input language in advance.
        """
        segments, info = self.model.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500  # avoid cutting words on brief pauses
            }
        )

        # segment.text already carries its own leading space from Whisper,
        # but joining with "" is fragile if a segment ever doesn't -> words
        # can get jammed together. Join with a space and strip each segment
        # individually to be safe either way.
        text = " ".join(segment.text.strip() for segment in segments).strip()

        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability
        }


whisper_service = WhisperService()