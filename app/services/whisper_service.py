from faster_whisper import WhisperModel


class WhisperService:

    def __init__(
        self,
        model_size: str = "PhanithLIM/whisper-small-khmer-ct2",
        device: str = "cpu",
        compute_type: str = "int8_float32"
    ):
        """
        model_size: path to a local CTranslate2-converted model, OR a stock
        Whisper size string ("tiny", "base", "small", "medium", "large-v3").

        Default is the Khmer-finetuned model (seanghay/whisper-small-khmer-v2,
        converted locally), which should meaningfully outperform stock Whisper
        on Khmer audio. Pass a stock size string instead if you want to compare
        against generic Whisper, e.g. WhisperService(model_size="medium").

        No medium/large Khmer-finetuned checkpoint is publicly available as of
        writing — only small/tiny finetunes exist (seanghay, PhanithLIM). So
        "upgrading" here means better inference config, not a bigger model.
        Worth A/B testing against "PhanithLIM/whisper-small-khmer-ct2" too —
        it's a separate training run and may do better/worse on your users'
        actual accents/audio conditions.

        compute_type options on CPU (device="cpu"):
            "int8"          -> fastest, least accurate
            "int8_float32"  -> middle ground (default — better accuracy than
                                int8 at a modest speed cost)
            "float32"       -> slowest, most accurate

        Note: "int8_float16" and plain "float16" require GPU support and will
        raise ValueError on CPU ("target device or backend do not support
        efficient int8_float16 computation") — that's why int8_float32 is
        used here instead as the CPU-safe middle ground.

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
            },
            # Biases decoding toward this app's domain vocabulary (money,
            # food, transport, common purchase words) — helps disambiguate
            # short/garbled clips toward plausible finance-related output
            # instead of unrelated homophones. Extend this list from real
            # production transcripts over time.
            initial_prompt=(
                "ចំណាយ ចំណូល ដុល្លារ រៀល បាយ កាហ្វេ ម៉ូតូឌុប សាប៊ូ "
                "ថ្លៃ ទិញ លុយ ពាន់ ម៉ឺន សែន"
            ),
            # Default is True in faster-whisper, which conditions each
            # segment's decoding on the previous segment's text. That's
            # meant for long-running audio (lectures, meetings) where
            # context carries across segments. Voice memos here are short,
            # single-sentence clips — conditioning on prior text mostly
            # adds risk of repetition/hallucination loops with no real
            # benefit, so it's disabled.
            condition_on_previous_text=False,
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