from faster_whisper import WhisperModel


class WhisperService:

    def __init__(
        self,
        khmer_model_size: str = "PhanithLIM/whisper-small-khmer-ct2",
        english_model_size: str = "Systran/faster-whisper-small.en",
        device: str = "cpu",
        compute_type: str = "int8_float32",
    ):
        """
        Loads TWO Whisper models, each used ONLY for its own language:

        - khmer_model_size: Khmer-finetuned checkpoint.
        - english_model_size: English-only checkpoint. English-only models
          beat multilingual models of the same size specifically on English
          audio.

        WHY THERE'S NO AUTOMATIC LANGUAGE DETECTION HERE (read this if
        you're wondering why the caller has to specify the language):

        Three different automatic-detection approaches were tried and all
        failed in practice, for concrete, measurable reasons:

        1. Top-1 language guess from a general multilingual model — Khmer,
           a low-resource language, kept getting misdetected as an unrelated
           language entirely.

        2. Racing both specialized models and keeping whichever produced the
           more confident transcription — failed because the Khmer-finetuned
           model is systematically OVERCONFIDENT. Narrow finetuning collapses
           its output distribution toward "always sounds like fluent Khmer,"
           so even on English audio it can't understand, it hallucinates
           Khmer text with HIGHER confidence than the English model gets on a
           CORRECT transcription of the same clip. No fixed calibration
           margin worked reliably in both directions — the gap size varied
           clip to clip.

        3. A dedicated language-ID pass using detect_language() on a
           separate multilingual model — more principled (compares a single
           calibrated probability distribution instead of two differently-
           trained models), but still produced low-confidence, unreliable
           guesses on real short/accented voice-memo audio (e.g. 31% top
           guess, genuinely ambiguous).

        Conclusion: automatic language detection on short, accented,
        real-world voice clips is inherently unreliable, even with the
        "correct" tool. Rather than keep chasing detection accuracy, the
        caller (e.g. the API endpoint, driven by which button/toggle the
        user picked before recording) specifies the language directly. This
        trades a small UX requirement (user indicates language up front) for
        full transcription accuracy and zero ambiguity — and it's also
        cheaper, since only one model runs per request instead of two or
        three.

        compute_type options on CPU (device="cpu"):
            "int8"          -> fastest, least accurate
            "int8_float32"  -> middle ground (default)
            "float32"       -> slowest, most accurate

        Note: faster_whisper only accelerates on CUDA GPUs. On Apple
        Silicon there is no Metal backend, so device="cpu" is correct
        here regardless of your machine's GPU.
        """
        print(f"[whisper_service] Loading Khmer model: {khmer_model_size} ...")
        self.khmer_model = WhisperModel(
            khmer_model_size, device=device, compute_type=compute_type
        )
        print("[whisper_service] Khmer model loaded.")

        print(f"[whisper_service] Loading English model: {english_model_size} ...")
        self.english_model = WhisperModel(
            english_model_size, device=device, compute_type=compute_type
        )
        print("[whisper_service] English model loaded. Both models ready.")

    def _transcribe_with(
        self, model: WhisperModel, audio_path: str, language: str
    ) -> dict:
        segments, info = model.transcribe(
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
                "ថ្លៃ ទិញ លុយ ពាន់ ម៉ឺន សែន "
                "expense income dollars riel bought paid coffee food "
                "haircut transport salary bill"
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

        segments = list(segments)  # materialize so we can use it twice

        if not segments:
            return {
                "text": "",
                "language": info.language,
                "language_probability": info.language_probability,
                "confidence": float("-inf"),
            }

        text = " ".join(segment.text.strip() for segment in segments).strip()

        total_duration = sum(seg.end - seg.start for seg in segments) or 1.0
        weighted_logprob = sum(
            seg.avg_logprob * (seg.end - seg.start) for seg in segments
        )
        confidence = weighted_logprob / total_duration

        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "confidence": confidence,
        }

    # CONFIDENCE THRESHOLD FOR LANGUAGE-MISMATCH DETECTION — read this
    # before tuning.
    #
    # If a user selects e.g. "English" but actually speaks Khmer, forcing
    # the English model to decode it produces low-confidence, often
    # incoherent English-sounding output. We flag results below this
    # threshold as a likely mismatch rather than silently returning
    # nonsense to the LLM extraction step.
    #
    # IMPORTANT ASYMMETRY — this check is much more reliable for the
    # English endpoint than the Khmer endpoint. From real testing, correct
    # English transcriptions have scored confidence as low as -0.77 (on
    # genuinely correct but accented/imperfect speech), so this threshold
    # has to stay conservative enough not to reject legitimate English.
    # Meanwhile the Khmer-finetuned model is empirically OVERCONFIDENT —
    # even when fed English audio it can't understand, it can score above
    # -0.25 while hallucinating fluent-looking Khmer garbage. That means
    # this same check is LESS able to catch "user selected Khmer but
    # actually spoke English" — the Khmer model may stay confident anyway.
    # Treat mismatch detection on the Khmer endpoint as a weaker signal
    # than on the English endpoint until tuned against real test data.
    #
    # TUNING: test with real mismatched audio (e.g. speak Khmer, select
    # English) and real correct audio in both languages, check the
    # confidence numbers via the debug field, and adjust from there.
    LOW_CONFIDENCE_THRESHOLD = -1.0

    def transcribe_khmer(self, audio_path: str) -> dict:
        """Transcribe audio known to be Khmer, using the Khmer-finetuned model."""
        return self._transcribe_with(self.khmer_model, audio_path, "km")

    def transcribe_english(self, audio_path: str) -> dict:
        """Transcribe audio known to be English, using the English-only model."""
        return self._transcribe_with(self.english_model, audio_path, "en")

    def transcribe(self, audio_path: str, language: str) -> dict:
        """
        Explicit dispatcher. `language` is REQUIRED (no default / no
        auto-detect) — must be "km" or "en". Callers should know the
        language up front (e.g. from a UI toggle/button the user selected
        before recording) and call transcribe_khmer()/transcribe_english()
        directly, or use this if routing by a variable is more convenient.

        Adds a "likely_mismatch" flag: True if confidence fell below
        LOW_CONFIDENCE_THRESHOLD, suggesting the audio may not actually be
        in the selected language (or was simply unclear). See the
        threshold's docstring above for tuning notes and the known
        asymmetry between the two languages.
        """
        if language == "km":
            result = self.transcribe_khmer(audio_path)
        elif language == "en":
            result = self.transcribe_english(audio_path)
        else:
            raise ValueError(
                f"Unsupported language {language!r}. Must be 'km' or 'en'."
            )

        result["likely_mismatch"] = result["confidence"] < self.LOW_CONFIDENCE_THRESHOLD
        return result


whisper_service = WhisperService()