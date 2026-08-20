import asyncio

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio


class WhisperService:

    def __init__(
        self,
        khmer_model_size: str = "PhanithLIM/whisper-small-khmer-ct2",
        english_model_size: str = "Systran/faster-whisper-small.en",
        lid_model_size: str = "medium",
        device: str = "cpu",
        compute_type: str = "int8_float32",
    ):
        """
        Loads THREE Whisper models with distinct jobs:

        - khmer_model_size: Khmer-finetuned checkpoint, used for the actual
          transcription when the caller selects Khmer.
        - english_model_size: English-only checkpoint, used for the actual
          transcription when the caller selects English.
        - lid_model_size: a stock MULTILINGUAL checkpoint, used ONLY as an
          independent cross-check to validate that the selected language
          actually matches the audio. Never used for the final transcription
          text itself.

        WHY THE CALLER SPECIFIES THE LANGUAGE (no auto-routing):

        Three different automatic-detection approaches were tried as the
        PRIMARY routing mechanism and all failed in practice: a general
        top-1 language guess misdetected Khmer as unrelated languages;
        racing both specialized models' decode confidence failed because
        the Khmer-finetuned model is systematically overconfident even on
        audio it can't understand; and a dedicated LID pass alone still gave
        low-confidence, ambiguous guesses on real short/accented clips.
        Rather than keep chasing full auto-detection, the caller specifies
        the language directly (e.g. from a UI toggle the user picks before
        recording), and only ONE specialized model runs per request —
        faster and more accurate than guessing.

        WHY THE LID MODEL IS STILL HERE, THEN (read this if you're
        debugging a "selected Khmer but spoke English" bug):

        Even though the caller states the language, we can't just trust it
        blindly — if the user selects the wrong option (or the UI defaults
        wrong), the Khmer-finetuned model will happily hallucinate fluent,
        HIGH-CONFIDENCE Khmer text from English audio it doesn't actually
        understand (see LOW_CONFIDENCE_THRESHOLD's docstring for the
        measured evidence — this isn't theoretical, it was observed
        repeatedly). Because that model's own confidence score can't be
        trusted to catch its own mistake, we ask a SEPARATE, independent
        model — one with no stake in "defending" either language — for a
        second opinion: P(km) vs P(en) from detect_language()'s calibrated
        probability distribution. If the independent check disagrees with
        what the caller selected, we flag it as a likely mismatch,
        REGARDLESS of how confident the selected-language model claimed to
        be. See transcribe() for exactly how the two signals are combined.

        HONEST LIMITATION: this is a heuristic safety net, not a guarantee.
        On short, noisy, or heavily accented clips, even the independent LID
        model can be genuinely unsure (real observed example: top guess only
        31% confidence, on an ambiguous clip). No combination of checks can
        perfectly resolve audio that's inherently ambiguous — the more
        reliable fix for hard clips is asking the user to re-record more
        clearly, not further heuristics.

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
        print("[whisper_service] English model loaded.")

        print(f"[whisper_service] Loading language-ID model: {lid_model_size} ...")
        self.lid_model = WhisperModel(
            lid_model_size, device=device, compute_type=compute_type
        )
        print("[whisper_service] Language-ID model loaded. All models ready.")

    def _detect_km_vs_en(self, audio) -> dict:
        """
        Independent second opinion: returns P(km) and P(en) specifically
        (ignoring all other languages) from the dedicated LID model's
        calibrated probability distribution. This model has no finetuning
        bias toward either language, so it doesn't share the Khmer model's
        overconfidence problem.

        `audio` is the already-decoded waveform (see transcribe()) rather
        than a file path, so this doesn't re-decode the same audio file a
        second time.
        """
        language, language_probability, all_language_probs = (
            self.lid_model.detect_language(audio)
        )
        probs_by_lang = dict(all_language_probs) if all_language_probs else {}
        return {
            "top1_language": language,
            "top1_probability": language_probability,
            "p_km": probs_by_lang.get("km", 0.0),
            "p_en": probs_by_lang.get("en", 0.0),
        }

    def _transcribe_with(self, model: WhisperModel, audio, language: str) -> dict:
        segments, info = model.transcribe(
            audio,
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
            # VAD filtered out everything — genuine silence/no speech, not a
            # language mismatch. Keep this distinct so the caller can give
            # an accurate message ("didn't hear anything" vs "wrong
            # language"), instead of a misleading mismatch message.
            return {
                "text": "",
                "language": info.language,
                "language_probability": info.language_probability,
                "confidence": None,
                "no_speech_detected": True,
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
            "no_speech_detected": False,
        }

    # CONFIDENCE THRESHOLD (own-model signal) — read this before tuning.
    #
    # If a user selects e.g. "English" but actually speaks Khmer, forcing
    # the English model to decode it produces low-confidence, often
    # incoherent English-sounding output. We flag results below this
    # threshold as a likely mismatch.
    #
    # ASYMMETRY: this signal alone is much more reliable for the English
    # endpoint than the Khmer endpoint. Correct English transcriptions have
    # scored confidence as low as -0.77 (genuinely correct but accented
    # speech), so this threshold has to stay lenient enough not to reject
    # legitimate English. Meanwhile the Khmer-finetuned model is empirically
    # OVERCONFIDENT — it can score above -0.25 while hallucinating fluent-
    # looking Khmer garbage from English audio. This is exactly why
    # _detect_km_vs_en() exists as a SECOND, independent signal below — see
    # transcribe() for how the two combine to catch what this one alone
    # would miss on the Khmer side.
    LOW_CONFIDENCE_THRESHOLD = -1.0

    # LID CROSS-CHECK MARGIN — how much the independent model must prefer
    # the OTHER language before we override the caller's language selection
    # as a likely mismatch. Kept as a margin rather than a bare comparison
    # because LID probabilities on short/ambiguous clips can be noisy in
    # absolute terms; requiring a clear preference reduces false positives
    # on genuinely correct but acoustically tricky audio. Tune from real
    # test data — lower it if real mismatches are slipping through, raise
    # it if legitimate audio is getting wrongly flagged.
    LID_MISMATCH_MARGIN = 0.20

    def transcribe_khmer(self, audio) -> dict:
        """Transcribe audio known to be Khmer, using the Khmer-finetuned model."""
        return self._transcribe_with(self.khmer_model, audio, "km")

    def transcribe_english(self, audio) -> dict:
        """Transcribe audio known to be English, using the English-only model."""
        return self._transcribe_with(self.english_model, audio, "en")

    async def transcribe(self, audio_path: str, language: str) -> dict:
        """
        Explicit dispatcher. `language` is REQUIRED — must be "km" or "en".

        Mismatch detection combines TWO independent signals (either one
        triggering is enough to flag "likely_mismatch"):

          1. The selected-language model's OWN decode confidence
             (LOW_CONFIDENCE_THRESHOLD) — catches cases where the forced
             transcription itself looks incoherent/low-confidence. Reliable
             mainly on the English side (see asymmetry note above).

          2. An INDEPENDENT LID model's P(km) vs P(en) cross-check
             (LID_MISMATCH_MARGIN) — catches cases where the selected-
             language model stayed confidently wrong (the Khmer
             overconfidence problem), because this second model has no
             finetuning bias defending either language.

        PERFORMANCE: both the selected-language transcription and the LID
        cross-check are synchronous, CPU-bound faster-whisper calls. They're
        offloaded to worker threads (asyncio.to_thread) so a single request
        doesn't block the event loop and stall every other request being
        served by this process, and they run concurrently via asyncio.gather
        since the LID check doesn't depend on the transcription's output —
        only on the same decoded audio. The audio itself is decoded once
        up front and shared by both, instead of each model decoding the
        file separately. On a genuinely silent clip this means the LID
        model's result is computed and then discarded (see
        "no_speech_detected" below) -- a small wasted computation traded
        for roughly halving wall-clock latency on the common case where
        speech IS present.
        """
        if language not in ("km", "en"):
            raise ValueError(
                f"Unsupported language {language!r}. Must be 'km' or 'en'."
            )

        audio = await asyncio.to_thread(decode_audio, audio_path)
        model = self.khmer_model if language == "km" else self.english_model

        result, lid_result = await asyncio.gather(
            asyncio.to_thread(self._transcribe_with, model, audio, language),
            asyncio.to_thread(self._detect_km_vs_en, audio),
        )

        if result["no_speech_detected"]:
            result["likely_mismatch"] = False
            result["mismatch_reason"] = None
            return result

        own_confidence_low = result["confidence"] < self.LOW_CONFIDENCE_THRESHOLD

        result["_debug_lid"] = lid_result

        selected_p = lid_result["p_km"] if language == "km" else lid_result["p_en"]
        other_p = lid_result["p_en"] if language == "km" else lid_result["p_km"]
        lid_disagrees = other_p > selected_p + self.LID_MISMATCH_MARGIN

        print(
            "[whisper_service] MISMATCH CHECK\n"
            f"  language={language}  own_confidence={result['confidence']:.4f} "
            f"(low={own_confidence_low})\n"
            f"  LID: P(km)={lid_result['p_km']:.4f}  P(en)={lid_result['p_en']:.4f}  "
            f"(disagrees={lid_disagrees})"
        )

        result["likely_mismatch"] = own_confidence_low or lid_disagrees
        if own_confidence_low and lid_disagrees:
            result["mismatch_reason"] = "both"
        elif own_confidence_low:
            result["mismatch_reason"] = "low_confidence"
        elif lid_disagrees:
            result["mismatch_reason"] = "lid_disagrees"
        else:
            result["mismatch_reason"] = None

        return result


whisper_service = WhisperService()