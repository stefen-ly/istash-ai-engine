import json
import logging
import re
import time
from typing import Any

from app.core.config import settings
from app.core.language import KHMER_ASSISTANT_INSTRUCTION, KHMER_RETRY_INSTRUCTION
from app.schemas.assistant import (
    AiGenerationRequest,
    AiGenerationResponse,
    AiResponsePayload,
    AiResult,
)
from app.services.ollama_client import (
    OllamaClient,
    OllamaClientError,
    OllamaInvalidResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)


logger = logging.getLogger("app.ai")


class AiGenerationError(Exception):
    pass


class AiModelUnavailableError(AiGenerationError):
    pass


class AiModelTimeoutError(AiGenerationError):
    pass


class AiInvalidResponseError(AiGenerationError):
    pass


class AiConfigurationError(AiGenerationError):
    pass


class AssistantService:
    _MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$")
    _KHMER_PATTERN = re.compile(r"[\u1780-\u17ff]")
    _KHMER_REQUEST_PATTERN = re.compile(r"\b(?:khmer|language\s*[:=]\s*km)\b", re.I)
    _REPEATED_FRAGMENT_PATTERN = re.compile(r"(\S{2,})(?:\s+\1){2,}", re.I)
    _GENERAL_QUESTION_PATTERN = re.compile(
        r"(?:យ៉ាងដូចម្តេច|តើអ្វីជា|ភាពខុសគ្នា|គួរកាត់បន្ថយ)"
    )
    _UNNATURAL_KHMER_PHRASES = (
        "សេចក្តីថ្លែងការណ៍",
        "សេចក្តីត្រូវការ",
        "ខ្ញុំមិនដឹកជញ្ជូនមានគោលដៅ",
        "ដើម្បីអ្នកអាចជួយបានជាងគេ",
    )
    _KHMER_REFUSAL_PHRASES = (
        "មិនអាចឆ្លើយ",
        "មិនអាចជួយ",
        "មិនមានព័ត៌មានគ្រប់គ្រាន់",
        "ត្រូវការព័ត៌មានបន្ថែម",
    )
    _DEFAULT_GENERATION_CONFIG: dict[str, Any] = {
        "temperature": 0.25,
        "top_p": 0.8,
        "top_k": 30,
        "repeat_penalty": 1.1,
        "num_predict": 600,
    }
    _KHMER_GREETING = (
        "សួស្តី! តើខ្ញុំអាចជួយអ្នកអំពីថវិកា ការចំណាយ "
        "ឬការសន្សំប្រាក់បានយ៉ាងដូចម្តេច?"
    )
    _ENGLISH_GREETING = (
        "Hello! How can I help you with budgeting, spending, saving, or other "
        "personal-finance questions?"
    )
    _ANSWER_INSTRUCTION = """

Generate only the content requested by the system and user prompts. If the system
prompt requests JSON, preserve that requested JSON format; otherwise return useful
plain text. Do not construct the FastAPI HTTP response and do not add transport
fields such as content, response, code, model, or finishReason. Base the answer only
on supplied context; never invent user financial details. Keep financial guidance
concise, simple, practical, and actionable.
""".strip()
    def __init__(self, client: OllamaClient | None = None):
        self.client = client or OllamaClient()

    async def generate(self, request: AiGenerationRequest) -> AiGenerationResponse:
        model = self._select_model(request.modelName)
        generation_config = {
            **self._DEFAULT_GENERATION_CONFIG,
            **self._normalize_generation_config(request.generationConfig),
        }
        is_khmer = self._is_khmer_request(request)
        started = time.perf_counter()
        logger.info(
            "AI generation started model=%s system_prompt_length=%d user_prompt_length=%d",
            model,
            len(request.systemPrompt),
            len(request.userPrompt),
        )

        system_prompt = self._build_system_prompt(request)

        greeting = None
        if not self._requests_structured_output(request.systemPrompt):
            greeting = self._greeting_response(request.userPrompt, is_khmer)
        if greeting is not None:
            return self._build_response(greeting, model, "stop")

        try:
            result = await self.client.generate_structured(
                system_prompt=system_prompt,
                user_prompt=request.userPrompt,
                model=model,
                generation_config=generation_config,
                # The provider generates answer content; FastAPI owns the API schema.
                output_schema=None,
            )
            try:
                answer = self.normalize_generated_content(result.content)
                quality_text = self._text_for_quality_validation(answer)
                retry_khmer = is_khmer and not self._is_acceptable_khmer(
                    quality_text, request.userPrompt
                )
            except AiInvalidResponseError:
                if not is_khmer:
                    raise
                retry_khmer = True

            if retry_khmer:
                logger.warning("AI generation retry reason=khmer_quality model=%s", model)
                result = await self.client.generate_structured(
                    system_prompt=f"{system_prompt}\n\n{KHMER_RETRY_INSTRUCTION}",
                    user_prompt=request.userPrompt,
                    model=model,
                    generation_config=generation_config,
                    output_schema=None,
                )
                answer = self.normalize_generated_content(result.content)
                quality_text = self._text_for_quality_validation(answer)
                if not self._is_acceptable_khmer(quality_text, request.userPrompt):
                    logger.warning(
                        "AI generation failed reason=khmer_quality model=%s", model
                    )
                    raise AiInvalidResponseError(
                        "AI model returned an unacceptable Khmer response"
                    )
        except OllamaTimeoutError as exc:
            logger.warning("AI generation failed reason=timeout model=%s", model)
            raise AiModelTimeoutError("AI model request timed out") from exc
        except OllamaUnavailableError as exc:
            logger.warning("AI generation failed reason=unavailable model=%s", model)
            raise AiModelUnavailableError("AI model is unavailable") from exc
        except OllamaInvalidResponseError as exc:
            logger.warning(
                "AI generation failed reason=invalid_upstream_response model=%s",
                model,
            )
            raise AiInvalidResponseError("AI model returned an invalid response") from exc
        except OllamaClientError as exc:
            logger.warning("AI generation failed reason=upstream_error model=%s", model)
            raise AiGenerationError("AI generation failed") from exc

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "AI generation completed model=%s duration_ms=%d content_type=%s "
            "content_length=%d finish_reason=%s",
            model,
            duration_ms,
            self._generated_content_type(answer),
            len(answer),
            result.finishReason or "stop",
        )
        return self._build_response(
            answer,
            result.model or model,
            result.finishReason or "stop",
        )

    @staticmethod
    def _build_response(
        answer: str, model: str, finish_reason: str
    ) -> AiGenerationResponse:
        return AiGenerationResponse(
            content=AiResponsePayload(
                response=AiResult(code=200, result=answer)
            ),
            model=model,
            finishReason=finish_reason,
        )

    @classmethod
    def _build_system_prompt(cls, request: AiGenerationRequest) -> str:
        instructions = [request.systemPrompt.strip(), cls._ANSWER_INSTRUCTION]
        if cls._is_khmer_request(request):
            instructions.append(KHMER_ASSISTANT_INSTRUCTION)
        return "\n\n".join(instructions)

    @classmethod
    def _is_khmer_request(cls, request: AiGenerationRequest) -> bool:
        combined = f"{request.systemPrompt}\n{request.userPrompt}"
        return bool(
            cls._KHMER_PATTERN.search(combined)
            or cls._KHMER_REQUEST_PATTERN.search(combined)
        )

    @classmethod
    def _greeting_response(cls, user_prompt: str, is_khmer: bool) -> str | None:
        normalized = user_prompt.strip().rstrip("!។?៕").strip().casefold()
        if is_khmer and normalized in {"សួស្តី", "ជំរាបសួរ"}:
            return cls._KHMER_GREETING
        if not is_khmer and normalized in {"hello", "hi", "hey"}:
            return cls._ENGLISH_GREETING
        return None

    @staticmethod
    def _requests_structured_output(system_prompt: str) -> bool:
        return bool(
            re.search(
                r"\b(?:json|output\s*schema|structured\s*output)\b",
                system_prompt,
                re.I,
            )
        )

    @classmethod
    def _is_acceptable_khmer(
        cls, answer: str, user_prompt: str = ""
    ) -> bool:
        khmer_chars = len(cls._KHMER_PATTERN.findall(answer))
        latin_chars = len(re.findall(r"[A-Za-z]", answer))
        has_corruption = "\ufffd" in answer or any(
            ord(char) < 32 and char not in "\n\r\t" for char in answer
        )
        has_repetition = bool(cls._REPEATED_FRAGMENT_PATTERN.search(answer))
        lowered = answer.casefold()
        has_failure_message = any(
            phrase in lowered
            for phrase in (
                "as an ai",
                "i cannot provide",
                "i'm unable to",
                "model error",
            )
        )
        has_known_unnatural_phrase = any(
            phrase in answer for phrase in cls._UNNATURAL_KHMER_PHRASES
        )
        refuses_general_question = bool(
            cls._GENERAL_QUESTION_PATTERN.search(user_prompt)
        ) and any(
            phrase in answer for phrase in cls._KHMER_REFUSAL_PHRASES
        )
        return (
            khmer_chars >= 3
            and khmer_chars >= latin_chars
            and not has_corruption
            and not has_repetition
            and not has_failure_message
            and not has_known_unnatural_phrase
            and not refuses_general_question
        )

    @classmethod
    def _select_model(cls, requested_model: str | None) -> str:
        model = (requested_model or "").strip() or settings.OLLAMA_MODEL.strip()
        if not model:
            raise AiConfigurationError("No AI model is configured")
        if (
            not cls._MODEL_PATTERN.fullmatch(model)
            or "://" in model
            or ".." in model
        ):
            raise AiConfigurationError("Invalid AI model name")
        return model

    @staticmethod
    def _normalize_generation_config(
        config: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not config:
            return {}

        normalized: dict[str, Any] = {}
        if "temperature" in config:
            value = config["temperature"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 2
            ):
                raise AiConfigurationError("temperature must be between 0 and 2")
            normalized["temperature"] = float(value)

        if "top_p" in config:
            value = config["top_p"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 1
            ):
                raise AiConfigurationError("top_p must be between 0 and 1")
            normalized["top_p"] = float(value)

        if "max_tokens" in config:
            value = config["max_tokens"]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= 8_192
            ):
                raise AiConfigurationError("max_tokens must be between 1 and 8192")
            normalized["num_predict"] = value

        return normalized

    @staticmethod
    def normalize_generated_content(value: Any) -> str:
        """Normalize provider-generated content without applying a business schema."""
        if value is None:
            logger.warning("AI generation failed reason=generated_content_null")
            raise AiInvalidResponseError("AI model returned empty generated content")

        if isinstance(value, str):
            cleaned = OllamaClient.clean_structured_json(value)
            if not cleaned:
                logger.warning("AI generation failed reason=generated_content_empty")
                raise AiInvalidResponseError("AI model returned empty generated content")

            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                # Non-empty strings are transport content. Spring owns any requested
                # business-level JSON parsing and schema validation.
                return cleaned

            if parsed is None:
                logger.warning("AI generation failed reason=generated_content_null")
                raise AiInvalidResponseError("AI model returned empty generated content")
            if isinstance(parsed, str):
                if not parsed.strip():
                    logger.warning("AI generation failed reason=generated_content_empty")
                    raise AiInvalidResponseError(
                        "AI model returned empty generated content"
                    )
                return parsed.strip()
            if isinstance(parsed, (dict, list)):
                return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))

            # A standalone JSON number or boolean is not useful generated content.
            logger.warning(
                "AI generation failed reason=unsupported_generated_content_type "
                "content_type=%s",
                type(parsed).__name__,
            )
            raise AiInvalidResponseError(
                "AI model returned unsupported generated content"
            )

        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

        logger.warning(
            "AI generation failed reason=unsupported_generated_content_type "
            "content_type=%s",
            type(value).__name__,
        )
        raise AiInvalidResponseError("AI model returned unsupported generated content")

    # Retained for internal/import compatibility with the previous helper name.
    extract_answer = normalize_generated_content

    @staticmethod
    def _text_for_quality_validation(content: str) -> str:
        """Use JSON string values for Khmer checks, never field names or structure."""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return content

        if not isinstance(parsed, (dict, list)):
            return content

        values: list[str] = []

        def collect(value: Any) -> None:
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, dict):
                for nested in value.values():
                    collect(nested)
            elif isinstance(value, list):
                for nested in value:
                    collect(nested)

        collect(parsed)
        return "\n".join(values)

    @staticmethod
    def _generated_content_type(content: str) -> str:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return "text"
        if isinstance(parsed, dict):
            return "object"
        if isinstance(parsed, list):
            return "array"
        return "text"
