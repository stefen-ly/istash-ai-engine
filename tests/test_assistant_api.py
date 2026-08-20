import json
import unittest
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.assistant_router import get_assistant_service, router
from app.core.config import settings
from app.schemas.assistant import OllamaGenerationResult
from app.services.assistant_service import AssistantService
from app.services.ollama_client import OllamaTimeoutError, OllamaUnavailableError


VALID_REQUEST = {
    "systemPrompt": "System",
    "userPrompt": "Question",
    "modelName": None,
    "generationConfig": {"temperature": 0.3},
    "outputSchema": {"type": "object"},
}


class AssistantApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_key = settings.INTERNAL_AI_API_KEY
        settings.INTERNAL_AI_API_KEY = "test-internal-key"
        self.mock_ollama = AsyncMock()
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content="Test answer",
            model="test-model",
            finishReason="stop",
        )
        self.service = AssistantService(client=self.mock_ollama)
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_assistant_service] = lambda: self.service
        self.client = TestClient(app)

    def tearDown(self) -> None:
        settings.INTERNAL_AI_API_KEY = self.previous_key

    def post(self, payload: dict, key: str | None = "test-internal-key"):
        headers = {"X-Internal-Api-Key": key} if key is not None else {}
        return self.client.post(
            "/internal/v1/ai/generate", json=payload, headers=headers
        )

    def test_missing_internal_key_is_unauthorized(self):
        response = self.post(VALID_REQUEST, None)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Invalid internal API key"})
        self.mock_ollama.generate_structured.assert_not_awaited()

    def test_wrong_internal_key_is_unauthorized(self):
        response = self.post(VALID_REQUEST, "wrong")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Invalid internal API key"})
        self.mock_ollama.generate_structured.assert_not_awaited()

    def test_legacy_header_name_is_not_accepted(self):
        response = self.client.post(
            "/internal/v1/ai/generate",
            json=VALID_REQUEST,
            headers={"X-API-Key": "test-internal-key"},
        )
        self.assertEqual(response.status_code, 401)
        self.mock_ollama.generate_structured.assert_not_awaited()

    def test_valid_request(self):
        response = self.post(VALID_REQUEST)
        self.assertEqual(response.status_code, 200)
        self.mock_ollama.generate_structured.assert_awaited_once()
        self.assertEqual(
            response.json(),
            {
                "content": {"response": {"code": 200, "result": "Test answer"}},
                "model": "test-model",
                "finishReason": "stop",
            },
        )

    def test_blank_prompts_are_rejected(self):
        for field in ("systemPrompt", "userPrompt"):
            with self.subTest(field=field):
                payload = {**VALID_REQUEST, field: "   "}
                self.assertEqual(self.post(payload).status_code, 422)

    def test_ollama_unavailable(self):
        self.mock_ollama.generate_structured.side_effect = OllamaUnavailableError()
        self.assertEqual(self.post(VALID_REQUEST).status_code, 503)

    def test_ollama_timeout(self):
        self.mock_ollama.generate_structured.side_effect = OllamaTimeoutError()
        self.assertEqual(self.post(VALID_REQUEST).status_code, 504)

    def test_nonempty_malformed_json_string_is_transported_for_spring(self):
        for content in ('{"answer":', "not json"):
            with self.subTest(content=content):
                self.mock_ollama.generate_structured.side_effect = None
                self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
                    content=content, model="test-model", finishReason="stop"
                )
                response = self.post(VALID_REQUEST)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["content"]["response"]["result"], content
                )

    def test_plain_text_and_json_content_are_normalized_for_transport(self):
        contents = (
            ("Hello", "Hello"),
            (
                '{"summary": "Hello!", "insights": [], "followUpQuestions": []}',
                '{"summary":"Hello!","insights":[],"followUpQuestions":[]}',
            ),
            ('["one", {"two": 2}]', '["one",{"two":2}]'),
            (
                '"{\\"summary\\":\\"Hello!\\",\\"insights\\":[]}"',
                '{"summary":"Hello!","insights":[]}',
            ),
        )
        for content, expected in contents:
            with self.subTest(content=content):
                self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
                    content=content, model="test-model", finishReason="stop"
                )
                response = self.post(VALID_REQUEST)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["content"]["response"]["result"], expected
                )

    def test_empty_and_null_results_fail_safely(self):
        for content in ("   ", '""', "null", None):
            with self.subTest(content=content):
                self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
                    content=content, model="test-model", finishReason="stop"
                )
                response = self.post(VALID_REQUEST)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(
                    response.json(),
                    {"detail": "AI model returned an invalid response"},
                )

    def test_provider_object_and_array_content_are_serialized(self):
        contents = (
            (
                {"category": "Food", "confidence": 0.95},
                '{"category":"Food","confidence":0.95}',
            ),
            ([{"answer": "Hello"}], '[{"answer":"Hello"}]'),
        )
        for content, expected in contents:
            with self.subTest(content=content):
                self.mock_ollama.generate_structured.return_value = (
                    OllamaGenerationResult(
                        content=content, model="test-model", finishReason="stop"
                    )
                )
                response = self.post(VALID_REQUEST)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["content"]["response"]["result"], expected
                )

    def test_fenced_json_is_transportable(self):
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=(
                "```json\n"
                '{"summary":"Hello!","insights":[],"followUpQuestions":[]}\n'
                "```"
            ),
            model="test-model",
            finishReason="stop",
        )

        response = self.post(VALID_REQUEST)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["content"]["response"]["result"],
            '{"summary":"Hello!","insights":[],"followUpQuestions":[]}',
        )

    def test_khmer_structured_output_ignores_english_json_keys(self):
        structured = {
            "summary": "សួស្តី! តើខ្ញុំអាចជួយអ្នកអ្វីបានខ្លះ?",
            "insights": [],
            "followUpQuestions": [],
        }
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=structured,
            model="test-model",
            finishReason="stop",
        )
        payload = {
            **VALID_REQUEST,
            "systemPrompt": (
                "Respond in Khmer. Return ONLY valid JSON with summary, insights, "
                "and followUpQuestions."
            ),
            "userPrompt": "សូមជួយខ្ញុំអំពីថវិកា",
        }

        response = self.post(payload)

        self.assertEqual(response.status_code, 200)
        transported = response.json()["content"]["response"]["result"]
        self.assertEqual(json.loads(transported), structured)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 1)

    def test_structured_greeting_request_is_not_replaced_by_static_text(self):
        structured = {
            "summary": "សួស្តី! តើខ្ញុំអាចជួយអ្នកអ្វីបានខ្លះ?",
            "insights": [],
            "followUpQuestions": [],
        }
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=structured, model="test-model", finishReason="stop"
        )

        response = self.post(
            {
                **VALID_REQUEST,
                "systemPrompt": "Respond in Khmer. Return only valid JSON.",
                "userPrompt": "សួស្តី",
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 1)
        self.assertEqual(
            json.loads(response.json()["content"]["response"]["result"]),
            structured,
        )

    def test_khmer_quality_retry_preserves_requested_json_format(self):
        self.mock_ollama.generate_structured.side_effect = (
            OllamaGenerationResult(
                content={
                    "summary": "English only",
                    "insights": [],
                    "followUpQuestions": [],
                },
                model="test-model",
                finishReason="stop",
            ),
            OllamaGenerationResult(
                content={
                    "summary": "អ្នកអាចចាប់ផ្តើមដោយកត់ត្រាចំណូល និងការចំណាយ។",
                    "insights": [],
                    "followUpQuestions": [],
                },
                model="test-model",
                finishReason="stop",
            ),
        )
        payload = {
            **VALID_REQUEST,
            "systemPrompt": (
                "Respond in Khmer. Return ONLY valid JSON with summary, insights, "
                "and followUpQuestions."
            ),
            "userPrompt": "តើខ្ញុំគួររៀបចំថវិកាយ៉ាងដូចម្តេច?",
        }

        response = self.post(payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)
        transported = json.loads(
            response.json()["content"]["response"]["result"]
        )
        self.assertEqual(set(transported), {"summary", "insights", "followUpQuestions"})
        retry_prompt = self.mock_ollama.generate_structured.await_args_list[1].kwargs[
            "system_prompt"
        ]
        self.assertIn("Return ONLY valid JSON", retry_prompt)
        self.assertIn("Preserve the output format", retry_prompt)

    def test_khmer_request_adds_language_guidance_without_api_schema(self):
        payload = {
            **VALID_REQUEST,
            "userPrompt": "តើខ្ញុំគួររៀបចំថវិកាយ៉ាងដូចម្តេច?",
        }
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content="កំណត់ចំណាយប្រចាំខែ។",
            model="test-model",
            finishReason=None,
        )

        response = self.post(payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["finishReason"], "stop")
        call = self.mock_ollama.generate_structured.await_args.kwargs
        self.assertIn("standard modern vocabulary", call["system_prompt"])
        self.assertIn("Never create nonexistent Khmer words", call["system_prompt"])
        self.assertIn("STYLE EXAMPLES", call["system_prompt"])
        self.assertIn("Answer general financial-education questions directly", call["system_prompt"])
        self.assertIn("iStash helps the user", call["system_prompt"])
        self.assertEqual(call["generation_config"]["temperature"], 0.3)
        self.assertEqual(call["generation_config"]["top_p"], 0.8)
        self.assertEqual(call["generation_config"]["top_k"], 30)
        self.assertEqual(call["generation_config"]["repeat_penalty"], 1.1)
        self.assertIsNone(call["output_schema"])

    def test_khmer_greeting_is_short_and_does_not_invent_financial_data(self):
        response = self.post(
            {
                **VALID_REQUEST,
                "systemPrompt": "Respond naturally in Khmer.",
                "userPrompt": "សួស្តី",
            }
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["content"]["response"]["result"]
        self.assertTrue(answer.startswith("សួស្តី!"))
        self.assertIn("ការសន្សំ", answer)
        self.assertNotIn("សេចក្តីថ្លែងការណ៍", answer)
        self.assertNotRegex(answer, r"\d")
        self.assertLess(len(answer), 160)
        self.assertIn("response", response.json()["content"])
        self.mock_ollama.generate_structured.assert_not_awaited()

    def test_khmer_budget_question_returns_actionable_contract(self):
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=(
                "កត់ត្រាចំណូល និងចំណាយប្រចាំខែជាមុន។ បន្ទាប់មក "
                "កំណត់ថវិកាសម្រាប់ក្រុមនីមួយៗ ហើយតាមដានការចំណាយជាប្រចាំ។"
            ),
            model="test-model",
            finishReason="stop",
        )
        response = self.post(
            {
                **VALID_REQUEST,
                "userPrompt": "តើខ្ញុំគួររៀបចំថវិកាប្រចាំខែយ៉ាងដូចម្តេច?",
            }
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["content"]["response"]["result"]
        self.assertIn("កត់ត្រា", answer)
        self.assertIn("content", response.json())
        self.assertNotRegex(answer, r"\d")
        self.assertLess(len(answer), 350)

    def test_khmer_savings_question_returns_concise_khmer(self):
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=(
                "កត់ត្រាចំណាយរបស់អ្នក និងកាត់បន្ថយចំណាយដែលមិនចាំបាច់។ "
                "កំណត់ចំនួនសន្សំជាប្រចាំបន្ទាប់ពីទទួលចំណូល។"
            ),
            model="test-model",
            finishReason="stop",
        )
        response = self.post(
            {
                **VALID_REQUEST,
                "userPrompt": "តើខ្ញុំអាចសន្សំប្រាក់បានច្រើនជាងមុនយ៉ាងដូចម្តេច?",
            }
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["content"]["response"]["result"]
        self.assertIn("សន្សំ", answer)
        self.assertLess(len(answer), 300)

    def test_low_quality_khmer_is_retried_once(self):
        self.mock_ollama.generate_structured.side_effect = (
            OllamaGenerationResult(
                content="I cannot provide this answer in Khmer.",
                model="test-model",
                finishReason="stop",
            ),
            OllamaGenerationResult(
                content="សូមកត់ត្រាចំណូល និងចំណាយ រួចកំណត់ថវិកាដែលសមស្រប។",
                model="test-model",
                finishReason="stop",
            ),
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "តើខ្ញុំគួររៀបចំថវិកាយ៉ាងដូចម្តេច?"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)
        retry_call = self.mock_ollama.generate_structured.await_args_list[1].kwargs
        self.assertIn("previous attempt", retry_call["system_prompt"])
        self.assertIn("កំណត់ថវិកា", response.json()["content"]["response"]["result"])

    def test_overly_formal_khmer_is_retried_once(self):
        self.mock_ollama.generate_structured.side_effect = (
            OllamaGenerationResult(
                content=(
                    "តើអ្នកមានសេចក្តីថ្លែងការណ៍ណាដែលត្រូវជួយខ្ញុំបន្ថែមទេ?"
                ),
                model="test-model",
                finishReason="stop",
            ),
            OllamaGenerationResult(
                content="តើខ្ញុំអាចជួយអ្នកអំពីការគ្រប់គ្រងប្រាក់បានយ៉ាងដូចម្តេច?",
                model="test-model",
                finishReason="stop",
            ),
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "ខ្ញុំចង់សួរអំពីហិរញ្ញវត្ថុ"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)
        self.assertNotIn(
            "សេចក្តីថ្លែងការណ៍",
            response.json()["content"]["response"]["result"],
        )

    def test_semantically_broken_khmer_is_retried_once(self):
        for broken in (
            "ខ្ញុំមិនដឹកជញ្ជូនមានគោលដៅសម្រាប់ថវិការបស់អ្នកទេ។",
            "សូមកត់ត្រាចំណូល ដើម្បីអ្នកអាចជួយបានជាងគេ។",
        ):
            with self.subTest(broken=broken):
                self.mock_ollama.reset_mock()
                self.mock_ollama.generate_structured.side_effect = (
                    OllamaGenerationResult(
                        content=broken, model="test-model", finishReason="stop"
                    ),
                    OllamaGenerationResult(
                        content=(
                            "អ្នកអាចចាប់ផ្តើមដោយកត់ត្រាចំណូល រួចកំណត់ថវិកា "
                            "និងតាមដានការចំណាយជាប្រចាំ។"
                        ),
                        model="test-model",
                        finishReason="stop",
                    ),
                )

                response = self.post(
                    {
                        **VALID_REQUEST,
                        "userPrompt": "តើខ្ញុំគួររៀបចំថវិកាយ៉ាងដូចម្តេច?",
                    }
                )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)
                self.assertNotEqual(
                    response.json()["content"]["response"]["result"], broken
                )

    def test_general_question_refusal_is_retried(self):
        self.mock_ollama.generate_structured.side_effect = (
            OllamaGenerationResult(
                content="ខ្ញុំមិនអាចជួយបានទេ ព្រោះត្រូវការព័ត៌មានបន្ថែម។",
                model="test-model",
                finishReason="stop",
            ),
            OllamaGenerationResult(
                content=(
                    "អ្នកអាចចាប់ផ្តើមដោយកត់ត្រាចំណូល និងការចំណាយ "
                    "រួចកំណត់ថវិកាសម្រាប់ប្រភេទនីមួយៗ។"
                ),
                model="test-model",
                finishReason="stop",
            ),
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "តើខ្ញុំគួររៀបចំថវិកាយ៉ាងដូចម្តេច?"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)
        self.assertNotIn(
            "ត្រូវការព័ត៌មានបន្ថែម",
            response.json()["content"]["response"]["result"],
        )

    def test_personal_savings_amount_without_context_does_not_invent_amount(self):
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=(
                "ចំនួនដែលគួរសន្សំអាស្រ័យលើចំណូល ការចំណាយ និងគោលដៅរបស់អ្នក។ "
                "សូមពិនិត្យព័ត៌មានទាំងនេះ រួចកំណត់ចំនួនដែលអាចសន្សំបានជាប្រចាំ។"
            ),
            model="test-model",
            finishReason="stop",
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "តើខ្ញុំគួរសន្សំប្រាក់ប៉ុន្មានក្នុងមួយខែ?"}
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["content"]["response"]["result"]
        self.assertIn("អាស្រ័យលើចំណូល", answer)
        self.assertNotRegex(answer, r"[$€£]\s*\d|\d+(?:[.,]\d+)?%?")
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 1)

    def test_expense_question_without_context_does_not_invent_a_reason(self):
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content=(
                "ខ្ញុំមិនទាន់មានព័ត៌មានអំពីប្រតិបត្តិការ និងការចំណាយរបស់អ្នកទេ។ "
                "សូមផ្តល់ព័ត៌មានទាំងនេះ ដើម្បីពិនិត្យមើលការចំណាយរបស់អ្នក។"
            ),
            model="test-model",
            finishReason="stop",
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "ហេតុអ្វីខ្ញុំចំណាយលុយច្រើនខែនេះ?"}
        )

        self.assertEqual(response.status_code, 200)
        answer = response.json()["content"]["response"]["result"]
        self.assertIn("មិនទាន់មានព័ត៌មាន", answer)
        self.assertIn("ប្រតិបត្តិការ", answer)
        self.assertNotRegex(answer, r"[$€£]\s*\d|\d+(?:[.,]\d+)?")

    def test_second_low_quality_khmer_response_fails_after_one_retry(self):
        self.mock_ollama.generate_structured.side_effect = (
            OllamaGenerationResult(
                content="English response only", model="test-model", finishReason="stop"
            ),
            OllamaGenerationResult(
                content="Still English only", model="test-model", finishReason="stop"
            ),
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "សូមជួយរៀបចំថវិការបស់ខ្ញុំ"}
        )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)

    def test_empty_initial_khmer_response_gets_one_retry(self):
        self.mock_ollama.generate_structured.side_effect = (
            OllamaGenerationResult(
                content=" ", model="test-model", finishReason="stop"
            ),
            OllamaGenerationResult(
                content="សូមកត់ត្រាចំណាយ និងកំណត់គោលដៅសន្សំដែលអាចអនុវត្តបាន។",
                model="test-model",
                finishReason="stop",
            ),
        )

        response = self.post(
            {**VALID_REQUEST, "userPrompt": "តើខ្ញុំអាចសន្សំប្រាក់យ៉ាងដូចម្តេច?"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.mock_ollama.generate_structured.await_count, 2)

    def test_english_generation_and_contract_are_unchanged(self):
        self.mock_ollama.generate_structured.return_value = OllamaGenerationResult(
            content="Track your income and expenses, then set category limits.",
            model="test-model",
            finishReason="stop",
        )
        response = self.post(
            {**VALID_REQUEST, "userPrompt": "How should I create a monthly budget?"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["content"]["response"]["result"],
            "Track your income and expenses, then set category limits.",
        )
        prompt = self.mock_ollama.generate_structured.await_args.kwargs["system_prompt"]
        self.assertNotIn("STYLE EXAMPLES", prompt)


if __name__ == "__main__":
    unittest.main()
