import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_PROMPT_LENGTH = 50_000
MAX_CONFIG_ENTRIES = 20
MAX_SCHEMA_ENTRIES = 100


class AiGenerationRequest(BaseModel):
    systemPrompt: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    userPrompt: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    modelName: str | None = Field(default=None, max_length=200)
    generationConfig: dict[str, Any] | None = None
    outputSchema: dict[str, Any] | None = None

    @field_validator("systemPrompt", "userPrompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value

    @field_validator("generationConfig")
    @classmethod
    def generation_config_must_be_small(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if value is not None and len(value) > MAX_CONFIG_ENTRIES:
            raise ValueError("generationConfig has too many entries")
        return value

    @field_validator("outputSchema")
    @classmethod
    def output_schema_must_be_sane(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if value is None:
            return value
        if len(value) > MAX_SCHEMA_ENTRIES:
            raise ValueError("outputSchema has too many root entries")
        if len(json.dumps(value, separators=(",", ":"))) > 100_000:
            raise ValueError("outputSchema is too large")
        if value.get("type") not in (None, "object"):
            raise ValueError("outputSchema root type must be object")
        properties = value.get("properties")
        if properties is not None and not isinstance(properties, dict):
            raise ValueError("outputSchema properties must be an object")
        return value


class AiResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: Literal[200] = 200
    result: str = Field(min_length=1)


class AiResponsePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: AiResult


class AiGenerationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: AiResponsePayload
    model: str = Field(min_length=1)
    finishReason: str = Field(min_length=1)


class OllamaGenerationResult(BaseModel):
    content: Any
    model: str | None = None
    finishReason: str | None = None


from app.schemas.common import Language

from .financial import FinancialSummary


# Legacy schemas retained for import compatibility. The old route is no longer
# registered because Spring now renders and supplies trusted prompts.


class AssistantQueryRequest(BaseModel):
    question: str
    walletId: str
    dateFrom: datetime
    dateTo: datetime
    lang: Language = "en"
    financialSummary: FinancialSummary

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How much did I spend on food this month?",
                "walletId": "123e4567-e89b-12d3-a456-426614174000",
                "dateFrom": "2026-08-01T00:00:00",
                "dateTo": "2026-08-31T23:59:59",
                "financialSummary": {
                    "totalIncome": 1500.00,
                    "totalExpense": 850.50,
                    "balance": 649.50,
                    "topCategories": [
                        {
                            "name": "Food",
                            "amount": 300.00
                        },
                        {
                            "name": "Transport",
                            "amount": 120.00
                        }
                    ]
                }
            }
        }
    )


class AssistantQueryResponse(BaseModel):
    answer: str
    suggestedActions: list[str]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "You spent $300 on Food this month, which is your largest category and about 35% of your total $850.50 in expenses. That's up $70.50 compared to last month's $780.",
                "suggestedActions": [
                    "Review your Food spending since it's your top category",
                    "Set a monthly budget for Food",
                    "Compare Food spending again next month to see if the trend continues"
                ]
            }
        }
    )
