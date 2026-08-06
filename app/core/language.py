from app.schemas.common import Language  # single source of truth for the type

# Re-exported so other modules can do `from app.core.language import Language`
__all__ = ["Language", "get_language_instruction", "get_message"]


# ---- Prompt-building instructions (for LLM calls) ----

LANGUAGE_PROMPT_INSTRUCTIONS: dict[Language, str] = {
    "en": """
Reply in natural, professional English only.
Do not use Khmer.
""",
    "km": """
Reply in natural, everyday Khmer only. Do NOT translate literally.
Sound like a Cambodian explaining finances to a friend.
Keep English category names exactly as provided (never translate them).

Always use these exact terms:
category -> ប្រភេទចំណាយ
expense / spending -> ចំណាយ
income -> ចំណូល
increase -> កើនឡើង
decrease -> ថយចុះ
compared to last month -> បើធៀបនឹងខែមុន
budget -> ថវិកា
total -> សរុប
month -> ខែ
review / check -> ពិនិត្យមើល
set a budget -> កំណត់ថវិកា
""",
}


def get_language_instruction(lang: Language) -> str:
    return LANGUAGE_PROMPT_INSTRUCTIONS[lang]


# ---- Static API response messages (errors, labels, etc.) ----
# Add keys here as you find more strings that need localizing across endpoints.

MESSAGES: dict[str, dict[Language, str]] = {
    "no_data": {
        "en": "No financial data is available for this period.",
        "km": "មិនមានទិន្នន័យហិរញ្ញវត្ថុសម្រាប់រយៈពេលនេះទេ។",
    },
    "invalid_audio": {
        "en": "The uploaded audio file could not be processed.",
        "km": "ឯកសារសំឡេងដែលបានផ្ទុកឡើងមិនអាចដំណើរការបានទេ។",
    },
    "generic_error": {
        "en": "Something went wrong. Please try again.",
        "km": "មានបញ្ហាកើតឡើង។ សូមព្យាយាមម្តងទៀត។",
    },
}


def get_message(key: str, lang: Language) -> str:
    return MESSAGES.get(key, {}).get(lang, MESSAGES.get(key, {}).get("en", key))