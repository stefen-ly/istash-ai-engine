import json
import re

from app.services.ollama_client import OllamaClient


# ----------------------------------------------------------------------
# Category evidence mapping
#
# Each concept maps to:
#   - aliases: possible category names in the DB (English + Khmer) used
#     to match against `allowed_categories`
#   - type: "EXPENSE" or "INCOME" — which transaction type this concept
#     is valid for, used as a hard constraint
#   - keywords: explicit evidence words/phrases (English + Khmer)
#
# Only title and description count as strong evidence for the keyword
# pre-filter. Merchant name alone is never sufficient — per spec, it is
# weak evidence only, so a merchant-only keyword hit does NOT short-
# circuit the AI call; it's left for the AI's fuller reasoning.
# ----------------------------------------------------------------------
# CATEGORY_CONCEPTS: dict[str, dict] = {
#     "food": {
#         "aliases": {"food", "អាហារ"},
#         "type": "EXPENSE",
#         "keywords": [
#             "coffee", "restaurant", "meal", "meals", "food", "drink", "grocery",
#             "groceries",
#             "កាហ្វេ", "ភោជនីយដ្ឋាន", "ម្ហូប", "បាយ", "អាហារ",
#         ],
#     },
#     "transport": {
#         "aliases": {"transport", "transportation", "ធ្វើដំណើរ"},
#         "type": "EXPENSE",
#         "keywords": [
#             "grab", "passapp", "taxi", "fuel", "gasoline", "bus",
#             "តាក់ស៊ី", "ប្រេង", "ធ្វើដំណើរ",
#         ],
#     },
#     "bills": {
#         "aliases": {"bills", "វិក្កយបត្រ"},
#         "type": "EXPENSE",
#         "keywords": [
#             "electricity", "water", "internet", "phone bill", "rent",
#             "អគ្គិសនី", "ទឹក", "អ៊ីនធឺណិត", "ថ្លៃជួល",
#         ],
#     },
#     "health": {
#         "aliases": {"health", "សុខភាព"},
#         "type": "EXPENSE",
#         "keywords": [
#             "medicine", "doctor", "hospital",
#             "ថ្នាំ", "គ្រូពេទ្យ", "មន្ទីរពេទ្យ",
#         ],
#     },
#     "education": {
#         "aliases": {"education", "ការអប់រំ"},
#         "type": "EXPENSE",
#         "keywords": [
#             "school", "course", "tuition", "book",
#             "សាលា", "វគ្គសិក្សា", "សៀវភៅ",
#         ],
#     },
#     # Salary is deliberately narrow: only explicit payroll-style evidence
#     # counts. A company/merchant/employer name is never sufficient on its
#     # own — this concept is only checked against INCOME candidates.
#     "salary": {
#         "aliases": {"salary", "ប្រាក់ខែ"},
#         "type": "INCOME",
#         "keywords": [
#             "salary", "payroll", "paycheck", "wage", "monthly salary", "bonus",
#             "ប្រាក់ខែ", "ប្រាក់ឈ្នួល", "បើកប្រាក់ខែ",
#         ],
#     },
# }

# OTHER_ALIASES = {"other", "ផ្សេងៗ"}


CATEGORY_CONCEPTS: dict[str, dict] = {
    # -------------------------------------------------------------------------
    # EXPENSES
    # -------------------------------------------------------------------------
    "food": {
        "aliases": {"food", "អាហារ"},
        "type": "EXPENSE",
        "keywords": [
            "coffee", "restaurant", "meal", "meals", "food", "drink", "grocery",
            "groceries", "bakery", "snack", "cafe", "boba", "milk tea", "breakfast",
            "lunch", "dinner", "supermarket", "beverage", "dessert", "fast food",
            "កាហ្វេ", "ភោជនីយដ្ឋាន", "ម្ហូប", "បាយ", "អាហារ", "នំ", "ភេសជ្ជៈ", "តែមុជ", "ផ្សារ"
        ],
    },
    "transport": {
        "aliases": {"transport", "transportation", "ធ្វើដំណើរ"},
        "type": "EXPENSE",
        "keywords": [
            "grab", "passapp", "taxi", "fuel", "gasoline", "bus", "parking",
            "toll", "tuktuk", "motorcycle repair", "oil change", "car wash",
            "mechanic", "subway", "train ticket", "flight ticket", "commute",
            "fare", "auto repair", "tyre repair",
            "តាក់ស៊ី", "ប្រេង", "ធ្វើដំណើរ", "សាំង", "ផ្ញើម៉ូតូ", "ផ្ញើឡាន", "កង់បី", "លាងឡាន"
        ],
    },
    "bills": {
        "aliases": {"bills", "utility", "វិក្កយបត្រ"},
        "type": "EXPENSE",
        "keywords": [
            "electricity", "water", "internet", "phone bill", "rent", "wifi",
            "garbage fee", "cable tv", "mobile topup", "utility", "power bill",
            "water bill", "broadband", "sewerage fee", "apartment rent",
            "house rent", "condo fee", "management fee", "gas cylinder", "phone refill",
            "អគ្គិសនី", "ទឹក", "អ៊ីនធឺណិត", "ថ្លៃជួល", "បញ្ជូលកាត", "សម្រាម"
        ],
    },
    "health": {
        "aliases": {"health", "medical", "សុខភាព"},
        "type": "EXPENSE",
        "keywords": [
            "medicine", "doctor", "hospital", "clinic", "pharmacy", "checkup",
            "dental", "dentist", "vitamins", "medical test", "blood test",
            "optician", "glasses", "contact lenses", "therapy", "first aid",
            "prescription", "surgery", "consultation fee", "supplements",
            "ថ្នាំ", "គ្រូពេទ្យ", "មន្ទីរពេទ្យ", "គ្លីនិក", "ឱសថស្ថាន", "ពេទ្យធ្មេញ", "វីតាមីន"
        ],
    },
    "education": {
        "aliases": {"education", "ការអប់រំ"},
        "type": "EXPENSE",
        "keywords": [
            "school", "course", "tuition", "book", "textbook", "training",
            "workshop", "exam fee", "stationery", "university", "college",
            "academy", "e-learning", "udemy", "coursera", "certification",
            "tutor", "school supplies", "pen", "notebook",
            "សាលា", "វគ្គសិក្សា", "សៀវភៅ", "ថ្លៃសាលា", "ប្រឡង", "សម្ភារៈសិក្សា"
        ],
    },
    "shopping": {
        "aliases": {"shopping", "ការទិញទំនិញ"},
        "type": "EXPENSE",
        "keywords": [
            "clothes", "clothing", "shoes", "shopping", "mall", "fashion",
            "accessories", "cosmetics", "electronics", "gadgets", "apparel",
            "jewelry", "perfume", "handbag", "boutique", "online shopping",
            "e-commerce", "department store", "watch", "sunglasses",
            "ខោអាវ", "ស្បែកជើង", "ទំនិញ", "ផ្សារទំនើប", "ជាវទំនិញ", "គ្រឿងសំអាង", "គ្រឿងអេឡិចត្រូនិក"
        ],
    },
    "personal_care": {
        "aliases": {"personal care", "beauty", "ថែរក្សាសម្ផស្ស"},
        "type": "EXPENSE",
        "keywords": [
            "barber", "haircut", "salon", "spa", "massage", "skincare",
            "makeup", "nail art", "grooming", "toiletries", "shampoo",
            "facial", "waxing", "hair color", "manicure", "pedicure",
            "body lotion", "sunscreen", "deodorant", "hair styling",
            "កាត់សក់", "សាឡូន", "ស្ប៉ា", "ម៉ាស្សា", "ថែរក្សាស្បែក", "ធ្វើក្រចក"
        ],
    },
    "entertainment": {
        "aliases": {"entertainment", "ការកម្សាន្ត"},
        "type": "EXPENSE",
        "keywords": [
            "movie", "cinema", "netflix", "game", "gaming", "concert",
            "karaoke", "party", "bar", "club", "spotify", "steam",
            "bowling", "amusement park", "event ticket", "music streaming",
            "billiards", "pub", "arcade", "playground",
            "ភាពយន្ត", "រោងភាពយន្ត", "ល្បែង", "ការកម្សាន្ត", "ខារ៉ាអូខេ", "កន្លែងរាំ"
        ],
    },
    "travel": {
        "aliases": {"travel", "ដំណើរកម្សាន្ត"},
        "type": "EXPENSE",
        "keywords": [
            "hotel", "flight", "airline", "ticket", "vacation", "trip",
            "resort", "booking", "airbnb", "sightseeing", "tour",
            "cruise", "homestay", "passport fee", "visa fee", "travel insurance",
            "luggage", "travel agent", "souvenir", "excursion",
            "សណ្ឋាគារ", "សំបុត្រយន្តហោះ", "ដំណើរកំសាន្ត", "ការធ្វើដំណើរឆ្ងាយ", "រីសត"
        ],
    },
    "maintenance_repair": {
        "aliases": {"maintenance", "repair", "ការជួសជុល"},
        "type": "EXPENSE",
        "keywords": [
            "repair", "car maintenance", "plumbing", "mechanic", "renovation",
            "appliance repair", "fixing", "home repair", "electrician",
            "handyman", "roof repair", "painting", "car repair", "ac repair",
            "servicing", "spare parts", "hardware store", "pipe repair",
            "wall fix", "furniture repair",
            "ជួសជុល", "ជួសជុលឡាន", "ជាងទឹក", "ជាងភ្លើង", "រៀបចំផ្ទះឡើងវិញ"
        ],
    },
    "subscriptions": {
        "aliases": {"subscriptions", "memberships", "ការជាវប្រចាំ"},
        "type": "EXPENSE",
        "keywords": [
            "subscription", "membership", "cloud storage", "saas", "software",
            "gym membership", "chatgpt", "icloud", "google one", "adobe",
            "youtube premium", "vpn", "domain renewal", "web hosting",
            "magazine subscription", "app subscription", "patreon", "spotify premium",
            "office365", "fitness club",
            "ការជាវ", "សមាជិកភាព", "កន្លែងហាត់ប្រាណ", "កម្មវិធី"
        ],
    },
    "debt_repayment": {
        "aliases": {"debt repayment", "loan payment", "សងបំណុល"},
        "type": "EXPENSE",
        "keywords": [
            "loan", "mortgage", "credit card", "debt", "interest payment",
            "installment", "microfinance", "loan principal", "card settlement",
            "debt settlement", "car loan", "home loan", "student loan",
            "pawnshop", "financing payment", "bank repayment", "credit payment",
            "borrowed money payback", "line of credit", "emi",
            "សងបំណុល", "ប្រាក់កម្ចី", "បង់រំលោះ", "ការប្រាក់", "ឥណទាន"
        ],
    },
    "taxes": {
        "aliases": {"tax", "taxes", "ពន្ធដារ"},
        "type": "EXPENSE",
        "keywords": [
            "tax", "income tax", "property tax", "road tax", "vat", "customs duty",
            "tax penalty", "withholding tax", "corporate tax", "stamp duty",
            "vehicle tax", "land tax", "patent tax", "sales tax", "filing fee",
            "tax audit fee", "import duty", "export duty", "excise tax", "municipal tax",
            "ពន្ធ", "ពន្ធលើប្រាក់ចំណូល", "ពន្ធផ្លូវ", "ពន្ធប្រចាំឆ្នាំ"
        ],
    },
    "investment": {
        "aliases": {"investment", "ការវិនិយោគ"},
        "type": "EXPENSE",
        "keywords": [
            "stock", "stocks", "crypto", "cryptocurrency", "mutual fund",
            "investment", "trading", "shares", "gold", "bonds", "etf",
            "real estate investment", "index fund", "startup investment",
            "gold bullion", "binance", "portfolio purchase", "security deposit",
            "equity", "treasury bill",
            "ការវិនិយោគ", "ភាគហ៊ុន", "រូបិយប័ណ្ណឌីជីថល", "មាស"
        ],
    },
    "insurance": {
        "aliases": {"insurance", "ធានារ៉ាប់រង"},
        "type": "EXPENSE",
        "keywords": [
            "insurance", "premium", "life insurance", "health insurance",
            "car insurance", "property insurance", "travel insurance",
            "fire insurance", "accident insurance", "policy payment",
            "term life", "whole life", "auto insurance", "home insurance",
            "dental insurance", "liability insurance", "business insurance",
            "insurance renewal", "family coverage", "disability insurance",
            "ធានារ៉ាប់រង", "ធានារ៉ាប់រងអាយុជីវិត", "ធានារ៉ាប់រងសុខភាព", "ធានារ៉ាប់រងយានយន្ត"
        ],
    },
    "donation": {
        "aliases": {"donation", "charity", "ការបរិច្ចាគ"},
        "type": "EXPENSE",
        "keywords": [
            "donate", "donation", "charity", "temple offering", "alms",
            "fundraiser", "tip", "offertory", "humanitarian aid", "nonprofit",
            "ngo contribution", "community fund", "disaster relief", "crowdfunding",
            "church offering", "orphanage support", "philanthropy", "beggar tip",
            "monk offering", "tithing",
            "បរិច្ចាគ", "ជំនួយ", "វត្ត", "ធម្មទាន", "ប្រាក់រង្វាន់លើកទឹកចិត្ត"
        ],
    },
    "pet": {
        "aliases": {"pet", "សត្វចិញ្ចឹម"},
        "type": "EXPENSE",
        "keywords": [
            "pet food", "vet", "veterinarian", "pet supplies", "dog food",
            "cat food", "pet grooming", "pet clinic", "dog walking",
            "pet boarding", "pet hotel", "pet toy", "pet litter",
            "pet vaccination", "pet medicine", "aquarium supplies", "fish food",
            "bird food", "pet leash", "pet carrier",
            "សត្វចិញ្ចឹម", "អាហារឆ្កែ", "អាហារឆ្មា", "គ្រូពេទ្យសត្វ", "កាត់រោមសត្វ"
        ],
    },
    "family_support": {
        "aliases": {"family support", "គាំទ្រគ្រួសារ"},
        "type": "EXPENSE",
        "keywords": [
            "send money to family", "remittance", "family support",
            "support parents", "allowance", "childcare", "pocket money",
            "money for kids", "parent allowance", "elderly support",
            "family assistance", "child support", "spouse allowance",
            "relative support", "home remittance", "family aid",
            "parents transfer", "dependent support", "babysitter pay", "nanny fee",
            "ផ្ញើលុយឲ្យគ្រួសារ", "ជួយគ្រួសារ", "ប្រាក់ឧបត្ថម្ភ", "មើលកូន"
        ],
    },

    # -------------------------------------------------------------------------
    # INCOME
    # -------------------------------------------------------------------------
    "salary": {
        "aliases": {"salary", "ប្រាក់ខែ"},
        "type": "INCOME",
        "keywords": [
            "salary", "payroll", "paycheck", "wage", "monthly salary", "bonus",
            "13th month salary", "overtime", "base pay", "net salary",
            "gross salary", "annual bonus", "performance bonus", "incentive pay",
            "employee compensation", "biweekly pay", "stipend pay", "payroll credit",
            "work salary", "direct deposit salary",
            "ប្រាក់ខែ", "ប្រាក់ឈ្នួល", "បើកប្រាក់ខែ", "ប្រាក់លើកទឹកចិត្ត", "ថែមម៉ោង"
        ],
    },
    "business_income": {
        "aliases": {"business income", "ចំណូលអាជីវកម្ម"},
        "type": "INCOME",
        "keywords": [
            "business income", "sales revenue", "shop income", "profit",
            "invoice payment received", "merchant payout", "daily sales",
            "store revenue", "client payment", "business earnings",
            "commercial income", "gross revenue", "retail sales", "wholesale income",
            "trade earnings", "pos payout", "stripe payout", "customer transfer",
            "service revenue", "business proceeds",
            "ចំណូលអាជីវកម្ម", "ចំណូលពីការលក់", "ប្រាក់ចំណេញ", "ការទូទាត់វិក្កយបត្រ"
        ],
    },
    "freelance_income": {
        "aliases": {"freelance income", "ការងារសេរី"},
        "type": "INCOME",
        "keywords": [
            "freelance", "gig", "contract payment", "commission",
            "project payment", "consulting fee", "freelance payout",
            "upwork withdrawal", "fiverr payout", "side hustle",
            "contractor pay", "agency commission", "design fee",
            "development fee", "writing fee", "consultant income",
            "gig earnings", "freelance retainer", "author royalty", "speaker fee",
            "ការងារសេរី", "ការងារកិច្ចសន្យា", "កម្រៃជើងសារ", "ថ្លៃប្រឹក្សាយោបល់"
        ],
    },
    "gift_income": {
        "aliases": {"gift income", "អំណោយ"},
        "type": "INCOME",
        "keywords": [
            "gift", "gift received", "ang pow", "cash gift", "wedding gift",
            "lucky money", "birthday gift", "holiday gift", "monetary gift",
            "red envelope", "graduation gift", "baby shower gift", "present",
            "cash reward", "celebration money", "family gift", "friend transfer",
            "gift money", "prize gift", "blessing money",
            "អំណោយ", "លុយអំណោយ", "ចង្ដាល់", "អាពាហ៍ពិពាហ៍", "អាំងប៉ាវ"
        ],
    },
    "rental_income": {
        "aliases": {"rental income", "ចំណូលពីការជួល"},
        "type": "INCOME",
        "keywords": [
            "rent received", "rental income", "tenant payment", "lease income",
            "room rent income", "property rent", "airbnb earnings", "sublease rent",
            "apartment rent received", "house rent received", "office lease payout",
            "commercial rent", "tenant deposit release", "land lease income",
            "rental yield", "building lease", "car rental earnings", "equipment lease",
            "monthly rent payment", "rental collection",
            "ចំណូលពីការជួល", "ថ្លៃជួលទទួលបាន", "ប្រាក់ជួលបន្ទប់"
        ],
    },
    "investment_income": {
        "aliases": {"investment income", "ចំណូលពីការវិនិយោគ"},
        "type": "INCOME",
        "keywords": [
            "dividend", "interest income", "capital gains", "investment return",
            "crypto profit", "stock yield", "bond interest", "savings interest",
            "staking reward", "mutual fund payout", "share profit", "realized gain",
            "portfolio yield", "payout received", "trust distribution",
            "annuity payout", "deposit interest", "crypto gain", "stock gain",
            "asset gain",
            "ភាគលាភ", "ការប្រាក់", "ចំណេញពីការវិនិយោគ", "ប្រាក់ចំណេញភាគហ៊ុន"
        ],
    },
    "cashback_refund": {
        "aliases": {"cashback", "refund", "ប្រាក់ត្រឡប់មកវិញ"},
        "type": "INCOME",
        "keywords": [
            "cashback", "refund", "reimbursement", "rebate", "reward points",
            "claim payout", "expense reimbursement", "tax refund", "merchant refund",
            "returned order credit", "credit card cashback", "store credit refund",
            "insurance payout refund", "overcharge refund", "travel claim refund",
            "discount reward", "promo cashback", "purchase rebate", "cancellation refund",
            "utility rebate",
            "ប្រាក់ត្រឡប់មកវិញ", "ការសងប្រាក់វិញ", "សំណង", "ប្រាក់សងវិញ"
        ],
    },
    "grants_scholarships": {
        "aliases": {"grant", "scholarship", "អាហារូបករណ៍"},
        "type": "INCOME",
        "keywords": [
            "scholarship", "grant", "stipend", "government subsidy", "fellowship",
            "financial aid", "research grant", "education allowance",
            "academic grant", "study allowance", "university stipend",
            "student aid", "tuition grant", "state aid", "development grant",
            "bursary", "merit stipend", "institutional grant", "sponsorship funds",
            "fellowship payout",
            "អាហារូបករណ៍", "ប្រាក់ឧបត្ថម្ភរដ្ឋ", "ជំនួយហិរញ្ញវត្ថុ"
        ],
    },
}

OTHER_ALIASES = {"other", "ផ្សេងៗ"}


def _normalize_name(name: str) -> str:
    """Lowercase, strip, and collapse internal whitespace for comparison."""
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def _text_contains_keyword(text: str, keyword: str) -> bool:
    """
    Case-insensitive contains check for ASCII keywords; exact substring
    check for Khmer keywords (Khmer has no case).
    """
    if keyword.isascii():
        return keyword.lower() in text.lower()
    return keyword in text


def _keyword_prefilter(
    strong_text: str,
    transaction_type: str,
    candidates: list,
) -> tuple[object, str] | None:
    """
    Attempt to resolve the category from strong keyword evidence alone
    (title + description ONLY — merchant name is excluded here since it
    is weak evidence per spec and must go through full AI reasoning).

    Returns (matched_candidate, matched_keyword) if exactly one concept
    matched, otherwise None (ambiguous or no match -> fall through to AI).
    """
    matches: dict[str, tuple[object, str]] = {}

    for candidate in candidates:
        candidate_norm = _normalize_name(candidate.name)

        for concept, config in CATEGORY_CONCEPTS.items():
            if config["type"] != transaction_type:
                continue
            if candidate_norm not in config["aliases"]:
                continue

            for keyword in config["keywords"]:
                if _text_contains_keyword(strong_text, keyword):
                    matches[concept] = (candidate, keyword)
                    break

    if len(matches) == 1:
        return next(iter(matches.values()))

    return None


def _find_category_by_name(name: str, candidates: list):
    """
    Normalized lookup: case-insensitive, whitespace-collapsed exact match
    first, then a loose contains-match fallback. Works for Khmer and
    English category names.
    """
    if not name:
        return None

    target = _normalize_name(name)

    for c in candidates:
        if _normalize_name(c.name) == target:
            return c

    for c in candidates:
        c_norm = _normalize_name(c.name)
        if target in c_norm or c_norm in target:
            return c

    return None


def _get_other_category(candidates: list):
    return next(
        (c for c in candidates if _normalize_name(c.name) in OTHER_ALIASES),
        candidates[0],
    )


def _is_salary_like(name: str) -> bool:
    return _normalize_name(name) in CATEGORY_CONCEPTS["salary"]["aliases"]


class CategoryService:

    def __init__(self):
        self.client = OllamaClient()

    async def predict_category(
        self,
        transaction_type: str,
        title: str,
        merchant_name: str | None,
        description: str | None,
        allowed_categories,
    ) -> dict:

        transaction_type = transaction_type.upper()

        candidates = [
            c for c in allowed_categories
            if c.categoryType.upper() == transaction_type
        ]

        if not candidates:
            raise ValueError("No categories available for this transaction type")

        # Strong evidence only: title + description. Merchant is
        # deliberately excluded from the pre-filter — it's weak evidence
        # per spec and must go through full AI reasoning, never shortcut.
        strong_text = " ".join(part for part in [title, description] if part)

        # ------------------------------------------------------------
        # 1. Keyword pre-filter — skip the AI call for obvious cases
        #    backed by title/description evidence only
        # ------------------------------------------------------------
        prefilter_result = _keyword_prefilter(strong_text, transaction_type, candidates)
        if prefilter_result is not None:
            matched, keyword = prefilter_result
            return {
                "suggestedCategoryId": matched.id,
                "suggestedCategoryName": matched.name,
                "confidence": 0.97,
                "reason": f"Contains '{keyword}', matching {matched.name}.",
                "modelVersion": "keyword-prefilter",
            }

        # ------------------------------------------------------------
        # 2. AI classification for anything not resolved by keywords
        # ------------------------------------------------------------
        category_names = "\n".join(f"- {c.name}" for c in candidates)

        prompt = f"""
You are a strict financial transaction classifier for a Cambodian expense
app. You are NOT a chatbot. This is a financial application — an
incorrect category is worse than answering "Other". Prefer uncertainty
over hallucination.

The transaction text may be in Khmer, English, or mixed Khmer and
English. Read and understand Khmer text directly.

==================================================
CORE PRINCIPLE
==================================================

NEVER infer facts that are not explicitly present in the text.

A merchant/company name does NOT mean Salary or income.
A person's name does NOT mean salary.
A large amount does NOT mean salary.
Missing or vague information must NOT be guessed — select "Other" instead.

==================================================
1. TRANSACTION TYPE IS A HARD CONSTRAINT
==================================================

Transaction type: {transaction_type}

You may ONLY select a category from the ALLOWED CATEGORIES list below.
Never select a category that conflicts with the transaction type.

==================================================
2. EVIDENCE WEIGHT
==================================================

Title: strong evidence.
Description: strong evidence.
Merchant name: weak evidence ONLY. Never classify based on merchant
name alone.

Example:
Type: EXPENSE
Merchant: "ABC Company Ltd"
Correct category_name: Other
Incorrect category_name: Salary
Correct reason: "មិនមានព័ត៌មានបញ្ជាក់អំពីប្រាក់ខែ ឬចំណូល"

==================================================
3. SALARY RULES (INCOME transactions only)
==================================================

Only select Salary if the text explicitly contains one of:
English: salary, payroll, paycheck, wage, monthly salary, bonus
Khmer: ប្រាក់ខែ, ប្រាក់ឈ្នួល, បើកប្រាក់ខែ

Do NOT select Salary because a company name, employer name, or a
transfer from a company exists.

Example:
"Received salary from ABC Company" => Salary
"Paid ABC Company" => NOT Salary

==================================================
4. REASON RULES
==================================================

The reason must describe ONLY the evidence actually found in the text —
a specific word or phrase. Never state or imply an assumption.

Allowed: "Contains 'coffee', matching Food category"
Not allowed: "ABC Company is a salary company" (no such evidence exists)

Use Khmer if the transaction text was mostly Khmer, otherwise English.

==================================================
5. CONFIDENCE RULES
==================================================

Confidence must reflect evidence strength, not certainty of tone:
0.95-1.0: explicit keyword match in title or description.
0.7-0.9: strong contextual evidence, but not a direct keyword.
0.4-0.6: weak evidence (e.g. only merchant name suggests it).
0.1-0.3: no clear evidence — this should normally mean category_name
         is "Other".

Never output 1.0 confidence without explicit keyword evidence.

==================================================
TRANSACTION
==================================================

Title: {title}
Merchant: {merchant_name or "N/A"}
Description: {description or "N/A"}

==================================================
ALLOWED CATEGORIES
==================================================

{category_names}

==================================================
OUTPUT
==================================================

Return ONLY this JSON, no markdown, no extra text, no extra fields:

{{
    "category_name": "",
    "confidence": 0.0,
    "reason": ""
}}

category_name MUST exactly match one of the allowed categories above.
"""

        raw = await self.client.generate(
            prompt,
            model=self.client.text_model,
            temperature=0,
            top_p=0.1,
        )

        try:
            result = json.loads(self.client.clean_json(raw))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw}"
            )

        return self._validate_ai_result(result, transaction_type, candidates)

    # ------------------------------------------------------------------
    # Backend validation — never trust the AI's output directly.
    #
    #   1. Validate JSON            -> handled by caller (json.loads above)
    #   2. Validate category exists -> _find_category_by_name
    #   3. Validate type match      -> _is_salary_like / concept type check
    #   4. Validate confidence range-> clamp(0, 1)
    #   5. Reject impossible result -> fall back to "Other", confidence 0.1
    # ------------------------------------------------------------------
    def _validate_ai_result(
        self,
        result: dict,
        transaction_type: str,
        candidates: list,
    ) -> dict:
        predicted_name = str(result.get("category_name", "")).strip()
        reason = str(result.get("reason", "")).strip() or "Category predicted by AI."

        try:
            confidence = float(result.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        # Hard rule: EXPENSE can never be Salary, no matter what the
        # model said or how confident it claimed to be.
        if transaction_type == "EXPENSE" and _is_salary_like(predicted_name):
            other = _get_other_category(candidates)
            return {
                "suggestedCategoryId": other.id,
                "suggestedCategoryName": other.name,
                "confidence": 0.1,
                "reason": "Category conflicts with expense transaction type",
                "modelVersion": self.client.text_model,
            }

        matched = _find_category_by_name(predicted_name, candidates)

        if matched is None:
            # Category doesn't exist in the allowed list at all —
            # reject the prediction rather than guess.
            other = _get_other_category(candidates)
            return {
                "suggestedCategoryId": other.id,
                "suggestedCategoryName": other.name,
                "confidence": 0.1,
                "reason": "AI category not in allowed list; no confident match found",
                "modelVersion": self.client.text_model,
            }

        return {
            "suggestedCategoryId": matched.id,
            "suggestedCategoryName": matched.name,
            "confidence": confidence,
            "reason": reason,
            "modelVersion": self.client.text_model,
        }