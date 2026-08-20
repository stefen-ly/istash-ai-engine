# AI Receipt OCR Engine

An AI-powered receipt processing service built with **FastAPI** and **Qwen3-VL-32B** via **OpenRouter**. The system extracts structured receipt information directly from receipt images without using traditional OCR engines such as Tesseract.

The extracted data can also be analyzed to predict the most appropriate expense category based on a list of allowed categories.

---

## Features

- 📷 AI-powered receipt understanding
- 🤖 Qwen3-VL-32B vision-language model
- 🤖 qwen/qwen-2.5-7b-instruct for category prediction
- 🌐 OpenRouter API integration
- 🌏 Khmer and English receipt support
- 📄 Structured JSON extraction
- 🏷️ Expense category prediction
- ⚡ FastAPI REST API
- 📚 Interactive Swagger API documentation

---

## Technology Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI |
| AI Model | Qwen3-VL-32B |
| AI Provider | OpenRouter |
| Validation | Pydantic |
| HTTP Client | httpx |
| Image Processing | Pillow |
| Server | Uvicorn |

---

## Architecture

```
                +--------------------+
                |      Client        |
                +---------+----------+
                          |
                          |
                 Upload Receipt Image
                          |
                          ▼
                +--------------------+
                |      FastAPI       |
                +---------+----------+
                          |
          Image Validation & Processing
                          |
                          ▼
                +--------------------+
                |    OpenRouter API  |
                +---------+----------+
                          |
                 Qwen3-VL-32B Model
                          |
                          ▼
              Structured Receipt JSON
                          |
                          ▼
              Category Prediction Engine
                          |
                          ▼
                    JSON Response
```

---

## Project Structure

```
app/
├── api/
│   ├── receipt.py
│   ├── category.py
│   ├── voice_to_text.py
│   ├── assistant_router.py
│   └── recommendation_router.py
│
├── core/
│   ├── config.py
│   └── security.py
│
├── schemas/
│   ├── receipt.py
│   └── category.py
│
├── services/
│   ├── receipt_service.py
│   ├── category_service.py
│   ├── voice_service.py
│   └── openrouter_client.py
│
├── utils/
│
└── main.py
```

---

## Prerequisites

- Python 3.11+
- OpenRouter API Key

---

## Installation

Clone the repository

```bash
git clone <repository-url>

cd <repository-name>
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

macOS/Linux

```bash
source .venv/bin/activate
```

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file.

```env
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5435/dbname
OPENROUTER_API_KEY=your_api_key
VISION_MODEL=qwen/qwen3-vl-32b-instruct
INTERNAL_API_KEY=your_generated_secret
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
INTERNAL_AI_API_KEY=your_separate_internal_ai_secret
AI_REQUEST_TIMEOUT_SECONDS=60
CORS_ORIGINS=["*"]
ENV=development
```

`CORS_ORIGINS=["*"]` is fine for local dev. In production, set it to the
actual calling origin(s), e.g. `CORS_ORIGINS=["https://your-spring-service.example.com"]`
-- with the wildcard, the app now disables `allow_credentials` automatically
(browsers reject that combination anyway), so anything relying on
credentialed cross-origin requests needs a real origin list here.

Generate a secure `INTERNAL_API_KEY`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Use a separately generated value for `INTERNAL_AI_API_KEY`. Never commit either
secret.

---

## Running the Project

```bash
uvicorn app.main:app --reload --port 8081
```

Server:

```
http://localhost:8081
```

Swagger:

```
http://localhost:8081/docs
```

Health check:

```
http://localhost:8081/health
```

---

## API Endpoints

### AI Internal Generation API

`POST /internal/v1/ai/generate` is the internal Spring Boot → FastAPI structured
AI generation endpoint. It requires:

```text
X-Internal-Api-Key: <INTERNAL_AI_API_KEY>
```

Spring sends rendered `systemPrompt` and `userPrompt` values and optional safe
generation settings. The legacy `outputSchema` request field remains accepted for
compatibility, but this endpoint no longer delegates its transport contract to the
model. FastAPI asks Ollama for generated content, preserves non-empty plain text,
and serializes JSON objects or arrays without enforcing Spring's business schema.
The complete generated content is always returned as a string at
`content.response.result` with model metadata.
FastAPI does not authenticate frontend users or query, calculate, or modify user
finance data; Spring remains the source of truth and performs authoritative output
schema validation.

```bash
curl -X POST http://localhost:8081/internal/v1/ai/generate \
  -H "Content-Type: application/json" \
  -H "X-Internal-Api-Key: YOUR_LOCAL_INTERNAL_KEY" \
  -d '{
    "systemPrompt": "You are a helpful personal finance assistant.",
    "userPrompt": "Explain what a budget is.",
    "modelName": null,
    "generationConfig": {
      "temperature": 0.3,
      "top_p": 0.9,
      "max_tokens": 500
    }
  }'
```

Successful responses use one language-independent structure:

```json
{
  "content": {
    "response": {
      "code": 200,
      "result": "A generated answer"
    }
  },
  "model": "qwen2.5:7b",
  "finishReason": "stop"
}
```

Khmer requests are inferred from Khmer text (or an explicit Khmer instruction),
receive Cambodian Khmer style guidance, and use conservative generation defaults.
Obvious greeting-only requests are answered briefly. If a generated Khmer answer
is empty, mostly English, corrupted, repetitive, or a provider failure message,
FastAPI makes at most one stricter retry before returning a controlled error.

### Scan Receipt

```
POST /api/v1/receipt/scan
```

Uploads a receipt image and returns structured receipt information.

Supported formats:

- JPG
- JPEG
- PNG
- WEBP

---

### Predict Category

```
POST /api/v1/category/predict
```

Predicts the most appropriate category using transaction information and a list of allowed categories.

---

## Example Response

```json
{
  "merchant": "Lucky Supermarket",
  "date": "2026-07-30",
  "time": "14:18",
  "currency": "KHR",
  "subtotal": 28500,
  "tax": null,
  "discount": null,
  "total": 28500,
  "payment_method": "ABA",
  "items": [
    {
      "name": "Milk",
      "quantity": 2,
      "price": 6500
    }
  ]
}
```

---

## Performance

Typical processing time:

| Step | Time |
|------|------|
| Image Upload | <0.5 sec |
| AI Inference | 1–3 sec |
| JSON Parsing | <0.1 sec |

Average response time:

**≈2–4 seconds**

(depending on image quality and OpenRouter latency)

---

## Integration Guide for Spring Boot (Backend-to-Backend)

This service is called by Spring Boot as an internal service — not directly by browsers. All requests must be authenticated with a shared API key.

### 1. Connection Details

| Item | Value |
|------|-------|
| Base URL (local) | `http://localhost:8081` |
| Base URL (prod) | *(internal service URL — provided separately)* |
| Auth method | API Key via header |
| Header name | `X-API-Key` |

> The API key value is shared securely (not committed to any repo or chat) — request it from the backend owner.

### 2. Authentication

Every request under `/api/v1/**` requires the header:

```
X-API-Key: <shared-secret>
```

Requests missing or with an invalid key receive:

```json
// 401 Unauthorized
{
  "detail": "Invalid API key"
}
```

The `/health` endpoint is the only exception — no auth required, safe for load balancer / readiness probes.

### 3. Available Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/health` | Liveness check (no auth) |
| POST | `/api/v1/receipt/scan` | Upload receipt image, get structured JSON |
| POST | `/api/v1/category/predict` | Predict expense category |
| POST | `/api/v1/voice/*` | Voice-to-transaction extraction |
| GET/POST | `/api/v1/assistant/*` | Assistant endpoints |
| GET/POST | `/api/v1/recommendation/*` | Recommendation endpoints |

Full schema and live testing: **`http://localhost:8081/docs`** (Swagger UI)
Machine-readable spec for code/DTO generation: **`http://localhost:8081/openapi.json`**

### 4. Example Request (curl)

```bash
curl -X POST http://localhost:8081/api/v1/receipt/scan \
  -H "X-API-Key: your-secret-here" \
  -F "file=@receipt.jpg"
```

### 5. Example Spring Boot Client (WebClient)

```java
@Configuration
public class FastApiClientConfig {

    @Value("${fastapi.base-url}")
    private String baseUrl;

    @Value("${fastapi.api-key}")
    private String apiKey;

    @Bean
    public WebClient fastApiWebClient() {
        return WebClient.builder()
            .baseUrl(baseUrl)
            .defaultHeader("X-API-Key", apiKey)
            .build();
    }
}
```

```yaml
# application.yml
fastapi:
  base-url: http://localhost:8081
  api-key: ${FASTAPI_INTERNAL_API_KEY}
```

```java
@Service
public class ReceiptClient {

    private final WebClient webClient;

    public ReceiptClient(WebClient fastApiWebClient) {
        this.webClient = fastApiWebClient;
    }

    public ReceiptDto scanReceipt(MultipartFile file) {
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("file", file.getResource());

        return webClient.post()
            .uri("/api/v1/receipt/scan")
            .contentType(MediaType.MULTIPART_FORM_DATA)
            .body(BodyInserters.fromMultipartData(builder.build()))
            .retrieve()
            .bodyToMono(ReceiptDto.class)
            .block();
    }
}
```

### 6. Error Response Format

All errors follow a consistent shape:

```json
{
  "detail": "message describing the error"
}
```

| Status | Meaning |
|--------|---------|
| 401 | Missing/invalid `X-API-Key` |
| 422 | Validation error (bad request body/params) |
| 500 | Unhandled server error (logged server-side) |

### 7. Timeouts (recommended on Spring's side)

AI inference (`/receipt/scan`) typically takes **2–4 seconds**. Configure client timeouts accordingly:

```java
HttpClient httpClient = HttpClient.create()
    .responseTimeout(Duration.ofSeconds(10)); // buffer above the ~2-4s typical latency

WebClient.builder()
    .clientConnector(new ReactorClientHttpConnector(httpClient))
    ...
```

### 8. Notes

- This service does not manage authentication/authorization for end users — that responsibility stays with Spring Boot. The API key only verifies the request originates from a trusted service.
- Response fields are defined by each endpoint's Pydantic schema — check `/openapi.json` for the exact current shape before writing DTOs, since fields may evolve.
- Networking: for production, prefer an internal service URL (VPC/cluster-internal DNS) over exposing this service on the public internet.

---

## Future Improvements

- Confidence score for extracted fields
- Multi-page receipt support
- Batch receipt processing
- Multi-currency normalization
- Receipt history database
- Receipt duplicate detection

---

## License

MIT License
