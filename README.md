# AI Receipt OCR Engine

An AI-powered receipt processing service built with **FastAPI** and **Qwen3-VL-32B** via **OpenRouter**. The system extracts structured receipt information directly from receipt images without using traditional OCR engines such as Tesseract.

The extracted data can also be analyzed to predict the most appropriate expense category based on a list of allowed categories.

---

## Features

- 📷 AI-powered receipt understanding
- 🤖 Qwen3-VL-32B vision-language model
- 🤖 qwen/qwen-2.5-7b-instruct for 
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
│   └── category.py
│
├── core/
│   └── config.py
│
├── schemas/
│   ├── receipt.py
│   └── category.py
│
├── services/
│   ├── receipt_service.py
│   ├── category_service.py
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
OPENROUTER_API_KEY=your_api_key
VISION_MODEL=qwen/qwen3-vl-32b-instruct
```

---

## Running the Project

```bash
uvicorn app.main:app --reload
```

Server:

```
http://localhost:8000
```

Swagger:

```
http://localhost:8000/docs
```

---

## API Endpoints

### Scan Receipt

```
POST /receipt/scan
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
POST /category/predict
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