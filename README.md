# Receipt & Voice Expense Extractor (FastAPI + Ollama + Whisper)

Extracts structured JSON from receipt images and voice notes, with support for
Khmer + English mixed input.

- **Receipt OCR**: image → `qwen2.5vl` (vision model via Ollama) → structured JSON
- **Voice-to-JSON**: audio → Whisper (Khmer fine-tune) → `qwen2.5` (text model via Ollama) → structured JSON

## Prerequisites

- Python 3.11+ (project tested on 3.14)
- [Ollama](https://ollama.com) installed and running
- `ffmpeg` installed (required by Whisper for audio decoding)
- ~10GB free disk space (models + dependencies)

## Setup steps after cloning

### 1. Install ffmpeg

```bash
brew install ffmpeg          # macOS
# or: sudo apt install ffmpeg  # Ubuntu/Debian
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate    # macOS/Linux
```

### 3. Install Python dependencies

```bash
pip install fastapi uvicorn[standard] httpx pillow python-multipart
pip install faster-whisper
pip install torch transformers ctranslate2   # needed once, for converting the Khmer Whisper model
```

> If you add a `requirements.txt` to the repo, replace this step with `pip install -r requirements.txt`.

### 4. Pull the Ollama models

```bash
ollama pull qwen2.5vl:3b   # vision model, used for receipt images
ollama pull qwen2.5:3b     # text model, used for voice transaction extraction
```

Confirm Ollama is running and can see them:
```bash
ollama list
```

### 5. Convert the Khmer-finetuned Whisper model

Stock Whisper struggles badly with Khmer. This project uses a community
Khmer fine-tune (`seanghay/whisper-small-khmer-v2`), converted to
CTranslate2 format for use with `faster_whisper`:

```bash
ct2-transformers-converter --model seanghay/whisper-small-khmer-v2 --output_dir whisper-small-khmer-v2-ct2
```

This downloads the model from Hugging Face and converts it — only needs to
be done once. Confirm it worked:
```bash
ls whisper-small-khmer-v2-ct2/
# should show model.bin, config.json, vocabulary.json, etc.
```

> `app/services/whisper_service.py` currently points at this folder by a
> relative path — either run the app from the repo root, or update the path
> to an absolute one matching where you ran the conversion.

### 6. Run the server

```bash
uvicorn app.main:app --reload
```

(adjust `app.main:app` to match your actual entrypoint module if different)

### 7. Test it

Open `http://localhost:8000/docs` and try:
- `POST /receipt/scan` — upload a receipt image
- `POST /voice-to-json` — upload a voice recording (Khmer or English)

Or via curl:
```bash
curl -X POST "http://localhost:8000/receipt/scan" -F "file=@/path/to/receipt.jpg"
curl -X POST "http://localhost:8000/voice-to-json" -F "file=@/path/to/audio.m4a"
```

## Notes

- GPU: Ollama uses your GPU automatically if supported (NVIDIA/CUDA or Apple
  Metal). Check with `ollama ps` while a request is running — the
  `PROCESSOR` column shows GPU vs CPU usage.
- `faster_whisper` (Whisper/audio) only accelerates on CUDA GPUs — on Apple
  Silicon it always runs on CPU, this is expected and not a bug.
- Khmer ASR accuracy is a known limitation even with the fine-tuned model
  (~62% WER reported). If accuracy is insufficient for your use case, a
  paid cloud STT provider with dedicated Khmer support (e.g. ElevenLabs
  Scribe, Gladia) is the next step up.