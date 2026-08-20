# Use the official Python image as the base
# Matches the local dev Python version (3.14) that requirements.txt was frozen from --
# several pinned packages (numpy, ctranslate2, av, onnxruntime) ship version-specific
# wheels, so this needs to line up with what was actually tested locally.
FROM python:3.14-slim

# ffmpeg: needed by faster-whisper/av for reliable audio decoding
# tesseract-ocr + khm/eng data: local ground-truth text extraction for
# receipt OCR (Khmer + English) ahead of the cloud vision model
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    tesseract-ocr \
    tesseract-ocr-khm \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The playwright pip package only installs the Python driver -- the actual
# Chromium binary pdf_service.py launches has to be fetched separately.
RUN playwright install --with-deps chromium

# Copy the FastAPI app files (excludes anything in .dockerignore, e.g. .env, .venv, uploads)
COPY . .

# Expose port 8000 to the outside world
EXPOSE 8000

# Run the FastAPI app with Uvicorn
# Railway sets $PORT dynamically -- fall back to 8000 for local/docker-compose use
# Using sh -c so ${PORT:-8000} still gets expanded, while keeping JSON-array form
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]