FROM python:3.12-slim

# System deps required by Playwright's Chromium
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python packages first (layer cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Chromium + all its system dependencies in one step
RUN playwright install --with-deps chromium

# Copy source code
COPY . .

# Persistent data lives under /data so Railway can mount a volume there
ENV CHROMA_PATH=/data/chroma_db
ENV DOCUMENTS_DIR=/data/documents
ENV RAW_DATA_DIR=/data/raw_data

RUN mkdir -p /data/chroma_db /data/documents /data/raw_data

EXPOSE 8000

# Railway injects $PORT; fall back to 8000 locally
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
