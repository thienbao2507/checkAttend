# Dockerfile
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Ho_Chi_Minh

# System deps cho OpenCV, mediapipe, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    tzdata \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài Python deps
COPY requirements.txt .
RUN python -m pip install --upgrade pip setuptools wheel \
 && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy source
COPY app.py process.py ./
# Copy models (pt/h5) vào image
COPY models/ ./models/


# Thư mục kết quả & models (trống)
RUN mkdir -p /app/check /app/models && touch /app/models/.keep

# Biến môi trường cho app
ENV MODEL_DIR=/app/models \
    CHECK_DIR=/app/check \
    PORT=5000

EXPOSE 5000

# Healthcheck đơn giản hit /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,os,sys; u=f'http://127.0.0.1:{os.environ.get(\"PORT\",\"5000\")}/health'; sys.exit(0 if urllib.request.urlopen(u,timeout=3).status==200 else 1)"


CMD ["python", "app.py"]
