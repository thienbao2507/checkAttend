FROM python:3.10-slim

ENV PYTHONDONOTWRITEBYTECODE=1 \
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
# Copy models (pt/hs) vào image
COPY models/ ./models/

# Thư mục kết quả & models (trống)
RUN mkdir -p /app/check /app/models /app/logs && touch /app/models/.keep

# Biến môi trường cho app
ENV MODEL_DIR=/app/models \
    CHECK_DIR=/app/check \
    PORT=5000 \
    GUNICORN_WORKERS=3 \
    GUNICORN_THREADS=4

EXPOSE 5000

# Healthcheck đơn giản hit /health
HEALTHCHECK --start-period=120s --interval=30s --timeout=5s --retries=5 \
    CMD python -c "import urllib.request,os,sys; u=f'http://127.0.0.1:{os.environ.get(\"PORT\",\"5000\")}/health'; sys.exit(0 if urllib.request.urlopen(u,timeout=3).status==200 else 1)"

# Cài gunicorn (nếu requirements.txt không có gunicorn)
RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir gunicorn \
    && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# CMD production: sử dụng gunicorn + gthread
CMD ["gunicorn", "-w", "3", "-k", "gthread", "--threads", "4", "-b", "0.0.0.0:5000", "app:app"]
