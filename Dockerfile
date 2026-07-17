FROM python:3.11-slim

WORKDIR /app

# opencv aur torch ke liye system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-hf.txt .
RUN pip install --no-cache-dir -r requirements-hf.txt

COPY app ./app
COPY models ./models

# Hugging Face Spaces root user allow nahi karta - UID 1000 use karna zaroori hai
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# HF Spaces default port 7860 expect karta hai
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]