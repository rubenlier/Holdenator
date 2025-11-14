FROM python:3.11-slim

# Minimal system deps; keep image small
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Pip config: no cache; CPU torch wheels from PyTorch index
ENV PIP_NO_CACHE_DIR=1
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

# Hugging Face local/offline behavior
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HOME=/app/hf

WORKDIR /app

# --- Python deps ---
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip && \
    pip install -r /app/requirements.txt

# --- Models (exactly your layout; no restructuring) ---
# Base model: ./gpt2-medium
# LoRA adapters: ./gpt2-lora-out (e.g., adapter-final or phase folders)
COPY gpt2-medium   /app/gpt2-medium
COPY gpt2-lora-out /app/gpt2-lora-out


# --- App code ---
COPY app.py /app/app.py

# Cloud-run style default
ENV PORT=8080
EXPOSE 8080

# Single worker (your app lazy-loads the model; multiple workers would duplicate memory)
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8080","--workers","1"]
