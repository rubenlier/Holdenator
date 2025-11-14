#!/usr/bin/env python
# app.py — FastAPI server for local GPT-2 + LoRA; only 'prompt' is dynamic.

import os, re, glob, threading, torch, time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

import json
import tempfile
from datetime import datetime, timezone



USAGE_LIMIT = 50
USAGE_FILE = os.path.join(tempfile.gettempdir(), "api_usage_weekly.json")
USAGE_LOCK = threading.Lock()


def _week_key():
    """
    ISO week key like '2025-W45' (ISO weeks start on Monday).
    Uses UTC so it's consistent on Cloud Run / anywhere.
    """
    now = datetime.now(timezone.utc).isocalendar()  # (year, week, weekday)
    return f"{now.year}-W{now.week:02d}"


def _load_usage_state():
    """
    Load current usage state from USAGE_FILE.
    If file missing or week changed, reset to count=0 for current week.
    """
    try:
        with open(USAGE_FILE, "r") as f:
            data = json.load(f)
    except Exception:
        data = {"period": _week_key(), "count": 0}

    if data.get("period") != _week_key():
        # New week → reset counter
        data = {"period": _week_key(), "count": 0}

    return data


def _save_usage_state(data):
    try:
        os.makedirs(os.path.dirname(USAGE_FILE), exist_ok=True)
        with open(USAGE_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        # If saving fails, we don't want to crash the whole API
        pass



def increment_usage_or_block(service="holden-hcaulfield-medium"):
    """
    Increments the weekly counter; raises 429 if limit reached.
    Works with max-instances=1 & concurrency=1.
    """
    with USAGE_LOCK:
        data = _load_usage_state()
        current = data.get("count", 0)

        if current >= USAGE_LIMIT:
            raise HTTPException(status_code=429, detail="Weekly usage limit reached")

        data["count"] = current + 1
        data["service"] = service
        data["limit"] = USAGE_LIMIT
        _save_usage_state(data)






# ===== Fixed config (only paths changed) =====
BASE_LOCAL_DIR  = "./gpt2-medium"  # <- your GPT-2 Medium folder
LORA_BASE_DIR   = "./gpt2-lora-out"                # <- keep your existing LoRA root
MERGE_ADAPTERS  = True                             # fold LoRA into base for faster inference
MAX_NEW_TOKENS  = 300
TEMPERATURE     = 0.8
TOP_P           = 0.9
# =============================================

app = FastAPI(title="GPT-2 + LoRA API (fixed params)")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   
    allow_methods=["*"],
    allow_headers=["*"],
)

_device = "cuda" if torch.cuda.is_available() else "cpu"
_dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

_tokenizer = None
_model = None
_init_lock = threading.Lock()

class GenerateRequest(BaseModel):
    prompt: str

def find_latest_lora_dir(base: str) -> str:
    """
    Robust LoRA dir discovery:
    1) If 'base' itself contains adapter_config.json → return base
    2) Prefer 'adapter-final' subdir if it exists
    3) Fallback to your old pattern: {base}-phase*
    4) Otherwise, search recursively for any dir with adapter_config.json,
       return the most recently modified one
    """
    # (1) base itself is the adapter dir?
    if os.path.isfile(os.path.join(base, "adapter_config.json")):
        return base

    # (2) explicit adapter-final subdir
    cand = os.path.join(base, "adapter-final")
    if os.path.isfile(os.path.join(cand, "adapter_config.json")):
        return cand

    # (3) your old '...-phase*' convention
    phase_dirs = sorted(
        glob.glob(f"{base}-phase*"),
        key=lambda p: int(re.sub(r".*phase", "", p)) if re.search(r"phase(\d+)$", p) else -1,
        reverse=True
    )
    for d in phase_dirs:
        if os.path.isfile(os.path.join(d, "adapter_config.json")):
            return d

    # (4) last-resort: deepest recent match under base
    matches = []
    for path in glob.glob(os.path.join(base, "**", "adapter_config.json"), recursive=True):
        d = os.path.dirname(path)
        try:
            mtime = os.path.getmtime(path)
        except Exception:
            mtime = 0
        matches.append((mtime, d))
    if matches:
        matches.sort(reverse=True)
        return matches[0][1]

    # If nothing found, just return base (will fail with clear error later)
    return base

def cut_after_four_periods(text: str) -> str:
    # Keep periods; return ~four sentences (split keeps delimiters).
    parts = re.split(r'(?<=\.)', text)
    return (''.join(parts[:8]) if len(parts) >= 8 else text).strip()

def _assert_dir(d: str, label: str):
    if not os.path.isdir(d):
        raise RuntimeError(f"{label} not found at: {d}")

def _load_model_once():
    global _tokenizer, _model
    if _model is not None and _tokenizer is not None:
        return

    with _init_lock:
        if _model is not None and _tokenizer is not None:
            return

        # --- sanity checks on local folders ---
        _assert_dir(BASE_LOCAL_DIR, "BASE_LOCAL_DIR (base model)")
        lora_dir = find_latest_lora_dir(LORA_BASE_DIR)
        _assert_dir(lora_dir, "LoRA dir")

        # --- tokenizer (robust: try fast, fall back to slow) ---
        try:
            tok = AutoTokenizer.from_pretrained(
                BASE_LOCAL_DIR,
                local_files_only=True
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(
                BASE_LOCAL_DIR,
                use_fast=False,
                local_files_only=True
            )

        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        # --- base model (keep your dtype kwarg exactly as you prefer) ---
        base = AutoModelForCausalLM.from_pretrained(
            BASE_LOCAL_DIR,
            torch_dtype=_dtype,              # <— intentionally kept as requested
            local_files_only=True
        ).to(_device)

        # --- LoRA adapters ---
        try:
            from peft import PeftModel
        except ImportError as e:
            raise RuntimeError("PEFT not installed. Add 'peft' to requirements.txt") from e

        try:
            model = PeftModel.from_pretrained(base, lora_dir, local_files_only=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load LoRA adapters from '{lora_dir}': {e}") from e

        if MERGE_ADAPTERS:
            model = model.merge_and_unload()

        model.config.pad_token_id = tok.pad_token_id
        model.config.eos_token_id = tok.eos_token_id
        model.eval()

        _tokenizer = tok
        _model = model

# NOTE: Do NOT load on startup. Cloud Run health-checks pass faster when we lazy-load.
# @app.on_event("startup")
# def _startup():
#     _load_model_once()

@app.get("/health")
def health():
    # Lightweight health for Cloud Run startup probe.
    return {"status": "ok", "device": _device, "loaded": bool(_model is not None)}

@app.get("/ready")
def ready():
    # Heavier readiness: triggers load if not yet loaded.
    try:
        _load_model_once()
        return {"ready": True, "device": _device}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Load error: {e}")

@app.post("/generate")
def generate(req: GenerateRequest):
    increment_usage_or_block()
    _load_model_once()
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not initialized.")

    enc = _tokenizer(req.prompt, return_tensors="pt")
    try:
        enc = enc.to(_device)  # works on recent transformers
    except AttributeError:
        for k, v in enc.items():
            if torch.is_tensor(v):
                enc[k] = v.to(_device)

    with torch.no_grad():
        out = _model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            eos_token_id=_tokenizer.eos_token_id,
            pad_token_id=_tokenizer.pad_token_id,
        )

    raw = _tokenizer.decode(out[0], skip_special_tokens=True)
    return {"text": cut_after_four_periods(raw)}


@app.get("/debug/usage_week")
def debug_usage_week():
    try:
        data = _load_usage_state()
        return data
    except Exception:
        return {"count": 0, "period": _week_key()}


@app.get("/debug/imports")
def debug_imports():
    import sys
    try:
        import peft, transformers, torch
        return {
            "python": sys.version,
            "peft": getattr(peft, "__version__", "unknown"),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/debug/ls")
def debug_ls():
    import os
    lora_dir = find_latest_lora_dir(LORA_BASE_DIR)
    return {
        "base_dir": BASE_LOCAL_DIR,
        "base_files": sorted(os.listdir(BASE_LOCAL_DIR)) if os.path.isdir(BASE_LOCAL_DIR) else "MISSING",
        "lora_dir": lora_dir,
        "lora_files": sorted(os.listdir(lora_dir)) if os.path.isdir(lora_dir) else "MISSING",
    }
