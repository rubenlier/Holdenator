#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
# prepare_dataset.py
import os
from itertools import chain
from datasets import Dataset
from transformers import AutoTokenizer

# ---------------- config ----------------
INPUT_TXT   = "catcher_clean.txt"   # your plain-text file

BASE_MODEL = "/home/rlier/holdenator/hf-local/models/gpt2-medium"  # absolute path


BLOCK_SIZE  = 512                   # training sequence length
VAL_RATIO   = 0.10                  # fraction for validation
OUT_DIR     = "holden_ds"           # output dataset folder
SEED        = 42
# ---------------------------------------

# ---- Load raw text ----
assert os.path.exists(INPUT_TXT), f"{INPUT_TXT} not found."
with open(INPUT_TXT, "r", encoding="utf-8") as f:
    text = f.read()

# ---- Initialize tokenizer ----
tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
tok.pad_token = tok.eos_token

# ---- Tokenize entire text (no truncation yet) ----
def tokenize_fn(examples):
    enc = tok(examples["text"], add_special_tokens=False)
    return {"input_ids": enc["input_ids"]}

raw_ds   = Dataset.from_dict({"text": [text]})
tok_ds   = raw_ds.map(tokenize_fn, remove_columns=["text"])

# ---- Pack into fixed-size blocks ----
def pack_blocks(examples):
    all_ids = list(chain.from_iterable(examples["input_ids"]))
    blocks = [all_ids[i:i+BLOCK_SIZE] for i in range(0, len(all_ids), BLOCK_SIZE)]
    blocks = [b for b in blocks if len(b) == BLOCK_SIZE]  # drop remainder
    return {"input_ids": blocks, "attention_mask": [[1]*BLOCK_SIZE]*len(blocks)}

packed = tok_ds.map(pack_blocks, batched=True, remove_columns=["input_ids"])

# Keep only the essentials
packed = packed.remove_columns([c for c in packed.column_names if c not in ["input_ids","attention_mask"]])

# ---- Random split over blocks ----
splits = packed.train_test_split(test_size=VAL_RATIO, seed=SEED)
train_ds, val_ds = splits["train"], splits["test"]

print(f"\nRandomized split: {len(train_ds)} train blocks, {len(val_ds)} val blocks.")

# ---- Save ----
os.makedirs(OUT_DIR, exist_ok=True)
train_ds.save_to_disk(os.path.join(OUT_DIR, "train"))
val_ds.save_to_disk(os.path.join(OUT_DIR, "val"))

print(f"✅ Dataset saved to '{OUT_DIR}'")
print(f"Train blocks: {len(train_ds):,} | Val blocks: {len(val_ds):,}")
print("Example token count per block:", len(train_ds[0]['input_ids']))
print("Columns:", train_ds.column_names)



#!/usr/bin/env python
# inspect_dataset.py
import os, random
from datasets import load_from_disk
from transformers import AutoTokenizer

# Paths and model name (adjust if different)
DATASET_DIR = "holden_ds"


BASE_MODEL = "/home/rlier/holdenator/hf-local/models/gpt2-medium"  # absolute path


# Load tokenizer and datasets
tok = AutoTokenizer.from_pretrained(BASE_MODEL,local_files_only=True)
tok.pad_token = tok.eos_token

train_ds = load_from_disk(os.path.join(DATASET_DIR, "train"))
val_ds   = load_from_disk(os.path.join(DATASET_DIR, "val"))

# Print basic info
print("========== Dataset info ==========")
print(f"Training set: {len(train_ds):,} sequences")
print(f"Validation set: {len(val_ds):,} sequences")

# Peek at one random example from training
i = random.randrange(len(train_ds))
example = train_ds[i]
ids = example["input_ids"]

print("\nSample index:", i)
print("Token count:", len(ids))
print("First 10 token IDs:", ids[:10])
print("\nDecoded text:\n" + tok.decode(ids, skip_special_tokens=False))

# (Optional) show average token length across the dataset
avg_train_len = sum(len(x["input_ids"]) for x in train_ds) / len(train_ds)
avg_val_len   = sum(len(x["input_ids"]) for x in val_ds) / len(val_ds)
print(f"\nAverage training sequence length: {avg_train_len:.1f} tokens")
print(f"Average validation sequence length: {avg_val_len:.1f} tokens")
print("==================================")


#!/usr/bin/env python
# finetune_lora.py
import os, math, torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments,
    DataCollatorForLanguageModeling, set_seed
)
from peft import LoraConfig, get_peft_model

# -------------- config ----------------


BASE_MODEL = "/home/rlier/holdenator/hf-local/models/gpt2-medium"  # absolute path


DATASET_DIR    = "holden_ds"
OUT_DIR        = "gpt2-lora-out"
LR             = 1e-4
EPOCHS         = 5
BATCH_PER_DEV  = 2
GRAD_ACCUM     = 16
WEIGHT_DECAY   = 0.01
DROPOUT        = 0.05
RANK           = 16
SCHEDULER      = "cosine"       # if your transformers is very old and errors, remove this line
WARMUP_RATIO   = 0.03
SEED           = 42
PAD_TO_MULT_OF = 8
NUM_WORKERS    = 0              # Windows-friendly
# --------------------------------------

set_seed(SEED)

# Tokenizer
tok = AutoTokenizer.from_pretrained(BASE_MODEL,local_files_only=True)
tok.pad_token = tok.eos_token

# Data (ensure no stray labels)
train_ds = load_from_disk(os.path.join(DATASET_DIR, "train"))
val_ds   = load_from_disk(os.path.join(DATASET_DIR, "val"))
for name in ("labels","label"):
    if name in train_ds.column_names:
        train_ds = train_ds.remove_columns(name)
    if name in val_ds.column_names:
        val_ds = val_ds.remove_columns(name)

# Base model
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL,local_files_only=True)
model.config.pad_token_id = tok.eos_token_id
model.config.use_cache = False  # plays nice with grad checkpointing

# LoRA targets
targets = ["c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]

peft_cfg = LoraConfig(
    r=RANK,
    lora_alpha=2 * RANK,
    lora_dropout=DROPOUT,
    target_modules=targets,
    bias="none",
    task_type="CAUSAL_LM",
    fan_in_fan_out=True,
)
model = get_peft_model(model, peft_cfg)
if hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()

# Collator (creates labels on-the-fly; pads consistently)
collator = DataCollatorForLanguageModeling(
    tokenizer=tok, mlm=False, pad_to_multiple_of=PAD_TO_MULT_OF
)

use_cuda = torch.cuda.is_available()

# ---- Version-friendly TrainingArguments (no evaluation/save strategy keys) ----
args_kwargs = dict(
    output_dir=OUT_DIR,
    per_device_train_batch_size=BATCH_PER_DEV,
    per_device_eval_batch_size=BATCH_PER_DEV,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    weight_decay=WEIGHT_DECAY,
    num_train_epochs=EPOCHS,
    warmup_ratio=WARMUP_RATIO,
    logging_steps=50,
    report_to=[],
    fp16=use_cuda,
    dataloader_pin_memory=use_cuda,
    dataloader_num_workers=NUM_WORKERS,
    save_steps=500,
    save_total_limit=2,
)
# optional scheduler (remove if your transformers version errors on this)
args_kwargs["lr_scheduler_type"] = SCHEDULER
# gradient_checkpointing speeds memory on GPU, but is slow on CPU. Remove if your version errors.
args_kwargs["gradient_checkpointing"] = True

args = TrainingArguments(**args_kwargs)

trainer = Trainer(
    model=model,
    args=args,
    data_collator=collator,
    train_dataset=train_ds,
    eval_dataset=val_ds,
)

# --- sanity checks ---
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,}")
assert trainable > 0, "No trainable parameters — check LoRA target_modules."

# quick forward sanity
batch = collator([train_ds[0], train_ds[1]])
batch = {k: v.to(model.device) for k, v in batch.items()}
with torch.no_grad():
    out = model(**batch)
print("Sanity forward loss:", float(out.loss))

# -------- baseline evaluation BEFORE training --------
metrics_pre = trainer.evaluate()
if "eval_loss" in metrics_pre:
    ppl_pre = math.exp(metrics_pre["eval_loss"])
    print(f"\n>>> BEFORE training: eval_loss={metrics_pre['eval_loss']:.4f}  eval_ppl={ppl_pre:.2f}\n")
else:
    print("\n>>> BEFORE training: eval metrics:", metrics_pre, "\n")



# ---- choose eval split and helper ----
try:
    test_ds = load_from_disk(os.path.join(DATASET_DIR, "test"))
    for name in ("labels","label"):
        if name in test_ds.column_names:
            test_ds = test_ds.remove_columns(name)
    eval_name = "TEST"
except Exception:
    test_ds = val_ds
    eval_name = "VAL (no test split found)"

def eval_and_print(split_ds, tag):
    metrics = trainer.evaluate(eval_dataset=split_ds)
    if "eval_loss" in metrics:
        ppl = math.exp(metrics["eval_loss"])
        print(f"\n>>> {tag}: eval_loss={metrics['eval_loss']:.4f}  eval_ppl={ppl:.2f}\n")
    else:
        print(f"\n>>> {tag}: eval metrics:", metrics, "\n")
    return metrics




# ------------------------ phased training ------------------------
PHASES = 6            # total phases you want
EPOCHS_PER_PHASE = EPOCHS  # reuse your EPOCHS setting per phase

# Trainer stops when it reaches args.num_train_epochs.
# We extend that number before each phase so calling train() again actually does more work.
completed_epochs = 0
prev_ppl = math.exp(metrics_pre["eval_loss"]) if "eval_loss" in metrics_pre else None

for phase in range(1, PHASES + 1):
    target_total_epochs = completed_epochs + EPOCHS_PER_PHASE
    trainer.args.num_train_epochs = target_total_epochs

    print(f"\n===== PHASE {phase}/{PHASES}: training epochs {completed_epochs} → {target_total_epochs} =====")
    trainer.train()
    completed_epochs = target_total_epochs

    # --- evaluation after this phase ---
    metrics_post = eval_and_print(test_ds, f"AFTER phase {phase} on {eval_name}")
    if prev_ppl is not None and "eval_loss" in metrics_post:
        ppl_now = math.exp(metrics_post["eval_loss"])
        print(f">>> ΔPPL since last eval: {ppl_now - prev_ppl:+.2f}")
        prev_ppl = ppl_now

    # --- save phase checkpoint ---
    phase_dir = f"{OUT_DIR}-phase{phase}"
    os.makedirs(phase_dir, exist_ok=True)
    trainer.save_model(phase_dir)
    tok.save_pretrained(phase_dir)
    print(f"Saved LoRA adapters + tokenizer to {phase_dir}")

# --- final save of latest state as OUT_DIR too ---
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print("Saved final LoRA adapters + tokenizer to", OUT_DIR)


