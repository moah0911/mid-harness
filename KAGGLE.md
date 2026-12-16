# Kaggle GPU training

The Rust pipeline prepares and validates the distillation dataset locally;
PyTorch/PEFT training runs either locally or on a Kaggle GPU kernel.

## Local Kaggle CLI (uv venv)

The system-wide Kaggle install had a Python-version mismatch (package in
the Python 3.14 user site, shebang pointing at Python 3.15). The working
setup is a `uv` venv in the project root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python kaggle six   # six: undeclared dep of kaggle 2.2.5
.venv/bin/kaggle --version                            # Kaggle CLI 2.2.5
.venv/bin/kaggle datasets list --page-size 2          # auth check
```

Authentication uses the OAuth token at `~/.kaggle/access_token`
(`kaggle auth login`); no `kaggle.json` or env vars are needed. Never
commit the token.

## Dataset

`kaggle/dataset/` contains the demo teacher corpus
(`boyinagowtham911/mid-harness-teacher-smoke`, private):

```bash
./target/release/mid-harness collect-teacher --traces runs.jsonl \
  --out kaggle/dataset/teacher.jsonl --backend openai --model <teacher> --balance
.venv/bin/kaggle datasets create -p kaggle/dataset        # first upload
.venv/bin/kaggle datasets version -p kaggle/dataset -m "v2"  # updates
```

## Kernel

`kaggle/kernel/` is a script kernel (`train_smoke.py`) that:

1. Locates `teacher.jsonl` under `/kaggle/input`
2. Subsamples `MAX_EXAMPLES` (default 48) with seed 42
3. LoRA-trains a small public model (`Qwen/Qwen2.5-0.5B-Instruct`) with
   the paper’s rank/alpha/lr (64/128, 1e-4), FP16 on T4
4. Saves the adapter to `/kaggle/working/adapter_smoke` and prints
   `SMOKE_TRAINING_OK`

```bash
.venv/bin/kaggle kernels push -p kaggle/kernel
.venv/bin/kaggle kernels status boyinagowtham911/mid-harness-lora-smoke-gpu
.venv/bin/kaggle kernels output boyinagowtham911/mid-harness-lora-smoke-gpu -p kaggle/output
.venv/bin/kaggle kernels logs boyinagowtham911/mid-harness-lora-smoke-gpu
```

This is a **smoke run** validating the trainer on a real GPU (dataset →
tokenize → LoRA → adapter). Paper-scale training (117k examples, 9B
backbone, 2 epochs, 4×H200 in the paper) needs a matching dataset upload,
a reachable base model, larger `MAX_EXAMPLES`/epochs, and Kaggle GPU
quota/time limits — adjust `BASE_MODEL`, `MAX_EXAMPLES`, batch size, and
gradient accumulation in `train_smoke.py` or use `scripts/train_lora.py`
directly in the kernel.

## Smoke run results (2026-12-15)

| Version | Result |
|---|---|
| v1 | `ERROR` — Kaggle image ships torchao 0.10.0; PEFT requires > 0.16 |
| v2 | `ERROR` — torchao workaround worked (LoRA created), but default collator crashed on variable-length batches |
| v3 | **`COMPLETE`** — padding collator added; loss 2.113 (1 epoch, 48 examples); `SMOKE_TRAINING_OK` |

v3 artifacts downloaded to `kaggle/output/adapter_smoke/`:
`adapter_config.json` (r=64, alpha=128, dropout=0.05, base
`Qwen/Qwen2.5-0.5B-Instruct`), `adapter_model.safetensors` (135 MB, 336
tensors, header verified), tokenizer files, and the kernel log. The kernel
log is committed at `kaggle/output/mid-harness-lora-smoke-gpu.log`; the
adapter weights and tokenizer files stay git-ignored. Fixes from
v1/v2 (torchao uninstall guard, padding collator) are in both
`kaggle/kernel/train_smoke.py` and `scripts/train_lora.py`.
