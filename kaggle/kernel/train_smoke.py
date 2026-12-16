"""Kaggle GPU smoke run for the Mid-Harness verifier LoRA trainer.

Validates the full path on a real GPU with a tiny public model and a
small subset of the demo teacher dataset:
  dataset (Kaggle input) -> tokenize -> LoRA (r64/a128, lr 1e-4) -> save adapter

For paper-scale training, replace BASE_MODEL and the subset size, attach
the real teacher corpus as the dataset source, and restore the Table 5
epochs/batch settings from scripts/train_lora.py.
"""

import glob
import json
import os
import random
import subprocess
import sys

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_EXAMPLES = int(os.environ.get("MAX_EXAMPLES", "48"))
MAX_LEN = 1024
OUT_DIR = "/kaggle/working/adapter_smoke"


def find_dataset() -> str:
    candidates = sorted(glob.glob("/kaggle/input/**/teacher.jsonl", recursive=True))
    if not candidates:
        candidates = sorted(glob.glob("/kaggle/input/**/*.jsonl", recursive=True))
    if not candidates:
        raise FileNotFoundError("teacher.jsonl not found under /kaggle/input")
    print(f"dataset file: {candidates[0]}")
    return candidates[0]


def build_text(row):
    prompt = (
        "You are a strict pairwise action verifier for an autonomous agent solving a "
        "command-line task.\n"
        f"## ORIGINAL TASK (ground truth)\n{row.get('goal', '')}\n{row.get('history_section', '')}\n"
        f"## CURRENT TERMINAL STATE\n{row.get('state', '')}\n\n"
        f"## CANDIDATE A\n{row.get('candidate_a', '')}\n\n"
        f"## CANDIDATE B\n{row.get('candidate_b', '')}\n"
    )
    target = json.dumps(
        {
            "reasoning": row.get("reasoning", ""),
            "scores": {"A": row.get("score_a"), "B": row.get("score_b")},
            "winner": row.get("winner"),
        }
    )
    return prompt, target


def main():
    import torch

    # Kaggle image ships torchao 0.10.0, which current PEFT rejects
    # (requires torchao > 0.16) during LoRA module creation. Uninstalling
    # it makes PEFT skip the torchao dispatch path entirely.
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("torchao uninstalled (PEFT compatibility workaround)")
    except Exception as exc:  # noqa: BLE001
        print(f"torchao uninstall skipped: {exc}")

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    print(f"torch {torch.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    rows = [json.loads(line) for line in open(find_dataset()) if line.strip()]
    counts = {}
    for r in rows:
        counts[r.get("winner", "?")] = counts.get(r.get("winner", "?"), 0) + 1
    print(f"full dataset: {len(rows)} examples, winners={counts}")

    rng = random.Random(42)
    rng.shuffle(rows)
    rows = rows[:MAX_EXAMPLES]
    pairs = [build_text(r) for r in rows]
    print(f"smoke subset: {len(pairs)} examples; base model: {BASE_MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for prompt, target in zip(batch["prompt"], batch["target"]):
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            ids = (p_ids + t_ids)[:MAX_LEN]
            out["input_ids"].append(ids)
            out["labels"].append(([-100] * len(p_ids) + t_ids)[:MAX_LEN])
            out["attention_mask"].append([1] * len(ids))
        return out

    ds = Dataset.from_dict(
        {"prompt": [p for p, _ in pairs], "target": [t for _, t in pairs]}
    ).map(tokenize, batched=True, remove_columns=["prompt", "target"])

    def collate(features):
        maxlen = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch_ids, batch_labels, batch_mask = [], [], []
        for f in features:
            ids, labs = f["input_ids"], f["labels"]
            n = len(ids)
            batch_ids.append(ids + [pad_id] * (maxlen - n))
            batch_labels.append(labs + [-100] * (maxlen - n))
            batch_mask.append([1] * n + [0] * (maxlen - n))
        return {
            "input_ids": torch.tensor(batch_ids),
            "labels": torch.tensor(batch_labels),
            "attention_mask": torch.tensor(batch_mask),
        }

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    lora = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=OUT_DIR,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            num_train_epochs=1,
            logging_steps=2,
            save_strategy="no",
            report_to=[],
            fp16=torch.cuda.is_available(),
        ),
        train_dataset=ds,
        data_collator=collate,
    )
    trainer.train()
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"SMOKE_TRAINING_OK adapter saved to {OUT_DIR}: {sorted(os.listdir(OUT_DIR))}")


if __name__ == "__main__":
    main()
