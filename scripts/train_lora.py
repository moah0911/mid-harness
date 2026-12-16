#!/usr/bin/env python3
"""LoRA verifier distillation trainer (paper Table 5).

Trains a verifier initialized from the generator backbone on teacher
pairwise responses (reasoning + scores + preference). The action
generator itself is untouched: the adapter is only activated for
verification.

Requires: torch, transformers, peft, datasets (GPU strongly recommended).
Run via the Rust CLI:

    mid-harness train-verifier --dataset teacher.jsonl --base-model <model>

Uses --dry-run in the Rust CLI to validate without launching this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_rows(path: Path):
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_text(row: dict) -> tuple[str, str]:
    prompt = (
        "You are a strict pairwise action verifier for an autonomous agent solving a "
        "command-line task.\n"
        f"## ORIGINAL TASK (ground truth)\n{row.get('goal', '')}\n{row.get('history_section', '')}\n"
        f"## CURRENT TERMINAL STATE\n{row.get('state', '')}\n\n"
        f"## CANDIDATE A\n{row.get('candidate_a', '')}\n\n"
        f"## CANDIDATE B\n{row.get('candidate_b', '')}\n"
    )
    if "reasoning" in row and row["reasoning"]:
        target = json.dumps(
            {
                "reasoning": row.get("reasoning", ""),
                "scores": {"A": row.get("score_a"), "B": row.get("score_b")},
                "winner": row.get("winner"),
            }
        )
    else:  # decision-only corpus
        target = str(row.get("winner", "A"))
    return prompt, target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-model", default="")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_rows(args.dataset)
    if not rows:
        print("error: empty dataset", file=sys.stderr)
        return 1
    counts = {"A": 0, "B": 0, "TIE": 0}
    for r in rows:
        counts[r.get("winner", "?")] = counts.get(r.get("winner", "?"), 0) + 1
    print(f"dataset: {len(rows)} examples, winners={counts}")

    cfg = {
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "learning_rate": 1e-4,
        "epochs": 2,
        "per_device_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "training_devices": 4,
    }
    if args.config and args.config.exists():
        cfg.update(json.loads(args.config.read_text()))
    print(f"training config: {cfg}")

    if args.dry_run:
        print("dry-run: dataset and config validated; not training.")
        return 0
    if not args.base_model:
        print("error: --base-model is required for training", file=sys.stderr)
        return 2

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:  # pragma: no cover - environment dependent
        print(
            f"error: training dependencies missing ({exc}). Install:\n"
            "  pip install torch transformers peft datasets accelerate",
            file=sys.stderr,
        )
        return 3

    pairs = [build_text(r) for r in rows]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for prompt, target in zip(batch["prompt"], batch["target"]):
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            ids = (p_ids + t_ids)[:2048]
            labels = ([-100] * len(p_ids) + t_ids)[:2048]
            out["input_ids"].append(ids)
            out["labels"].append(labels)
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

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16
    )
    lora = LoraConfig(
        r=args.base_model and cfg["lora_rank"] or 64,
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out_dir),
            per_device_train_batch_size=cfg["per_device_batch_size"],
            gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            learning_rate=cfg["learning_rate"],
            num_train_epochs=cfg["epochs"],
            logging_steps=20,
            save_strategy="no",
            report_to=[],
            bf16=True,
        ),
        train_dataset=ds,
        data_collator=collate,
    )
    trainer.train()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    tokenizer.save_pretrained(str(args.out_dir))
    print(f"saved distilled verifier adapter to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
