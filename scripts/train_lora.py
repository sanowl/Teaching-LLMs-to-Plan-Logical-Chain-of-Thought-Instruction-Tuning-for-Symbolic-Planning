#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

# Ensure local src/ is importable
ROOT = os.path.dirname(os.path.dirname(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch
from torch.utils.data import Dataset
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model


@dataclass
class TrainConfig:
    model_name_or_path: str
    output_dir: str = "checkpoints/llora"
    train_file: str = "data/train.jsonl"
    val_file: Optional[str] = None
    max_length: int = 1024
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 1
    grad_accum: int = 16
    warmup_ratio: float = 0.03
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None
    bf16: bool = False
    fp16: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    seed: int = 42


def load_yaml_config(path: str) -> TrainConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return TrainConfig(**raw)


class JsonlSFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.records: List[Dict] = []
        with open(path, "r") as f:
            for line in f:
                self.records.append(json.loads(line))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        inp = rec["input"].rstrip()
        tgt = rec["target"].rstrip()
        # Supervise only on target; mask input tokens
        full = inp + "\n\n" + tgt
        enc = self.tokenizer(
            full,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        # Determine the split point index by tokenizing separately
        enc_inp = self.tokenizer(inp + "\n\n", max_length=self.max_length, truncation=True, padding=False, return_tensors=None)
        n_prompt = len(enc_inp["input_ids"])
        labels = enc["input_ids"].copy()
        # Mask prompt tokens
        for i in range(min(n_prompt, len(labels))):
            labels[i] = -100
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def build_model_and_tokenizer(cfg: TrainConfig):
    tok = AutoTokenizer.from_pretrained(cfg.model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name_or_path)
    # LoRA
    target_modules = cfg.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    os.makedirs(cfg.output_dir, exist_ok=True)

    model, tok = build_model_and_tokenizer(cfg)
    train_ds = JsonlSFTDataset(cfg.train_file, tok, cfg.max_length)
    eval_ds = JsonlSFTDataset(cfg.val_file, tok, cfg.max_length) if cfg.val_file else None

    targs = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        evaluation_strategy=("steps" if cfg.val_file else "no"),
        eval_steps=cfg.eval_steps,
        bf16=cfg.bf16,
        fp16=cfg.fp16,
        dataloader_pin_memory=False,
        optim="adamw_torch",
        report_to=["none"],
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tok,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)


if __name__ == "__main__":
    main()
