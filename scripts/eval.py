#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Tuple

# Ensure local src/ is importable
ROOT = os.path.dirname(os.path.dirname(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from logical_cot_planning.domains.blocks_world import (
    BlocksWorld,
    initial_state_from_stacks,
    goal_from_stacks,
)


def extract_plan_names(text: str) -> List[str]:
    # Extract lines after a line "Plan:"; stop on blank line or EOF
    plan_idx = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower() == "plan:":
            plan_idx = i
            break
    names: List[str] = []
    if plan_idx is None:
        # fallback: find lines that look like Action(args)
        for line in lines[-20:]:
            if re.match(r"^[A-Za-z]+\([A-Za-z](?:,[A-Za-z])*\)$", line.strip()):
                names.append(line.strip())
        return names
    for line in lines[plan_idx + 1 : ]:
        s = line.strip()
        if not s:
            break
        names.append(s)
    return names


def evaluate_blocks(record: Dict, pred_text: str) -> Tuple[bool, bool, float, int, int, int, List[str]]:
    meta = record["meta"]
    blocks = meta["blocks"]
    init_stacks = meta["init_stacks"]
    goal_stacks = meta["goal_stacks"]
    domain = BlocksWorld(blocks)
    ground = {ga.name: ga for ga in domain.all_ground_actions()}
    s = initial_state_from_stacks(init_stacks)
    g = goal_from_stacks(goal_stacks)
    plan_names = extract_plan_names(pred_text)
    pred_len = len(plan_names)
    valid_steps = 0
    for n in plan_names:
        a = ground.get(n)
        if a is None or not a.pre.issubset(s):
            break
        s = a.apply(s)
        valid_steps += 1
    executed_all = (valid_steps == pred_len)
    success = set(g).issubset(s)
    invalid_steps = pred_len - valid_steps
    opt_len = len(record.get("meta", {}).get("plan", []))
    exact_match = 1 if plan_names == record.get("meta", {}).get("plan", []) else 0
    valid_frac = (valid_steps / pred_len) if pred_len > 0 else 1.0
    return success, executed_all, valid_frac, invalid_steps, pred_len, opt_len, plan_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Model or adapter directory")
    ap.add_argument("--data", required=True, help="JSONL file with eval records")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device)
    model.eval()

    n = 0
    count_success = 0
    count_exec_ok = 0
    sum_valid_frac = 0.0
    sum_invalid_steps = 0
    sum_pred_len = 0
    sum_opt_len = 0
    sum_exact_match = 0
    sum_opt_gap_all = 0  # pred_len - opt_len (all)
    sum_opt_gap_exec = 0
    count_opt_gap_exec = 0
    with open(args.data, "r") as f:
        for line in f:
            rec = json.loads(line)
            inp = rec["input"].rstrip()
            enc = tok(inp, return_tensors="pt").to(args.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = tok.decode(out[0], skip_special_tokens=True)
            # Keep only the model continuation
            gen = text[len(inp):].strip()
            succ, exec_ok, valid_frac, invalid_steps, pred_len, opt_len, used = evaluate_blocks(rec, gen)
            count_success += int(succ)
            count_exec_ok += int(exec_ok)
            sum_valid_frac += valid_frac
            sum_invalid_steps += invalid_steps
            sum_pred_len += pred_len
            sum_opt_len += opt_len
            sum_exact_match += int(used == rec.get("meta", {}).get("plan", []))
            sum_opt_gap_all += (pred_len - opt_len)
            if exec_ok:
                sum_opt_gap_exec += (pred_len - opt_len)
                count_opt_gap_exec += 1
            n += 1
    metrics = {
        "n": n,
        "success_rate": count_success / n if n else 0.0,
        "exec_ok_rate": count_exec_ok / n if n else 0.0,
        "avg_valid_action_fraction": (sum_valid_frac / n) if n else 0.0,
        "avg_invalid_steps": (sum_invalid_steps / n) if n else 0.0,
        "avg_pred_plan_len": (sum_pred_len / n) if n else 0.0,
        "avg_opt_plan_len": (sum_opt_len / n) if n else 0.0,
        "exact_match_rate": (sum_exact_match / n) if n else 0.0,
        "avg_optimality_gap_all": (sum_opt_gap_all / n) if n else 0.0,
        "avg_optimality_gap_exec_only": (sum_opt_gap_exec / count_opt_gap_exec) if count_opt_gap_exec else 0.0,
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
