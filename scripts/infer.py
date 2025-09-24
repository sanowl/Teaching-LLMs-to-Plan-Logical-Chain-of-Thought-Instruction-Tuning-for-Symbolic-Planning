#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys

# Ensure local src/ is importable
ROOT = os.path.dirname(os.path.dirname(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from logical_cot_planning.domains.blocks_world import (
    BlocksWorld,
    make_blocks,
    random_stacks,
    initial_state_from_stacks,
    goal_from_stacks,
)
from logical_cot_planning.formatting import (
    format_problem_prompt,
    format_state_text,
    format_goal_text,
)


def build_random_prompt(n_blocks: int, seed: int = 0):
    rng = random.Random(seed)
    blocks = list(make_blocks(n_blocks))
    init_stacks = random_stacks(blocks, rng=rng)
    goal_stacks = random_stacks(blocks, rng=rng)
    s0 = initial_state_from_stacks(init_stacks)
    g = goal_from_stacks(goal_stacks)
    prompt = format_problem_prompt("BlocksWorld", format_state_text(s0), format_goal_text(g))
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device)
    model.eval()

    prompt = build_random_prompt(args.n_blocks, args.seed)
    print("PROMPT:\n" + prompt)

    enc = tok(prompt, return_tensors="pt").to(args.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
    text = tok.decode(out[0], skip_special_tokens=True)
    print("\nOUTPUT:\n" + text)


if __name__ == "__main__":
    main()
