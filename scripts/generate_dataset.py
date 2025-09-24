#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

# Ensure local src/ is importable
ROOT = os.path.dirname(os.path.dirname(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from logical_cot_planning.strips import bfs_plan, format_state
from logical_cot_planning.domains.blocks_world import (
    BlocksWorld,
    make_blocks,
    random_stacks,
    initial_state_from_stacks,
    goal_from_stacks,
    stacks_to_text,
)
from logical_cot_planning.formatting import (
    format_problem_prompt,
    format_state_text,
    format_goal_text,
    format_logical_cot,
    format_plan,
)


def solve_instance(blocks: List[str], init_stacks: List[List[str]], goal_stacks: List[List[str]], rng: random.Random):
    domain = BlocksWorld(blocks)
    s0 = initial_state_from_stacks(init_stacks)
    g = goal_from_stacks(goal_stacks)
    # Enumerate all ground actions once for BFS
    actions = domain.all_ground_actions()
    plan = bfs_plan(s0, g, actions, max_expansions=200000)
    if plan is None:
        return None
    # build trace with states
    trace = []
    cur = s0
    for a in plan:
        ns = a.apply(cur)
        trace.append((cur, a, ns))
        cur = ns
    return s0, g, plan, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--n-problems", type=int, default=1000)
    ap.add_argument("--min-blocks", type=int, default=3)
    ap.add_argument("--max-blocks", type=int, default=5)
    ap.add_argument("--max-stacks", type=int, default=None)
    ap.add_argument("--max-retries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    n_ok = 0
    n_attempt = 0
    with open(args.out, "w") as f:
        while n_ok < args.n_problems and n_attempt < args.max_retries:
            n_attempt += 1
            n_blocks = rng.randint(args.min_blocks, args.max_blocks)
            blocks = list(make_blocks(n_blocks))
            init_stacks = random_stacks(blocks, args.max_stacks, rng)
            goal_stacks = random_stacks(blocks, args.max_stacks, rng)
            # avoid trivial same config
            if init_stacks == goal_stacks:
                continue
            # Avoid identical goal atom set to initial
            if goal_from_stacks(init_stacks) == goal_from_stacks(goal_stacks):
                continue
            solved = solve_instance(blocks, init_stacks, goal_stacks, rng)
            if solved is None:
                continue
            s0, g, plan, trace = solved
            if len(plan) == 0:
                # avoid trivial cases
                continue

            initial_desc = format_state_text(s0)
            goal_desc = format_goal_text(g)
            prompt = format_problem_prompt("BlocksWorld", initial_desc, goal_desc)
            target = format_logical_cot(trace) + "\n\n" + format_plan(plan)

            rec: Dict = {
                "input": prompt,
                "target": target,
                "meta": {
                    "domain": "BlocksWorld",
                    "blocks": blocks,
                    "init_stacks": init_stacks,
                    "goal_stacks": goal_stacks,
                    "init_stacks_text": stacks_to_text(init_stacks),
                    "goal_stacks_text": stacks_to_text(goal_stacks),
                    "plan": [a.name for a in plan],
                },
            }
            f.write(json.dumps(rec) + "\n")
            n_ok += 1

    print(f"Wrote {n_ok} problems to {args.out} (attempts={n_attempt})")


if __name__ == "__main__":
    main()
