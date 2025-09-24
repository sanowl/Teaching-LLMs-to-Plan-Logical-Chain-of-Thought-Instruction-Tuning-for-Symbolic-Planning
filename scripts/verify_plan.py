#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import List

# Ensure local src/ is importable
ROOT = os.path.dirname(os.path.dirname(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from logical_cot_planning.domains.blocks_world import (
    BlocksWorld,
    initial_state_from_stacks,
    goal_from_stacks,
    make_blocks,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, help="Path to a JSONL dataset file")
    ap.add_argument("--index", type=int, default=0, help="Sample index to verify")
    args = ap.parse_args()

    with open(args.sample, "r") as f:
        for i, line in enumerate(f):
            if i == args.index:
                rec = json.loads(line)
                break
        else:
            raise SystemExit(f"Index {args.index} out of range.")

    meta = rec["meta"]
    blocks: List[str] = meta["blocks"]
    init_stacks = meta["init_stacks"]
    goal_stacks = meta["goal_stacks"]
    plan_names: List[str] = meta["plan"]

    domain = BlocksWorld(blocks)
    ground = {ga.name: ga for ga in domain.all_ground_actions()}
    s = initial_state_from_stacks(init_stacks)
    g = goal_from_stacks(goal_stacks)

    print("Initial atoms:")
    for a in sorted(s):
        print("  ", a)
    print("Goal atoms:")
    for a in sorted(g):
        print("  ", a)

    for t, an in enumerate(plan_names, start=1):
        a = ground.get(an)
        if a is None:
            print(f"Step {t}: Unknown action {an}")
            return
        ok = a.pre.issubset(s)
        print(f"Step {t}: {an} | applicable={ok}")
        if not ok:
            missing = sorted(a.pre - set(s))
            print("  Missing preconditions:", missing)
            return
        s = a.apply(s)

    success = set(g).issubset(s)
    print("Final success:", success)


if __name__ == "__main__":
    main()
