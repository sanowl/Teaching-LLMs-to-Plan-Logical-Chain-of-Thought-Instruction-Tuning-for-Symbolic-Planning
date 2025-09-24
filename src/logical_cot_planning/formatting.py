from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

from .strips import GroundAction, State, format_state, diff_state


def format_problem_prompt(domain_name: str, initial_desc: str, goal_desc: str) -> str:
    return (
        f"You are a planner for the {domain_name} domain.\n"
        f"Initial state:\n{initial_desc}\n\n"
        f"Goal conditions:\n{goal_desc}\n\n"
        "Produce a logical chain-of-thought that checks preconditions and effects at each step, "
        "then output the final plan as one grounded action per line under the header 'Plan:'."
    )


def format_state_text(s: State) -> str:
    return "\n".join(sorted(s))


def format_goal_text(goal: Sequence[str]) -> str:
    return "\n".join(sorted(set(goal)))


def format_logical_cot(trace: List[Tuple[State, GroundAction, State]]) -> str:
    lines: List[str] = []
    lines.append("Reasoning:")
    for t, (s, a, ns) in enumerate(trace, start=1):
        lines.append(f"Step {t}: {a.name}")
        lines.append("  Preconditions:")
        for p in sorted(a.pre):
            status = "OK" if p in s else "MISSING"
            lines.append(f"    - {p} [{status}]")
        added, removed = diff_state(s, ns)
        if added:
            lines.append("  Effects (add):")
            for x in sorted(added):
                lines.append(f"    + {x}")
        if removed:
            lines.append("  Effects (del):")
            for x in sorted(removed):
                lines.append(f"    - {x}")
    return "\n".join(lines)


def format_plan(actions: Sequence[GroundAction]) -> str:
    lines = ["Plan:"]
    for a in actions:
        lines.append(a.name)
    return "\n".join(lines)

