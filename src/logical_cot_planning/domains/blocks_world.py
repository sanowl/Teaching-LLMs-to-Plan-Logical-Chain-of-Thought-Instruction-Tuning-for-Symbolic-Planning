from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Set, Tuple

from ..strips import ActionSchema, Domain, GroundAction, State, atom


def make_blocks(n: int) -> Tuple[str, ...]:
    # Name blocks as A, B, C, ...
    import string
    assert 1 <= n <= len(string.ascii_uppercase)
    return tuple(string.ascii_uppercase[:n])


class BlocksWorld(Domain):
    def __init__(self, blocks: Sequence[str]):
        super().__init__(objects=blocks)

        # Predicates: On(x,y), OnTable(x), Clear(x), Holding(x), HandEmpty
        # Actions (classic STRIPS):
        self.actions = [
            ActionSchema(
                name="PickUp",
                params=("x",),
                pre=(("OnTable", ("x",)), ("Clear", ("x",)), ("HandEmpty", ())),
                add=(("Holding", ("x",)),),
                delete=(("OnTable", ("x",)), ("Clear", ("x",)), ("HandEmpty", ())),
            ),
            ActionSchema(
                name="PutDown",
                params=("x",),
                pre=(("Holding", ("x",)),),
                add=(("OnTable", ("x",)), ("Clear", ("x",)), ("HandEmpty", ())),
                delete=(("Holding", ("x",)),),
            ),
            ActionSchema(
                name="Unstack",
                params=("x", "y"),
                pre=(("On", ("x", "y")), ("Clear", ("x",)), ("HandEmpty", ())),
                add=(("Holding", ("x",)), ("Clear", ("y",))),
                delete=(("On", ("x", "y")), ("Clear", ("x",)), ("HandEmpty", ())),
            ),
            ActionSchema(
                name="Stack",
                params=("x", "y"),
                pre=(("Holding", ("x",)), ("Clear", ("y",))),
                add=(("On", ("x", "y")), ("HandEmpty", ()), ("Clear", ("x",))),
                delete=(("Holding", ("x",)), ("Clear", ("y",))),
            ),
        ]

    def binding_guard(self, sch: ActionSchema, binding):
        # x != y for binary actions
        if sch.name in ("Unstack", "Stack"):
            return binding["x"] != binding["y"]
        return True


def encode_literal(pred: str, *args: str) -> str:
    return atom(pred, *args)


def initial_state_from_stacks(stacks: Sequence[Sequence[str]]) -> State:
    # Build initial state atoms for BlocksWorld
    atoms: Set[str] = set()
    atoms.add("HandEmpty")
    # OnTable + On + Clear
    for stack in stacks:
        if not stack:
            continue
        bottom = stack[0]
        atoms.add(atom("OnTable", bottom))
        for i in range(1, len(stack)):
            upper = stack[i]
            lower = stack[i - 1]
            atoms.add(atom("On", upper, lower))
        atoms.add(atom("Clear", stack[-1]))
    return frozenset(atoms)


def goal_from_stacks(stacks: Sequence[Sequence[str]]) -> Set[str]:
    # Goal only needs On/OnTable (Clear/HandEmpty not required typically)
    g: Set[str] = set()
    for stack in stacks:
        if not stack:
            continue
        bottom = stack[0]
        g.add(atom("OnTable", bottom))
        for i in range(1, len(stack)):
            upper = stack[i]
            lower = stack[i - 1]
            g.add(atom("On", upper, lower))
    return g


def stacks_to_text(stacks: Sequence[Sequence[str]]) -> str:
    return " | ".join(["-".join(stack) if stack else "_" for stack in stacks])
def random_stacks(blocks: Sequence[str], max_stacks: int | None = None, rng=None) -> List[List[str]]:
    import random
    rng = rng or random
    m = max_stacks or len(blocks)
    stacks: List[List[str]] = [[] for _ in range(m)]
    # Randomly assign a permutation of blocks into random stacks one by one
    perm = list(blocks)
    rng.shuffle(perm)
    for b in perm:
        stacks[rng.randrange(m)].append(b)
    # Remove empty stacks at the end for compactness
    stacks = [s for s in stacks if s]
    # Make sure order is top->bottom stored top first (index 0 is on table)
    return [list(s) for s in stacks]
