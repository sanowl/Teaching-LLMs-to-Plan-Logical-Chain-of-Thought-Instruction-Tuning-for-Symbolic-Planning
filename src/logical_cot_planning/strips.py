from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


Atom = str  # e.g., "On(A,B)", "Clear(A)", "HandEmpty"
State = frozenset[Atom]


def atom(pred: str, *args: str) -> Atom:
    if args:
        inside = ",".join(args)
        return f"{pred}({inside})"
    return pred


def parse_atom(a: Atom) -> Tuple[str, Tuple[str, ...]]:
    if "(" not in a:
        return a, tuple()
    p, rest = a.split("(", 1)
    assert rest.endswith(")")
    args = rest[:-1].split(",") if rest[:-1] else []
    return p, tuple(args)


@dataclass(frozen=True)
class ActionSchema:
    name: str
    params: Tuple[str, ...]  # variables, e.g. ("x", "y")
    pre: Tuple[Tuple[str, Tuple[str, ...]], ...]  # predicate with variables
    add: Tuple[Tuple[str, Tuple[str, ...]], ...]
    delete: Tuple[Tuple[str, Tuple[str, ...]], ...]

    def ground(self, binding: Dict[str, str]) -> "GroundAction":
        def inst(tpl: Tuple[str, Tuple[str, ...]]) -> Atom:
            pred, args = tpl
            return atom(pred, *[binding[a] for a in args])

        pre = frozenset(inst(t) for t in self.pre)
        add = frozenset(inst(t) for t in self.add)
        delete = frozenset(inst(t) for t in self.delete)
        name = f"{self.name}(" + ",".join(binding[p] for p in self.params) + ")"
        return GroundAction(name=name, pre=pre, add=add, delete=delete)


@dataclass(frozen=True)
class GroundAction:
    name: str
    pre: frozenset[Atom]
    add: frozenset[Atom]
    delete: frozenset[Atom]

    def applicable(self, s: State) -> bool:
        return self.pre.issubset(s)

    def apply(self, s: State) -> State:
        return frozenset((s - self.delete) | self.add)


class Domain:
    def __init__(self, objects: Sequence[str]):
        self.objects = tuple(objects)
        self.actions: List[ActionSchema] = []

    def all_ground_actions(self) -> List[GroundAction]:
        result: List[GroundAction] = []
        for sch in self.actions:
            result.extend(self._ground_schema_all_bindings(sch))
        return result

    def _ground_schema_all_bindings(self, sch: ActionSchema) -> List[GroundAction]:
        # Naive full Cartesian product over objects for parameters, filtered by custom guard
        if not sch.params:
            return [sch.ground({})]
        bindings: List[Dict[str, str]] = []
        def rec(i: int, cur: Dict[str, str]):
            if i == len(sch.params):
                if self.binding_guard(sch, cur):
                    bindings.append(cur.copy())
                return
            v = sch.params[i]
            for o in self.objects:
                cur[v] = o
                rec(i + 1, cur)
                del cur[v]
        rec(0, {})
        return [sch.ground(b) for b in bindings]

    def binding_guard(self, sch: ActionSchema, binding: Dict[str, str]) -> bool:
        # Override to prune illegal parameter equalities etc.
        return True


def bfs_plan(start: State, goal: Set[Atom], actions: Sequence[GroundAction], max_expansions: int = 200000) -> Optional[List[GroundAction]]:
    if set(goal).issubset(start):
        return []
    from collections import deque

    q = deque()  # (state, parent_index, action_index)
    parents: List[Tuple[int, int]] = []  # parent idx, action idx
    states: List[State] = []
    visited = {start}

    def push(s: State, parent_i: int, act_i: int):
        states.append(s)
        parents.append((parent_i, act_i))
        q.append(len(states) - 1)

    push(start, -1, -1)
    expansions = 0
    while q and expansions < max_expansions:
        idx = q.popleft()
        s = states[idx]
        expansions += 1
        for ai, a in enumerate(actions):
            if not a.applicable(s):
                continue
            ns = a.apply(s)
            if ns in visited:
                continue
            visited.add(ns)
            push(ns, idx, ai)
            if set(goal).issubset(ns):
                # reconstruct
                seq: List[GroundAction] = []
                cur = len(states) - 1
                while parents[cur][0] != -1:
                    p, act_i = parents[cur]
                    seq.append(actions[act_i])
                    cur = p
                return list(reversed(seq))
    return None


def format_state(s: State) -> str:
    return "{" + ", ".join(sorted(s)) + "}"


def diff_state(s1: State, s2: State) -> Tuple[Set[Atom], Set[Atom]]:
    removed = set(s1) - set(s2)
    added = set(s2) - set(s1)
    return added, removed

