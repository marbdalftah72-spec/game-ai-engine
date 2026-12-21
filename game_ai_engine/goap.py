"""Goal-Oriented Action Planning (A* over symbolic world states)."""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field


@dataclass
class Action:
    name: str
    preconditions: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)
    cost: float = 1.0

    def applicable(self, state: dict) -> bool:
        return all(state.get(k) == v for k, v in self.preconditions.items())

    def apply(self, state: dict) -> dict:
        new = dict(state)
        new.update(self.effects)
        return new


@dataclass
class PlanResult:
    actions: list = field(default_factory=list)
    cost: float = float("inf")
    expanded: int = 0

    @property
    def found(self) -> bool:
        return self.cost != float("inf")

    @property
    def names(self) -> list:
        return [a.name for a in self.actions]


def _key(state: dict):
    return tuple(sorted(state.items()))


def _heuristic(state: dict, goal: dict) -> int:
    return sum(1 for k, v in goal.items() if state.get(k) != v)


def plan(start: dict, goal: dict, actions, max_expanded: int = 10000) -> PlanResult:
    """Cheapest action sequence taking start to a state satisfying goal."""
    if _heuristic(start, goal) == 0:
        return PlanResult([], 0.0, 0)
    heap = [(_heuristic(start, goal), 0.0, 0, dict(start), [])]
    best_g = {_key(start): 0.0}
    counter = 0
    expanded = 0
    while heap and expanded < max_expanded:
        _, g, _, state, path = heapq.heappop(heap)
        expanded += 1
        if _heuristic(state, goal) == 0:
            return PlanResult(path, g, expanded)
        for action in actions:
            if not action.applicable(state):
                continue
            new_state = action.apply(state)
            ng = g + action.cost
            k = _key(new_state)
            if ng < best_g.get(k, float("inf")):
                best_g[k] = ng
                counter += 1
                heapq.heappush(heap, (ng + _heuristic(new_state, goal), ng,
                                      counter, new_state, path + [action]))
    return PlanResult([], float("inf"), expanded)


def default_actions() -> list:
    """Classic locked-door scenario used by the CLI and demos."""
    return [
        Action("get_key", {"has_key": False}, {"has_key": True}, cost=2),
        Action("unlock_door", {"has_key": True, "door_open": False},
               {"door_open": True}, cost=1),
        Action("break_door", {"has_axe": True, "door_open": False},
               {"door_open": True}, cost=5),
        Action("get_axe", {"has_axe": False}, {"has_axe": True}, cost=3),
        Action("enter_room", {"door_open": True}, {"inside": True}, cost=1),
        Action("rest", {"tired": True}, {"tired": False}, cost=1),
    ]


def default_start() -> dict:
    return {"has_key": False, "has_axe": False, "door_open": False,
            "inside": False, "tired": False}
