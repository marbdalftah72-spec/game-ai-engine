"""Behaviour trees: composites, decorators, leaves, blackboard."""
from __future__ import annotations

import enum


class Status(enum.Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    RUNNING = "running"


class Blackboard(dict):
    def get_or(self, key, default=None):
        return self.get(key, default)


class Node:
    name = "node"

    def tick(self, bb: Blackboard) -> Status:
        raise NotImplementedError

    def reset(self):
        pass


class Action(Node):
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def tick(self, bb):
        result = self.fn(bb)
        if isinstance(result, Status):
            return result
        return Status.SUCCESS if result else Status.FAILURE


class Condition(Node):
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def tick(self, bb):
        return Status.SUCCESS if self.fn(bb) else Status.FAILURE


class Sequence(Node):
    """All children must succeed; remembers running child (memory)."""

    def __init__(self, name, children, memory=True):
        self.name, self.children, self.memory = name, list(children), memory
        self._index = 0

    def reset(self):
        self._index = 0
        for c in self.children:
            c.reset()

    def tick(self, bb):
        start = self._index if self.memory else 0
        for i in range(start, len(self.children)):
            status = self.children[i].tick(bb)
            if status is Status.RUNNING:
                self._index = i
                return Status.RUNNING
            if status is Status.FAILURE:
                self._index = 0
                return Status.FAILURE
        self._index = 0
        return Status.SUCCESS


class Selector(Node):
    """First succeeding child wins."""

    def __init__(self, name, children, memory=False):
        self.name, self.children, self.memory = name, list(children), memory
        self._index = 0

    def reset(self):
        self._index = 0
        for c in self.children:
            c.reset()

    def tick(self, bb):
        start = self._index if self.memory else 0
        for i in range(start, len(self.children)):
            status = self.children[i].tick(bb)
            if status is Status.RUNNING:
                self._index = i
                return Status.RUNNING
            if status is Status.SUCCESS:
                self._index = 0
                return Status.SUCCESS
        self._index = 0
        return Status.FAILURE


class Parallel(Node):
    def __init__(self, name, children, success_threshold=None):
        self.name, self.children = name, list(children)
        self.success_threshold = success_threshold or len(children)

    def tick(self, bb):
        statuses = [c.tick(bb) for c in self.children]
        successes = statuses.count(Status.SUCCESS)
        failures = statuses.count(Status.FAILURE)
        if successes >= self.success_threshold:
            return Status.SUCCESS
        if failures > len(self.children) - self.success_threshold:
            return Status.FAILURE
        return Status.RUNNING


class Inverter(Node):
    def __init__(self, child):
        self.child, self.name = child, f"not({child.name})"

    def tick(self, bb):
        s = self.child.tick(bb)
        if s is Status.SUCCESS:
            return Status.FAILURE
        if s is Status.FAILURE:
            return Status.SUCCESS
        return s


class Succeeder(Node):
    def __init__(self, child):
        self.child, self.name = child, f"succeeder({child.name})"

    def tick(self, bb):
        self.child.tick(bb)
        return Status.SUCCESS


class Repeat(Node):
    def __init__(self, child, times: int):
        if times < 0:
            raise ValueError("times must be >= 0")
        self.child, self.times = child, times
        self.name = f"repeat{times}({child.name})"
        self._done = 0

    def reset(self):
        self._done = 0

    def tick(self, bb):
        while self._done < self.times:
            s = self.child.tick(bb)
            if s is Status.RUNNING:
                return Status.RUNNING
            if s is Status.FAILURE:
                self._done = 0
                return Status.FAILURE
            self._done += 1
        self._done = 0
        return Status.SUCCESS


class Cooldown(Node):
    """Child may succeed at most once per `ticks` ticks."""

    def __init__(self, child, ticks: int):
        self.child, self.ticks = child, ticks
        self.name = f"cooldown{ticks}({child.name})"
        self._wait = 0

    def tick(self, bb):
        if self._wait > 0:
            self._wait -= 1
            return Status.FAILURE
        s = self.child.tick(bb)
        if s is Status.SUCCESS:
            self._wait = self.ticks
        return s


def describe(node: Node, indent: int = 0) -> str:
    lines = ["  " * indent + f"- {node.name} ({type(node).__name__})"]
    for child in getattr(node, "children", []):
        lines.append(describe(child, indent + 1))
    child = getattr(node, "child", None)
    if child is not None:
        lines.append(describe(child, indent + 1))
    return "\n".join(lines)


def guard_tree() -> Node:
    """Example: flee if hurt, else attack if enemy near, else patrol."""
    return Selector("root", [
        Sequence("flee_if_hurt", [
            Condition("low_health", lambda bb: bb.get("health", 100) < 25),
            Action("flee", lambda bb: bb.__setitem__("action", "flee") or True),
        ]),
        Sequence("attack_if_near", [
            Condition("enemy_near", lambda bb: bb.get("enemy_distance", 99) < 3),
            Action("attack", lambda bb: bb.__setitem__("action", "attack") or True),
        ]),
        Action("patrol", lambda bb: bb.__setitem__("action", "patrol") or True),
    ])
