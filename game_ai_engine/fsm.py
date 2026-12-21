"""Finite-state machines with guards, callbacks and history."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Transition:
    source: str
    event: str
    target: str
    guard: object = None   # callable(context) -> bool
    action: object = None  # callable(context) -> None


@dataclass
class State:
    name: str
    on_enter: object = None
    on_exit: object = None
    on_update: object = None


class StateMachine:
    def __init__(self, initial: str, context: dict = None):
        self.states = {}
        self.transitions = []
        self.context = context if context is not None else {}
        self.current = None
        self._initial = initial
        self.history = []
        self.add_state(initial)

    def add_state(self, name: str, on_enter=None, on_exit=None, on_update=None):
        self.states[name] = State(name, on_enter, on_exit, on_update)
        return self

    def add_transition(self, source, event, target, guard=None, action=None):
        for name in (source, target):
            if name not in self.states:
                self.add_state(name)
        self.transitions.append(Transition(source, event, target, guard, action))
        return self

    def start(self):
        self.current = self._initial
        self.history = [self.current]
        st = self.states[self.current]
        if st.on_enter:
            st.on_enter(self.context)
        return self.current

    def can(self, event: str) -> bool:
        return any(t.source == self.current and t.event == event
                   and (t.guard is None or t.guard(self.context))
                   for t in self.transitions)

    def fire(self, event: str) -> bool:
        if self.current is None:
            self.start()
        for t in self.transitions:
            if t.source != self.current or t.event != event:
                continue
            if t.guard is not None and not t.guard(self.context):
                continue
            old = self.states[self.current]
            if old.on_exit:
                old.on_exit(self.context)
            if t.action:
                t.action(self.context)
            self.current = t.target
            self.history.append(self.current)
            new = self.states[self.current]
            if new.on_enter:
                new.on_enter(self.context)
            return True
        return False

    def update(self, dt: float = 0.0):
        if self.current is None:
            self.start()
        st = self.states[self.current]
        if st.on_update:
            st.on_update(self.context, dt)
        return self.current

    def reset(self):
        self.current = None
        self.history = []
        return self.start()

    def to_dict(self) -> dict:
        return {"current": self.current, "history": list(self.history),
                "states": sorted(self.states),
                "transitions": [{"source": t.source, "event": t.event,
                                 "target": t.target} for t in self.transitions]}


def guard_agent_machine(context=None) -> StateMachine:
    """Example NPC: patrol -> chase -> attack -> flee, health-driven."""
    ctx = context if context is not None else {"health": 100, "enemy_seen": False,
                                               "in_range": False}
    fsm = StateMachine("patrol", ctx)
    fsm.add_transition("patrol", "tick", "chase",
                       guard=lambda c: c.get("enemy_seen", False))
    fsm.add_transition("chase", "tick", "attack",
                       guard=lambda c: c.get("in_range", False))
    fsm.add_transition("chase", "tick", "patrol",
                       guard=lambda c: not c.get("enemy_seen", False))
    fsm.add_transition("attack", "tick", "flee",
                       guard=lambda c: c.get("health", 100) < 25)
    fsm.add_transition("attack", "tick", "chase",
                       guard=lambda c: not c.get("in_range", False)
                       and c.get("health", 100) >= 25)
    fsm.add_transition("flee", "tick", "patrol",
                       guard=lambda c: c.get("health", 0) >= 60)
    fsm.start()
    return fsm
