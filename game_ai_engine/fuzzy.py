"""Fuzzy logic: membership functions, rules, centroid defuzzification."""
from __future__ import annotations

from dataclasses import dataclass, field


def triangular(x, a, b, c):
    if not (a <= b <= c):
        raise ValueError("need a <= b <= c")
    if x <= a or x >= c:
        return 1.0 if x == b else 0.0
    if x < b:
        return (x - a) / (b - a) if b > a else 1.0
    return (c - x) / (c - b) if c > b else 1.0


def trapezoidal(x, a, b, c, d):
    if not (a <= b <= c <= d):
        raise ValueError("need a <= b <= c <= d")
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b > a else 1.0
    return (d - x) / (d - c) if d > c else 1.0


def left_shoulder(x, a, b):
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / (b - a)


def right_shoulder(x, a, b):
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (x - a) / (b - a)


@dataclass
class FuzzySet:
    name: str
    fn: object  # callable(x) -> membership in [0,1]
    centroid: float = 0.0  # representative output value

    def membership(self, x) -> float:
        return max(0.0, min(1.0, self.fn(x)))


@dataclass
class FuzzyVariable:
    name: str
    sets: dict = field(default_factory=dict)

    def add(self, fuzzy_set: FuzzySet):
        self.sets[fuzzy_set.name] = fuzzy_set
        return self

    def fuzzify(self, x) -> dict:
        return {name: s.membership(x) for name, s in self.sets.items()}


@dataclass
class Rule:
    """IF var IS set [AND ...] THEN output IS set, with weight."""
    conditions: list  # [(variable_name, set_name), ...]
    output_set: str
    weight: float = 1.0
    connective: str = "and"  # or "or"


class FuzzySystem:
    """Single-output Mamdani-style system, centroid-of-singletons output."""

    def __init__(self, output: FuzzyVariable):
        self.inputs = {}
        self.output = output
        self.rules = []

    def add_input(self, variable: FuzzyVariable):
        self.inputs[variable.name] = variable
        return self

    def add_rule(self, conditions, output_set, weight=1.0, connective="and"):
        if output_set not in self.output.sets:
            raise ValueError(f"unknown output set: {output_set}")
        self.rules.append(Rule(list(conditions), output_set, weight, connective))
        return self

    def evaluate(self, values: dict) -> float:
        fuzzified = {name: var.fuzzify(values[name])
                     for name, var in self.inputs.items() if name in values}
        numerator = denominator = 0.0
        for rule in self.rules:
            degrees = [fuzzified[v][s] for v, s in rule.conditions
                       if v in fuzzified and s in fuzzified[v]]
            if not degrees:
                continue
            strength = (min(degrees) if rule.connective == "and"
                        else max(degrees)) * rule.weight
            centroid = self.output.sets[rule.output_set].centroid
            numerator += strength * centroid
            denominator += strength
        return numerator / denominator if denominator else 0.0


def aggression_system() -> FuzzySystem:
    """Distance + health -> aggression in [0, 100]."""
    distance = FuzzyVariable("distance")
    distance.add(FuzzySet("near", lambda x: left_shoulder(x, 2, 8)))
    distance.add(FuzzySet("far", lambda x: right_shoulder(x, 5, 15)))
    health = FuzzyVariable("health")
    health.add(FuzzySet("low", lambda x: left_shoulder(x, 20, 50)))
    health.add(FuzzySet("high", lambda x: right_shoulder(x, 50, 85)))
    aggression = FuzzyVariable("aggression")
    aggression.add(FuzzySet("calm", lambda x: left_shoulder(x, 10, 40), centroid=10))
    aggression.add(FuzzySet("hostile", lambda x: triangular(x, 30, 55, 80), centroid=55))
    aggression.add(FuzzySet("berserk", lambda x: right_shoulder(x, 60, 90), centroid=95))
    system = FuzzySystem(aggression)
    system.add_input(distance).add_input(health)
    system.add_rule([("distance", "far")], "calm")
    system.add_rule([("distance", "near"), ("health", "high")], "berserk")
    system.add_rule([("distance", "near"), ("health", "low")], "hostile")
    return system
