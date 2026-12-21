"""Utility AI: response curves and scored action selection."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .vectors import clamp


def linear(x, slope=1.0, intercept=0.0):
    return clamp(slope * x + intercept, 0.0, 1.0)


def inverse_linear(x):
    return clamp(1.0 - x, 0.0, 1.0)


def quadratic(x, exponent=2.0):
    return clamp(clamp(x, 0.0, 1.0) ** exponent, 0.0, 1.0)


def logistic(x, steepness=10.0, midpoint=0.5):
    return 1.0 / (1.0 + math.exp(-steepness * (x - midpoint)))


def threshold(x, at=0.5, below=0.0, above=1.0):
    return above if x >= at else below


def bell(x, center=0.5, width=0.2):
    if width <= 0:
        raise ValueError("width must be positive")
    return math.exp(-((x - center) ** 2) / (2 * width * width))


CURVES = {"linear": linear, "inverse": inverse_linear, "quadratic": quadratic,
          "logistic": logistic, "threshold": threshold, "bell": bell}


@dataclass
class Consideration:
    """Reads context[key], normalizes by [min,max], applies a curve."""
    key: str
    curve: str = "linear"
    minimum: float = 0.0
    maximum: float = 1.0
    weight: float = 1.0
    curve_kwargs: dict = field(default_factory=dict)

    def score(self, context: dict) -> float:
        if self.curve not in CURVES:
            raise ValueError(f"unknown curve: {self.curve}")
        raw = float(context.get(self.key, 0.0))
        span = self.maximum - self.minimum
        normalized = 0.0 if span == 0 else clamp((raw - self.minimum) / span, 0, 1)
        return CURVES[self.curve](normalized, **self.curve_kwargs)


@dataclass
class UtilityAction:
    name: str
    considerations: list = field(default_factory=list)
    weight: float = 1.0

    def score(self, context: dict) -> float:
        if not self.considerations:
            return self.weight
        # Multiplicative combination with compensation (Dave Mark style):
        # geometric-mean-like so one zero consideration vetoes the action.
        product = 1.0
        for c in self.considerations:
            product *= c.score(context) ** c.weight
        n = len(self.considerations)
        compensation = 1.0 - (1.0 / n)
        return self.weight * product * (1.0 + (1.0 - product) * compensation)


class UtilityBrain:
    def __init__(self, actions, rng=None, temperature: float = 0.0):
        if not actions:
            raise ValueError("need at least one action")
        self.actions = list(actions)
        self.rng = rng or random.Random()
        self.temperature = temperature

    def scores(self, context: dict) -> dict:
        return {a.name: a.score(context) for a in self.actions}

    def decide(self, context: dict) -> str:
        scored = sorted(self.scores(context).items(), key=lambda kv: -kv[1])
        if self.temperature > 0 and len(scored) > 1:
            # Softmax sampling for less predictable NPCs.
            weights = [math.exp(s / self.temperature) for _, s in scored]
            total = sum(weights)
            pick = self.rng.random() * total
            acc = 0.0
            for (name, _), w in zip(scored, weights):
                acc += w
                if pick <= acc:
                    return name
        return scored[0][0]

    def ranked(self, context: dict) -> list:
        return sorted(self.scores(context).items(), key=lambda kv: -kv[1])


def survival_brain() -> UtilityBrain:
    return UtilityBrain([
        UtilityAction("eat", [Consideration("hunger", "quadratic"),
                              Consideration("food_available", "linear")]),
        UtilityAction("sleep", [Consideration("tiredness", "quadratic")]),
        UtilityAction("flee", [Consideration("danger", "logistic"),
                               Consideration("health", "inverse")]),
        UtilityAction("explore", [Consideration("curiosity", "linear")], weight=0.4),
    ])
