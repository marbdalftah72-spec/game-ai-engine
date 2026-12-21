"""Markov chains and opponent move prediction."""
from __future__ import annotations

import random
from collections import Counter, defaultdict


class MarkovChain:
    def __init__(self, order: int = 1, seed=None):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.transitions = defaultdict(Counter)  # context tuple -> Counter
        self.rng = random.Random(seed)

    def train(self, sequence):
        seq = list(sequence)
        for i in range(len(seq) - self.order):
            context = tuple(seq[i:i + self.order])
            self.transitions[context][seq[i + self.order]] += 1
        return self

    def probabilities(self, context) -> dict:
        ctx = tuple(context)[-self.order:]
        counter = self.transitions.get(ctx)
        if not counter:
            return {}
        total = sum(counter.values())
        return {k: v / total for k, v in counter.items()}

    def predict(self, context):
        probs = self.probabilities(context)
        if not probs:
            return None
        return max(probs.items(), key=lambda kv: kv[1])[0]

    def sample_next(self, context):
        probs = self.probabilities(context)
        if not probs:
            return None
        pick = self.rng.random()
        acc = 0.0
        for item, p in probs.items():
            acc += p
            if pick <= acc:
                return item
        return next(iter(probs))

    def generate(self, seed_sequence, length: int) -> list:
        out = list(seed_sequence)
        while len(out) < length:
            nxt = self.sample_next(out)
            if nxt is None:
                break
            out.append(nxt)
        return out[:length]

    def accuracy(self, sequence) -> float:
        seq = list(sequence)
        correct = total = 0
        for i in range(len(seq) - self.order):
            pred = self.predict(seq[i:i + self.order])
            if pred is not None:
                total += 1
                correct += int(pred == seq[i + self.order])
        return correct / total if total else 0.0


class OpponentModel:
    """Predicts an opponent's next move; suggests the counter-move."""

    COUNTERS = {"rock": "paper", "paper": "scissors", "scissors": "rock"}

    def __init__(self, order: int = 1, seed=None):
        self.chain = MarkovChain(order=order, seed=seed)
        self.history = []

    def observe(self, move):
        self.history.append(move)
        if len(self.history) > self.chain.order:
            self.chain.train(self.history[-self.chain.order - 1:])
        return self

    def observe_many(self, moves):
        for m in moves:
            self.observe(m)
        return self

    def predict_next(self):
        if len(self.history) < self.chain.order:
            return None
        return self.chain.predict(self.history)

    def suggest_counter(self):
        predicted = self.predict_next()
        if predicted is None:
            return None
        return self.COUNTERS.get(predicted, predicted)
