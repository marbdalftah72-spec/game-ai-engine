"""Small feed-forward neural network with backpropagation (pure Python)."""
from __future__ import annotations

import math
import random


def sigmoid(x):
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def tanh(x):
    return math.tanh(x)


def relu(x):
    return x if x > 0 else 0.0


ACTIVATIONS = {
    "sigmoid": (sigmoid, lambda y: y * (1 - y)),
    "tanh": (tanh, lambda y: 1 - y * y),
    "relu": (relu, lambda y: 1.0 if y > 0 else 0.0),
    "linear": (lambda x: x, lambda y: 1.0),
}


class MLP:
    """layers e.g. [2, 8, 1]; trained by SGD on mean-squared error."""

    def __init__(self, layers, activation="sigmoid", learning_rate=0.5, seed=None):
        if len(layers) < 2 or any(n <= 0 for n in layers):
            raise ValueError("layers must be >=2 positive sizes")
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation: {activation}")
        self.layers = list(layers)
        self.activation_name = activation
        self.act, self.act_deriv = ACTIVATIONS[activation]
        self.lr = learning_rate
        rng = random.Random(seed)
        self.weights = []  # weights[l][i][j]: layer l node i -> l+1 node j
        self.biases = []
        for a, b in zip(layers, layers[1:]):
            scale = math.sqrt(2.0 / a)
            self.weights.append([[rng.gauss(0, scale) for _ in range(b)]
                                 for _ in range(a)])
            self.biases.append([0.0] * b)

    def forward(self, inputs):
        if len(inputs) != self.layers[0]:
            raise ValueError(f"expected {self.layers[0]} inputs")
        activations = [list(map(float, inputs))]
        current = activations[0]
        for w, b in zip(self.weights, self.biases):
            nxt = []
            for j in range(len(b)):
                total = b[j] + sum(current[i] * w[i][j] for i in range(len(current)))
                nxt.append(self.act(total))
            activations.append(nxt)
            current = nxt
        return current, activations

    def predict(self, inputs):
        return self.forward(inputs)[0]

    def train_one(self, inputs, targets) -> float:
        outputs, acts = self.forward(inputs)
        if len(targets) != len(outputs):
            raise ValueError("target size mismatch")
        loss = sum((o - t) ** 2 for o, t in zip(outputs, targets)) / len(outputs)
        # Output deltas
        deltas = [None] * len(self.weights)
        deltas[-1] = [(o - t) * self.act_deriv(o)
                      for o, t in zip(outputs, targets)]
        for l in range(len(self.weights) - 2, -1, -1):
            deltas[l] = []
            for i in range(self.layers[l + 1]):
                err = sum(deltas[l + 1][j] * self.weights[l + 1][i][j]
                          for j in range(self.layers[l + 2]))
                deltas[l].append(err * self.act_deriv(acts[l + 1][i]))
        for l in range(len(self.weights)):
            for i in range(self.layers[l]):
                for j in range(self.layers[l + 1]):
                    self.weights[l][i][j] -= self.lr * deltas[l][j] * acts[l][i]
            for j in range(self.layers[l + 1]):
                self.biases[l][j] -= self.lr * deltas[l][j]
        return loss

    def train(self, dataset, epochs=500, seed=None):
        """dataset: list of (inputs, targets). Returns final mean loss."""
        if not dataset:
            raise ValueError("empty dataset")
        rng = random.Random(seed)
        data = list(dataset)
        loss = float("inf")
        for _ in range(epochs):
            rng.shuffle(data)
            loss = sum(self.train_one(x, y) for x, y in data) / len(data)
        return loss

    def to_dict(self):
        return {"layers": self.layers, "activation": self.activation_name,
                "learning_rate": self.lr, "weights": self.weights,
                "biases": self.biases}

    @classmethod
    def from_dict(cls, data):
        net = cls(data["layers"], data.get("activation", "sigmoid"),
                  data.get("learning_rate", 0.5))
        net.weights = [[list(row) for row in layer] for layer in data["weights"]]
        net.biases = [list(b) for b in data["biases"]]
        return net


XOR_DATASET = [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])]
