"""Monte Carlo tree search with UCT selection."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class _Node:
    state: object
    parent: object = None
    move: object = None
    children: dict = field(default_factory=dict)
    untried: list = field(default_factory=list)
    visits: int = 0
    wins: float = 0.0  # from perspective of player who moved to reach here


class MCTS:
    """Works with any search.Game. Rollouts are uniform-random."""

    def __init__(self, game, iterations: int = 500, exploration: float = 1.41421356,
                 seed=None):
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        self.game = game
        self.iterations = iterations
        self.exploration = exploration
        self.rng = random.Random(seed)

    def _uct(self, node: _Node, child: _Node) -> float:
        if child.visits == 0:
            return float("inf")
        exploit = child.wins / child.visits
        explore = self.exploration * math.sqrt(math.log(node.visits) / child.visits)
        return exploit + explore

    def search(self, state):
        game = self.game
        root = _Node(state=state, untried=game.legal_moves(state))
        if not root.untried:
            return None, {}
        for _ in range(self.iterations):
            node = root
            # Selection
            while not node.untried and node.children:
                node = max(node.children.values(), key=lambda c: self._uct(node, c))
            # Expansion
            if node.untried and not game.is_terminal(node.state):
                move = node.untried.pop(self.rng.randrange(len(node.untried)))
                child = _Node(state=game.apply(node.state, move), parent=node,
                              move=move)
                child.untried = game.legal_moves(child.state)
                node.children[move] = child
                node = child
            # Simulation
            result = self._rollout(node.state, game.current_player(state))
            # Backpropagation: result is score for player to move at root.
            root_player = game.current_player(state)
            n = node
            while n is not None:
                n.visits += 1
                if n.parent is not None:
                    mover = game.current_player(n.parent.state)
                    n.wins += result if mover == root_player else -result
                n = n.parent
        stats = {move: {"visits": c.visits,
                        "win_rate": (c.wins / c.visits if c.visits else 0.0)}
                 for move, c in root.children.items()}
        best = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
        return best, stats

    def _rollout(self, state, root_player) -> float:
        game = self.game
        s = state
        while not game.is_terminal(s):
            moves = game.legal_moves(s)
            if not moves:
                break
            s = game.apply(s, self.rng.choice(moves))
        score = game.evaluate(s, root_player)
        if score > 0:
            return 1.0
        if score < 0:
            return -1.0
        return 0.0
