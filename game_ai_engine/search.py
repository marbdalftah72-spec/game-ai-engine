"""Adversarial search: minimax, alpha-beta, negamax, tic-tac-toe."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SearchResult:
    move: object = None
    score: float = 0.0
    nodes: int = 0
    depth: int = 0


class Game:
    """Interface for two-player zero-sum games. Players are +1 and -1."""

    def legal_moves(self, state) -> list:
        raise NotImplementedError

    def apply(self, state, move):
        raise NotImplementedError

    def is_terminal(self, state) -> bool:
        raise NotImplementedError

    def evaluate(self, state, player: int) -> float:
        """Score from `player`'s perspective."""
        raise NotImplementedError

    def current_player(self, state) -> int:
        raise NotImplementedError


def minimax(game: Game, state, depth: int, alpha_beta: bool = True) -> SearchResult:
    player = game.current_player(state)
    counter = [0]

    def rec(s, d, alpha, beta):
        counter[0] += 1
        if d == 0 or game.is_terminal(s):
            return game.evaluate(s, player), None
        moves = game.legal_moves(s)
        if not moves:
            return game.evaluate(s, player), None
        maximizing = game.current_player(s) == player
        best_move = moves[0]
        best = float("-inf") if maximizing else float("inf")
        for move in moves:
            score, _ = rec(game.apply(s, move), d - 1, alpha, beta)
            if maximizing and score > best:
                best, best_move = score, move
                alpha = max(alpha, best)
            elif not maximizing and score < best:
                best, best_move = score, move
                beta = min(beta, best)
            if alpha_beta and beta <= alpha:
                break
        return best, best_move

    score, move = rec(state, depth, float("-inf"), float("inf"))
    return SearchResult(move=move, score=score, nodes=counter[0], depth=depth)


def negamax(game: Game, state, depth: int) -> SearchResult:
    counter = [0]

    def rec(s, d, alpha, beta):
        counter[0] += 1
        if d == 0 or game.is_terminal(s):
            return game.evaluate(s, game.current_player(s)), None
        best, best_move = float("-inf"), None
        for move in game.legal_moves(s):
            score, _ = rec(game.apply(s, move), d - 1, -beta, -alpha)
            score = -score
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best, best_move

    score, move = rec(state, depth, float("-inf"), float("inf"))
    return SearchResult(move=move, score=score, nodes=counter[0], depth=depth)


# ---------------------------------------------------------------- tic-tac-toe
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


class TicTacToe(Game):
    """State: string of 9 chars from 'XO.'. X moves first."""

    def __init__(self):
        pass

    @staticmethod
    def winner(state: str):
        for a, b, c in LINES:
            if state[a] != "." and state[a] == state[b] == state[c]:
                return state[a]
        return None

    def current_player(self, state: str) -> int:
        return 1 if state.count("X") == state.count("O") else -1

    def legal_moves(self, state: str) -> list:
        if self.winner(state):
            return []
        return [i for i, ch in enumerate(state) if ch == "."]

    def apply(self, state: str, move: int) -> str:
        if state[move] != ".":
            raise ValueError(f"cell {move} occupied")
        mark = "X" if self.current_player(state) == 1 else "O"
        return state[:move] + mark + state[move + 1:]

    def is_terminal(self, state: str) -> bool:
        return self.winner(state) is not None or "." not in state

    def evaluate(self, state: str, player: int) -> float:
        w = self.winner(state)
        if w is None:
            return 0.0
        winner_player = 1 if w == "X" else -1
        empties = state.count(".")
        # Prefer faster wins / slower losses.
        return (10 + empties) if winner_player == player else -(10 + empties)


def best_tictactoe_move(board: str) -> SearchResult:
    if len(board) != 9 or any(c not in "XO." for c in board):
        raise ValueError("board must be 9 chars of X, O, .")
    game = TicTacToe()
    if game.is_terminal(board):
        return SearchResult(move=None, score=game.evaluate(board, game.current_player(board)))
    return minimax(game, board, depth=9)


class TakeAwayGame(Game):
    """Take 1..max_take tokens; taking the last token wins.
    State: (tokens_left, player_to_move)."""

    def __init__(self, max_take: int = 3):
        if max_take < 1:
            raise ValueError("max_take must be >= 1")
        self.max_take = max_take

    def current_player(self, state) -> int:
        return state[1]

    def legal_moves(self, state) -> list:
        return list(range(1, min(self.max_take, state[0]) + 1))

    def apply(self, state, move):
        return (state[0] - move, -state[1])

    def is_terminal(self, state) -> bool:
        return state[0] == 0

    def evaluate(self, state, player: int) -> float:
        if state[0] == 0:
            # Player to move has no move and loses.
            return -10.0 if state[1] == player else 10.0
        return 0.0
