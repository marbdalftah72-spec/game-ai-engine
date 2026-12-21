"""Structured input validation for engine requests."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ValidationReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def add_error(self, msg):
        self.errors.append(msg)
        return self

    def add_warning(self, msg):
        self.warnings.append(msg)
        return self

    def raise_if_bad(self):
        if self.errors:
            raise ValueError("; ".join(self.errors))
        return self

    def to_dict(self):
        return {"ok": self.ok, "errors": list(self.errors),
                "warnings": list(self.warnings)}


def validate_grid_request(width, height, start, goal, walls=()) -> ValidationReport:
    r = ValidationReport()
    if not isinstance(width, int) or width <= 0:
        r.add_error("width must be a positive integer")
    if not isinstance(height, int) or height <= 0:
        r.add_error("height must be a positive integer")
    if r.errors:
        return r
    if width * height > 1_000_000:
        r.add_warning("very large grid; search may be slow")
    for label, cell in (("start", start), ("goal", goal)):
        if not (isinstance(cell, (tuple, list)) and len(cell) == 2):
            r.add_error(f"{label} must be an (x, y) pair")
        elif not (0 <= cell[0] < width and 0 <= cell[1] < height):
            r.add_error(f"{label} out of bounds: {tuple(cell)}")
    wall_set = {tuple(w) for w in walls}
    if tuple(start) in wall_set:
        r.add_error("start is inside a wall")
    if tuple(goal) in wall_set:
        r.add_error("goal is inside a wall")
    for w in wall_set:
        if not (0 <= w[0] < width and 0 <= w[1] < height):
            r.add_error(f"wall out of bounds: {w}")
    return r


def validate_board(board: str) -> ValidationReport:
    r = ValidationReport()
    if not isinstance(board, str) or len(board) != 9:
        r.add_error("board must be a 9-character string")
        return r
    bad = sorted(set(board) - set("XO."))
    if bad:
        r.add_error(f"invalid board characters: {bad}")
    if abs(board.count("X") - board.count("O")) > 1:
        r.add_error("impossible X/O counts")
    if board.count("O") > board.count("X"):
        r.add_error("O cannot have more marks than X")
    return r


def validate_probability(value, name="value") -> ValidationReport:
    r = ValidationReport()
    if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        r.add_error(f"{name} must be a number in [0, 1]")
    return r


def validate_context(context, required=()) -> ValidationReport:
    r = ValidationReport()
    if not isinstance(context, dict):
        r.add_error("context must be a dict")
        return r
    for key in required:
        if key not in context:
            r.add_error(f"missing context key: {key}")
    for key, value in context.items():
        if isinstance(value, float) and value != value:  # NaN
            r.add_error(f"context[{key!r}] is NaN")
    return r
