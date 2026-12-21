"""Tile grid world representation."""
from __future__ import annotations

from collections import deque

Cell = tuple  # (x, y)

DIRECTIONS_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIRECTIONS_8 = DIRECTIONS_4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


class Grid:
    """A rectangular grid with walls and per-cell movement costs."""

    def __init__(self, width: int, height: int, walls=None, costs=None):
        if width <= 0 or height <= 0:
            raise ValueError("grid dimensions must be positive")
        self.width = width
        self.height = height
        self.walls = set(walls or ())
        for w in self.walls:
            if not self.in_bounds(w):
                raise ValueError(f"wall out of bounds: {w}")
        self.costs = dict(costs or {})
        for cell, cost in self.costs.items():
            if cost <= 0:
                raise ValueError(f"cost must be positive for {cell}")

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def passable(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and cell not in self.walls

    def cost(self, cell: Cell) -> float:
        return self.costs.get(cell, 1.0)

    def set_wall(self, cell: Cell, wall: bool = True) -> None:
        if not self.in_bounds(cell):
            raise ValueError(f"cell out of bounds: {cell}")
        if wall:
            self.walls.add(cell)
        else:
            self.walls.discard(cell)

    def neighbors(self, cell: Cell, diagonal: bool = False):
        dirs = DIRECTIONS_8 if diagonal else DIRECTIONS_4
        for dx, dy in dirs:
            nxt = (cell[0] + dx, cell[1] + dy)
            if not self.passable(nxt):
                continue
            if dx and dy:  # prevent corner cutting
                if not self.passable((cell[0] + dx, cell[1])):
                    continue
                if not self.passable((cell[0], cell[1] + dy)):
                    continue
            step = 1.4142135623730951 if (dx and dy) else 1.0
            yield nxt, step * self.cost(nxt)

    def flood_fill(self, start: Cell) -> set:
        if not self.passable(start):
            return set()
        seen = {start}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            for nxt, _ in self.neighbors(cur):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return seen

    def line_of_sight(self, a: Cell, b: Cell) -> bool:
        """Bresenham line; True if no wall strictly between a and b."""
        x0, y0 = a
        x1, y1 = b
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            if (x, y) != a and (x, y) != b and (x, y) in self.walls:
                return False
            if (x, y) == (x1, y1):
                return True
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy

    def render(self, path=None, start=None, goal=None) -> str:
        path_set = set(path or ())
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                cell = (x, y)
                if cell == start:
                    row.append("S")
                elif cell == goal:
                    row.append("G")
                elif cell in self.walls:
                    row.append("#")
                elif cell in path_set:
                    row.append("*")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)

    @classmethod
    def from_ascii(cls, lines) -> "Grid":
        lines = [ln.rstrip("\n") for ln in lines if ln.strip() != ""]
        if not lines:
            raise ValueError("empty map")
        width = max(len(ln) for ln in lines)
        walls = set()
        for y, ln in enumerate(lines):
            for x, ch in enumerate(ln):
                if ch == "#":
                    walls.add((x, y))
        return cls(width, len(lines), walls)

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height,
                "walls": sorted(list(w) for w in self.walls),
                "costs": {f"{x},{y}": c for (x, y), c in self.costs.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> "Grid":
        costs = {}
        for key, c in (data.get("costs") or {}).items():
            x, y = key.split(",")
            costs[(int(x), int(y))] = c
        return cls(data["width"], data["height"],
                   walls=[tuple(w) for w in data.get("walls", [])], costs=costs)
