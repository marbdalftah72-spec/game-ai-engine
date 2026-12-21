"""Graph search on grids: A*, Dijkstra, BFS, greedy, flow fields."""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

from .grid import Grid
from .vectors import manhattan, euclidean, chebyshev

HEURISTICS = {"manhattan": manhattan, "euclidean": euclidean,
              "chebyshev": chebyshev, "zero": lambda a, b: 0}


@dataclass
class PathResult:
    path: list = field(default_factory=list)
    cost: float = float("inf")
    expanded: int = 0
    algorithm: str = ""

    @property
    def found(self) -> bool:
        return bool(self.path)

    @property
    def length(self) -> int:
        return max(0, len(self.path) - 1)


def _reconstruct(came_from: dict, goal) -> list:
    path = [goal]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def astar(grid: Grid, start, goal, heuristic: str = "manhattan",
          diagonal: bool = False) -> PathResult:
    if heuristic not in HEURISTICS:
        raise ValueError(f"unknown heuristic: {heuristic}")
    h = HEURISTICS[heuristic]
    if not grid.passable(start) or not grid.passable(goal):
        return PathResult(algorithm="astar")
    open_heap = [(h(start, goal), 0.0, start)]
    g_score = {start: 0.0}
    came_from = {}
    closed = set()
    expanded = 0
    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            return PathResult(_reconstruct(came_from, goal), g, expanded, "astar")
        for nxt, step in grid.neighbors(cur, diagonal):
            ng = g + step
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(open_heap, (ng + h(nxt, goal), ng, nxt))
    return PathResult(expanded=expanded, algorithm="astar")


def dijkstra(grid: Grid, start, goal=None, diagonal: bool = False):
    """With goal: PathResult. Without: dict cell->cost for all reachable."""
    if not grid.passable(start):
        return PathResult(algorithm="dijkstra") if goal else {}
    dist = {start: 0.0}
    came_from = {}
    heap = [(0.0, start)]
    closed = set()
    expanded = 0
    while heap:
        d, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if goal is not None and cur == goal:
            return PathResult(_reconstruct(came_from, goal), d, expanded, "dijkstra")
        for nxt, step in grid.neighbors(cur, diagonal):
            nd = d + step
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                came_from[nxt] = cur
                heapq.heappush(heap, (nd, nxt))
    if goal is not None:
        return PathResult(expanded=expanded, algorithm="dijkstra")
    return dist


def bfs(grid: Grid, start, goal) -> PathResult:
    if not grid.passable(start) or not grid.passable(goal):
        return PathResult(algorithm="bfs")
    queue = deque([start])
    came_from = {}
    seen = {start}
    expanded = 0
    while queue:
        cur = queue.popleft()
        expanded += 1
        if cur == goal:
            path = _reconstruct(came_from, goal)
            return PathResult(path, float(len(path) - 1), expanded, "bfs")
        for nxt, _ in grid.neighbors(cur):
            if nxt not in seen:
                seen.add(nxt)
                came_from[nxt] = cur
                queue.append(nxt)
    return PathResult(expanded=expanded, algorithm="bfs")


def greedy_best_first(grid: Grid, start, goal) -> PathResult:
    if not grid.passable(start) or not grid.passable(goal):
        return PathResult(algorithm="greedy")
    heap = [(manhattan(start, goal), start)]
    came_from = {}
    seen = {start}
    expanded = 0
    while heap:
        _, cur = heapq.heappop(heap)
        expanded += 1
        if cur == goal:
            path = _reconstruct(came_from, goal)
            return PathResult(path, float(len(path) - 1), expanded, "greedy")
        for nxt, _ in grid.neighbors(cur):
            if nxt not in seen:
                seen.add(nxt)
                came_from[nxt] = cur
                heapq.heappush(heap, (manhattan(nxt, goal), nxt))
    return PathResult(expanded=expanded, algorithm="greedy")


ALGORITHMS = {"astar": astar, "dijkstra": lambda g, s, t, **k: dijkstra(g, s, t),
              "bfs": lambda g, s, t, **k: bfs(g, s, t),
              "greedy": lambda g, s, t, **k: greedy_best_first(g, s, t)}


def find_path(grid: Grid, start, goal, algorithm: str = "astar", **kw) -> PathResult:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm}; choose {sorted(ALGORITHMS)}")
    return ALGORITHMS[algorithm](grid, start, goal, **kw)


def flow_field(grid: Grid, goal) -> dict:
    """For every reachable cell, the next cell to step toward goal."""
    dist = dijkstra(grid, goal)
    field_map = {}
    for cell in dist:
        if cell == goal:
            field_map[cell] = goal
            continue
        best, best_d = cell, dist[cell]
        for nxt, _ in grid.neighbors(cell):
            if dist.get(nxt, float("inf")) < best_d:
                best, best_d = nxt, dist[nxt]
        field_map[cell] = best
    return field_map


def smooth_path(grid: Grid, path: list) -> list:
    """String-pulling: drop waypoints visible directly from earlier ones."""
    if len(path) <= 2:
        return list(path)
    result = [path[0]]
    anchor = 0
    for i in range(2, len(path)):
        if not grid.line_of_sight(path[anchor], path[i]):
            result.append(path[i - 1])
            anchor = i - 1
    result.append(path[-1])
    return result
