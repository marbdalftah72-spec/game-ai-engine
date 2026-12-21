"""Procedural generation: caves, BSP rooms, value-noise heightmaps."""
from __future__ import annotations

import math
import random

from .grid import Grid


def cellular_cave(width, height, fill_probability=0.45, iterations=5,
                  seed=None) -> Grid:
    """Cellular-automata cave; border always walled."""
    if not 0 <= fill_probability <= 1:
        raise ValueError("fill_probability in [0,1]")
    rng = random.Random(seed)
    cells = [[rng.random() < fill_probability for _ in range(width)]
             for _ in range(height)]

    def wall_count(x, y):
        count = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height) or cells[ny][nx]:
                    count += 1
        return count

    for _ in range(iterations):
        new = [[False] * width for _ in range(height)]
        for y in range(height):
            for x in range(width):
                if x == 0 or y == 0 or x == width - 1 or y == height - 1:
                    new[y][x] = True
                else:
                    n = wall_count(x, y)
                    new[y][x] = n >= 5 if cells[y][x] else n >= 5
        cells = new
    walls = {(x, y) for y in range(height) for x in range(width) if cells[y][x]}
    return Grid(width, height, walls)


def largest_open_region(grid: Grid) -> set:
    seen_all = set()
    best = set()
    for y in range(grid.height):
        for x in range(grid.width):
            cell = (x, y)
            if grid.passable(cell) and cell not in seen_all:
                region = grid.flood_fill(cell)
                seen_all |= region
                if len(region) > len(best):
                    best = region
    return best


def bsp_dungeon(width, height, min_room=4, max_depth=4, seed=None):
    """Binary-space-partition dungeon. Returns (Grid, rooms list)."""
    rng = random.Random(seed)
    rooms = []

    def split(x, y, w, h, depth):
        if depth == 0 or w < min_room * 2 or h < min_room * 2:
            rw = rng.randint(min_room, max(min_room, w - 2))
            rh = rng.randint(min_room, max(min_room, h - 2))
            rx = x + rng.randint(0, max(0, w - rw - 1))
            ry = y + rng.randint(0, max(0, h - rh - 1))
            rooms.append((rx, ry, rw, rh))
            return
        if w > h:
            cut = rng.randint(min_room, w - min_room)
            split(x, y, cut, h, depth - 1)
            split(x + cut, y, w - cut, h, depth - 1)
        else:
            cut = rng.randint(min_room, h - min_room)
            split(x, y, w, cut, depth - 1)
            split(x, y + cut, w, h - cut, depth - 1)

    split(1, 1, width - 2, height - 2, max_depth)
    open_cells = set()
    centers = []
    for rx, ry, rw, rh in rooms:
        centers.append((rx + rw // 2, ry + rh // 2))
        for y in range(ry, ry + rh):
            for x in range(rx, rx + rw):
                open_cells.add((x, y))
    # Corridors between consecutive room centers (L-shaped).
    for (x0, y0), (x1, y1) in zip(centers, centers[1:]):
        x, y = x0, y0
        while x != x1:
            open_cells.add((x, y))
            x += 1 if x1 > x else -1
        while y != y1:
            open_cells.add((x, y))
            y += 1 if y1 > y else -1
        open_cells.add((x1, y1))
    walls = {(x, y) for y in range(height) for x in range(width)} - open_cells
    return Grid(width, height, walls), rooms


def value_noise(width, height, scale=4.0, octaves=3, seed=None):
    """Fractal value noise heightmap, values in [0,1]."""
    if scale <= 0 or octaves < 1:
        raise ValueError("scale > 0 and octaves >= 1 required")
    rng = random.Random(seed)
    total = [[0.0] * width for _ in range(height)]
    amplitude, frequency, norm = 1.0, 1.0, 0.0
    for _ in range(octaves):
        gw = max(2, int(width / scale * frequency) + 2)
        gh = max(2, int(height / scale * frequency) + 2)
        lattice = [[rng.random() for _ in range(gw)] for _ in range(gh)]
        for y in range(height):
            for x in range(width):
                fx = x / width * (gw - 1)
                fy = y / height * (gh - 1)
                x0, y0 = int(fx), int(fy)
                tx, ty = fx - x0, fy - y0
                sx = tx * tx * (3 - 2 * tx)
                sy = ty * ty * (3 - 2 * ty)
                top = lattice[y0][x0] * (1 - sx) + lattice[y0][x0 + 1] * sx
                bot = lattice[y0 + 1][x0] * (1 - sx) + lattice[y0 + 1][x0 + 1] * sx
                total[y][x] += amplitude * (top * (1 - sy) + bot * sy)
        norm += amplitude
        amplitude *= 0.5
        frequency *= 2.0
    return [[v / norm for v in row] for row in total]


def heightmap_to_grid(heightmap, water_level=0.35) -> Grid:
    height = len(heightmap)
    width = len(heightmap[0]) if height else 0
    walls = {(x, y) for y in range(height) for x in range(width)
             if heightmap[y][x] < water_level}
    return Grid(width, height, walls)
