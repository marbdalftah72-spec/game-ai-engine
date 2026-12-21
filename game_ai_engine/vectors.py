"""Immutable 2D vector math used by steering, grids and procedural code."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec2:
    x: float = 0.0
    y: float = 0.0

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vec2":
        return Vec2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "Vec2":
        if scalar == 0:
            raise ZeroDivisionError("cannot divide Vec2 by zero")
        return Vec2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> "Vec2":
        return Vec2(-self.x, -self.y)

    @property
    def length_squared(self) -> float:
        return self.x * self.x + self.y * self.y

    @property
    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        n = self.length
        return Vec2(0.0, 0.0) if n == 0 else self / n

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: "Vec2") -> float:
        return self.x * other.y - self.y * other.x

    def distance_to(self, other: "Vec2") -> float:
        return (self - other).length

    def angle(self) -> float:
        """Angle in radians from +x axis, in (-pi, pi]."""
        return math.atan2(self.y, self.x)

    def rotated(self, radians: float) -> "Vec2":
        c, s = math.cos(radians), math.sin(radians)
        return Vec2(self.x * c - self.y * s, self.x * s + self.y * c)

    def perpendicular(self) -> "Vec2":
        return Vec2(-self.y, self.x)

    def clamped(self, max_length: float) -> "Vec2":
        if max_length < 0:
            raise ValueError("max_length must be >= 0")
        n = self.length
        return self if n <= max_length or n == 0 else self * (max_length / n)

    def lerp(self, other: "Vec2", t: float) -> "Vec2":
        t = clamp(t, 0.0, 1.0)
        return Vec2(self.x + (other.x - self.x) * t,
                    self.y + (other.y - self.y) * t)

    def as_tuple(self) -> tuple:
        return (self.x, self.y)

    @classmethod
    def from_angle(cls, radians: float, magnitude: float = 1.0) -> "Vec2":
        return cls(math.cos(radians) * magnitude, math.sin(radians) * magnitude)

    @classmethod
    def zero(cls) -> "Vec2":
        return cls(0.0, 0.0)


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must be <= high")
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t, 0.0, 1.0)


def angle_difference(a: float, b: float) -> float:
    """Smallest signed difference b-a wrapped to (-pi, pi]."""
    d = (b - a) % (2 * math.pi)
    return d - 2 * math.pi if d > math.pi else d


def manhattan(a: tuple, b: tuple) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a: tuple, b: tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def chebyshev(a: tuple, b: tuple) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))
