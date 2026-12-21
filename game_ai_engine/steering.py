"""Steering behaviours and flocking (Reynolds boids)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .vectors import Vec2


@dataclass
class Agent:
    position: Vec2 = field(default_factory=Vec2)
    velocity: Vec2 = field(default_factory=Vec2)
    max_speed: float = 4.0
    max_force: float = 0.5
    mass: float = 1.0

    def apply_force(self, force: Vec2, dt: float = 1.0):
        accel = force.clamped(self.max_force) / self.mass
        self.velocity = (self.velocity + accel * dt).clamped(self.max_speed)
        self.position = self.position + self.velocity * dt
        return self.position


def _steer(agent: Agent, desired: Vec2) -> Vec2:
    return (desired - agent.velocity).clamped(agent.max_force)


def seek(agent: Agent, target: Vec2) -> Vec2:
    desired = (target - agent.position).normalized() * agent.max_speed
    return _steer(agent, desired)


def flee(agent: Agent, threat: Vec2) -> Vec2:
    desired = (agent.position - threat).normalized() * agent.max_speed
    return _steer(agent, desired)


def arrive(agent: Agent, target: Vec2, slowing_radius: float = 5.0) -> Vec2:
    offset = target - agent.position
    dist = offset.length
    if dist == 0:
        return _steer(agent, Vec2.zero())
    speed = agent.max_speed * min(1.0, dist / max(slowing_radius, 1e-9))
    return _steer(agent, offset.normalized() * speed)


def pursue(agent: Agent, target_pos: Vec2, target_vel: Vec2) -> Vec2:
    dist = agent.position.distance_to(target_pos)
    lookahead = dist / max(agent.max_speed, 1e-9)
    return seek(agent, target_pos + target_vel * lookahead)


def evade(agent: Agent, threat_pos: Vec2, threat_vel: Vec2) -> Vec2:
    dist = agent.position.distance_to(threat_pos)
    lookahead = dist / max(agent.max_speed, 1e-9)
    return flee(agent, threat_pos + threat_vel * lookahead)


def wander(agent: Agent, rng: random.Random, jitter: float = 0.4,
           circle_distance: float = 2.0, circle_radius: float = 1.0) -> Vec2:
    heading = agent.velocity.normalized() if agent.velocity.length else Vec2(1, 0)
    center = agent.position + heading * circle_distance
    angle = rng.uniform(0, 6.283185307179586)
    target = center + Vec2.from_angle(angle, circle_radius * (0.5 + jitter))
    return seek(agent, target)


def obstacle_avoidance(agent: Agent, obstacles, lookahead: float = 3.0) -> Vec2:
    """obstacles: iterable of (center Vec2, radius)."""
    force = Vec2.zero()
    heading = agent.velocity.normalized() if agent.velocity.length else Vec2(1, 0)
    ahead = agent.position + heading * lookahead
    for center, radius in obstacles:
        if ahead.distance_to(center) < radius + 0.5 or \
                agent.position.distance_to(center) < radius + 0.5:
            away = (ahead - center).normalized()
            force = force + away * agent.max_force
    return force.clamped(agent.max_force)


def separation(agent: Agent, neighbors, radius: float = 2.0) -> Vec2:
    force = Vec2.zero()
    for other in neighbors:
        if other is agent:
            continue
        offset = agent.position - other.position
        d = offset.length
        if 0 < d < radius:
            force = force + offset.normalized() / d
    return force.clamped(agent.max_force) if force.length else force


def alignment(agent: Agent, neighbors, radius: float = 5.0) -> Vec2:
    velocities = [o.velocity for o in neighbors
                  if o is not agent and agent.position.distance_to(o.position) < radius]
    if not velocities:
        return Vec2.zero()
    avg = Vec2(sum(v.x for v in velocities) / len(velocities),
               sum(v.y for v in velocities) / len(velocities))
    return _steer(agent, avg.normalized() * agent.max_speed)


def cohesion(agent: Agent, neighbors, radius: float = 5.0) -> Vec2:
    positions = [o.position for o in neighbors
                 if o is not agent and agent.position.distance_to(o.position) < radius]
    if not positions:
        return Vec2.zero()
    center = Vec2(sum(p.x for p in positions) / len(positions),
                  sum(p.y for p in positions) / len(positions))
    return seek(agent, center)


def flock_step(agents, weights=(1.5, 1.0, 1.0), dt: float = 1.0):
    """One boids step for all agents (forces computed before moving)."""
    w_sep, w_ali, w_coh = weights
    forces = []
    for agent in agents:
        f = (separation(agent, agents) * w_sep
             + alignment(agent, agents) * w_ali
             + cohesion(agent, agents) * w_coh)
        forces.append(f)
    for agent, force in zip(agents, forces):
        agent.apply_force(force, dt)
    return agents


def combine(*weighted_forces) -> Vec2:
    """combine((force, weight), ...) -> summed force."""
    total = Vec2.zero()
    for force, weight in weighted_forces:
        total = total + force * weight
    return total
