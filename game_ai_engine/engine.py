"""GameAIEngine facade: one API over every subsystem."""
from __future__ import annotations

import random

from . import behavior_tree as bt
from . import fsm as fsm_mod
from . import fuzzy as fuzzy_mod
from . import genetic as genetic_mod
from . import goap as goap_mod
from . import markov as markov_mod
from . import neural as neural_mod
from . import pathfinding
from . import procedural
from . import search as search_mod
from . import steering
from . import utility as utility_mod
from . import validation
from .grid import Grid
from .mcts import MCTS
from .reporting import Report, benchmark, subsystem_inventory
from .vectors import Vec2


class GameAIEngine:
    def __init__(self, seed=None):
        self.seed = seed
        self.rng = random.Random(seed)
        self.stats = {"paths_found": 0, "paths_failed": 0, "moves_chosen": 0,
                      "plans_made": 0, "decisions": 0}
        self._fuzzy = fuzzy_mod.aggression_system()
        self._utility = utility_mod.survival_brain()
        self._opponent = markov_mod.OpponentModel(seed=seed)

    # ---------------------------------------------------------- pathfinding
    def find_path(self, width, height, start, goal, walls=(), algorithm="astar",
                  diagonal=False):
        validation.validate_grid_request(width, height, start, goal, walls).raise_if_bad()
        grid = Grid(width, height, walls={tuple(w) for w in walls})
        result = pathfinding.find_path(grid, tuple(start), tuple(goal),
                                       algorithm=algorithm, diagonal=diagonal)
        self.stats["paths_found" if result.found else "paths_failed"] += 1
        return result

    def flow_field(self, width, height, goal, walls=()):
        grid = Grid(width, height, walls={tuple(w) for w in walls})
        return pathfinding.flow_field(grid, tuple(goal))

    # ---------------------------------------------------------- board games
    def best_tictactoe_move(self, board: str):
        validation.validate_board(board).raise_if_bad()
        result = search_mod.best_tictactoe_move(board)
        self.stats["moves_chosen"] += 1
        return result.move

    def mcts_tictactoe_move(self, board: str, iterations: int = 400):
        validation.validate_board(board).raise_if_bad()
        game = search_mod.TicTacToe()
        move, stats = MCTS(game, iterations=iterations,
                           seed=self.rng.randrange(1 << 30)).search(board)
        self.stats["moves_chosen"] += 1
        return move, stats

    # ---------------------------------------------------------- decisions
    def decide_utility(self, context: dict) -> str:
        validation.validate_context(context).raise_if_bad()
        self.stats["decisions"] += 1
        return self._utility.decide(context)

    def utility_scores(self, context: dict) -> dict:
        return self._utility.scores(context)

    def aggression(self, distance: float, health: float) -> float:
        return self._fuzzy.evaluate({"distance": distance, "health": health})

    def behavior_action(self, blackboard: dict) -> str:
        bb = bt.Blackboard(blackboard)
        bt.guard_tree().tick(bb)
        self.stats["decisions"] += 1
        return bb.get("action", "patrol")

    def npc_state(self, context: dict, ticks: int = 1) -> str:
        machine = fsm_mod.guard_agent_machine(dict(context))
        for _ in range(ticks):
            machine.fire("tick")
        return machine.current

    # ---------------------------------------------------------- planning
    def plan(self, goal: dict, start: dict = None, actions=None):
        result = goap_mod.plan(start or goap_mod.default_start(), goal,
                               actions or goap_mod.default_actions())
        if result.found:
            self.stats["plans_made"] += 1
        return result

    # ---------------------------------------------------------- learning
    def evolve(self, generations: int = 30, genome_length: int = 6,
               target=None):
        fitness = (genetic_mod.target_fitness(target) if target is not None
                   else genetic_mod.sphere_fitness)
        ga = genetic_mod.GeneticAlgorithm(
            fitness, genome_length=genome_length, low=-5, high=5,
            seed=self.rng.randrange(1 << 30))
        return ga.evolve(generations)

    def train_xor(self, epochs: int = 800):
        net = neural_mod.MLP([2, 8, 1], learning_rate=0.5,
                             seed=self.rng.randrange(1 << 30))
        loss = net.train(neural_mod.XOR_DATASET, epochs=epochs,
                         seed=self.rng.randrange(1 << 30))
        predictions = [round(net.predict(x)[0], 3)
                       for x, _ in neural_mod.XOR_DATASET]
        return {"loss": loss, "predictions": predictions, "network": net}

    def observe_opponent(self, moves):
        self._opponent.observe_many(moves)
        return {"predicted": self._opponent.predict_next(),
                "counter": self._opponent.suggest_counter()}

    # ---------------------------------------------------------- world gen
    def generate_cave(self, width=40, height=24):
        return procedural.cellular_cave(width, height,
                                        seed=self.rng.randrange(1 << 30))

    def generate_dungeon(self, width=48, height=32):
        return procedural.bsp_dungeon(width, height,
                                      seed=self.rng.randrange(1 << 30))

    def flock_demo(self, agents: int = 12, steps: int = 20):
        flock = [steering.Agent(
            position=Vec2(self.rng.uniform(0, 20), self.rng.uniform(0, 20)),
            velocity=Vec2(self.rng.uniform(-1, 1), self.rng.uniform(-1, 1)))
            for _ in range(agents)]
        for _ in range(steps):
            steering.flock_step(flock)
            for a in flock:  # keep the demo flock inside a 20x20 arena
                x = min(20.0, max(0.0, a.position.x))
                y = min(20.0, max(0.0, a.position.y))
                vx = -a.velocity.x if x != a.position.x else a.velocity.x
                vy = -a.velocity.y if y != a.position.y else a.velocity.y
                a.position, a.velocity = Vec2(x, y), Vec2(vx, vy)
        center = Vec2(sum(a.position.x for a in flock) / agents,
                      sum(a.position.y for a in flock) / agents)
        spread = sum(a.position.distance_to(center) for a in flock) / agents
        return {"agents": agents, "steps": steps,
                "center": center.as_tuple(), "mean_spread": spread}

    # ---------------------------------------------------------- reporting
    def snapshot(self) -> dict:
        return {"seed": self.seed, "stats": dict(self.stats),
                "inventory": subsystem_inventory()}

    def report(self) -> Report:
        report = Report()
        report.add("inventory", subsystem_inventory())
        report.add("stats", dict(self.stats))
        demo_path = self.find_path(12, 8, (0, 0), (11, 7),
                                   walls={(5, y) for y in range(6)})
        report.add("pathfinding_demo",
                   {"found": demo_path.found, "cost": demo_path.cost,
                    "expanded": demo_path.expanded,
                    "path_length": demo_path.length})
        report.add("tictactoe_demo",
                   {"board": "XX.OO....",
                    "best_move": self.best_tictactoe_move("XX.OO....")})
        plan = self.plan({"inside": True})
        report.add("goap_demo", {"plan": plan.names, "cost": plan.cost})
        report.add("fuzzy_demo",
                   {"near_healthy_aggression": round(self.aggression(1, 90), 2),
                    "far_aggression": round(self.aggression(30, 90), 2)})
        return report

    def benchmark_pathfinding(self, repeats: int = 5) -> dict:
        grid = self.generate_cave(60, 40)
        open_cells = sorted(procedural.largest_open_region(grid))
        start, goal = open_cells[0], open_cells[-1]
        result = benchmark(
            lambda: pathfinding.astar(grid, start, goal).cost, repeats)
        result.pop("result", None)
        return result
