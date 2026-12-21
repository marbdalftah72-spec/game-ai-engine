"""Runnable tour: python examples/demo.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from game_ai_engine import GameAIEngine


def main():
    engine = GameAIEngine(seed=7)

    path = engine.find_path(14, 9, (0, 0), (13, 8),
                            walls={(6, y) for y in range(7)})
    print("path:", path.path)
    print("cost:", path.cost, "expanded:", path.expanded)

    print("tic-tac-toe winning move:", engine.best_tictactoe_move("XX.OO...."))
    print("GOAP:", engine.plan({"inside": True}).names)
    print("utility:", engine.decide_utility(
        {"hunger": 0.95, "food_available": 1, "tiredness": 0.1,
         "danger": 0.0, "health": 1.0, "curiosity": 0.2}))
    print("aggression near/healthy:", round(engine.aggression(1, 95), 1))
    print("aggression far:", round(engine.aggression(40, 95), 1))
    print("behaviour:", engine.behavior_action({"health": 10,
                                                "enemy_distance": 1}))
    print("npc:", engine.npc_state({"health": 90, "enemy_seen": True,
                                    "in_range": False}, ticks=1))
    evolved = engine.evolve(generations=40, genome_length=5)
    print("evolved fitness:", round(evolved.best.fitness, 4))
    print("xor:", engine.train_xor()["predictions"])
    print("opponent:", engine.observe_opponent(
        ["rock", "paper", "rock", "paper", "rock"]))
    cave = engine.generate_cave(40, 16)
    print(cave.render())
    print(engine.report().to_markdown())


if __name__ == "__main__":
    main()
