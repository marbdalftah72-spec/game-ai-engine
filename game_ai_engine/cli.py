"""Command-line interface: python -m game_ai_engine.cli <command>."""
from __future__ import annotations

import argparse
import json
import sys

from .engine import GameAIEngine
from .grid import Grid
from .persistence import save_json
from .reporting import subsystem_inventory


def _parse_cell(text):
    x, y = text.split(",")
    return (int(x), int(y))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="game-ai",
                                     description="Game AI Engine CLI")
    parser.add_argument("--seed", type=int, default=42)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run a tour of every subsystem")
    sub.add_parser("inventory", help="list subsystems")

    p = sub.add_parser("pathfind", help="find a path on a grid")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--height", type=int, default=8)
    p.add_argument("--start", default="0,0")
    p.add_argument("--goal", default="11,7")
    p.add_argument("--wall", action="append", default=[])
    p.add_argument("--algorithm", default="astar",
                   choices=["astar", "dijkstra", "bfs", "greedy"])
    p.add_argument("--diagonal", action="store_true")

    p = sub.add_parser("tictactoe", help="best move for a board like XX.OO....")
    p.add_argument("--board", default=".........")
    p.add_argument("--mcts", type=int, default=0, help="MCTS iterations (0=off)")

    p = sub.add_parser("evolve", help="genetic algorithm demo")
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--genes", type=int, default=6)

    p = sub.add_parser("plan", help="GOAP locked-door plan")
    p.add_argument("--goal", default="inside")

    p = sub.add_parser("fuzzy", help="fuzzy aggression score")
    p.add_argument("--distance", type=float, default=3.0)
    p.add_argument("--health", type=float, default=80.0)

    p = sub.add_parser("decide", help="utility AI decision")
    p.add_argument("--hunger", type=float, default=0.8)
    p.add_argument("--danger", type=float, default=0.1)
    p.add_argument("--tiredness", type=float, default=0.2)
    p.add_argument("--health", type=float, default=0.9)
    p.add_argument("--food", type=float, default=1.0)
    p.add_argument("--curiosity", type=float, default=0.5)

    p = sub.add_parser("cave", help="generate a cellular cave")
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--height", type=int, default=20)

    p = sub.add_parser("report", help="write a JSON/Markdown report")
    p.add_argument("--output", default="")
    p.add_argument("--format", choices=["json", "markdown"], default="json")

    sub.add_parser("bench", help="benchmark A* on a generated cave")
    sub.add_parser("xor", help="train the MLP on XOR")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    engine = GameAIEngine(seed=args.seed)
    cmd = args.command

    if cmd == "inventory":
        print(json.dumps(subsystem_inventory(), indent=2))
    elif cmd == "demo":
        path = engine.find_path(12, 8, (0, 0), (11, 7),
                                walls={(5, y) for y in range(6)})
        grid = Grid(12, 8, walls={(5, y) for y in range(6)})
        print(grid.render(path.path, (0, 0), (11, 7)))
        print(f"path cost={path.cost} expanded={path.expanded}")
        print("tic-tac-toe XX.OO.... best move:",
              engine.best_tictactoe_move("XX.OO...."))
        print("GOAP plan:", engine.plan({"inside": True}).names)
        print("utility decision:", engine.decide_utility(
            {"hunger": 0.9, "food_available": 1, "tiredness": 0.1,
             "danger": 0.0, "health": 1.0, "curiosity": 0.3}))
        print("fuzzy aggression (near, healthy):",
              round(engine.aggression(1, 90), 2))
        print("behaviour tree:", engine.behavior_action(
            {"health": 90, "enemy_distance": 1}))
        print("NPC state:", engine.npc_state(
            {"health": 90, "enemy_seen": True, "in_range": True}, ticks=2))
        print("flock:", engine.flock_demo())
        print("opponent:", engine.observe_opponent(
            ["rock", "paper", "rock", "paper", "rock"]))
        print("stats:", engine.stats)
    elif cmd == "pathfind":
        walls = [_parse_cell(w) for w in args.wall]
        result = engine.find_path(args.width, args.height,
                                  _parse_cell(args.start), _parse_cell(args.goal),
                                  walls=walls, algorithm=args.algorithm,
                                  diagonal=args.diagonal)
        grid = Grid(args.width, args.height, walls=set(walls))
        print(grid.render(result.path, _parse_cell(args.start),
                          _parse_cell(args.goal)))
        print(json.dumps({"found": result.found, "cost": result.cost,
                          "expanded": result.expanded,
                          "path": result.path}))
        return 0 if result.found else 1
    elif cmd == "tictactoe":
        move = engine.best_tictactoe_move(args.board)
        out = {"board": args.board, "best_move": move}
        if args.mcts:
            mcts_move, stats = engine.mcts_tictactoe_move(args.board, args.mcts)
            out["mcts_move"] = mcts_move
            out["mcts_stats"] = {str(k): v for k, v in stats.items()}
        print(json.dumps(out, indent=2))
    elif cmd == "evolve":
        result = engine.evolve(generations=args.generations,
                               genome_length=args.genes)
        print(json.dumps({"best_fitness": result.best.fitness,
                          "best_genome": [round(g, 4) for g in result.best.genome],
                          "history": [round(h, 4) for h in result.history]},
                         indent=2))
    elif cmd == "plan":
        result = engine.plan({args.goal: True})
        print(json.dumps({"goal": args.goal, "plan": result.names,
                          "cost": result.cost}))
        return 0 if result.found else 1
    elif cmd == "fuzzy":
        print(json.dumps({"distance": args.distance, "health": args.health,
                          "aggression": round(
                              engine.aggression(args.distance, args.health), 2)}))
    elif cmd == "decide":
        context = {"hunger": args.hunger, "danger": args.danger,
                   "tiredness": args.tiredness, "health": args.health,
                   "food_available": args.food, "curiosity": args.curiosity}
        print(json.dumps({"decision": engine.decide_utility(context),
                          "scores": {k: round(v, 4) for k, v in
                                     engine.utility_scores(context).items()}},
                         indent=2))
    elif cmd == "cave":
        print(engine.generate_cave(args.width, args.height).render())
    elif cmd == "report":
        report = engine.report()
        text = report.to_json() if args.format == "json" else report.to_markdown()
        if args.output:
            if args.format == "json":
                save_json(report.to_dict(), args.output)
            else:
                with open(args.output, "w", encoding="utf-8") as fh:
                    fh.write(text)
            print(f"wrote {args.output}")
        else:
            print(text)
    elif cmd == "bench":
        print(json.dumps(engine.benchmark_pathfinding(), indent=2))
    elif cmd == "xor":
        result = engine.train_xor()
        print(json.dumps({"loss": result["loss"],
                          "predictions": result["predictions"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
