# Game AI Engine

A dependency-free Python toolkit for building game artificial
intelligence: pathfinding, adversarial search, Monte Carlo tree search,
finite-state machines, behaviour trees, steering, utility AI, GOAP planning,
fuzzy logic, genetic algorithms, a small neural network, Markov opponent
modelling, and procedural map generation — unified behind one facade API
and a command-line interface.

Pure Python standard library. No third-party packages, no network, no GPU.

## Quick start

```bash
python -m game_ai_engine.cli demo
python -m game_ai_engine.cli pathfind --width 10 --height 10 --start 0,0 --goal 9,9 --wall 5,0 --wall 5,1
python -m game_ai_engine.cli tictactoe --board "XX.OO...."
python -m game_ai_engine.cli evolve --generations 30 --seed 7
python -m game_ai_engine.cli report --output report.json
python -m unittest discover -s tests -v
```

## Library use

```python
from game_ai_engine import GameAIEngine

engine = GameAIEngine(seed=42)
path = engine.find_path(width=12, height=8, start=(0, 0), goal=(11, 7),
                        walls={(5, y) for y in range(6)})
move = engine.best_tictactoe_move("XX.OO....")   # -> 2 (winning move)
plan = engine.plan(goal={"has_key": True, "door_open": True})
print(engine.report())
```

## Subsystems

| Module | What it provides |
|---|---|
| `vectors` | Immutable 2D vectors, angles, interpolation |
| `grid` | Tile grid, neighbours, line of sight, flood fill |
| `pathfinding` | A*, Dijkstra, BFS, greedy best-first, flow fields, path smoothing |
| `search` | Minimax + alpha-beta, negamax, tic-tac-toe & connect-style evaluators |
| `mcts` | Monte Carlo tree search (UCT) for turn-based games |
| `fsm` | Finite-state machines with guards, history, hierarchical states |
| `behavior_tree` | Sequence/selector/parallel/decorator nodes, blackboard |
| `steering` | Seek, flee, arrive, pursue, evade, wander, flocking (boids) |
| `utility` | Utility AI: curves, considerations, scored action selection |
| `goap` | Goal-oriented action planning (A* over world states) |
| `fuzzy` | Fuzzy sets, membership functions, rule inference, defuzzification |
| `genetic` | Genetic algorithm: selection, crossover, mutation, elitism |
| `neural` | Feed-forward MLP with backpropagation, trained in pure Python |
| `markov` | Markov chains + n-gram opponent move prediction |
| `procedural` | Cellular-automata caves, BSP rooms, value-noise heightmaps |
| `persistence` | JSON save/load of engine state, agents, and reports |
| `validation` | Input validation with structured error reporting |
| `reporting` | Run reports: subsystem stats, benchmarks, JSON/Markdown export |
| `engine` | `GameAIEngine` facade tying every subsystem together |
| `cli` | Command-line interface (`demo`, `pathfind`, `tictactoe`, `evolve`, `plan`, `fuzzy`, `report`, `bench`) |

## Documentation

- [Architecture](docs/architecture.md)
- [API reference](docs/api.md)
- [Algorithms](docs/algorithms.md)
- [Examples](examples/demo.py)

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![Game AI Engine cover](https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Game%20AI%20Engine&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Game AI Engine repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=game-ai-engine&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
