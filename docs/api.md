# API reference

## Facade

```python
from game_ai_engine import GameAIEngine
engine = GameAIEngine(seed=42)
```

| Method | Returns |
|---|---|
| `find_path(w, h, start, goal, walls=(), algorithm="astar", diagonal=False)` | `PathResult(path, cost, expanded)` |
| `flow_field(w, h, goal, walls=())` | dict cell → next cell |
| `best_tictactoe_move(board)` | cell index 0–8 or `None` |
| `mcts_tictactoe_move(board, iterations=400)` | `(move, stats)` |
| `decide_utility(context)` / `utility_scores(context)` | action name / dict |
| `aggression(distance, health)` | float 0–100 |
| `behavior_action(blackboard)` | `"flee" / "attack" / "patrol"` |
| `npc_state(context, ticks=1)` | FSM state name |
| `plan(goal, start=None, actions=None)` | `PlanResult` with `.names`, `.cost` |
| `evolve(generations=30, genome_length=6, target=None)` | `EvolutionResult` |
| `train_xor(epochs=800)` | `{"loss", "predictions", "network"}` |
| `observe_opponent(moves)` | `{"predicted", "counter"}` |
| `generate_cave(w, h)` / `generate_dungeon(w, h)` | `Grid` / `(Grid, rooms)` |
| `flock_demo(agents=12, steps=20)` | dict with center and spread |
| `snapshot()` / `report()` / `benchmark_pathfinding()` | dict / `Report` / dict |

## Key subsystem APIs

- `pathfinding.astar(grid, start, goal, heuristic="manhattan", diagonal=False)`
  — heuristics: `manhattan`, `euclidean`, `chebyshev`, `zero`.
- `search.minimax(game, state, depth)` / `search.negamax(...)` — implement
  `search.Game` (`legal_moves`, `apply`, `is_terminal`, `evaluate`,
  `current_player`; players are `+1`/`-1`).
- `mcts.MCTS(game, iterations, exploration, seed).search(state)` → `(move, stats)`.
- `fsm.StateMachine(initial, context)` with `add_transition(src, event, dst,
  guard=, action=)`, `fire(event)`, `can(event)`, `history`.
- `behavior_tree` nodes: `Sequence`, `Selector`, `Parallel`, `Inverter`,
  `Succeeder`, `Repeat`, `Cooldown`, `Action`, `Condition`; tick with a
  `Blackboard` (a dict) and get a `Status`.
- `steering`: `seek/flee/arrive/pursue/evade/wander/obstacle_avoidance`,
  boids `separation/alignment/cohesion`, `flock_step(agents)`.
- `utility.UtilityBrain(actions).decide(context)`; curves: `linear`,
  `inverse`, `quadratic`, `logistic`, `threshold`, `bell`.
- `goap.plan(start, goal, actions)` with `goap.Action(name, pre, effects, cost)`.
- `fuzzy.FuzzySystem(output_var)`, `add_input`, `add_rule(conditions, output)`,
  `evaluate(values)`.
- `genetic.GeneticAlgorithm(fitness, genome_length, ...).evolve(generations)`.
- `neural.MLP([2, 8, 1]).train(dataset, epochs)`, `.predict(x)`, JSON via
  `to_dict`/`from_dict`.
- `markov.MarkovChain(order).train(seq)`, `.predict(context)`,
  `.probabilities(context)`, `.generate(seed_seq, length)`.
- `procedural.cellular_cave / bsp_dungeon / value_noise / heightmap_to_grid`.
- `persistence.save_json/load_json/save_grid/load_grid/save_network/...`
  (atomic writes).
- `validation.validate_grid_request / validate_board / validate_context`
  → `ValidationReport` with `.ok`, `.errors`, `.raise_if_bad()`.

## CLI

```
python -m game_ai_engine.cli [--seed N] <command>
commands: demo inventory pathfind tictactoe evolve plan fuzzy decide
          cave report bench xor
```
