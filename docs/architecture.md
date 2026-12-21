# Architecture

## Layers

1. **Foundations** — `vectors` (immutable 2D math) and `grid` (tile world,
   walls, costs, line of sight, flood fill). Everything spatial builds on these.
2. **Search** — `pathfinding` (A*, Dijkstra, BFS, greedy, flow fields),
   `search` (minimax/alpha-beta/negamax over a `Game` interface), `mcts`
   (UCT rollouts over the same interface).
3. **Decision making** — `fsm`, `behavior_tree`, `utility`, `goap`, `fuzzy`.
   Five different answers to "what should this NPC do now?", each suited to a
   different game: FSMs for simple guards, behaviour trees for authored
   hierarchies, utility AI for needs-driven agents, GOAP for emergent plans,
   fuzzy logic for smooth analog responses.
4. **Movement** — `steering`: Reynolds behaviours plus boids flocking.
5. **Learning** — `genetic` (evolution), `neural` (MLP + backprop),
   `markov` (opponent modelling).
6. **World generation** — `procedural`: cellular caves, BSP dungeons,
   fractal value noise.
7. **Services** — `validation` (structured errors), `persistence` (atomic
   JSON), `reporting` (JSON/Markdown reports, benchmarks).
8. **Facade + CLI** — `engine.GameAIEngine` composes all of the above behind
   one object with usage stats; `cli` exposes it as subcommands.

## Design rules

- **Standard library only.** Every subsystem is readable, hackable Python.
- **Determinism on request.** Every stochastic subsystem accepts a seed.
- **Validation at the boundary.** The facade validates requests and raises
  `ValueError` with all problems listed, never a bare `KeyError` deep inside.
- **Data over callbacks where possible.** GOAP actions, utility
  considerations and fuzzy rules are plain dataclasses that serialize.
- **No global state.** Engines, brains and machines are instances.

## Data flow example

`GameAIEngine.find_path` → `validation.validate_grid_request` →
`grid.Grid` → `pathfinding.find_path` → `PathResult` → stats updated →
optionally rendered by `Grid.render` or serialized via `persistence`.
