# Algorithms

## Pathfinding
- **A\*** — Dijkstra guided by an admissible heuristic (Manhattan for
  4-connected grids, octile-style Chebyshev/Euclidean for diagonals).
  Optimal when the heuristic never overestimates; expands far fewer nodes
  than Dijkstra on open maps.
- **Dijkstra** — optimal, explores in cost order; run from the goal it gives
  a distance field for **flow fields** (many agents, one search).
- **BFS** — optimal in steps on unweighted grids.
- **Greedy best-first** — fastest, not optimal; useful for fleeing agents.
- **Path smoothing** — string-pulling with Bresenham line of sight.

## Adversarial search
- **Minimax + alpha-beta** — exact play; alpha-beta prunes branches that
  cannot affect the outcome (tic-tac-toe solved instantly).
- **Negamax** — the same search written from the mover's perspective.
- **MCTS/UCT** — selection by upper confidence bound, random rollouts,
  backpropagation; scales to games too big to solve exactly.

## Decision making
- **FSM** — explicit states/transitions with guards; predictable, debuggable.
- **Behaviour trees** — composable Sequence/Selector/Parallel/decorators;
  the industry standard for authored NPC logic.
- **Utility AI** — every action scores itself from response curves;
  multiplicative combination lets one consideration veto an action.
- **GOAP** — A* backwards/forwards over symbolic world states; plans emerge
  from action preconditions/effects instead of being authored.
- **Fuzzy logic** — membership functions + rules + centroid defuzzification
  for smooth analog outputs (aggression, steering blend weights).

## Learning
- **Genetic algorithm** — tournament selection, one-point crossover,
  Gaussian mutation, elitism; fitness history is monotone with elitism.
- **MLP** — backpropagation with sigmoid/tanh/ReLU; learns XOR.
- **Markov opponent model** — n-gram transition counts predict the
  opponent's next move; counter-move suggestion included.

## Procedural generation
- **Cellular automata caves** — random fill + majority-rule smoothing.
- **BSP dungeons** — recursive space partition, rooms, L-corridors.
- **Value noise** — fractal (multi-octave) smoothstep-interpolated lattice
  noise for heightmaps.
