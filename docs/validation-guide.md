# Validation Guide

This guide complements the README and existing documentation for **Game AI Engine** (pathfinding, search, MCTS, behaviour trees, steering, GOAP, fuzzy logic and evolution). It records checks that keep changes safe and test scenarios worth adding next.

## Validation checklist

- Seed every randomised algorithm (MCTS, evolution) in tests so results are reproducible.
- Test pathfinding on a fully blocked grid and where start equals goal.
- Assert steering stays within configured maximum speed and turn rate; verify behaviour-tree success/failure/running transitions.

## Suggested test additions

- Compare A* path cost against a Dijkstra reference on a small grid.
- Add a GOAP scenario with an unreachable goal and assert a clean no-plan result.

## Running the existing tests

From the repository root, run the project's documented test command. For `unittest`-style suites:

```bash
python -m unittest discover -s tests -v
```

If `pytest` is available, `python -m pytest -q` runs the same suite. A change is ready when the full suite passes and new behaviour ships with a test that fails without the change.

## Contribution notes

- Keep examples synthetic and self-contained; do not commit real personal data, credentials or private documents.
- Prefer small, focused commits stating the behaviour changed.
- Update README/API documentation in the same change whenever public behaviour changes.
