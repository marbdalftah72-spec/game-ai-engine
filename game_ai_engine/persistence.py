"""JSON persistence for grids, networks, chains and engine snapshots."""
from __future__ import annotations

import json
import os
import tempfile


def save_json(data, path: str) -> str:
    """Atomic write via temp file + rename."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def load_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_grid(grid, path: str) -> str:
    return save_json({"kind": "grid", "grid": grid.to_dict()}, path)


def load_grid(path: str):
    from .grid import Grid
    data = load_json(path)
    return Grid.from_dict(data["grid"] if data.get("kind") == "grid" else data)


def save_network(net, path: str) -> str:
    return save_json({"kind": "mlp", "network": net.to_dict()}, path)


def load_network(path: str):
    from .neural import MLP
    data = load_json(path)
    return MLP.from_dict(data["network"] if data.get("kind") == "mlp" else data)


def chain_to_dict(chain) -> dict:
    return {"order": chain.order,
            "transitions": {"|".join(map(str, ctx)): dict(counter)
                            for ctx, counter in chain.transitions.items()}}


def save_snapshot(snapshot: dict, path: str) -> str:
    return save_json({"kind": "snapshot", "snapshot": snapshot}, path)


def load_snapshot(path: str) -> dict:
    data = load_json(path)
    return data["snapshot"] if data.get("kind") == "snapshot" else data
