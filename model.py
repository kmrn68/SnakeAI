"""The Q-table and the Q-Learning update rule.

This module knows nothing about Snake: it only maps integer states to
action values, and saves or loads them safely with pickle.
"""

from __future__ import annotations

import math
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1


class ModelError(Exception):
    """A model file exists but cannot be used (corrupted or incompatible)."""


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Everything needed to continue training where it stopped."""

    q: "QTable"
    epsilon: float
    episodes: int


class _SafeUnpickler(pickle.Unpickler):
    """Allow plain data only, so a malicious .pkl file cannot run code."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Forbidden object in model file: {module}.{name}")


def save_checkpoint(path: Path, q: "QTable", epsilon: float, episodes: int) -> None:
    """Save atomically: a crash mid-write leaves the previous file intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": FORMAT_VERSION,
        "values": q.values.tolist(),
        "alpha": float(q.alpha),
        "gamma": float(q.gamma),
        "epsilon": float(epsilon),
        "episodes": int(episodes),
    }
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "wb") as file:
        pickle.dump(data, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)


def load_checkpoint(path: Path, n_states: int, n_actions: int) -> Checkpoint | None:
    """Load a saved model.

    Returns None if the file does not exist. Raises ModelError if it exists
    but is unreadable, corrupted or has the wrong shape.
    """
    if not path.exists():
        return None
    try:
        with open(path, "rb") as file:
            data = _SafeUnpickler(file).load()
        if data["version"] != FORMAT_VERSION:
            raise ValueError(f"unsupported version {data['version']}")
        values = np.asarray(data["values"], dtype=np.float64)
        if values.shape != (n_states, n_actions):
            raise ValueError(f"expected shape {(n_states, n_actions)}, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("Q-table contains NaN or infinite values")
        epsilon, episodes = float(data["epsilon"]), int(data["episodes"])
        if not (math.isfinite(epsilon) and 0 <= epsilon <= 1) or episodes < 0:
            raise ValueError("invalid epsilon or episode count")
        q = QTable(n_states, n_actions, float(data["alpha"]), float(data["gamma"]))
        q.values = values
    except Exception as error:  # a damaged pickle can raise almost anything
        raise ModelError(f"{type(error).__name__}: {error}") from error
    return Checkpoint(q, epsilon, episodes)


class QTable:
    """Tabular action-value function Q(s, a)."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
    ) -> None:
        if n_states < 1 or n_actions < 1:
            raise ValueError("n_states and n_actions must be positive.")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1].")
        self.alpha = alpha
        self.gamma = gamma
        # All zeros: the agent starts with no knowledge at all.
        self.values = np.zeros((n_states, n_actions), dtype=np.float64)

    def best_action(self, state: int, rng: np.random.Generator) -> int:
        """Return the highest-valued action, breaking ties at random."""
        row = self.values[state].tolist()
        top = max(row)
        if row.count(top) == 1:  # fast path: no tie to break
            return row.index(top)
        best = [action for action, value in enumerate(row) if value == top]
        return best[int(rng.integers(len(best)))]

    def update(
        self, state: int, action: int, reward: float, next_state: int, done: bool
    ) -> None:
        """Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]"""
        future = 0.0 if done else self.gamma * max(self.values[next_state].tolist())
        current = self.values.item(state, action)
        self.values[state, action] = current + self.alpha * (reward + future - current)
