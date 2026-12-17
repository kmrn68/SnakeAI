"""Headless (no graphics) training for the Snake agent.

Examples:
    python train.py                    # 1500 episodes, continues the saved model
    python train.py --episodes 20000
    python train.py --fresh            # ignore the saved model, start from zero
    python train.py --seed 42
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from agent import N_ACTIONS, N_STATES, Agent
from game import SnakeGame
from model import Checkpoint, ModelError, load_checkpoint, save_checkpoint

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "models" / "q_table.pkl"
DEFAULT_HISTORY_PATH = ROOT / "results" / "training_history.csv"
MAX_IDLE_STEPS = 800


def train(
    agent: Agent,
    game: SnakeGame,
    episodes: int,
    report_every: int = 100,
    verbose: bool = True,
    on_episode: Callable[[int], bool] | None = None,
) -> pd.DataFrame:
    """Train the agent in place and return one row of statistics per episode.

    Ctrl+C stops training early; the episodes finished so far are returned.
    ``on_episode`` is called with the number of finished episodes and can
    return False to stop early (the menu uses it for its progress bar).
    """
    if episodes < 1 or report_every < 1:
        raise ValueError("episodes and report_every must be positive.")

    rows: list[dict[str, Any]] = []
    recent: deque[int] = deque(maxlen=report_every)
    best = 0
    start = time.perf_counter()
    try:
        for episode in range(1, episodes + 1):
            epsilon = agent.epsilon  # the value used during this episode
            stats = agent.run_episode(game)
            elapsed = time.perf_counter() - start
            rows.append(
                {
                    "episode": episode,
                    "score": stats.score,
                    "reward": round(stats.reward, 3),
                    "steps": stats.steps,
                    "epsilon": round(epsilon, 5),
                    "elapsed_s": round(elapsed, 3),
                }
            )
            recent.append(stats.score)
            best = max(best, stats.score)
            if verbose and (episode % report_every == 0 or episode == episodes):
                print(
                    f"Episode {episode:6d}/{episodes} | {episode / episodes:4.0%}"
                    f" | avg score {sum(recent) / len(recent):6.2f} | best {best:3d}"
                    f" | {elapsed:6.1f} s | {episode / elapsed:5.0f} ep/s"
                )
            if on_episode is not None and not on_episode(episode):
                break
    except KeyboardInterrupt:
        if verbose:
            print(f"\nStopped by user after {len(rows)} episodes.")
    return pd.DataFrame(rows)


def save_history(history: pd.DataFrame, path: Path) -> Path:
    """Write the history to CSV, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        history.to_csv(path, index=False)
    except PermissionError:
        # On Windows this usually means the CSV is open in Excel.
        path = path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        history.to_csv(path, index=False)
    return path


def load_or_none(path: Path) -> Checkpoint | None:
    """Load the saved model; set a corrupted file aside instead of crashing."""
    try:
        return load_checkpoint(path, N_STATES, N_ACTIONS)
    except ModelError as error:
        aside = path.with_name(f"{path.stem}_corrupted_{time.strftime('%Y%m%d_%H%M%S')}.pkl")
        os.replace(path, aside)
        print(f"WARNING: the saved model could not be loaded ({error})")
        print(f"It was moved to {aside.name}. Starting from zero.\n")
        return None


def load_history(path: Path, episodes: int) -> pd.DataFrame:
    """Return the saved history up to ``episodes``, or an empty frame."""
    try:
        history = pd.read_csv(path)
        return history[history["episode"] <= episodes]
    except (FileNotFoundError, KeyError, ValueError):
        return pd.DataFrame()


def run_training(
    episodes: int,
    fresh: bool = False,
    seed: int | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    history_path: Path = DEFAULT_HISTORY_PATH,
    on_episode: Callable[[int], bool] | None = None,
) -> None:
    """Load or create a model, train it, and save the model and its history."""
    agent = Agent(seed=seed)
    checkpoint = None if fresh else load_or_none(model_path)
    previous = 0
    if checkpoint is None:
        print("Starting a new model.")
    else:
        agent.q, agent.epsilon, previous = checkpoint.q, checkpoint.epsilon, checkpoint.episodes
        print(f"Loaded a model with {previous} episodes of experience. Continuing.")
    game = SnakeGame(max_idle_steps=MAX_IDLE_STEPS, seed=seed)
    print(f"Training for {episodes} episodes (Ctrl+C to stop early)\n")

    history = train(agent, game, episodes, on_episode=on_episode)
    if history.empty:
        print("No episode finished, nothing to save.")
        return

    total = previous + len(history)
    save_checkpoint(model_path, agent.q, agent.epsilon, total)

    elapsed = history["elapsed_s"].iloc[-1]
    history["episode"] += previous
    if previous:
        old = load_history(history_path, previous)
        if not old.empty:
            history["elapsed_s"] += old["elapsed_s"].iloc[-1]
            history = pd.concat([old, history], ignore_index=True)
    saved_history = save_history(history, history_path)

    this_run = history["score"].tail(total - previous)
    last = this_run.tail(500)
    print(f"\nTraining time:            {elapsed:.1f} s")
    print(f"Average score (last {len(last)}): {last.mean():.2f}")
    print(f"Best score (this run):    {this_run.max()}")
    print(f"Total experience:         {total} episodes")
    print(f"Model saved to:           {model_path}")
    print(f"History saved to:         {saved_history}")


def main(
    argv: list[str] | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    history_path: Path = DEFAULT_HISTORY_PATH,
) -> None:
    parser = argparse.ArgumentParser(description="Train the Snake agent headless.")
    parser.add_argument("--episodes", type=int, default=1500, help="games to play (default: 1500)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for a reproducible run")
    parser.add_argument("--fresh", action="store_true", help="start from zero and replace the saved model")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    run_training(args.episodes, args.fresh, args.seed, model_path, history_path)


if __name__ == "__main__":
    main()
