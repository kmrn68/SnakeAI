"""Evaluate the trained Snake AI against a random agent and plot its learning.

Examples:
    python evaluate.py                  # 300 games per agent, then show the plots
    python evaluate.py --episodes 1000
    python evaluate.py --no-show        # save the plots without opening a window
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from agent import ACTIONS, N_ACTIONS, N_STATES, Agent
from game import Action, SnakeGame
from model import ModelError, load_checkpoint
from train import DEFAULT_HISTORY_PATH, DEFAULT_MODEL_PATH, MAX_IDLE_STEPS, save_history

RESULTS_DIR = DEFAULT_HISTORY_PATH.parent


class RandomAgent(Agent):
    """Baseline: picks each action uniformly at random and never learns."""

    def act(self, state: int, explore: bool = True) -> Action:
        return ACTIONS[self.rng.integers(N_ACTIONS)]


def evaluate_agent(agent: Agent, episodes: int, seed: int) -> dict[str, Any]:
    """Play ``episodes`` games without learning and summarize them."""
    if episodes < 1:
        raise ValueError("episodes must be positive.")
    game = SnakeGame(max_idle_steps=MAX_IDLE_STEPS, seed=seed)
    start = time.perf_counter()
    stats = [agent.run_episode(game, learn=False) for _ in range(episodes)]
    return {
        "episodes": episodes,
        "average_score": round(sum(s.score for s in stats) / episodes, 2),
        "max_score": max(s.score for s in stats),
        "average_reward": round(sum(s.reward for s in stats) / episodes, 2),
        "evaluation_time_s": round(time.perf_counter() - start, 2),
    }


def plot_history(history: pd.DataFrame, path: Path, show: bool) -> None:
    """Draw the four training plots in one figure and save it as a PNG."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = min(100, len(history))
    episode, score = history["episode"], history["score"]
    average = score.rolling(window, min_periods=1).mean()
    reward_average = history["reward"].rolling(window, min_periods=1).mean()

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    figure.suptitle("Snake AI training", fontsize=14, fontweight="bold")
    (a, b), (c, d) = axes

    a.scatter(episode, score, s=5, alpha=0.35, color="#2a9d5c", linewidths=0)
    a.set(title="1. Score per episode", xlabel="Episode", ylabel="Score")
    b.plot(episode, average, color="#d6336c")
    b.set(title=f"2. Moving average score ({window} episodes)", xlabel="Episode", ylabel="Score")
    c.plot(episode, history["reward"], color="#1c7ed6", alpha=0.2, label="per episode")
    c.plot(episode, reward_average, color="#1c7ed6", label=f"average of {window}")
    c.set(title="3. Reward per episode", xlabel="Episode", ylabel="Total reward")
    c.legend()
    d.plot(history["elapsed_s"], average, color="#e8890c")
    d.set(title="4. Learning progress over time", xlabel="Training time (s)", ylabel="Average score")
    for axis in axes.flat:
        axis.grid(alpha=0.25)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(figure)


def main(
    argv: list[str] | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    history_path: Path = DEFAULT_HISTORY_PATH,
    results_dir: Path = RESULTS_DIR,
) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained Snake AI.")
    parser.add_argument("--episodes", type=int, default=300, help="games per agent (default: 300)")
    parser.add_argument("--seed", type=int, default=123, help="random seed (default: 123)")
    parser.add_argument("--no-show", action="store_true", help="save the plots without displaying them")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    try:
        checkpoint = load_checkpoint(model_path, N_STATES, N_ACTIONS)
    except ModelError as error:
        sys.exit(f"The saved model could not be loaded ({error}). Run: python train.py")
    if checkpoint is None:
        sys.exit("No trained model found. Run this first: python train.py")

    trained = Agent(seed=args.seed)
    trained.q = checkpoint.q
    print(f"Playing {args.episodes} games with each agent...\n")
    results = pd.DataFrame(
        [
            {"agent": "Trained AI", **evaluate_agent(trained, args.episodes, args.seed)},
            {"agent": "Random", **evaluate_agent(RandomAgent(seed=args.seed), args.episodes, args.seed)},
        ]
    )

    print(f"{'':16}{'Trained AI':>12}{'Random':>12}")
    for label, column in [
        ("Average score", "average_score"),
        ("Max score", "max_score"),
        ("Average reward", "average_reward"),
        ("Games", "episodes"),
    ]:
        print(f"{label:16}{results[column].iloc[0]:>12}{results[column].iloc[1]:>12}")
    saved = save_history(results, results_dir / "evaluation.csv")
    print(f"\nTraining experience: {checkpoint.episodes} episodes")

    try:
        history = pd.read_csv(history_path)
        missing = {"episode", "score", "reward", "elapsed_s"} - set(history.columns)
        if history.empty or missing:
            raise ValueError("the file is empty or has missing columns")
    except (FileNotFoundError, ValueError) as error:
        print(f"Results saved to:    {saved}")
        print(f"No plots: training history is unavailable ({error}).")
        return

    print(f"Training time:       {history['elapsed_s'].iloc[-1]:.1f} s")
    print(f"Results saved to:    {saved}")
    plot_path = results_dir / "training_plots.png"
    print(f"Plots saved to:      {plot_path}")
    if not args.no_show:
        print("\nClose the plot window to finish.")
    plot_history(history, plot_path, show=not args.no_show)


if __name__ == "__main__":
    main()
