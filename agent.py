"""Q-Learning agent for Snake: state encoding, rewards and exploration.

Run this file directly for a short learning demo:  python agent.py
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from game import DELTAS, TURNS, Action, EndReason, Point, SnakeGame, StepResult
from model import QTable

N_FEATURES = 14
N_STATES = 2**N_FEATURES
N_ACTIONS = len(Action)
ACTIONS = tuple(Action)

# For each current direction: the (dx, dy) of going straight, right and left.
# Precomputed so encode_state does no enum construction in the hot loop.
_PROBES = tuple(tuple(DELTAS[(d + turn) % 4] for turn in TURNS) for d in range(4))


def has_room(game: SnakeGame, start: Point) -> bool:
    """Return True if, entering ``start``, the snake can reach enough free cells.

    A flood fill from ``start`` that stops as soon as it has found as many
    cells as the snake is long (or reached the tail cell itself). False means
    the move is fatal or leads into a pocket too small for the body.
    """
    width, height, occupied = game.width, game.height, game.occupied
    tail, needed = game.snake[-1], len(game.snake)
    x, y = start
    if not (0 <= x < width and 0 <= y < height):
        return False
    if start == tail:
        return True
    if start in occupied:
        return False
    seen = {start}
    stack = [start]
    while stack:
        x, y = stack.pop()
        for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            cx, cy = cell
            if cell in seen or not (0 <= cx < width and 0 <= cy < height):
                continue
            if cell in occupied and cell != tail:
                continue
            seen.add(cell)
            if len(seen) >= needed:
                return True
            stack.append(cell)
    return False


def encode_state(game: SnakeGame) -> int:
    """Pack the 14 boolean observations into one integer (the Q-table row).

    Bits 0-2:  danger straight, right, left
    Bits 3-6:  moving up, right, down, left
    Bits 7-10: food is up, right, down, left of the head
    Bits 11-13: not enough room straight, right, left (dead end or trap)
    """
    d = game.direction
    hx, hy = game.snake[0]
    collides = game.collision_at
    (ax, ay), (bx, by), (cx, cy) = _PROBES[d]
    state = 1 << (3 + d)
    if collides((hx + ax, hy + ay)):
        state |= 1
    if collides((hx + bx, hy + by)):
        state |= 2
    if collides((hx + cx, hy + cy)):
        state |= 4
    if not has_room(game, (hx + ax, hy + ay)):
        state |= 1 << 11
    if not has_room(game, (hx + bx, hy + by)):
        state |= 1 << 12
    if not has_room(game, (hx + cx, hy + cy)):
        state |= 1 << 13
    if game.food is not None:
        fx, fy = game.food
        state |= (fy < hy) << 7 | (fx > hx) << 8 | (fy > hy) << 9 | (fx < hx) << 10
    return state


@dataclass(frozen=True, slots=True)
class Rewards:
    food: float = 10.0
    death: float = -10.0  # wall, self-collision or starvation
    win: float = 100.0
    step: float = -0.01
    shaping: float = 1.0  # weight of the potential-based distance term


def potential(game: SnakeGame) -> float:
    """Phi(s): close to 1 next to the food, close to 0 far away, 0 if terminal."""
    if game.done or game.food is None:
        return 0.0
    (hx, hy), (fx, fy) = game.head, game.food
    return 1.0 - (abs(hx - fx) + abs(hy - fy)) / (game.width + game.height)


def compute_reward(
    result: StepResult,
    phi_before: float,
    phi_after: float,
    gamma: float,
    rewards: Rewards,
) -> float:
    """Base reward plus potential-based shaping: gamma * Phi(s') - Phi(s)."""
    if result.reason is EndReason.WON:
        base = rewards.win
    elif result.done:
        base = rewards.death
    elif result.ate_food:
        base = rewards.food
    else:
        base = rewards.step
    return base + rewards.shaping * (gamma * phi_after - phi_before)


@dataclass(frozen=True, slots=True)
class EpisodeStats:
    score: int
    reward: float
    steps: int


class Agent:
    """Epsilon-greedy Q-Learning agent."""

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.001,
        epsilon_decay: float = 0.99,
        rewards: Rewards | None = None,
        seed: int | None = None,
    ) -> None:
        if not 0 <= epsilon_min <= epsilon <= 1:
            raise ValueError("Expected 0 <= epsilon_min <= epsilon <= 1.")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1].")
        self.q = QTable(N_STATES, N_ACTIONS, alpha, gamma)
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rewards = rewards or Rewards()
        self.rng = np.random.default_rng(seed)

    def act(self, state: int, explore: bool = True) -> Action:
        """Choose an action: random with probability epsilon, else greedy."""
        if explore and self.rng.random() < self.epsilon:
            return ACTIONS[self.rng.integers(N_ACTIONS)]
        return ACTIONS[self.q.best_action(state, self.rng)]

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def run_episode(self, game: SnakeGame, learn: bool = True) -> EpisodeStats:
        """Play one full game. With learn=False the agent is greedy and frozen."""
        total = 0.0
        for reward in self.episode_steps(game, learn):
            total += reward
        return EpisodeStats(game.score, total, game.steps)

    def episode_steps(self, game: SnakeGame, learn: bool = True) -> Iterator[float]:
        """Play one game lazily: each iteration makes one move and yields its reward.

        Headless training and the visualizer both use this, so what you watch
        is exactly what gets trained.
        """
        game.reset()
        state = encode_state(game)
        phi = potential(game)
        done = False
        while not done:
            action = self.act(state, explore=learn)
            result = game.step(action)
            done = result.done
            next_state = encode_state(game)
            next_phi = potential(game)
            reward = compute_reward(result, phi, next_phi, self.q.gamma, self.rewards)
            if learn:
                self.q.update(state, action, reward, next_state, done)
            state, phi = next_state, next_phi
            if done and learn:
                self.decay_epsilon()
            yield reward


def demo(episodes: int = 500) -> None:
    """Train briefly in memory and print the progress (nothing is saved)."""
    game = SnakeGame(max_idle_steps=800, seed=0)
    agent = Agent(seed=0)

    before = [agent.run_episode(game, learn=False).score for _ in range(50)]
    print(f"Before training: average score {np.mean(before):6.2f}\n")

    start = time.perf_counter()
    scores: list[int] = []
    for episode in range(1, episodes + 1):
        scores.append(agent.run_episode(game).score)
        if episode % 50 == 0:
            print(
                f"Episode {episode:4d} | avg score {np.mean(scores[-50:]):6.2f}"
                f" | best {max(scores):3d} | epsilon {agent.epsilon:.3f}"
            )
    elapsed = time.perf_counter() - start

    after = [agent.run_episode(game, learn=False).score for _ in range(100)]
    print(f"\nTraining time:  {elapsed:.1f} s")
    print(f"After training: average score {np.mean(after):6.2f}, max {max(after)}")


if __name__ == "__main__":
    demo()
