"""Tests for the Q-Learning agent."""

import unittest
from collections import deque

import numpy as np

from agent import Agent, Rewards, compute_reward, encode_state, has_room, potential
from game import Direction, EndReason, SnakeGame, StepResult
from model import QTable


def bits(state: int) -> set[int]:
    return {i for i in range(11) if state >> i & 1}


def make_game(head: tuple[int, int], direction: Direction, food: tuple[int, int]) -> SnakeGame:
    game = SnakeGame(10, 10)
    game.snake = deque([head])
    game.occupied = {head}
    game.direction, game.food = direction, food
    return game


class TestState(unittest.TestCase):
    def test_open_space_food_up_right(self):
        game = make_game((5, 5), Direction.RIGHT, food=(8, 2))
        self.assertEqual(bits(encode_state(game)), {4, 7, 8})

    def test_wall_ahead(self):
        game = make_game((9, 5), Direction.RIGHT, food=(2, 5))
        self.assertEqual(bits(encode_state(game)), {0, 4, 10})

    def test_danger_is_relative_to_direction(self):
        game = make_game((0, 5), Direction.UP, food=(0, 8))
        self.assertEqual(bits(encode_state(game)), {2, 3, 9})

    def test_body_is_danger(self):
        game = make_game((5, 5), Direction.RIGHT, food=(5, 8))
        game.snake = deque([(5, 5), (5, 6), (6, 6), (7, 6)])
        game.occupied = set(game.snake)
        self.assertIn(1, bits(encode_state(game)))


class TestRoom(unittest.TestCase):
    def setUp(self):
        # The body walls off the top-left corner: (0,0) and (1,0) are a 2-cell pocket.
        self.game = make_game((2, 0), Direction.LEFT, food=(8, 8))
        body = [(2, 0), (2, 1), (1, 1), (0, 1), (0, 2), (0, 3), (0, 4)]
        self.game.snake = deque(body)
        self.game.occupied = set(body)

    def test_pocket_is_a_trap(self):
        self.assertFalse(has_room(self.game, (1, 0)))
        self.assertIn(11, {i for i in range(14) if encode_state(self.game) >> i & 1})

    def test_open_side_is_safe(self):
        self.assertTrue(has_room(self.game, (3, 0)))

    def test_wall_and_body_have_no_room(self):
        self.assertFalse(has_room(self.game, (2, -1)))
        self.assertFalse(has_room(self.game, (2, 1)))

    def test_tail_cell_is_safe(self):
        self.assertTrue(has_room(self.game, (0, 4)))


class TestRewards(unittest.TestCase):
    r = Rewards(shaping=0)

    def test_base_rewards(self):
        cases = [
            (StepResult(False, False), -0.01),
            (StepResult(True, False), 10),
            (StepResult(False, True, EndReason.WALL), -10),
            (StepResult(False, True, EndReason.STARVED), -10),
            (StepResult(True, True, EndReason.WON), 100),
        ]
        for result, expected in cases:
            self.assertAlmostEqual(compute_reward(result, 0.5, 0.5, 0.95, self.r), expected)

    def test_closer_beats_farther(self):
        move = StepResult(False, False)
        closer = compute_reward(move, 0.5, 0.55, 0.95, Rewards())
        farther = compute_reward(move, 0.5, 0.45, 0.95, Rewards())
        self.assertGreater(closer, farther)

    def test_terminal_potential_is_zero(self):
        game = make_game((5, 5), Direction.UP, food=(1, 1))
        game.done = True
        self.assertEqual(potential(game), 0)


class TestQLearning(unittest.TestCase):
    def test_update_matches_equation(self):
        q = QTable(2, 3, alpha=0.5, gamma=0.9)
        q.values[0, 1] = 2.0
        q.values[1] = [1.0, 4.0, 3.0]
        q.update(0, 1, reward=1.0, next_state=1, done=False)
        self.assertAlmostEqual(q.values[0, 1], 2 + 0.5 * (1 + 0.9 * 4 - 2))

    def test_terminal_update_ignores_future(self):
        q = QTable(2, 3, alpha=0.5, gamma=0.9)
        q.values[1] = 100.0
        q.update(0, 0, reward=-10, next_state=1, done=True)
        self.assertAlmostEqual(q.values[0, 0], -5)

    def test_greedy_picks_best(self):
        agent = Agent(seed=0)
        agent.q.values[5] = [0, 7, 3]
        self.assertTrue(all(agent.act(5, explore=False) == 1 for _ in range(100)))

    def test_full_exploration_tries_everything(self):
        agent = Agent(seed=0)
        self.assertEqual({agent.act(0) for _ in range(200)}, {0, 1, 2})

    def test_epsilon_decays_to_floor(self):
        agent = Agent(epsilon_min=0.05, epsilon_decay=0.5)
        for _ in range(50):
            agent.decay_epsilon()
        self.assertEqual(agent.epsilon, 0.05)


class TestEpisodes(unittest.TestCase):
    def test_evaluation_does_not_change_the_agent(self):
        agent = Agent(seed=0)
        agent.run_episode(SnakeGame(max_idle_steps=100, seed=0), learn=False)
        self.assertFalse(agent.q.values.any())
        self.assertEqual(agent.epsilon, 1.0)

    def test_agent_actually_learns(self):
        game = SnakeGame(10, 10, max_idle_steps=100, seed=0)
        agent = Agent(seed=0)
        for _ in range(250):
            agent.run_episode(game)
        scores = [agent.run_episode(game, learn=False).score for _ in range(30)]
        self.assertGreater(np.mean(scores), 5)


if __name__ == "__main__":
    unittest.main()


class TestStepwisePlay(unittest.TestCase):
    """The visualizer advances episodes one move at a time."""

    def test_one_move_per_iteration(self):
        game = SnakeGame(max_idle_steps=100, seed=0)
        for moves, _ in enumerate(Agent(seed=0).episode_steps(game), start=1):
            self.assertEqual(game.steps, moves)
        self.assertTrue(game.done)

    def test_same_learning_as_headless(self):
        headless, visual = Agent(seed=4), Agent(seed=4)
        game_a = SnakeGame(10, 10, max_idle_steps=100, seed=4)
        game_b = SnakeGame(10, 10, max_idle_steps=100, seed=4)
        for _ in range(20):
            headless.run_episode(game_a)
            for _ in visual.episode_steps(game_b):
                pass
        self.assertTrue((headless.q.values == visual.q.values).all())
        self.assertEqual(headless.epsilon, visual.epsilon)
