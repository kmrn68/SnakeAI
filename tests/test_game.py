"""Tests for the Snake game mechanics. Run with: python -m unittest discover -v"""

import os
import random
import unittest
from collections import deque

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from game import Action, Direction, EndReason, Point, SnakeGame
from main import counts_for_best, next_action


def make_game(
    cells: list[Point], direction: Direction, food: Point = (9, 9)
) -> SnakeGame:
    """Build a 10x10 game in an exact position (head first)."""
    game = SnakeGame(10, 10, seed=1)
    game.snake = deque(cells)
    game.occupied = set(cells)
    game.direction = direction
    game.food = food
    return game


class TestMovement(unittest.TestCase):
    def check(self, action: Action, direction: Direction, head: Point) -> None:
        game = make_game([(5, 5), (4, 5), (3, 5)], Direction.RIGHT)
        game.step(action)
        self.assertEqual((game.direction, game.head), (direction, head))

    def test_straight(self):
        self.check(Action.STRAIGHT, Direction.RIGHT, (6, 5))

    def test_turn_right(self):
        self.check(Action.TURN_RIGHT, Direction.DOWN, (5, 6))

    def test_turn_left(self):
        self.check(Action.TURN_LEFT, Direction.UP, (5, 4))

    def test_reverse_is_illegal(self):
        for d in Direction:
            game = make_game([(5, 5)], d)
            self.assertIsNone(game.action_for(Direction((d + 2) % 4)))

    def test_invalid_action_is_rejected(self):
        for bad in (-1, 3):
            game = SnakeGame()
            with self.assertRaises(ValueError):
                game.step(bad)
            self.assertEqual(game.steps, 0)


class TestCollisions(unittest.TestCase):
    def test_all_four_walls(self):
        cases = [((5, 0), Direction.UP), ((9, 5), Direction.RIGHT),
                 ((5, 9), Direction.DOWN), ((0, 5), Direction.LEFT)]
        for cell, direction in cases:
            with self.subTest(direction=direction.name):
                game = make_game([cell], direction, food=(2, 2))
                self.assertIs(game.step().reason, EndReason.WALL)

    def test_self_collision(self):
        game = make_game([(5, 5), (5, 6), (4, 6), (4, 5), (3, 5)], Direction.UP)
        self.assertIs(game.step(Action.TURN_LEFT).reason, EndReason.SELF)

    def test_chasing_the_tail_is_allowed(self):
        game = make_game([(5, 5), (5, 6), (4, 6), (4, 5)], Direction.UP)
        self.assertFalse(game.step(Action.TURN_LEFT).done)

    def test_no_moves_after_game_over(self):
        game = make_game([(9, 5)], Direction.RIGHT)
        game.step()
        with self.assertRaises(RuntimeError):
            game.step()


class TestFoodAndScore(unittest.TestCase):
    def test_eating_grows_and_scores(self):
        game = make_game([(5, 5), (4, 5), (3, 5)], Direction.RIGHT, food=(6, 5))
        self.assertTrue(game.step().ate_food)
        self.assertEqual((game.score, len(game.snake)), (1, 4))

    def test_normal_move_keeps_length(self):
        game = make_game([(5, 5), (4, 5), (3, 5)], Direction.RIGHT)
        game.step()
        self.assertEqual((game.score, len(game.snake)), (0, 3))

    def test_food_uses_the_only_free_cell(self):
        game = SnakeGame(5, 5)
        cells = {(x, y) for x in range(5) for y in range(5)}
        game.occupied = cells - {(3, 2)}
        self.assertEqual(game._spawn_food(), (3, 2))

    def test_same_seed_same_food(self):
        self.assertEqual(SnakeGame(seed=42).food, SnakeGame(seed=42).food)

    def test_filling_the_board_wins(self):
        game = SnakeGame(5, 5)
        cells = [(x, y) for y in range(5)
                 for x in (range(5) if y % 2 == 0 else range(4, -1, -1))]
        game.snake = deque(cells[:-1][::-1])
        game.occupied = set(game.snake)
        game.food, game.direction = cells[-1], Direction.RIGHT
        self.assertIs(game.step().reason, EndReason.WON)


class TestLifecycle(unittest.TestCase):
    def test_idle_limit(self):
        game = SnakeGame(max_idle_steps=3)
        game.food = (0, 0)
        results = [game.step() for _ in range(3)]
        self.assertIs(results[-1].reason, EndReason.STARVED)

    def test_reset(self):
        game = make_game([(9, 5)], Direction.RIGHT)
        game.score = 7
        game.step()
        game.reset()
        self.assertFalse(game.done)
        self.assertIsNone(game.reason)
        self.assertEqual((game.score, game.steps, len(game.snake)), (0, 0, 3))

    def test_invariants_over_100k_random_moves(self):
        rng = random.Random(0)
        game = SnakeGame(8, 8, seed=0)
        for _ in range(100_000):
            if game.done:
                game.reset()
            game.step(Action(rng.randrange(3)))
            if game.occupied != set(game.snake) or game.food in game.occupied:
                self.fail("game state became inconsistent")


class TestHumanControls(unittest.TestCase):
    def test_two_quick_turns_happen_on_two_ticks(self):
        game = make_game([(5, 5), (4, 5), (3, 5)], Direction.RIGHT)
        keys = deque([Direction.UP, Direction.LEFT])
        game.step(next_action(game, keys))
        self.assertEqual(game.direction, Direction.UP)
        game.step(next_action(game, keys))
        self.assertEqual(game.direction, Direction.LEFT)

    def test_reverse_key_is_ignored(self):
        game = make_game([(5, 5), (4, 5), (3, 5)], Direction.RIGHT)
        self.assertIs(next_action(game, deque([Direction.LEFT])), Action.STRAIGHT)

    def test_slowing_down_disqualifies_a_record(self):
        self.assertFalse(counts_for_best(slowest_speed=3, level_speed=12))
        self.assertTrue(counts_for_best(slowest_speed=12, level_speed=12))
        self.assertTrue(counts_for_best(slowest_speed=15, level_speed=12))


if __name__ == "__main__":
    unittest.main()
