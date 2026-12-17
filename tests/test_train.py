"""Tests for headless training."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent import Agent
from game import SnakeGame
from train import save_history, train


def run(episodes: int = 40):
    return train(Agent(seed=3), SnakeGame(10, 10, seed=3, max_idle_steps=100), episodes, verbose=False)


class TestTraining(unittest.TestCase):
    def test_one_row_per_episode(self):
        history = run()
        self.assertEqual(list(history["episode"]), list(range(1, 41)))

    def test_same_seed_same_result(self):
        self.assertEqual(list(run()["score"]), list(run()["score"]))

    def test_ctrl_c_keeps_finished_episodes(self):
        agent = Agent(seed=3)
        real, calls = Agent.run_episode, []

        def interrupted(self, game, learn=True):
            if len(calls) == 5:
                raise KeyboardInterrupt
            calls.append(1)
            return real(self, game, learn)

        with mock.patch.object(Agent, "run_episode", interrupted):
            history = train(agent, SnakeGame(10, 10, max_idle_steps=100), 40, verbose=False)
        self.assertEqual(len(history), 5)

    def test_history_is_saved_in_a_new_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_history(run(5), Path(folder) / "results" / "history.csv")
            self.assertEqual(len(path.read_text().splitlines()), 6)

    def test_training_never_loads_pygame(self):
        code = "import sys, train; sys.exit('pygame' in sys.modules)"
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=root).returncode, 0)


if __name__ == "__main__":
    unittest.main()
