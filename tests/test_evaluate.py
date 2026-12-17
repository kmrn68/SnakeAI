"""Tests for evaluation and plotting."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import train
from evaluate import RandomAgent, evaluate_agent, main


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "q.pkl"
        self.history = self.root / "history.csv"

    def evaluate(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--episodes", "10", "--no-show"], self.model, self.history, self.root)

    def make_model(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            train.main(["--episodes", "40", "--seed", "1"], self.model, self.history)

    def test_random_agent_never_learns(self):
        agent = RandomAgent(seed=0)
        evaluate_agent(agent, episodes=5, seed=0)
        self.assertFalse(agent.q.values.any())

    def test_creates_csv_and_plots(self):
        self.make_model()
        self.evaluate()
        results = pd.read_csv(self.root / "evaluation.csv")
        self.assertEqual(list(results["agent"]), ["Trained AI", "Random"])
        self.assertGreater((self.root / "training_plots.png").stat().st_size, 10_000)

    def test_evaluating_does_not_modify_the_model(self):
        self.make_model()
        before = self.model.read_bytes()
        self.evaluate()
        self.assertEqual(self.model.read_bytes(), before)

    def test_missing_model(self):
        with self.assertRaisesRegex(SystemExit, "No trained model"):
            self.evaluate()

    def test_missing_history_still_evaluates(self):
        self.make_model()
        self.history.unlink()
        self.evaluate()
        self.assertTrue((self.root / "evaluation.csv").exists())


if __name__ == "__main__":
    unittest.main()
