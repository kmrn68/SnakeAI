"""Tests for saving, loading and resuming models."""

import contextlib
import io
import os
import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from model import ModelError, QTable, load_checkpoint, save_checkpoint
from agent import N_STATES
from train import main


class Evil:
    def __reduce__(self):
        return (os.getcwd, ())


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "models" / "q.pkl"

    def test_round_trip_creates_the_folder(self):
        q = QTable(4, 3)
        q.values[2, 1] = 7.5
        save_checkpoint(self.path, q, epsilon=0.25, episodes=123)
        loaded = load_checkpoint(self.path, 4, 3)
        self.assertTrue((loaded.q.values == q.values).all())
        self.assertEqual((loaded.epsilon, loaded.episodes), (0.25, 123))

    def test_missing_file(self):
        self.assertIsNone(load_checkpoint(self.path, 4, 3))

    def test_bad_files(self):
        self.path.parent.mkdir()
        for content in (b"", b"garbage", pickle.dumps([1, 2]), pickle.dumps(Evil())):
            with self.subTest(content=content[:20]):
                self.path.write_bytes(content)
                with self.assertRaises(ModelError):
                    load_checkpoint(self.path, 4, 3)

    def test_wrong_shape(self):
        save_checkpoint(self.path, QTable(4, 3), 0.5, 1)
        with self.assertRaises(ModelError):
            load_checkpoint(self.path, 8, 3)


class TestResume(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "models" / "q.pkl"
        self.history = Path(folder.name) / "results" / "history.csv"

    def run_main(self, *args: str) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--episodes", "20", "--seed", "1", *args], self.model, self.history)

    def episodes(self) -> int:
        return load_checkpoint(self.model, N_STATES, 3).episodes

    def test_second_run_continues(self):
        self.run_main()
        self.run_main()
        self.assertEqual(self.episodes(), 40)
        self.assertEqual(list(pd.read_csv(self.history)["episode"]), list(range(1, 41)))

    def test_fresh_starts_over(self):
        self.run_main()
        self.run_main("--fresh")
        self.assertEqual(self.episodes(), 20)

    def test_corrupted_model_is_set_aside(self):
        self.model.parent.mkdir()
        self.model.write_bytes(b"broken")
        self.run_main()
        self.assertEqual(self.episodes(), 20)
        aside = list(self.model.parent.glob("q_corrupted_*.pkl"))
        self.assertEqual(aside[0].read_bytes(), b"broken")


if __name__ == "__main__":
    unittest.main()
