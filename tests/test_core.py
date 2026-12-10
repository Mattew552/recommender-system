from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from pipeline.core import build_core


class CoreTests(TestCase):
    def test_cascade_and_independence_from_evaluation_windows(self):
        stable = [("u1", "a"), ("u1", "b"), ("u2", "a"), ("u2", "b")]
        positives = stable + [("u3", "b"), ("u3", "c"), ("u4", "c"), ("u1", "a")]
        frame = pl.DataFrame(
            [(*pair, True) for pair in positives] + [("u4", "b", False)],
            schema=["user_id", "item_id", "is_positive"],
            orient="row",
        )
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            train = directory / "train.parquet"
            frame.write_parquet(train)
            for name in ("valid", "test"):
                frame.head(1).write_parquet(directory / f"{name}.parquet")

            first = build_core(train, directory / "core", n=2)
            result = pl.read_parquet(directory / "core" / "train_core.parquet")

            for name in ("valid", "test"):
                frame.reverse().write_parquet(directory / f"{name}.parquet")
            second = build_core(train, directory / "core", n=2)

        self.assertEqual(first, second)
        self.assertCountEqual(result.rows(), stable)
        self.assertEqual(first["before"], {"users": 4, "items": 3, "pairs": 7})
        self.assertEqual(first["after"], {"users": 2, "items": 2, "pairs": 4})
        self.assertEqual(first["iterations"], 3)
        self.assertEqual(first["status"], "small")
