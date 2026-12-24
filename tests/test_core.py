from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from pipeline.core import build_core


class CoreTests(TestCase):
    def test_thresholds_use_all_reviews_once_and_ignore_future(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        train = directory / "train.parquet"
        # v и w выбывают, но их отзывы учитываются в частотах товаров b и c.
        rows = [
            ("u", "a", True), ("u", "a", True), ("u", "b", True),
            ("v", "b", False), ("w", "c", True), ("z", "c", False), ("z", "d", True),
        ]
        frame = pl.DataFrame(rows, schema=["user_id", "item_id", "is_positive"], orient="row")
        frame.with_row_index("timestamp").write_parquet(train)
        first = build_core(train, directory / "core", n=2)
        for name in ("valid", "test"):
            frame.reverse().write_parquet(directory / f"{name}.parquet")
        self.assertEqual(first, build_core(train, directory / "core", n=2))
        result = pl.read_parquet(directory / "core/train_core.parquet")
        self.assertEqual(result.rows(), [("u", "a"), ("u", "b")])
        self.assertEqual(first["before"], {"users": 4, "items": 4, "rows": 7})
        self.assertEqual(first["eligible_ids"], {"users": 2, "items": 3})
        self.assertEqual(first["joined"], {"users": 2, "items": 3, "rows": 4})
        self.assertEqual(first["positive"]["rows"], 3)
        self.assertEqual(first["after"], {"users": 1, "items": 2, "pairs": 2})
        self.assertEqual(first["status"], "small")
        self.assertEqual(build_core(train, directory / "core", n=5)["status"], "empty")
