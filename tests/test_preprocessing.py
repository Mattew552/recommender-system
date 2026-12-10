import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from pipeline.split import split
from pipeline.transform import transform

FIRST_TIMESTAMP = 830_908_800_000  # 1996-05-01 UTC
LAST_EXCLUDED_TIMESTAMP = 1_696_118_400_000  # 2023-10-01 UTC
TWO_WEEKS_MS = 14 * 24 * 60 * 60 * 1_000


class TransformTests(TestCase):
    def test_normalizes_and_validates_reviews_before_deduplication(self):
        time = FIRST_TIMESTAMP
        base = {"user_id": " u ", "parent_asin": " i ", "rating": 4.0, "timestamp": time}
        reviews = [
            base,
            dict(base, user_id="u", parent_asin="i"),
            dict(base, timestamp=time + 1),
            dict(base, rating=3.0),
            dict(base, user_id="u2"),
            dict(base, parent_asin="i2"),
            dict(base, timestamp=None, sort_timestamp=time + 2, rating=5.0),
        ]
        for invalid_fields in (
            {"user_id": None},
            {"user_id": "   "},
            {"parent_asin": ""},
            {"rating": None},
            {"rating": 0.9},
            {"rating": 5.1},
            {"timestamp": None},
            {"timestamp": time - 1},
            {"timestamp": LAST_EXCLUDED_TIMESTAMP},
        ):
            reviews.append(dict(base, **invalid_fields))

        with TemporaryDirectory() as directory:
            source = Path(directory) / "All_Beauty.json"
            source.write_text("\n".join(map(json.dumps, reviews)) + "\n", encoding="utf-8")
            output = source.with_name("events.parquet")
            quality = transform(source, output)
            events = pl.read_parquet(output)

        self.assertEqual(
            quality,
            {"raw_rows": 16, "removed_invalid": 9, "removed_duplicates": 1, "clean_rows": 6},
        )
        self.assertEqual(
            events.schema,
            pl.Schema(
                {
                    "user_id": pl.String,
                    "item_id": pl.String,
                    "rating": pl.Float32,
                    "timestamp": pl.Int64,
                    "is_positive": pl.Boolean,
                }
            ),
        )
        self.assertCountEqual(
            events.rows(),
            [
                ("u", "i", 4.0, time, True),
                ("u", "i", 4.0, time + 1, True),
                ("u", "i", 3.0, time, False),
                ("u2", "i", 4.0, time, True),
                ("u", "i2", 4.0, time, True),
                ("u", "i", 5.0, time + 2, True),
            ],
        )


class SplitTests(TestCase):
    def test_assigns_boundary_events_to_category_wide_windows(self):
        end = 1_690_000_000_000
        valid_start = end - 2 * TWO_WEEKS_MS
        test_start = end - TWO_WEEKS_MS
        events = pl.DataFrame(
            {
                "user_id": ["u1", "u2", "u2", "u1", "u2"],
                "item_id": ["i"] * 5,
                "rating": [5.0, 3.0, 4.0, 3.0, 4.0],
                "timestamp": [end - 1, valid_start - 1, test_start, test_start - 1, valid_start],
                "is_positive": [True, False, True, False, True],
            }
        )

        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            events_path = output_dir / "events.parquet"
            events.write_parquet(events_path)
            cutoffs, stats = split(events_path, output_dir)

            for name, timestamps in {
                "train": [valid_start - 1],
                "valid": [valid_start, test_start - 1],
                "test": [test_start, end - 1],
            }.items():
                with self.subTest(split=name):
                    actual = pl.read_parquet(output_dir / f"{name}.parquet")
                    expected = events.filter(pl.col("timestamp").is_in(timestamps))
                    self.assertCountEqual(actual.rows(), expected.rows())

        self.assertEqual(
            cutoffs, {"valid_start": valid_start, "test_start": test_start, "end": end}
        )
        self.assertEqual(
            stats.rows(),
            [
                ("train", 1, 0, valid_start - 1, valid_start - 1),
                ("valid", 2, 1, valid_start, test_start - 1),
                ("test", 2, 2, test_start, end - 1),
            ],
        )

    def test_leaves_published_outputs_intact_when_a_split_is_empty(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            events_path = output_dir / "events.parquet"
            pl.DataFrame({"timestamp": [FIRST_TIMESTAMP], "is_positive": [True]}).write_parquet(
                events_path
            )
            previous_files = [output_dir / f"{name}.parquet" for name in ("train", "valid", "test")]
            for path in previous_files:
                path.write_bytes(b"previous output")

            with self.assertRaisesRegex(ValueError, "Пустые выборки"):
                split(events_path, output_dir)

            for path in previous_files:
                self.assertEqual(path.read_bytes(), b"previous output")
