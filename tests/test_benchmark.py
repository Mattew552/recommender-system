import json
from dataclasses import asdict
from math import log2, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import polars as pl

from pipeline.benchmark import BenchmarkParams, run_benchmark
from pipeline.core import build_core
from pipeline.evaluate import metrics, read_evaluation
from pipeline.models.als import ALS, ALSParams
from pipeline.models.common import load_training, recommend, recommendation_frame
from pipeline.models.item_knn import ItemKNN, cosine_graph
from pipeline.models.storage import load_model, save_model
from pipeline.models.top_popular import TopPopular
from pipeline.report import positive_train_presence, user_funnel


def interactions(rows):
    return pl.DataFrame(rows, schema=["user_id", "item_id", "is_positive"], orient="row")


class BenchmarkTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        positive = [
            ("u1", "a"), ("u1", "b"),
            ("u2", "a"), ("u2", "b"), ("u2", "c"),
            ("u3", "b"), ("u3", "c"), ("u3", "d"),
            ("u4", "c"), ("u4", "d"),
            ("u5", "d"), ("u5", "e"), ("u6", "e"),
        ]
        self.train_path = self.directory / "train.parquet"
        interactions([(*pair, True) for pair in positive] + [("u1", "d", False)]).write_parquet(self.train_path)
        self.core_dir = self.directory / "core"
        self.core = build_core(self.train_path, self.core_dir, n=2)
        self.train = load_training(self.core_dir / "train_core.parquet")
        self.valid = self.directory / "valid.parquet"
        interactions(
            [
                ("u1", "c", True), ("u1", "c", True), ("u1", "x", True),
                ("u1", "d", True), ("u2", "a", True), ("u7", "z", True),
                ("u7", "b", False),
            ]
        ).write_parquet(self.valid)
        self.evaluation = read_evaluation(self.train_path, self.valid, self.train, train_catalog=5)

    def test_generators_exclude_all_train_items_and_metrics_match_manual_example(self):
        self.assertEqual(self.core["iterations"], 3)
        self.assertEqual(self.evaluation.relevant, {"u1": {"c", "x"}, "u7": {"z"}})
        self.assertEqual(self.evaluation.available, {"u1": {"c"}})
        self.assertEqual(self.evaluation.histories["u1"], {"a", "b", "d"})
        self.assertEqual(set(self.train.user_index), {"u1", "u2", "u3", "u4"})

        graph = cosine_graph(self.train, 3, threads=1)
        models = (
            TopPopular(self.train),
            ItemKNN(self.train, graph, neighbors=3),
            ALS(self.train, ALSParams(factors=2, iterations=4), threads=1, batch_size=2),
        )
        for model in models:
            with self.subTest(model=model.name):
                recs = recommend(model, self.train, self.evaluation.histories, k=2)
                self.assertEqual([item for item, _ in recs["u1"]], ["c"])

                expected_cold = ["b", "c"] if isinstance(model, TopPopular) else []
                self.assertEqual([item for item, _ in recs["u7"]], expected_cold)
                for user, items in recs.items():
                    ids = [item for item, _ in items]
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertFalse(set(ids) & self.evaluation.histories[user])

                report = metrics(self.evaluation, recs, k=2)
                self.assertEqual(report["all"]["recall"], 0.25)
                self.assertAlmostEqual(report["all"]["ndcg"], 0.5 / (1 + 1 / log2(3)))
                self.assertEqual(report["available"], {"users": 1, "pairs": 1, "recall": 1.0, "ndcg": 1.0})
                self.assertEqual(report["empty_lists"], 0 if expected_cold else 1)
                self.assertEqual(report["short_lists"], 1 if expected_cold else 2)
                self.assertEqual(report["coverage"], 0.4 if expected_cold else 0.2)
                self.assertEqual(
                    recommendation_frame(model.name, recs).columns,
                    ["user_id", "item_id", "model", "rank", "score"],
                )

                if isinstance(model, ItemKNN):
                    self.assertAlmostEqual(recs["u1"][0][1], 1 / sqrt(6) + 2 / 3)
                elif isinstance(model, TopPopular):
                    self.assertEqual(recs["u1"][0][1], 3.0)
                    self.assertNotIn("d", dict(recommend(model, self.train, {"u5": {"d", "e"}}, 4)["u5"]))

    def test_rank_discount_and_empty_results(self):
        report = metrics(self.evaluation, {"u1": [("b", 2.0), ("c", 1.0)]}, k=2)
        self.assertAlmostEqual(report["all"]["ndcg"], 0.5 / (log2(3) + 1))
        empty = metrics(self.evaluation, {}, k=2)
        self.assertEqual(empty["all"], {"users": 2, "pairs": 3, "recall": 0.0, "ndcg": 0.0})
        self.assertEqual(empty["short_lists"], 2)
        self.assertEqual(empty["coverage"], 0.0)

    def test_validation_can_finish_without_a_test_file(self):
        params = BenchmarkParams(ks=(2,), knn_neighbors=(3,), als_factors=(2,), als_iterations=2, threads=1)
        output = run_benchmark(self.directory, self.core_dir, 2, params, valid_only=True)
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {"selection.json", "valid_metrics.json", "valid_recommendations.parquet"},
        )
        selection = json.loads((output / "selection.json").read_text())
        self.assertEqual(selection["selected"]["ALS"]["factors"], 2)

    def test_user_losses_are_attributed_to_history_core_or_catalog(self):
        test_path = self.directory / "test.parquet"
        interactions([
            ("u1", "c", True), ("u2", "e", True),
            ("u5", "c", True), ("u7", "z", True),
        ]).write_parquet(test_path)
        fold = read_evaluation(self.train_path, test_path, self.train, train_catalog=5)
        train_users, positive_users, positive_items = positive_train_presence(
            self.train_path, {"test": fold}
        )
        self.assertEqual(train_users, 6)
        self.assertEqual(
            user_funnel(fold, self.train, positive_users, positive_items),
            {
                "novel_positive_users": 4,
                "users_with_train_history": 3,
                "users_with_positive_train_history": 3,
                "users_in_core": 2,
                "users_folded_in": 1,
                "users_with_profile": 3,
                "users_with_relevant_core_items": 2,
                "lost_to_cold_start": 1,
                "lost_without_positive_history": 0,
                "lost_to_core_user_filter": 0,
                "lost_to_core_item_catalog": 1,
                "users_available_at_n1": 3,
            },
        )

    def test_test_run_uses_saved_validation_selection(self):
        params = BenchmarkParams(ks=(2,), knn_neighbors=(3,), als_factors=(2,), als_iterations=2, threads=1)
        validation = run_benchmark(self.directory, self.core_dir, 2, params, valid_only=True)
        interactions([("u1", "c", True)]).write_parquet(self.directory / "test.parquet")

        with patch("pipeline.benchmark.select_model", side_effect=AssertionError("unexpected tuning")):
            output = run_benchmark(
                self.directory, self.core_dir, 2, BenchmarkParams(),
                valid_only=False, selection_dir=validation,
            )

        self.assertEqual((validation / "selection.json").read_bytes(), (output / "selection.json").read_bytes())
        self.assertEqual(
            (validation / "valid_metrics.json").read_bytes(), (output / "valid_metrics.json").read_bytes()
        )
        final = json.loads((output / "test_metrics.json").read_text())["models"]
        self.assertEqual([model["metrics"][0]["k"] for model in final], [2, 2, 2])
        self.assertEqual(final[-1]["parameters"]["factors"], 2)

        interactions([("u2", "d", True)]).write_parquet(self.valid)
        with self.assertRaisesRegex(ValueError, "другому ядру или valid"):
            run_benchmark(
                self.directory, self.core_dir, 2, params,
                valid_only=False, selection_dir=validation,
            )

    def test_fold_in_uses_only_positive_core_items_but_masks_all_ratings(self):
        rows = [("u5", "c", False), ("u5", "d", True), ("u8", "a", False)]
        pl.concat([pl.read_parquet(self.train_path), interactions(rows)]).write_parquet(self.train_path)
        interactions([("u5", "b", True), ("u6", "b", True), ("u8", "b", True),
                      ("u7", "b", True), ("u1", "c", True)]).write_parquet(self.valid)
        fold = read_evaluation(self.train_path, self.valid, self.train, 5)
        self.assertEqual(fold.profiles, {"u5": {self.train.item_index["d"]}})
        self.assertEqual(fold.available, {"u5": {"b"}, "u1": {"c"}})
        for model in [
            ItemKNN(self.train, cosine_graph(self.train, 3, 1), 3),
            ALS(self.train, ALSParams(factors=2, iterations=4, alpha=10), 1, 3),
        ]:
            with self.subTest(model=model.name):
                before = recommend(model, self.train, fold.histories, 4)
                after = recommend(model, self.train, fold.histories, 4, fold.profiles)
                self.assertEqual(before["u5"], [])
                self.assertIn("b", dict(after["u5"]))
                self.assertFalse(set(dict(after["u5"])) & {"c", "d", "e"})
                self.assertEqual(before["u1"], after["u1"])
                for user in ("u6", "u7", "u8"):
                    self.assertEqual(after[user], [])
        disabled = read_evaluation(self.train_path, self.valid, self.train, 5, fold_in=False)
        self.assertFalse(disabled.profiles)
        self.assertEqual(disabled.relevant, fold.relevant)

    def test_checkpoints_match_predictions_without_fitting(self):
        params = ALSParams(factors=3, alpha=20, iterations=3)
        snapshots = [
            (TopPopular(self.train), {}),
            (ItemKNN(self.train, cosine_graph(self.train, 64, 1), 100), {"neighbors": 100}),
            (ALS(self.train, params, 1, 2), asdict(params)),
        ]
        for model, config in snapshots:
            directory = self.directory / model.name
            histories = {"u1": {"a", "b", "d"}, "u5": {"d", "e"}}
            profiles = {"u5": {self.train.item_index["d"]}}
            expected = recommend(model, self.train, histories, 3, profiles)
            save_model(directory, model, config, "original")
            with patch("pipeline.models.als.AlternatingLeastSquares.fit", side_effect=AssertionError):
                loaded = load_model(directory, self.train, model.name, config, "original", 1, 2)
                self.assertEqual(expected, recommend(loaded, self.train, histories, 3, profiles))
            with self.assertRaises(ValueError):
                load_model(directory, self.train, model.name, config, "other")
