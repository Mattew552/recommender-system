from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import optuna
import polars as pl

from pipeline.evaluate import read_evaluation
from pipeline.models.common import load_training
from pipeline.tuning import Search, Trainer, export_trials, open_study


class TuningTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        pairs = pl.DataFrame({"user_id": ["u", "u", "v", "v"], "item_id": ["a", "b", "b", "c"]})
        pairs.with_columns(is_positive=True).write_parquet(root / "train.parquet")
        train = load_training(root / "train.parquet")
        pl.DataFrame({"user_id": ["u"], "item_id": ["c"], "is_positive": [True]}).write_parquet(
            root / "valid.parquet"
        )
        valid = read_evaluation(root / "train.parquet", root / "valid.parquet", train, 3)
        self.trainer = Trainer(train, threads=1, batch_size=2)
        self.root, self.valid = root, valid

    def test_chunked_and_continuous_search_match(self):
        protocol = {"dataset": "example", "model": "ALS"}
        search = Search()

        def run(filename, totals):
            for total in totals:
                study = open_study(self.root / filename, protocol, search)
                self.trainer.tune(study, self.valid, search, total)
            return [(t.params, t.state, t.value) for t in study.trials]

        resumed = run("part.sqlite3", [4, 5, 6, 8])
        self.assertEqual(len({t[0]["alpha"] for t in resumed[3:6]}), 3)
        self.assertEqual(resumed, run("full.sqlite3", [8]))

    def test_resume_and_reject_other_protocol(self):
        root, valid, trainer = self.root, self.valid, self.trainer
        search = Search()
        for name in ("ItemKNN", "ALS"):
            path = root / f"{name}.sqlite3"
            protocol = {"dataset": "example", "model": name, "valid_sha256": "abc"}
            study = open_study(path, protocol, search)
            params = trainer.tune(study, valid, search, 1)
            resumed = open_study(path, protocol, search)
            with patch.object(trainer, "fit", side_effect=AssertionError):
                self.assertEqual(params, trainer.tune(resumed, valid, search, 1))
            trainer.tune(resumed, valid, search, 2)
            export_trials(resumed, root / "trials.csv")
            report = pl.read_csv(root / "trials.csv")
            self.assertEqual(report.height, 2)
            self.assertEqual(report["best"].sum(), 1)
            self.assertEqual(study.best_value, 1.0)
            if name == "ALS":
                self.assertEqual(params["seed"], 42)
                self.assertIn(2, resumed.trials[1].intermediate_values)
                with patch.object(optuna.Trial, "should_prune", return_value=True):
                    trainer.tune(resumed, valid, search, 3)
                self.assertEqual(resumed.trials[2].state.name, "PRUNED")
            with self.assertRaises(ValueError):
                open_study(path, protocol | {"valid_sha256": "xyz"}, search)
