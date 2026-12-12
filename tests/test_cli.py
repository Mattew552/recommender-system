import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import polars as pl

from pipeline.benchmark import Experiment
from pipeline.main import main
from pipeline.report import read_results


class CliTests(TestCase):
    def test_default_core_validation_and_explicit_test(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        job = Experiment("Books", root=root)
        job.split.mkdir(parents=True)
        schema = ["user_id", "item_id", "is_positive"]
        rows = [(str(i), str(j), True) for i in range(5) for j in range(5) if i != j]
        rows.extend([("outside", "0", True), ("outside", "2", False)])
        pl.DataFrame(rows, schema=schema, orient="row").write_parquet(job.split / "train.parquet")
        validation = pl.DataFrame(
            [("0", "0", True), ("outside", "1", True), ("cold", "3", True)],
            schema=schema, orient="row",
        )
        validation.write_parquet(job.split / "valid.parquet")

        def cli(command, *args):
            argv = ["pipeline.main", command, "--dataset", "Books", "--data-dir", str(root / "data"), *args]
            with (
                patch("sys.argv", argv),
                patch("pipeline.main.Experiment", return_value=job) as factory,
                redirect_stdout(io.StringIO()),
            ):
                main()
            if command != "core":
                self.assertEqual(factory.call_args.args[1], 4)

        cli("core")
        self.assertTrue((job.core / "train_core.parquet").exists())
        cli("benchmark", "--threads", "1", "--trials", "1", "--k", "10", "20")
        self.assertFalse(list(job.results.rglob("test*")))
        cli("report")
        before = read_results(job.results)
        self.assertEqual(before.height, 6)
        self.assertEqual(before.filter(pl.col("model") == "ALS")["empty_lists"].to_list(), [1, 1])
        cli("benchmark", "--load", "--threads", "1")
        self.assertTrue(before.equals(read_results(job.results)))
        validation.write_parquet(job.split / "test.parquet")
        cli("benchmark", "--final-test", "--threads", "1")
        self.assertTrue(before.drop("window").equals(read_results(job.results, "test").drop("window")))
