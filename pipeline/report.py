"""Диагностика состава выборок и отчёт по готовому benchmark."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .benchmark import write_json
from .core import file_hash
from .evaluate import Evaluation, read_evaluation
from .models.common import TrainingData, load_training
from .plots import plot_metrics, plot_users


def positive_train_presence(
    train_path: Path, folds: dict[str, Evaluation]
) -> tuple[int, set[str], set[str]]:
    users = {user for fold in folds.values() for user in fold.relevant}
    items = {item for fold in folds.values() for values in fold.relevant.values() for item in values}
    user_ids = pl.Series(sorted(users), dtype=pl.String).implode()
    item_ids = pl.Series(sorted(items), dtype=pl.String).implode()
    positive = pl.col("is_positive")
    user, item = pl.col("user_id"), pl.col("item_id")
    count, known_users, known_items = (
        pl.scan_parquet(train_path)
        .select(
            user.n_unique().alias("train_users"),
            user.filter(positive & user.is_in(user_ids)).unique().implode(),
            item.filter(positive & item.is_in(item_ids)).unique().implode(),
        )
        .collect(engine="streaming")
        .row(0)
    )
    return count, set(known_users), set(known_items)


def user_funnel(
    fold: Evaluation, training: TrainingData, positive_users: set[str], positive_items: set[str]
) -> dict:
    targets = set(fold.relevant)
    with_history = sum(bool(history) for history in fold.histories.values())
    positive_count = len(targets & positive_users)
    core_count = sum(user in training.user_index for user in targets)
    profiled = core_count + len(fold.profiles)
    available = len(fold.available)
    return {
        "novel_positive_users": len(targets),
        "users_with_train_history": with_history,
        "users_with_positive_train_history": positive_count,
        "users_in_core": core_count,
        "users_folded_in": len(fold.profiles),
        "users_with_profile": profiled,
        "users_with_relevant_core_items": available,
        "lost_to_cold_start": len(targets) - with_history,
        "lost_without_positive_history": with_history - positive_count,
        "lost_to_core_user_filter": positive_count - profiled,
        "lost_to_core_item_catalog": profiled - available,
        "users_available_at_n1": sum(
            user in positive_users and bool(items & positive_items)
            for user, items in fold.relevant.items()
        ),
    }


def recommendation_hits(fold: Evaluation, recommendations: pl.DataFrame, reports: list[dict]) -> dict:
    summary = {}
    for model in reports:
        rows = recommendations.filter(pl.col("model") == model["model"])
        by_k = {}
        for report in model["metrics"]:
            k = report["k"]
            filtered = rows.filter(pl.col("rank") <= k)
            hits = {
                user for user, item in filtered.select("user_id", "item_id").iter_rows()
                if item in fold.relevant[user]
            }
            by_k[k] = {
                "users_with_recommendations": filtered["user_id"].n_unique(),
                "users_with_hits": len(hits),
            }
        summary[model["model"]] = by_k
    return summary


def build_report(split_dir: Path, core_dir: Path, dataset: str, n: int) -> Path:
    benchmark = core_dir / "benchmark"
    selection = json.loads((benchmark / "selection.json").read_text(encoding="utf-8"))
    trials = json.loads((benchmark / "valid_metrics.json").read_text(encoding="utf-8"))
    test = json.loads((benchmark / "test_metrics.json").read_text(encoding="utf-8"))
    selected = selection["selected"]
    reports = {
        "valid": [trial for trial in trials if trial["parameters"] == selected[trial["model"]]],
        "test": test["models"],
    }

    train_path = split_dir / "train.parquet"
    core_path = core_dir / "train_core.parquet"
    paths_and_hashes = (
        (train_path, selection["core"]["train_sha256"]),
        (core_path, selection["core"]["core_sha256"]),
        (split_dir / "valid.parquet", selection["valid_sha256"]),
        (split_dir / "test.parquet", test["test_sha256"]),
    )
    if selection["n"] != n or any(file_hash(path) != digest for path, digest in paths_and_hashes):
        raise ValueError("Входные файлы изменились после benchmark. Запустите сравнение повторно.")

    training = load_training(core_path)
    catalog = reports["test"][0]["metrics"][0]["train_catalog"]
    folds = {
        window: read_evaluation(train_path, split_dir / f"{window}.parquet", training, catalog)
        for window in reports
    }
    train_users, positive_users, positive_items = positive_train_presence(train_path, folds)
    stats = {
        "dataset": dataset,
        "n": n,
        "train": {
            "users": train_users,
            "positive_users": selection["core"]["before"]["users"],
            "core_users": selection["core"]["after"]["users"],
        },
        "windows": {},
    }
    for window, fold in folds.items():
        window_path = split_dir / f"{window}.parquet"
        window_users, rated_positive = pl.scan_parquet(window_path).select(
            pl.col("user_id").n_unique().alias("window_users"),
            pl.col("user_id").filter(pl.col("is_positive")).n_unique().alias("positive_users"),
        ).collect().row(0)
        funnel = user_funnel(fold, training, positive_users, positive_items)
        results = pl.read_parquet(benchmark / f"{window}_recommendations.parquet")
        stats["windows"][window] = {
            "window_users": window_users,
            "positive_users": rated_positive,
            "train_users_absent_from_novel_evaluation": train_users - funnel["users_with_train_history"],
            **funnel,
            "models": recommendation_hits(fold, results, reports[window]),
        }

    output = benchmark / "report"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temp_dir:
        work = Path(temp_dir)
        write_json(work / "users.json", stats)
        plot_users(dataset, n, stats["windows"], work / "users.png")
        plot_metrics(dataset, n, reports, work / "metrics.png")
        for file in work.iterdir():
            file.replace(output / file.name)
    return output
