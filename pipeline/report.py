"""Диагностика состава выборок и отчёт по готовому benchmark."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .core import file_hash
from .evaluate import Evaluation
from .models.common import TrainingData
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


def read_results(directory: Path, window: str = "valid") -> pl.DataFrame:
    """Прочитать только компактные результаты, не открывая датасет и модели."""
    from .tuning import MODELS

    frames = []
    baseline = None
    for name in MODELS:
        folder = directory / name
        selection = folder / "selection.json"
        protocol = json.loads(selection.read_text(encoding="utf-8"))["protocol"]
        if protocol.pop("model") != name:
            raise ValueError("Некорректная модель в selection.json")
        if window == "test":
            meta = json.loads((folder / "test.json").read_text(encoding="utf-8"))
            if meta["selection_sha256"] != file_hash(selection):
                raise ValueError("Настройки изменились после оценки test")
            protocol["test_sha256"] = meta["test_sha256"]
        frame = pl.read_csv(folder / f"{window}_metrics.csv").sort("k")
        signature = (protocol, frame.select("k", "users", "pairs", "train_catalog").rows())
        if baseline is not None and signature != baseline:
            raise ValueError("Для сравнения нужны одинаковые данные и K у всех моделей")
        baseline = signature
        frames.append(frame)
    return pl.concat(frames, how="vertical_relaxed")


def build_report(directory: Path, output: Path, include_test: bool = False) -> Path:
    windows, reports = {}, {}
    for window in (("valid", "test") if include_test else ("valid",)):
        frame = read_results(directory, window)
        stats = directory / "TopPopular" / f"{window}_users.json"
        windows[window] = json.loads(stats.read_text(encoding="utf-8"))
        reports[window] = [
            {"model": group["model"][0], "metrics": group.to_dicts()}
            for group in frame.partition_by("model", maintain_order=True)
        ]
    dataset, n = frame.select("dataset", "n").row(0)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp_dir:
        work = Path(temp_dir)
        plot_users(dataset, n, windows, work / "users.png")
        plot_metrics(dataset, n, reports, work / "metrics.png")
        for file in work.iterdir():
            file.replace(output / file.name)
    return output
