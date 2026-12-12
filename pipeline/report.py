"""Диагностика состава выборок и отчёт по готовому benchmark."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .core import file_hash
from .evaluate import Evaluation
from .models.common import TrainingData
from .plots import plot_metrics, plot_users


def user_funnel(fold: Evaluation, training: TrainingData) -> dict:
    targets = set(fold.relevant)
    with_history = sum(bool(history) for history in fold.histories.values())
    positive_count = len(fold.positive_users)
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
            user in fold.positive_users and bool(items & fold.positive_items)
            for user, items in fold.relevant.items()
        ),
    }


def read_model_result(folder: Path, window: str) -> tuple[dict, pl.DataFrame]:
    """Проверить, что таблица метрик соответствует сохранённым настройкам."""
    selection = folder / "selection.json"
    selected = json.loads(selection.read_text(encoding="utf-8"))
    protocol = selected["protocol"]
    if protocol["model"] != folder.name:
        raise ValueError(f"{folder}: некорректная модель в selection.json")
    if window == "test":
        meta = json.loads((folder / "test.json").read_text(encoding="utf-8"))
        if meta["selection_sha256"] != file_hash(selection):
            raise ValueError("Настройки изменились после оценки test")
        protocol["test_sha256"] = meta["test_sha256"]
    frame = pl.read_csv(folder / f"{window}_metrics.csv").sort("k")
    expected = (protocol["dataset"], protocol["core"]["n"], folder.name, window)
    actual = frame.select("dataset", "n", "model", "window").unique().rows()
    if actual != [expected] or frame["k"].to_list() != selected["ks"]:
        raise ValueError(f"{folder}: метрики не соответствуют selection.json и окну {window}")
    return selected, frame


def validation_tables(folders: dict[str, Path]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Настройки и метрики одной модели по категориям для учебных ноутбуков."""
    settings, frames = [], []
    for dataset, folder in folders.items():
        selected, frame = read_model_result(folder, "valid")
        protocol = selected["protocol"]
        if dataset != protocol["dataset"]:
            raise ValueError(f"В {folder} сохранена другая категория")
        settings.append({"dataset": dataset, **protocol["core"]["after"], **selected["parameters"]})
        frames.append(frame)
    return pl.DataFrame(settings), pl.concat(frames, how="vertical_relaxed")


def validation_summary(frame: pl.DataFrame, ks: tuple[int, ...]) -> pl.DataFrame:
    return frame.filter(pl.col("k").is_in(ks)).select(
        "dataset", "k", "users", (pl.col("users") - pl.col("empty_lists")).alias("with_list"),
        "hit_users", (pl.col("recall", "ndcg", "coverage") * 100).round(5).name.suffix("_pct"),
    )


def read_results(directory: Path, window: str = "valid") -> pl.DataFrame:
    """Прочитать только компактные результаты, не открывая датасет и модели."""
    from .tuning import MODELS

    frames = []
    baseline = None
    for name in MODELS:
        selected, frame = read_model_result(directory / name, window)
        protocol = selected["protocol"]
        protocol.pop("model")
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
        stats = directory / f"{window}_users.json"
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
