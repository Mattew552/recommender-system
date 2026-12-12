"""Независимые прогоны генераторов, выбор на valid и явная оценка test."""

import json
import re
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .core import file_hash
from .evaluate import Evaluation, metrics, read_evaluation
from .models.common import (
    Generator,
    TrainingData,
    load_training,
    recommend,
    recommendation_frame,
)
from .models.storage import load_model, save_model
from .models.top_popular import TopPopular
from .report import positive_train_presence, user_funnel
from .tuning import DEFAULT_TRIALS, MODELS, Search, Trainer, export_trials, open_study

DEFAULT_KS = (3, 5, 10, 15, 20, 25, 30)
DEFAULT_CORE = 4
ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Experiment:
    dataset: str
    n: int = DEFAULT_CORE
    name: str = "main"
    root: Path = ROOT
    data_dir: Path | None = None

    def __post_init__(self):
        for part in (self.name, self.dataset):
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", part):
                raise ValueError(f"Недопустимое имя: {part}")
        if self.n < 1:
            raise ValueError("n должно быть положительным")

    @property
    def split(self) -> Path:
        return (self.data_dir or self.root / "data") / "processed" / self.dataset

    @property
    def core(self) -> Path:
        return self.split / "core" / f"n{self.n}"

    @property
    def results(self) -> Path:
        return self.root / "results" / self.name / self.dataset / f"n{self.n}"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts" / self.name / self.dataset / f"n{self.n}"

    def protocol(self) -> dict:
        core = json.loads((self.core / "core.json").read_text(encoding="utf-8"))
        if (
            core["n"] != self.n
            or file_hash(self.split / "train.parquet") != core["train_sha256"]
            or file_hash(self.core / "train_core.parquet") != core["core_sha256"]
        ):
            raise ValueError("Ядро не соответствует train. Запустите core повторно.")
        if core["status"] == "empty":
            raise ValueError("Ядро пустое. Выберите меньшее n.")
        return {
            "version": 1, "dataset": self.dataset, "core": core,
            "valid_sha256": file_hash(self.split / "valid.parquet"),
            "objective": "macro NDCG@10", "fold_in": True,
        }


def metric_row(dataset: str, n: int, name: str, window: str, report: dict) -> dict:
    return {
        "dataset": dataset, "n": n, "model": name, "window": window, "k": report["k"],
        **report["all"],
        **{f"available_{key}": value for key, value in report["available"].items()},
        **{key: value for key, value in report.items() if key not in {"k", "all", "available"}},
    }


def save_predictions(directory: Path, window: str, name: str, results: dict, fold: Evaluation) -> None:
    for user, ranking in results.items():
        items = {item for item, _ in ranking}
        if len(items) != len(ranking) or items & fold.histories[user]:
            raise RuntimeError(f"{name}: повтор или известный товар в выдаче")
    target = directory / f"{window}_recommendations.parquet"
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / target.name
        recommendation_frame(name, results).write_parquet(path)
        path.replace(target)


def check_tuning(experiment: Experiment, name: str, protocol: dict) -> None:
    directory = experiment.results / name
    selection = directory / "selection.json"
    if selection.exists():
        previous = json.loads(selection.read_text(encoding="utf-8"))
        if previous["protocol"] != {**protocol, "model": name}:
            raise ValueError("Другие входные данные. Укажите новый --experiment.")
    db = experiment.artifacts / name / "optuna.sqlite3"
    previous_run = selection.exists() or (directory / "optuna_trials.csv").exists()
    if name != TopPopular.name and previous_run and (not db.is_file() or not db.stat().st_size):
        raise ValueError(
            f"{name}: нет базы Optuna для продолжения. Восстановите базу, "
            "используйте --fit-selected или задайте новый --experiment."
        )


def selection_hashes(directory: Path) -> dict[str, str]:
    return {path.parent.name: file_hash(path) for path in directory.glob("*/selection.json")}


def check_frozen(directory: Path, mode: str) -> dict:
    """Первый test фиксирует настройки всей категории, даже при запуске с --model."""
    frozen = {}
    hashes = selection_hashes(directory)
    for name in MODELS:
        folder = directory / name
        metadata = folder / "test.json"
        scores = folder / "test_metrics.csv"
        if not metadata.exists() and not scores.exists():
            continue
        if mode == "tune":
            raise ValueError("Уже есть оценка test. Для нового подбора укажите другой --experiment.")
        if not (metadata.exists() and scores.exists()):
            raise ValueError(f"{name}: неполный отчёт test. Восстановите файлы из копии.")
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        if meta["selection_sha256"] != hashes.get(name):
            raise ValueError("Настройки изменились после оценки test")
        if "selections" in meta and meta["selections"] != hashes:
            raise ValueError("Состав моделей или настройки изменились после оценки test")
        frozen[name] = meta
    return frozen


def read_selections(experiment: Experiment, protocol: dict, names, mode: str, ks, frozen: dict):
    if mode == "tune":
        for name in names:
            check_tuning(experiment, name, protocol)
        return {}, ks or DEFAULT_KS

    selections = {}
    requested_ks = ks
    # При оценке одной модели убеждаемся, что для остальных зафиксированы те же K.
    checked = set(names) | set(selection_hashes(experiment.results)) if mode == "test" else names
    for name in sorted(checked):
        path = experiment.results / name / "selection.json"
        selected = json.loads(path.read_text(encoding="utf-8"))
        if selected["protocol"] != {**protocol, "model": name}:
            raise ValueError("Выбранные параметры относятся к другому ядру или valid")
        ks = ks or tuple(selected["ks"])
        if tuple(selected["ks"]) != ks:
            if mode == "test" or frozen:
                raise ValueError("Для test нужны те же K, что при фиксации на valid")
            if requested_ks is None:
                raise ValueError("Разные значения K у моделей. Задайте общие K через --k.")
            selected["ks"] = list(ks)
        selections[name] = selected
    return {name: selections[name] for name in names}, ks


def prepare_evaluation(experiment: Experiment, train: TrainingData, window: str) -> tuple[Evaluation, dict]:
    train_path = experiment.split / "train.parquet"
    catalog = pl.scan_parquet(train_path).select(pl.col("item_id").n_unique()).collect().item()
    fold = read_evaluation(train_path, experiment.split / f"{window}.parquet", train, catalog)
    if not fold.relevant:
        raise ValueError(f"Нет новых положительных взаимодействий в {window}")
    _, users, items = positive_train_presence(train_path, {window: fold})
    return fold, user_funnel(fold, train, users, items)


def evaluate_model(
    experiment: Experiment, model: Generator, train: TrainingData, fold: Evaluation,
    ks, window: str, local: Path, study=None,
) -> list[dict]:
    results = recommend(model, train, fold.histories, max(ks), fold.profiles)
    if study is not None and max(ks) >= 10:
        value = metrics(fold, results, 10)["all"]["ndcg"]
        if not isclose(value, study.best_value, abs_tol=1e-10):
            raise RuntimeError(f"Не воспроизведён NDCG@10: {value} вместо {study.best_value}")
    save_predictions(local, window, model.name, results, fold)
    return [
        metric_row(experiment.dataset, experiment.n, model.name, window, metrics(fold, results, k))
        for k in ks
    ]


def print_scores(rows: list[dict]) -> None:
    last = rows[-1]
    print(f"{last['model']}: {last['users']} пользователей, {last['empty_lists']} пустых списков")
    for row in rows:
        print(
            f"  {row['window']} @{row['k']}: Recall {row['recall']:.5%}, "
            f"NDCG {row['ndcg']:.5%}, Coverage {row['coverage']:.5%}"
        )


def run_test(experiment: Experiment, trainer: Trainer, selections: dict, ks: tuple, frozen: dict) -> None:
    # Проверяем снимки всех запрошенных моделей до первого обращения к test.
    models = {}
    for name, selected in selections.items():
        if name in frozen:
            continue
        models[name] = load_model(
            experiment.artifacts / name, trainer.train, name, selected["parameters"],
            selected["protocol"]["core"]["core_sha256"], trainer.threads, trainer.batch_size,
        )
    test_hash = file_hash(experiment.split / "test.parquet")
    if any(meta["test_sha256"] != test_hash for meta in frozen.values()):
        raise ValueError("Изменился test.parquet. Укажите новый --experiment.")
    if not models:
        print("Оценка test уже сохранена. Повторный запуск не изменяет результаты.")
        return

    hashes = selection_hashes(experiment.results)
    fold, funnel = prepare_evaluation(experiment, trainer.train, "test")
    # Не публикуем метрики и выдачи по одной модели во время расчёта остальных.
    reports = {}
    with TemporaryDirectory(dir=experiment.artifacts) as tmp:
        for name in list(models):
            stage = Path(tmp) / name
            stage.mkdir()
            rows = evaluate_model(experiment, models.pop(name), trainer.train, fold, ks, "test", stage)
            reports[name] = rows
            pl.DataFrame(rows).write_csv(stage / "test_metrics.csv")
            write_json(stage / "test_users.json", funnel)
            write_json(stage / "test.json", {
                "test_sha256": test_hash, "selection_sha256": hashes[name], "selections": hashes,
            })
        for name in reports:
            stage = Path(tmp) / name
            predictions = stage / "test_recommendations.parquet"
            predictions.replace(experiment.artifacts / name / predictions.name)
            for path in stage.iterdir():
                path.replace(experiment.results / name / path.name)
    for rows in reports.values():
        print_scores(rows)


def tune_model(
    experiment: Experiment, trainer: Trainer, name: str, protocol: dict, fold: Evaluation,
    ks: tuple, trials: int | None, search: Search,
):
    spec = {**protocol, "model": name}
    study = None
    params = {}
    if name != TopPopular.name:
        history = experiment.results / name / "optuna_trials.csv"
        study = open_study(experiment.artifacts / name / "optuna.sqlite3", spec, search, history)
        params = trainer.tune(study, fold, search, trials or DEFAULT_TRIALS[name])
    return {
        "protocol": spec, "parameters": params, "ks": list(ks),
        "best_trial": study.best_trial.number if study else None,
    }, study


def run_validation(
    experiment: Experiment, trainer: Trainer, mode: str, selected: dict, fold: Evaluation, funnel: dict, study,
) -> None:
    protocol = selected["protocol"]
    name = protocol["model"]
    ks = selected["ks"]
    output = experiment.results / name
    local = experiment.artifacts / name
    output.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    params = selected["parameters"]
    core_hash = protocol["core"]["core_sha256"]
    manifest = local / "model.json"
    reuse = mode == "load"
    if mode == "tune" and manifest.exists():
        cached = json.loads(manifest.read_text(encoding="utf-8"))
        reuse = cached["parameters"] == params and cached["core_sha256"] == core_hash
    if reuse:
        generator = load_model(local, trainer.train, name, params, core_hash, trainer.threads, trainer.batch_size)
    else:
        generator = trainer.fit(name, params)
    rows = evaluate_model(experiment, generator, trainer.train, fold, ks, "valid", local, study)
    if not reuse:
        save_model(local, generator, params, core_hash)
    with TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        if mode == "tune" or json.loads((output / "selection.json").read_text(encoding="utf-8")) != selected:
            write_json(work / "selection.json", selected)
        if study is not None:
            export_trials(study, work / "optuna_trials.csv")
        write_json(work / "valid_users.json", funnel)
        pl.DataFrame(rows).write_csv(work / "valid_metrics.csv")
        for path in work.iterdir():
            path.replace(output / path.name)
    print_scores(rows)


def run_benchmark(
    experiment: Experiment, *, model: str | None = None, mode: str = "tune",
    ks: tuple[int, ...] | None = None, trials: int | None = None, search: Search = Search(),
    threads: int = 8, batch_size: int = 64,
) -> Path:
    """tune, fit и load работают на valid. Только test читает отложенное окно."""
    if mode not in {"tune", "fit", "load", "test"} or (model is not None and model not in MODELS):
        raise ValueError("Неизвестный режим или модель")
    if (ks is not None and (not ks or min(ks) < 1)) or min(threads, batch_size) < 1:
        raise ValueError("Нужны положительные K, число потоков и размер батча")
    if trials is not None and (trials < 1 or mode != "tune"):
        raise ValueError("Число попыток задаётся только для подбора и должно быть положительным")
    if ks is not None:
        ks = tuple(sorted(set(ks)))
    names = [model] if model else MODELS
    protocol = experiment.protocol()
    frozen = check_frozen(experiment.results, mode)
    selections, ks = read_selections(experiment, protocol, names, mode, ks, frozen)
    train = load_training(experiment.core / "train_core.parquet")
    trainer = Trainer(train, threads, batch_size)
    if mode == "test":
        run_test(experiment, trainer, selections, ks, frozen)
        return experiment.results

    fold, funnel = prepare_evaluation(experiment, train, "valid")
    for name in names:
        print(f"{experiment.dataset}, {name}, {mode}", flush=True)
        study = None
        if mode == "tune":
            selections[name], study = tune_model(experiment, trainer, name, protocol, fold, ks, trials, search)
        run_validation(experiment, trainer, mode, selections[name], fold, funnel, study)
    return experiment.results
