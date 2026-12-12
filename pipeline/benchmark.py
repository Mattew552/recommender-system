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
from .models.common import load_training, recommend, recommendation_frame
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


def read_selections(experiment: Experiment, protocol: dict, names, mode: str, ks):
    """Проверить все выбранные модели до чтения окна оценки."""
    selections = {}
    requested_ks = ks
    for name in names:
        directory = experiment.results / name
        if mode == "tune":
            db = experiment.artifacts / name / "optuna.sqlite3"
            previous_run = (directory / "selection.json").exists() or (directory / "optuna_trials.csv").exists()
            if name != TopPopular.name and previous_run and (not db.is_file() or not db.stat().st_size):
                raise ValueError(
                    f"{name}: нет базы Optuna для продолжения. Восстановите базу, "
                    "используйте --fit-selected или задайте новый --experiment."
                )
            if (directory / "selection.json").exists():
                previous = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
                if previous["protocol"] != {**protocol, "model": name}:
                    raise ValueError("Другие входные данные. Укажите новый --experiment.")
            if (directory / "test_metrics.csv").exists():
                raise ValueError("Уже есть оценка test. Для нового подбора укажите другой --experiment.")
            continue
        selected = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
        if selected["protocol"] != {**protocol, "model": name}:
            raise ValueError("Выбранные параметры относятся к другому ядру или valid")
        if ks is None:
            ks = tuple(selected["ks"])
        if tuple(selected["ks"]) != ks:
            if mode == "test" or (directory / "test_metrics.csv").exists():
                raise ValueError("Для test нужны те же K, что при фиксации на valid")
            if requested_ks is None:
                raise ValueError("Разные значения K у моделей. Задайте общие K через --k.")
            selected["ks"] = list(ks)
        selections[name] = selected

    return selections, ks or DEFAULT_KS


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
    window = "test" if mode == "test" else "valid"
    names = [model] if model else MODELS
    protocol = experiment.protocol()
    selections, ks = read_selections(experiment, protocol, names, mode, ks)
    train_path = experiment.split / "train.parquet"
    train = load_training(experiment.core / "train_core.parquet")
    catalog = pl.scan_parquet(train_path).select(pl.col("item_id").n_unique()).collect().item()
    fold = read_evaluation(train_path, experiment.split / f"{window}.parquet", train, catalog)
    if not fold.relevant:
        raise ValueError(f"Нет новых положительных взаимодействий в {window}")
    _, users, items = positive_train_presence(train_path, {window: fold})
    funnel = user_funnel(fold, train, users, items)
    core_hash = protocol["core"]["core_sha256"]
    trainer = Trainer(train, threads, batch_size)
    for name in names:
        output = experiment.results / name
        local = experiment.artifacts / name
        output.mkdir(parents=True, exist_ok=True)
        local.mkdir(parents=True, exist_ok=True)
        print(f"{experiment.dataset}, {name}, {mode}", flush=True)
        study = None
        if mode == "tune":
            spec = {**protocol, "model": name}
            params = {}
            if name != TopPopular.name:
                study = open_study(local / "optuna.sqlite3", spec, search, output / "optuna_trials.csv")
                params = trainer.tune(study, fold, search, trials or DEFAULT_TRIALS[name])
            selected = {
                "protocol": spec, "parameters": params, "ks": list(ks),
                "best_trial": study.best_trial.number if study else None,
            }
        else:
            selected = selections[name]
            params = selected["parameters"]
        manifest = local / "model.json"
        reuse = False
        if mode == "tune" and manifest.exists():
            cached = json.loads(manifest.read_text(encoding="utf-8"))
            reuse = cached["parameters"] == params and cached["core_sha256"] == core_hash
        if mode in {"load", "test"} or reuse:
            generator = load_model(local, train, name, params, core_hash, threads, batch_size)
        else:
            generator = trainer.fit(name, params)
        results = recommend(generator, train, fold.histories, max(ks), fold.profiles)
        if study is not None:
            value = metrics(fold, results, 10)["all"]["ndcg"] if max(ks) >= 10 else None
            if value is not None and not isclose(value, study.best_value, abs_tol=1e-10):
                raise RuntimeError(f"Не воспроизведён NDCG@10: {value} вместо {study.best_value}")
        rows = [metric_row(experiment.dataset, experiment.n, name, window, metrics(fold, results, k)) for k in ks]
        if mode in {"tune", "fit"} and not reuse:
            save_model(local, generator, params, core_hash)
        save_predictions(local, window, name, results, fold)
        with TemporaryDirectory(dir=output) as temp:
            work = Path(temp)
            if mode != "test":
                write_json(work / "selection.json", selected)
            if study is not None:
                export_trials(study, work / "optuna_trials.csv")
            if mode == "test":
                write_json(work / "test.json", {
                    "test_sha256": file_hash(experiment.split / "test.parquet"),
                    "selection_sha256": file_hash(output / "selection.json"),
                })
            write_json(work / f"{window}_users.json", funnel)
            pl.DataFrame(rows).write_csv(work / f"{window}_metrics.csv")
            for path in work.iterdir():
                path.replace(output / path.name)
        print(f"{name}: {len(fold.relevant)} пользователей, {rows[-1]['empty_lists']} пустых списков")
        for row in rows:
            print(
                f"  {window} @{row['k']}: Recall {row['recall']:.5%}, "
                f"NDCG {row['ndcg']:.5%}, Coverage {row['coverage']:.5%}"
            )
        del generator
    return experiment.results
