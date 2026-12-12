"""Подбор параметров на valid и однократная оценка выбранных моделей на test."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import polars as pl

from .core import file_hash
from .evaluate import Evaluation, metrics, read_evaluation
from .models.als import ALS, ALSParams
from .models.common import (
    Generator,
    Recommendations,
    TrainingData,
    load_training,
    recommend,
    recommendation_frame,
)
from .models.item_knn import ItemKNN, cosine_graph
from .models.top_popular import TopPopular


@dataclass(frozen=True)
class BenchmarkParams:
    ks: Sequence[int] = (10, 20)
    knn_neighbors: Sequence[int] = (32, 64)
    als_factors: Sequence[int] = (16, 32)
    als_regularization: float = 0.1
    als_iterations: int = 10
    als_seed: int = 42
    threads: int = 8
    batch_size: int = 64


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def candidates(
    train: TrainingData, name: str, params: BenchmarkParams
) -> Iterable[tuple[Generator, dict]]:
    if name == TopPopular.name:
        yield TopPopular(train), {}
    elif name == ItemKNN.name:
        graph = cosine_graph(train, max(params.knn_neighbors), params.threads)
        for neighbors in sorted(set(params.knn_neighbors)):
            yield ItemKNN(train, graph, neighbors), {"neighbors": neighbors}
    elif name == ALS.name:
        for factors in sorted(set(params.als_factors)):
            config = ALSParams(factors, params.als_regularization, params.als_iterations, params.als_seed)
            print(f"ALS: обучение с factors={factors}", flush=True)
            yield ALS(train, config, params.threads, params.batch_size), asdict(config)
    else:
        raise ValueError(f"Неизвестный генератор {name}")


def score(
    model: Generator, train: TrainingData, fold: Evaluation, ks: Sequence[int]
) -> tuple[Recommendations, list[dict]]:
    results = recommend(model, train, fold.histories, max(ks), fold.profiles)
    return results, [metrics(fold, results, k) for k in ks]


def select_model(
    proposals: Iterable[tuple[Generator, dict]], train: TrainingData, valid: Evaluation,
    ks: Sequence[int],
) -> tuple[Generator, dict, Recommendations, list[dict]]:
    best_score = float("-inf")
    best = None
    trials = []
    for model, config in proposals:
        results, report = score(model, train, valid, ks)
        trials.append({"model": model.name, "parameters": config, "metrics": report})
        ndcg = report[0]["all"]["ndcg"]
        selection_score = ndcg if ndcg is not None else -1.0
        print(f"valid {model.name} {config} NDCG@{ks[0]}={ndcg}", flush=True)
        if selection_score > best_score:
            best_score = selection_score
            best = (model, config, results)

    if best is None:
        raise ValueError("Нет конфигураций для выбора")
    model, config, results = best
    return model, config, results, trials


def fit_selected_models(train: TrainingData, params: BenchmarkParams, selected: dict) -> dict[str, Generator]:
    print("Обучение с параметрами из сохранённого valid: TopPopular, ItemKNN", flush=True)
    graph = cosine_graph(train, max(params.knn_neighbors), params.threads)
    print("Обучение с параметрами из сохранённого valid: ALS", flush=True)
    return {
        TopPopular.name: TopPopular(train),
        ItemKNN.name: ItemKNN(train, graph, selected[ItemKNN.name]["neighbors"]),
        ALS.name: ALS(train, ALSParams(**selected[ALS.name]), params.threads, params.batch_size),
    }


def run_benchmark(
    split_dir: Path, core_dir: Path, n: int, params: BenchmarkParams, valid_only: bool,
    selection_dir: Path | None = None,
) -> Path:
    if valid_only and selection_dir is not None:
        raise ValueError("Фиксация параметров из сохранённого valid предназначена для оценки на test.")
    train_path = split_dir / "train.parquet"
    core_path = core_dir / "train_core.parquet"
    core_report = json.loads((core_dir / "core.json").read_text(encoding="utf-8"))
    if (
        core_report["n"] != n
        or file_hash(train_path) != core_report["train_sha256"]
        or file_hash(core_path) != core_report["core_sha256"]
    ):
        raise ValueError("Артефакты ядра не соответствуют текущему train. Запустите core повторно.")

    valid_path = split_dir / "valid.parquet"
    valid_hash = file_hash(valid_path)
    if selection_dir is not None:
        selection = json.loads((selection_dir / "selection.json").read_text(encoding="utf-8"))
        if selection["n"] != n or selection["core"] != core_report or selection["valid_sha256"] != valid_hash:
            raise ValueError("Сохранённый выбор параметров относится к другому ядру или valid.")
        params = BenchmarkParams(**selection["benchmark_parameters"])

    train = load_training(core_path)
    catalog = pl.scan_parquet(train_path).select(pl.col("item_id").n_unique()).collect().item()
    if core_report["status"] != "ok":
        print(f"Статус ядра: {core_report['status']}", flush=True)

    output = core_dir / ("validation" if valid_only else "benchmark")
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temp_dir:
        work = Path(temp_dir)
        if selection_dir is not None:
            selected = selection["selected"]
            for name in ("selection.json", "valid_metrics.json", "valid_recommendations.parquet"):
                copyfile(selection_dir / name, work / name)
            models = fit_selected_models(train, params, selected)
        else:
            valid = read_evaluation(train_path, valid_path, train, catalog)
            selected = {}
            validation_trials = []
            validation_frames = []
            models = {}
            for name in (TopPopular.name, ItemKNN.name, ALS.name):
                print(f"Подбор на valid: {name}", flush=True)
                model, config, results, trials = select_model(candidates(train, name, params), train, valid, params.ks)
                models[name] = model
                selected[name] = config
                validation_trials.extend(trials)
                validation_frames.append(recommendation_frame(name, results))

            write_json(
                work / "selection.json",
                {
                    "n": n,
                    "core": core_report,
                    "valid_sha256": valid_hash,
                    "selection_metric": f"macro NDCG@{params.ks[0]} on all valid users",
                    "tie_break": "smaller neighbors or factors",
                    "benchmark_parameters": asdict(params),
                    "selected": selected,
                },
            )
            write_json(work / "valid_metrics.json", validation_trials)
            pl.concat(validation_frames).write_parquet(work / "valid_recommendations.parquet")

        if not valid_only:
            test_path = split_dir / "test.parquet"
            test = read_evaluation(train_path, test_path, train, catalog)
            test_frames = []
            test_metrics = []
            for name, model in models.items():
                results, report = score(model, train, test, params.ks)
                test_frames.append(recommendation_frame(name, results))
                test_metrics.append({"model": name, "parameters": selected[name], "metrics": report})
                print(f"test {name}: {report}", flush=True)
            write_json(
                work / "test_metrics.json",
                {"test_sha256": file_hash(test_path), "models": test_metrics},
            )
            pl.concat(test_frames).write_parquet(work / "test_recommendations.parquet")

        for file in work.iterdir():
            file.replace(output / file.name)
    return output
