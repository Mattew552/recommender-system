"""Подбор на valid. Одна база и один набор входных файлов на исследование."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from .evaluate import Evaluation, metrics
from .models.als import ALS, ALSParams
from .models.common import TrainingData, recommend
from .models.item_knn import BASE_NEIGHBORS, ItemKNN, Neighborhoods, cosine_graph
from .models.storage import Model
from .models.top_popular import TopPopular

if TYPE_CHECKING:
    import optuna

MODELS = (TopPopular.name, ItemKNN.name, ALS.name)
MAX_NEIGHBORS = 300
DEFAULT_TRIALS = {ItemKNN.name: 30, ALS.name: 15}


@dataclass(frozen=True)
class Search:
    seed: int = 42
    factors: tuple[int, ...] = (16, 32, 64)
    max_neighbors: int = MAX_NEIGHBORS

    def __post_init__(self):
        if not self.factors or min(self.factors) < 1 or self.max_neighbors < 10 or self.seed < 0:
            raise ValueError("Проверьте размерности ALS, число соседей и seed поиска")

    def initial(self, model: str, dataset: str) -> list[dict]:
        if model == ItemKNN.name:
            return [
                {"neighbors": k} for k in dict.fromkeys([32, 10, 64, 150, self.max_neighbors])
                if k <= self.max_neighbors
            ]
        # Первое испытание воспроизводит исходную конфигурацию категории.
        initial = 32 if dataset == "Beauty_and_Personal_Care" else 16
        return [
            dict(factors=f, alpha=a, regularization=r, iterations=10)
            for f, a, r in [(initial, 1.0, 0.1), (32, 20.0, 0.1), (64, 40.0, 0.05)]
            if f in self.factors
        ]


def open_study(path: Path, protocol: dict, search: Search) -> optuna.Study:
    import optuna
    from sqlalchemy.pool import NullPool

    path.parent.mkdir(parents=True, exist_ok=True)
    spec = json.loads(json.dumps({"protocol": protocol, "search": asdict(search)}))
    study = optuna.create_study(
        storage=optuna.storages.RDBStorage(
            f"sqlite:///{path.resolve()}", engine_kwargs={"poolclass": NullPool},
        ),
        study_name="ndcg10", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=search.seed, n_startup_trials=6),
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=2, reduction_factor=3),
    )
    if not study.trials:
        study.set_user_attr("spec", spec)
    elif study.user_attrs.get("spec") != spec:
        raise ValueError("Данные или параметры поиска изменились. Укажите новый --experiment.")
    return study


def export_trials(study: optuna.Study, path: Path) -> None:
    from optuna.trial import TrialState

    best = study.best_trial.number
    rows = [
        {
            "trial": t.number, "status": t.state.name,
            "ndcg10": t.value if t.state == TrialState.COMPLETE else None,
            "parameters": json.dumps(t.params, sort_keys=True),
            "intermediate": json.dumps(t.intermediate_values, sort_keys=True),
            "best": t.number == best,
        }
        for t in study.trials if t.state != TrialState.WAITING
    ]
    pl.DataFrame(rows, infer_schema_length=None).write_csv(path)


class Trainer:
    def __init__(self, train: TrainingData, threads: int, batch_size: int):
        self.train = train
        self.threads = threads
        self.batch_size = batch_size
        self.bank = None

    def fit(self, name: str, params: dict, *, callback=None, limit: int = 0) -> Model:
        if name == ALS.name:
            return ALS(self.train, ALSParams(**params), self.threads, self.batch_size, callback=callback)
        if name == ItemKNN.name:
            size = max(params["neighbors"], limit)
            if self.bank is None or self.bank.limit < size:
                graph = cosine_graph(self.train, BASE_NEIGHBORS, self.threads)
                self.bank = Neighborhoods(self.train, graph, size)
            return ItemKNN(self.train, self.bank, params["neighbors"])
        if name == TopPopular.name:
            return TopPopular(self.train)
        raise ValueError(f"Неизвестный генератор {name}")

    def tune(
        self, study: optuna.Study, valid: Evaluation, search: Search, total: int,
    ) -> dict:
        import optuna
        from optuna.trial import TrialState

        if not valid.relevant:
            raise ValueError("Для подбора нужны новые положительные пары в valid")
        protocol = study.user_attrs["spec"]["protocol"]
        name = protocol["model"]
        if not study.trials:
            for params in search.initial(name, protocol["dataset"]):
                study.enqueue_trial(params)

        def score(model: Model) -> float:
            ranking = recommend(model, self.train, valid.histories, 10, valid.profiles)
            return metrics(valid, ranking, 10)["all"]["ndcg"]

        def objective(trial: optuna.Trial) -> float:
            if name == ItemKNN.name:
                k = trial.suggest_int("neighbors", 10, search.max_neighbors, log=True)
                for previous in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
                    if previous.params["neighbors"] == k:
                        return previous.value
                return score(self.fit(name, {"neighbors": k}, limit=search.max_neighbors))

            params = {
                "factors": trial.suggest_categorical("factors", search.factors),
                "alpha": trial.suggest_float("alpha", 1.0, 100.0, log=True),
                "regularization": trial.suggest_float("regularization", 0.001, 1.0, log=True),
                "iterations": trial.suggest_int("iterations", 5, 20, step=5),
                "seed": search.seed,
            }

            def check(model: ALS, step: int) -> None:
                if step not in (2, 6, 18) or step >= params["iterations"]:
                    return
                trial.report(score(model), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Опорный вариант доучиваем полностью, чтобы всегда было с чем сравнить.
            return score(self.fit(name, params, callback=check if trial.number else None))

        finished = len(study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED)))
        if total > finished:
            study.optimize(objective, n_trials=total - finished)
        selected = dict(study.best_params)
        if name == ALS.name:
            selected["seed"] = search.seed
        return selected
