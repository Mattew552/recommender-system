"""Локальные снимки моделей. Индексы восстанавливаются сортировкой того же train_core."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import load_npz, save_npz

from ..core import file_hash
from .als import ALS, ALSParams
from .common import TrainingData
from .item_knn import ItemKNN
from .top_popular import TopPopular

Model = ALS | ItemKNN | TopPopular
FORMAT = 1


def save_model(directory: Path, model: Model, parameters: dict, core_hash: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "model.npz"
        if isinstance(model, ALS):
            np.savez(path, users=model.model.user_factors, items=model.model.item_factors)
        elif isinstance(model, ItemKNN):
            save_npz(path, model.bank.graph, compressed=False)
        else:
            np.savez(path, counts=model.counts)
        meta = {
            "format": FORMAT, "model": model.name, "parameters": parameters,
            "core_sha256": core_hash, "model_sha256": file_hash(path),
        }
        manifest = path.with_suffix(".json")
        manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        path.replace(directory / path.name)
        manifest.replace(directory / manifest.name)


def load_model(
    directory: Path, train: TrainingData, name: str, parameters: dict, core_hash: str,
    threads: int = 8, batch_size: int = 64,
) -> Model:
    path = directory / "model.npz"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (
        meta["format"] != FORMAT or meta["model"] != name or meta["parameters"] != parameters
        or meta["core_sha256"] != core_hash or meta["model_sha256"] != file_hash(path)
    ):
        raise ValueError("Файл модели повреждён или не соответствует ядру и параметрам")
    users, items = train.interactions.shape
    if name == ItemKNN.name:
        graph = load_npz(path)
        if graph.shape == (items, items):
            return ItemKNN(train, graph, parameters["neighbors"])
    else:
        with np.load(path, allow_pickle=False) as data:
            if name == TopPopular.name and data["counts"].shape == (items,):
                return TopPopular(train, data["counts"])
            if name == ALS.name:
                config = ALSParams(**parameters)
                x, y = data["users"], data["items"]
                if x.shape == (users, config.factors) and y.shape == (items, config.factors):
                    return ALS(train, config, threads, batch_size, factors=(x, y))
    raise ValueError("Размерность модели не соответствует ядру")
