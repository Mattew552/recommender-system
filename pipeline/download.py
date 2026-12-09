"""Загрузка исходных отзывов Amazon Reviews 2023."""

import shutil
from pathlib import Path
from urllib.request import urlopen

DATASETS = ("All_Beauty", "Toys_and_Games", "Books")
REVIEWS_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
    "/resolve/main/raw/review_categories"
)


def find_source(dataset: str, data_dir: Path) -> Path:
    """Найти локальный JSONL, в том числе с расширением .json."""
    if dataset not in DATASETS:
        raise ValueError(f"Неизвестная категория: {dataset}")
    for suffix in (".jsonl", ".json"):
        source = data_dir / f"{dataset}{suffix}"
        if source.is_file():
            return source
    raise FileNotFoundError(
        f"В {data_dir} нет {dataset}.jsonl или {dataset}.json. "
        f"Запустите download для {dataset}."
    )


def download(dataset: str, data_dir: Path) -> Path:
    try:
        return find_source(dataset, data_dir)
    except FileNotFoundError:
        pass

    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / f"{dataset}.jsonl"
    partial = target.with_suffix(".jsonl.part")

    # Исключительное открытие защищает загрузку от второго процесса.
    try:
        output = partial.open("xb")
    except FileExistsError as error:
        raise FileExistsError(
            f"Уже существует {partial}. Если загрузка прервалась, удалите этот файл."
        ) from error

    try:
        with output, urlopen(f"{REVIEWS_URL}/{target.name}", timeout=60) as response:
            shutil.copyfileobj(response, output, length=1024 * 1024)
            expected_size = response.getheader("Content-Length")
            received_size = output.tell()
            if received_size == 0:
                raise OSError("Сервер вернул пустой файл.")
            if expected_size is not None and received_size != int(expected_size):
                raise OSError(f"Получено {received_size} байт, ожидалось {expected_size}.")
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    return target
