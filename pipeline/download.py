"""Загрузка исходных отзывов Amazon Reviews 2023."""

import re
import shutil
import sys
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATASETS = ("All_Beauty", "Toys_and_Games", "Books", "Beauty_and_Personal_Care")
RETRIES_WITHOUT_PROGRESS = 5
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}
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


class IncompleteDownload(OSError):
    """Соединение закрылось до получения всех ожидаемых байтов."""


def resume_state(partial: Path, metadata: Path) -> tuple[int, str, int]:
    try:
        etag, raw_size = metadata.read_text(encoding="utf-8").splitlines()
        total = int(raw_size)
        offset = partial.stat().st_size
    except (FileNotFoundError, ValueError):
        return 0, "", 0

    if etag.startswith('"') and etag.endswith('"') and 0 < offset <= total:
        return offset, etag, total
    return 0, "", 0


def resume_end(response, offset: int, etag: str, total: int) -> int:
    """Проверить версию и диапазон перед дозаписью. Вернуть правую границу без включения."""
    content_range = response.getheader("Content-Range", "")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
    if not offset or match is None or response.getheader("ETag") != etag:
        raise OSError("Сервер вернул непроверяемый диапазон для докачки.")
    start, end, size = map(int, match.groups())
    if start != offset or size != total or not start <= end < size:
        raise OSError(f"Неверный диапазон для докачки: {content_range}")
    return end + 1


def transfer(url: str, partial: Path, metadata: Path) -> bool:
    """Записать тело одного ответа и сообщить, получен ли весь файл."""
    offset, etag, total = resume_state(partial, metadata)
    if offset and offset == total:
        return True

    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers.update({"Range": f"bytes={offset}-", "If-Range": etag})

    with urlopen(Request(url, headers=headers), timeout=60) as response:
        if response.status == 206:
            expected_end = resume_end(response, offset, etag, total)
            mode = "ab"
        elif response.status == 200:
            # При смене версии сервер присылает файл целиком.
            offset = 0
            etag = response.getheader("ETag", "")
            content_length = response.getheader("Content-Length")
            total = int(content_length) if content_length is not None else None
            mode = "wb"
            expected_end = total
        else:
            raise OSError(f"Неожиданный HTTP-статус {response.status}")

        with partial.open(mode) as output:
            if mode == "wb":
                if total and etag.startswith('"') and etag.endswith('"'):
                    metadata.write_text(f"{etag}\n{total}\n", encoding="utf-8")
                else:
                    metadata.unlink(missing_ok=True)

            shutil.copyfileobj(response, output, length=1024 * 1024)
            received_size = output.tell()
            if received_size == 0:
                raise IncompleteDownload("Сервер вернул пустой файл.")
            if expected_end is not None and received_size != expected_end:
                if received_size > expected_end:
                    output.truncate(offset)
                    raise OSError(f"Сервер прислал лишние байты для {partial.name}.")
                raise IncompleteDownload(
                    f"Получено {received_size} байт, ожидалось {expected_end}."
                )

    return total is None or received_size == total


def transfer_with_retries(url: str, partial: Path, metadata: Path) -> None:
    failures = 0
    while True:
        previous_offset, previous_etag, _ = resume_state(partial, metadata)
        try:
            if transfer(url, partial, metadata):
                return
            failures = 0
        except (
            URLError, ConnectionError, TimeoutError, HTTPException, IncompleteDownload
        ) as error:
            if isinstance(error, HTTPError) and error.code not in RETRYABLE_STATUSES:
                raise
            offset, etag, _ = resume_state(partial, metadata)
            if offset > previous_offset and (not previous_etag or etag == previous_etag):
                failures = 0
            if failures == RETRIES_WITHOUT_PROGRESS:
                raise
            failures += 1
            delay = min(2 ** (failures - 1), 8)
            print(
                f"{partial.name}: {error} Повтор через {delay} с с позиции {offset} байт.",
                file=sys.stderr,
                flush=True,
            )
            sleep(delay)


def download(dataset: str, data_dir: Path) -> Path:
    try:
        return find_source(dataset, data_dir)
    except FileNotFoundError:
        pass

    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / f"{dataset}.jsonl"
    partial = target.with_suffix(".jsonl.part")
    metadata = partial.with_suffix(".part.meta")
    lock = partial.with_suffix(".part.lock")

    # Частичный файл переживает ошибку, а блокировка защищает от параллельной записи.
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(
            f"Уже существует {lock}. Удалите блокировку, только если загрузка завершена."
        ) from error

    try:
        if not target.is_file():
            transfer_with_retries(f"{REVIEWS_URL}/{target.name}", partial, metadata)
            partial.replace(target)
        metadata.unlink(missing_ok=True)
    finally:
        lock.unlink(missing_ok=True)

    return target
