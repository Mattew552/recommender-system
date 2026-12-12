"""Командная строка пайплайна подготовки данных."""

import argparse
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .core import build_core
from .download import DATASETS, download, find_source
from .split import SPLIT_NAMES, split
from .transform import transform

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def format_timestamp(timestamp: int) -> str:
    utc = EPOCH + timedelta(milliseconds=timestamp)
    return f"{timestamp} ({utc.isoformat(timespec='milliseconds')})"


def print_quality(dataset: str, report: dict[str, int]) -> None:
    print(
        f"{dataset}: исходных строк {report['raw_rows']}, "
        f"некорректных {report['removed_invalid']}, "
        f"дублей {report['removed_duplicates']}, событий {report['clean_rows']}."
    )


def print_splits(dataset: str, cutoffs: dict[str, int], summary: pl.DataFrame) -> None:
    print(f"{dataset}: границы valid, test и конец наблюдений (UTC)")
    for name, timestamp in cutoffs.items():
        print(f"  {name} = {format_timestamp(timestamp)}")
    for row in summary.iter_rows(named=True):
        print(
            f"  {row['split']}: строк {row['events']}, положительных {row['positives']}, "
            f"min timestamp {format_timestamp(row['min_timestamp'])}, "
            f"max timestamp {format_timestamp(row['max_timestamp'])}"
        )


def run(dataset: str, source: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        work = Path(temp_dir)
        report = transform(source, work / "events.parquet")
        print_quality(dataset, report)
        cutoffs, summary = split(work / "events.parquet", work)
        for name in ("events", *SPLIT_NAMES):
            staged = work / f"{name}.parquet"
            staged.replace(output_dir / staged.name)
    print_splits(dataset, cutoffs, summary)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное целое")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("ожидается конечное положительное число")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка данных Amazon Reviews 2023")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("download", "Скачать исходные отзывы"),
        ("transform", "Очистить локальные отзывы"),
        ("split", "Разделить готовый events.parquet"),
        ("run", "Очистить локальные отзывы и разделить события"),
        ("core", "Построить n-core из train.parquet"),
        ("benchmark", "Подобрать настройки на valid и оценить модели"),
        ("report", "Построить диагностику пользователей и графики benchmark"),
    ):
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument("--dataset", required=True, choices=DATASETS)
        subparser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Каталог данных")

        if command in {"core", "benchmark", "report"}:
            subparser.add_argument("--n-core", type=positive_int, default=4)
        if command == "benchmark":
            subparser.add_argument("--k", type=positive_int, nargs="+", default=[10, 20])
            subparser.add_argument("--knn-neighbors", type=positive_int, nargs="+", default=[32, 64])
            subparser.add_argument("--als-factors", type=positive_int, nargs="+", default=[16, 32])
            subparser.add_argument("--als-regularization", type=positive_float, default=0.1)
            subparser.add_argument("--als-iterations", type=positive_int, default=10)
            subparser.add_argument("--als-seed", type=int, default=42)
            subparser.add_argument("--threads", type=positive_int, default=8)
            subparser.add_argument("--batch-size", type=positive_int, default=64)
            stage = subparser.add_mutually_exclusive_group()
            stage.add_argument("--valid-only", action="store_true", help="Не открывать test")
            stage.add_argument(
                "--selection-dir", type=Path,
                help="Оценить test с параметрами из сохранённого отчёта valid",
            )

    args = parser.parse_args()
    output_dir = args.data_dir / "processed" / args.dataset
    events_path = output_dir / "events.parquet"

    try:
        if args.command == "download":
            print(download(args.dataset, args.data_dir))
        elif args.command == "core":
            core_dir = output_dir / "core" / f"n{args.n_core}"
            report = build_core(output_dir / "train.parquet", core_dir, args.n_core)
            print(f"{args.dataset}, n={args.n_core}: {report['iterations']} раундов удаления")
            for label, key in (("До", "before"), ("После", "after")):
                sizes = report[key]
                print(f"{label}: пользователей {sizes['users']}, товаров {sizes['items']}, пар {sizes['pairs']}")
            if report["status"] != "ok":
                print("Ядро пустое." if report["status"] == "empty" else "Ядро очень маленькое.")
        elif args.command == "benchmark":
            from .benchmark import BenchmarkParams, run_benchmark

            params = BenchmarkParams(
                ks=tuple(dict.fromkeys(args.k)),
                knn_neighbors=tuple(args.knn_neighbors), als_factors=tuple(args.als_factors),
                als_regularization=args.als_regularization, als_iterations=args.als_iterations,
                als_seed=args.als_seed, threads=args.threads, batch_size=args.batch_size,
            )
            core_dir = output_dir / "core" / f"n{args.n_core}"
            print(run_benchmark(output_dir, core_dir, args.n_core, params, args.valid_only, args.selection_dir))
        elif args.command == "report":
            from .report import build_report

            core_dir = output_dir / "core" / f"n{args.n_core}"
            print(build_report(output_dir, core_dir, args.dataset, args.n_core))
        elif args.command == "split":
            cutoffs, summary = split(events_path, output_dir)
            print_splits(args.dataset, cutoffs, summary)
        else:
            source = find_source(args.dataset, args.data_dir)
            if args.command == "transform":
                print_quality(args.dataset, transform(source, events_path))
            else:
                run(args.dataset, source, output_dir)
    except (OSError, ValueError, RuntimeError, HTTPException, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
