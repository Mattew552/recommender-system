"""Командная строка подготовки данных и оценки генераторов."""

import argparse
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .analysis import event_summary, sample_summary
from .benchmark import DEFAULT_CORE, Experiment, run_benchmark, write_json
from .core import build_core
from .download import DATASETS, download, find_source
from .split import SPLIT_NAMES, split
from .transform import transform
from .tuning import MODELS, Search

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
    print(f"{dataset}: границы train, valid, test и конец наблюдений (UTC)")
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
        write_json(work / "quality.json", report)
        cutoffs, summary = split(work / "events.parquet", work)
        for name in ("events", *SPLIT_NAMES):
            staged = work / f"{name}.parquet"
            staged.replace(output_dir / staged.name)
        (work / "quality.json").replace(output_dir / "quality.json")
    print_splits(dataset, cutoffs, summary)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное целое")
    return number


def add_benchmark_options(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--model", choices=MODELS, help="По умолчанию все модели")
    subparser.add_argument("--k", type=positive_int, nargs="+")
    subparser.add_argument("--trials", type=positive_int, help="Всего попыток на исследование")
    subparser.add_argument("--als-factors", nargs="+", type=positive_int, default=Search().factors)
    subparser.add_argument("--als-seed", type=int, default=42)
    subparser.add_argument("--threads", type=positive_int, default=8)
    subparser.add_argument("--batch-size", type=positive_int, default=64)
    stage = subparser.add_mutually_exclusive_group()
    subparser.set_defaults(mode="tune")
    for option, mode, description in (
        ("--valid-only", "tune", "Подбор на valid (по умолчанию)"),
        ("--fit-selected", "fit", "Обучить по selection.json без подбора"),
        ("--load", "load", "Оценить сохранённую модель на valid"),
        ("--final-test", "test", "Оценить сохранённую модель на test без переобучения"),
    ):
        stage.add_argument(option, dest="mode", action="store_const", const=mode, help=description)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Подготовка данных и оценка рекомендаций на Amazon Reviews 2023")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("download", "Скачать исходные отзывы"),
        ("transform", "Очистить локальные отзывы"),
        ("split", "Разделить готовый events.parquet"),
        ("run", "Очистить локальные отзывы и разделить события"),
        ("core", "Отобрать пользователей и товары по числу отзывов в train"),
        ("analyze", "Сохранить сводки и помесячную статистику для ноутбуков"),
        ("benchmark", "Подобрать настройки на valid и оценить модели"),
        ("report", "Построить диагностику пользователей и графики benchmark"),
    ):
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument("--dataset", required=True, choices=DATASETS)
        subparser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Каталог данных")

        if command in {"core", "analyze", "benchmark", "report"}:
            subparser.add_argument("--n-core", type=positive_int, default=DEFAULT_CORE)
        if command in {"analyze", "benchmark", "report"}:
            subparser.add_argument("--experiment", default="main")
        if command == "report":
            subparser.add_argument("--include-test", action="store_true")
        if command == "benchmark":
            add_benchmark_options(subparser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    output_dir = args.data_dir / "processed" / args.dataset
    events_path = output_dir / "events.parquet"

    try:
        if args.command == "download":
            print(download(args.dataset, args.data_dir))
        elif args.command == "core":
            core_dir = output_dir / "core" / f"n{args.n_core}"
            report = build_core(output_dir / "train.parquet", core_dir, args.n_core)
            print(f"{args.dataset}, n={args.n_core}, один проход по частотам train")
            for key in ("before", "eligible_ids", "joined", "positive", "after"):
                print(key, report[key])
            if report["status"] != "ok":
                print("Ядро пустое." if report["status"] == "empty" else "Ядро очень маленькое.")
        elif args.command in {"analyze", "benchmark", "report"}:
            experiment = Experiment(args.dataset, args.n_core, args.experiment, data_dir=args.data_dir)
            if args.command == "analyze":
                protocol = experiment.protocol()
                stats = sample_summary(experiment.split, experiment.core)
                stats["core"] = protocol["core"]
                experiment.results.mkdir(parents=True, exist_ok=True)
                write_json(experiment.results / "sample.json", stats)
                write_json(experiment.results.parent / "events_summary.json", event_summary(events_path))
                quality = output_dir / "quality.json"
                if quality.exists():
                    (experiment.results.parent / quality.name).write_bytes(quality.read_bytes())
                print(experiment.results)
            elif args.command == "report":
                from .report import build_report

                print(build_report(experiment.results, experiment.artifacts / "report", args.include_test))
            else:
                print(run_benchmark(
                    experiment, model=args.model, mode=args.mode, ks=tuple(args.k) if args.k else None, trials=args.trials,
                    search=Search(seed=args.als_seed, factors=tuple(args.als_factors)),
                    threads=args.threads, batch_size=args.batch_size,
                ))
        elif args.command == "split":
            cutoffs, summary = split(events_path, output_dir)
            print_splits(args.dataset, cutoffs, summary)
        else:
            source = find_source(args.dataset, args.data_dir)
            if args.command == "transform":
                quality = transform(source, events_path)
                write_json(output_dir / "quality.json", quality)
                print_quality(args.dataset, quality)
            else:
                run(args.dataset, source, output_dir)
    except (OSError, ValueError, RuntimeError, HTTPException, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
