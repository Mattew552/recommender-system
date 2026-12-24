"""Графики состава выборок и метрик генераторов."""

import itertools
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

WINDOW_COLORS = {"valid": "#2864a0", "test": "#c66631"}
MODEL_COLORS = {"ALS": "C0", "ItemKNN": "C1", "TopPopular": "C2"}
LABELS = {"Beauty_and_Personal_Care": "Beauty", "Books": "Books", "Toys_and_Games": "Toys"}


def plot_users(dataset: str, n: int, windows: dict, output: Path) -> None:
    stages = {
        "raw": "Все авторы окна",
        "warm": "Оба ID в матрице train",
        "positive": "Есть положительный отзыв",
        "novel": "Есть новый положительный товар",
    }
    fig = Figure(figsize=(10.5, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for index, window in enumerate(windows):
        offset = (index - (len(windows) - 1) / 2) * 0.36
        values = [windows[window][key]["users"] for key in stages]
        bars = ax.barh(
            [i + offset for i in range(len(stages))], values, height=0.32,
            label=window, color=WINDOW_COLORS[window],
        )
        ax.bar_label(bars, labels=[f"{value:,}".replace(",", " ") for value in values], padding=4)
    ax.set_yticks(range(len(stages)), stages.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 1.17 * max(1, *(window["raw"]["users"] for window in windows.values())))
    ax.set_xlabel("Пользователи")
    ax.set_title(f"{dataset} · доступность рекомендаций при n={n}", loc="left")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)


def ranking_curves(frame: pl.DataFrame) -> Figure:
    """У строки одна шкала. Столбцы сравнивают категории либо окна одной категории."""
    import matplotlib.pyplot as plt

    groups = frame.partition_by(["dataset", "window"], maintain_order=True)
    windows = frame["window"].unique(maintain_order=True).to_list()
    models = [name for name in MODEL_COLORS if name in frame["model"]]
    ks = sorted(frame["k"].unique())
    fig, axes = plt.subplots(
        3, len(groups), figsize=(max(6, 4.65 * len(groups)), 9.8),
        sharey="row", layout="constrained", squeeze=False,
    )
    for col, group in enumerate(groups):
        dataset, window = group.select("dataset", "window").row(0)
        title = LABELS.get(dataset, dataset)
        axes[0, col].set_title(title if len(windows) == 1 else f"{title} · {window}")
        for row, metric in enumerate(("NDCG", "Recall", "Coverage")):
            ax = axes[row, col]
            for name in models:
                part = group.filter(pl.col("model") == name).sort("k")
                if part["k"].to_list() != ks:
                    raise ValueError("Для сравнения нужны одни и те же модели и K")
                ax.plot(ks, part[metric.lower()], "o-", color=MODEL_COLORS[name], label=name, ms=5)
            if col == 0:
                ax.set_ylabel(metric + "@K")
            if row == 2:
                ax.set_xlabel("K")
            ax.set_xticks(ks)
            ax.grid(axis="y", alpha=.35)
            ax.set_axisbelow(True)
    for row in axes:
        maximum = max(line.get_ydata().max() for ax in row for line in ax.lines)
        row[0].set_ylim((-.03 * maximum, 1.07 * maximum) if maximum else (0, 1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(models))
    fig.suptitle("Метрики ранжирования · " + " / ".join(windows), fontsize=15)
    return fig


def review_timeline(samples: dict[str, dict]) -> Figure:
    """Объём отзывов по месяцам среди пользователей и товаров с положительной историей."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(15, 7))
    fig.subplots_adjust(left=.075, right=.95, top=.79, bottom=.18)
    fig.suptitle("Отзывы пользователей о товарах после отбора по train", fontsize=16)
    dates = {}
    for idx, (label, sample) in enumerate(samples.items()):
        edges = [datetime.fromtimestamp(ms / 1000, UTC) for ms in sample["edges_ms"]]
        midpoints = [a + (b - a) / 2 for a, b in itertools.pairwise(edges)]
        if idx == 0:
            ax.set_xticks(edges)
        ax.plot(midpoints, sample["monthly_reviews"], "o-", ms=5, label=label, clip_on=False)
        dates[label] = [edges[i] for i in (0, 24, 30, 36)]
        for date in dates[label]:
            ax.axvline(date, color="0.35", ls="--", lw=.9, zorder=1)
    # Границы категорий различаются на несколько часов. Закраска показывает первую категорию.
    start, valid, test, end = next(iter(dates.values()))
    ax.axvspan(valid, test, color="tab:green", alpha=.09)
    ax.axvspan(test, end, color="tab:orange", alpha=.09)
    for a, b, name in [(start, valid, "Train"), (valid, test, "Valid"), (test, end, "Test")]:
        ax.text(a + (b - a) / 2, .94, name, transform=ax.get_xaxis_transform(), ha="center")
    columns = ["Категория", "Начало train", "Начало valid", "Начало test", "Конец test"]
    rows = [[key, *(d.strftime("%d.%m.%Y") for d in bounds)] for key, bounds in dates.items()]
    header = ax.table(cellText=rows, colLabels=columns, cellLoc="center", edges="open",
                      bbox=(.24, 1.02, .76, .19))
    header.set_fontsize(10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01))
    ax.xaxis.set_major_formatter(DateFormatter("%m.%Y", tz=UTC))
    ax.tick_params(axis="x", labelrotation=55, labelsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    ax.set(xlabel="Границы месячных интервалов (UTC)", ylabel="Количество отзывов")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.margins(x=.005)
    ax.grid(alpha=.22)
    return fig


def search_curves(studies: dict):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(studies), figsize=(5 * len(studies), 3.8),
                             layout="constrained", squeeze=False)
    for ax, (dataset, study) in zip(axes[0], studies.items(), strict=True):
        complete = study.filter(study["status"] == "COMPLETE").sort("trial")
        x, y = complete["trial"], complete["ndcg10"]
        ax.scatter(x, y, color="#1967bf", s=26)
        ax.step(x, y.cum_max(), where="post", color="#008268", lw=2)
        ax.set_title(dataset.replace("_and_", " & ").replace("_", " "), fontsize=12)
        ax.set_xlabel("Номер попытки")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3%}".replace(".", ",")))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("NDCG@10 на valid  ·  точки — завершённые попытки, линия — лучший результат", fontsize=14)
    return fig
