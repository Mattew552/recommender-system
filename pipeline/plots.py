"""Графики состава выборок и метрик генераторов."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

WINDOW_COLORS = {"valid": "#2864a0", "test": "#c66631"}
MODEL_COLORS = {"TopPopular": "#2864a0", "ItemKNN": "#c66631", "ALS": "#198475"}


def plot_users(dataset: str, n: int, windows: dict, output: Path) -> None:
    stages = {
        "novel_positive_users": "Есть новый релевантный товар",
        "users_with_train_history": "Есть история в train",
        "users_with_positive_train_history": "Есть положительная история",
        "users_with_profile": "Профиль в ядре или Fold-in",
        "users_with_relevant_core_items": "Есть релевантный товар в ядре",
    }
    fig = Figure(figsize=(10.5, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for index, window in enumerate(windows):
        offset = (index - (len(windows) - 1) / 2) * 0.36
        values = [windows[window][key] for key in stages]
        bars = ax.barh(
            [i + offset for i in range(len(stages))], values, height=0.32,
            label=window, color=WINDOW_COLORS[window],
        )
        ax.bar_label(bars, labels=[f"{value:,}".replace(",", " ") for value in values], padding=4)
    ax.set_yticks(range(len(stages)), stages.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 1.17 * max(1, *(window["novel_positive_users"] for window in windows.values())))
    ax.set_xlabel("Пользователи")
    ax.set_title(f"{dataset} · доступность рекомендаций при n={n}", loc="left")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)


def plot_metrics(dataset: str, n: int, reports: dict[str, list[dict]], output: Path) -> None:
    fig = Figure(figsize=(18, 4 * len(reports)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(reports), 3, sharex="col", sharey="col", squeeze=False)
    maxima = [0.0, 0.0, 0.0]
    for row, window in enumerate(reports):
        models = reports[window]
        ks = [report["k"] for report in models[0]["metrics"]]
        for col, key in enumerate(("recall", "ndcg", "coverage")):
            ax = axes[row, col]
            width = 0.74 / len(models)
            for position, model in enumerate(models):
                values = [
                    report[key]
                    for report in model["metrics"]
                ]
                labels = ["н/д" if value is None else f"{100 * value:.3g}" for value in values]
                bars = ax.bar(
                    [i - 0.37 + width * (position + 0.5) for i in range(len(ks))],
                    [100 * value if value is not None else 0 for value in values],
                    width * 0.9, label=model["model"], color=MODEL_COLORS[model["model"]],
                )
                maxima[col] = max(maxima[col], *(100 * (value or 0) for value in values))
                ax.bar_label(bars, labels=labels, padding=3, fontsize=7.5, rotation=90)
            ax.set_xticks(range(len(ks)), [f"K={k}" for k in ks])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title({"recall": "Recall", "ndcg": "NDCG", "coverage": "Coverage"}[key])
            if col == 0:
                ax.set_ylabel(f"{window}, %")
    for col, maximum in enumerate(maxima):
        axes[0, col].set_ylim(0, 1.24 * maximum if maximum else 1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"{dataset} · n={n} · все оцениваемые пользователи")
    fig.savefig(output, dpi=180)


def ranking_curves(frame):
    """По строке на категорию и по столбцу на генератор. Значения в CSV заданы в долях."""
    import matplotlib.pyplot as plt

    datasets = frame["dataset"].unique(maintain_order=True).to_list()
    names = [name for name in ("ALS", "ItemKNN", "TopPopular") if name in frame["model"]]
    grid = len(names) > 1
    rows, cols = (len(datasets), len(names)) if grid else (1, len(datasets))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, rows * 2.85 + 1.65), squeeze=False)
    fig.subplots_adjust(left=.085, right=.985, bottom=.16 if grid else .25, top=.86 if grid else .71,
                        wspace=.29, hspace=.45)
    colors = ("#1967bf", "#cc5906", "#008268")
    for i, ds in enumerate(datasets):
        label = ds.replace("_and_", " & ").replace("_", " ")
        for j, model in enumerate(names):
            ax = axes[i, j] if grid else axes[0, i]
            part = frame.filter((frame["dataset"] == ds) & (frame["model"] == model)).sort("k")
            ks = part["k"].to_list()
            for metric, marker, color in zip(("Recall", "NDCG", "Coverage"), "os^", colors, strict=True):
                values = part[metric.lower()].to_list()
                ax.plot(ks, values, color=color, lw=2.2, marker=marker, markersize=6,
                        markeredgecolor="white", markeredgewidth=.6, label=metric + "@K")
            if not grid or i == 0:
                ax.set_title(model if grid else label, fontsize=13, weight="bold", color="#17324a", pad=10)
            if grid and j == 0:
                ax.set_ylabel(label, labelpad=10, fontsize=11, weight="bold", color="#17324a")
            if len(ks) <= 10:
                ax.set_xticks(ks)
            ymax = max(max(part[key]) or 0 for key in ("recall", "ndcg", "coverage"))
            ax.set_ylim(-.045 * ymax, ymax * 1.12 if ymax else .01)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:.3g}%".replace(".", ",")))
            ax.tick_params(length=0, pad=5, labelsize=10, colors="#435972")
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dce5ed")
            ax.set_axisbelow(True)
    title = "Метрики генераторов" if grid else names[0]
    fig.text(.028, .951 if grid else .90,
             f"{title}   ·   {frame['window'][0]}   ·   {frame['n'][0]}-core",
             fontsize=18, weight="bold", color="#17324a")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.99, .986),
               ncols=3, frameon=False, fontsize=11)
    fig.text(.03, .04, "K — число первых товаров в выдаче. У каждой панели своя вертикальная шкала.",
             color="#435972", fontsize=11)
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
