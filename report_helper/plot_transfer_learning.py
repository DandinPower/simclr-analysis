from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "latest"
FIG_DIR = ROOT / "report_helper" / "figures"
TABLE_DIR = ROOT / "report_helper" / "tables"

DATASETS = [
    {
        "key": "stl10",
        "label": "STL-10",
    },
    {
        "key": "food101",
        "label": "Food-101",
    },
    {
        "key": "flowers102",
        "label": "Flowers-102",
    },
]

SOURCES = [
    {
        "key": "random",
        "label": "Random frozen",
        "short_label": "Random",
        "color": "#9E9E9E",
    },
    {
        "key": "ssl",
        "label": "SSL encoder",
        "short_label": "SSL",
        "color": "#4C78A8",
    },
    {
        "key": "sl",
        "label": "Supervised encoder",
        "short_label": "SL",
        "color": "#F58518",
    },
]

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def experiment_dir(dataset_key: str, source_key: str) -> Path:
    return OUTPUT_ROOT / f"transfer_{dataset_key}_{source_key}"


def load_best_probe_metrics() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for source in SOURCES:
            metrics = pd.read_csv(
                experiment_dir(dataset["key"], source["key"]) / "linear_probe_metrics.csv"
            )
            best_index = metrics["linear_probe_test_accuracy"].idxmax()
            best = metrics.loc[best_index]
            rows.append(
                {
                    "dataset": dataset["key"],
                    "dataset_label": dataset["label"],
                    "source": source["key"],
                    "source_label": source["label"],
                    "source_short_label": source["short_label"],
                    "accuracy": float(best["linear_probe_test_accuracy"]),
                    "best_epoch": int(best["epoch"]),
                }
            )
    return pd.DataFrame(rows)


def build_summary(best_metrics: pd.DataFrame) -> pd.DataFrame:
    dataset_order = {
        dataset["key"]: index
        for index, dataset in enumerate(DATASETS)
    }
    pivot = (
        best_metrics.pivot(
            index=["dataset", "dataset_label"],
            columns="source",
            values="accuracy",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    pivot["_order"] = pivot["dataset"].map(dataset_order)
    pivot = pivot.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    pivot["ssl_gain_over_random"] = pivot["ssl"] - pivot["random"]
    pivot["sl_gap_over_ssl"] = pivot["sl"] - pivot["ssl"]
    pivot["gap_closed_percent"] = (
        (pivot["ssl"] - pivot["random"]) / (pivot["sl"] - pivot["random"]) * 100
    )

    mean_row = {
        "dataset": "mean",
        "dataset_label": "Mean",
        "random": pivot["random"].mean(),
        "ssl": pivot["ssl"].mean(),
        "sl": pivot["sl"].mean(),
        "ssl_gain_over_random": pivot["ssl_gain_over_random"].mean(),
        "sl_gap_over_ssl": pivot["sl_gap_over_ssl"].mean(),
        "gap_closed_percent": pivot["gap_closed_percent"].mean(),
    }
    return pd.concat([pivot, pd.DataFrame([mean_row])], ignore_index=True)


def load_per_class_deltas() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        frames = []
        for source in SOURCES:
            per_class = pd.read_csv(
                experiment_dir(dataset["key"], source["key"])
                / "artifacts"
                / "per_class_metrics.csv"
            )
            frames.append(
                per_class[["class_index", "class_name", "accuracy"]].rename(
                    columns={"accuracy": source["key"]}
                )
            )
        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(frame, on=["class_index", "class_name"])
        merged["dataset"] = dataset["key"]
        merged["dataset_label"] = dataset["label"]
        merged["ssl_minus_random"] = merged["ssl"] - merged["random"]
        merged["sl_minus_ssl"] = merged["sl"] - merged["ssl"]
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def write_summary_table(summary: pd.DataFrame) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_DIR / "transfer_learning_summary.csv", index=False)

    rows = []
    for _, row in summary.iterrows():
        style_start = "\\textbf{" if row["dataset"] == "mean" else ""
        style_end = "}" if row["dataset"] == "mean" else ""
        rows.append(
            f"{style_start}{row['dataset_label']}{style_end} & "
            f"{style_start}{row['random']:.2f}{style_end} & "
            f"{style_start}{row['ssl']:.2f}{style_end} & "
            f"{style_start}{row['sl']:.2f}{style_end} & "
            f"{style_start}{row['ssl_gain_over_random']:.2f}{style_end} & "
            f"{style_start}{row['sl_gap_over_ssl']:.2f}{style_end} & "
            f"{style_start}{row['gap_closed_percent']:.2f}{style_end}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "Dataset & Random (\\%) & SSL (\\%) & SL (\\%) & SSL gain & SL gap & Gap closed (\\%)\\\\",
            "\\midrule",
            *rows[:-1],
            "\\midrule",
            rows[-1],
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    (TABLE_DIR / "transfer_learning_summary.tex").write_text(table, encoding="utf-8")


def make_transfer_overview(best_metrics: pd.DataFrame, summary: pd.DataFrame, deltas: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dataset_labels = [dataset["label"] for dataset in DATASETS]
    source_lookup = {source["key"]: source for source in SOURCES}
    plot_summary = summary.loc[summary["dataset"] != "mean"].copy()
    mean_gap_closed = summary.loc[
        summary["dataset"] == "mean",
        "gap_closed_percent",
    ].iloc[0]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.85),
        gridspec_kw={"width_ratios": [1.35, 0.95, 1.05]},
        constrained_layout=True,
    )

    ax = axes[0]
    x = np.arange(len(DATASETS))
    width = 0.23
    for offset, source in zip([-width, 0, width], SOURCES):
        values = [
            best_metrics.loc[
                (best_metrics["dataset"] == dataset["key"])
                & (best_metrics["source"] == source["key"]),
                "accuracy",
            ].iloc[0]
            for dataset in DATASETS
        ]
        ax.bar(
            x + offset,
            values,
            width=width,
            color=source["color"],
            label=source["short_label"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_labels, rotation=18, ha="right")
    ax.set_ylabel("Transfer accuracy (%)")
    ax.set_title("Frozen encoder transfer")
    ax.set_ylim(0, 85)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.bar(
        plot_summary["dataset_label"],
        plot_summary["gap_closed_percent"],
        color="#4C78A8",
        width=0.62,
    )
    ax.axhline(
        mean_gap_closed,
        color="#E45756",
        linewidth=1.4,
        linestyle="--",
        label=f"mean {mean_gap_closed:.1f}%",
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Gap closed by SSL (%)")
    ax.set_title("Near supervised transfer")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower left")
    for label in ax.get_xticklabels():
        label.set_rotation(18)
        label.set_ha("right")
    for index, row in enumerate(plot_summary.itertuples(index=False)):
        ax.text(
            index,
            row.gap_closed_percent + 2.0,
            f"{row.gap_closed_percent:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_axisbelow(True)

    ax = axes[2]
    distributions = [
        deltas["ssl_minus_random"],
        deltas["sl_minus_ssl"],
    ]
    labels = ["SSL - random", "SL - SSL"]
    box = ax.boxplot(
        distributions,
        vert=False,
        patch_artist=True,
        tick_labels=labels,
        widths=0.55,
        showfliers=False,
        medianprops={"color": "#333333", "linewidth": 1.2},
    )
    for patch, color in zip(box["boxes"], ["#4C78A8", "#F58518"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.38)
        patch.set_edgecolor(color)

    rng = np.random.default_rng(42)
    for y, values, color in [
        (1, deltas["ssl_minus_random"], "#4C78A8"),
        (2, deltas["sl_minus_ssl"], "#F58518"),
    ]:
        jitter = rng.normal(0, 0.045, size=len(values))
        ax.scatter(
            values,
            np.full(len(values), y) + jitter,
            s=5,
            alpha=0.16,
            color=color,
            linewidths=0,
        )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Per-class accuracy delta (points)")
    ax.set_title("Class-level pattern")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)

    for axis in axes:
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "transfer_learning_overview.pdf")
    fig.savefig(FIG_DIR / "transfer_learning_overview.png", dpi=200)
    plt.close(fig)


def main() -> None:
    best_metrics = load_best_probe_metrics()
    summary = build_summary(best_metrics)
    deltas = load_per_class_deltas()
    write_summary_table(summary)
    make_transfer_overview(best_metrics, summary, deltas)

    ssl_beats_random = int((deltas["ssl_minus_random"] > 0).sum())
    ssl_matches_sl = int((deltas["sl_minus_ssl"] <= 0).sum())
    print(
        f"Transfer classes: {len(deltas)}; "
        f"SSL > random: {ssl_beats_random}; "
        f"SSL >= SL: {ssl_matches_sl}"
    )


if __name__ == "__main__":
    main()
