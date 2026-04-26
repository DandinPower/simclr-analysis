from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "latest"
FIG_DIR = ROOT / "report_helper" / "figures"
TABLE_DIR = ROOT / "report_helper" / "tables"

METHODS = [
    {
        "label": "Random frozen",
        "short_label": "Random",
        "experiment": "random_frozen_backbone",
        "metric": "linear_probe_best_test_accuracy",
        "column": "random_accuracy",
        "color": "#9E9E9E",
        "projection_title": "Random frozen features",
    },
    {
        "label": "SSL encoder",
        "short_label": "SSL",
        "experiment": "ssl_baseline",
        "metric": "linear_probe_best_test_accuracy",
        "column": "ssl_accuracy",
        "color": "#4C78A8",
        "projection_title": "SSL encoder features",
    },
    {
        "label": "SL end-to-end",
        "short_label": "SL",
        "experiment": "sl_baseline",
        "metric": "supervised_best_test_accuracy",
        "column": "sl_accuracy",
        "color": "#F58518",
        "projection_title": "SL features",
    },
]

CLASS_ORDER = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

COLORS = {
    class_name: plt.get_cmap("tab10")(index)
    for index, class_name in enumerate(CLASS_ORDER)
}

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


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_accuracy_summary() -> pd.DataFrame:
    rows = []
    for method in METHODS:
        summary = read_json(OUTPUT_ROOT / method["experiment"] / "summary.json")
        rows.append(
            {
                "method": method["label"],
                "method_short": method["short_label"],
                "accuracy": summary["metrics"][method["metric"]],
                "color": method["color"],
            }
        )
    return pd.DataFrame(rows)


def load_per_class() -> pd.DataFrame:
    per_class = None
    for method in METHODS:
        method_per_class = pd.read_csv(
            OUTPUT_ROOT / method["experiment"] / "artifacts" / "per_class_metrics.csv"
        )[["class_name", "accuracy"]].rename(columns={"accuracy": method["column"]})
        if per_class is None:
            per_class = method_per_class
        else:
            per_class = per_class.merge(method_per_class, on="class_name")
    return per_class


def write_summary_table(accuracy_summary: pd.DataFrame, per_class: pd.DataFrame) -> None:
    sl_accuracy = accuracy_summary.loc[
        accuracy_summary["method"] == "SL end-to-end", "accuracy"
    ].iloc[0]
    rows = []
    for method in METHODS:
        accuracy = accuracy_summary.loc[
            accuracy_summary["method"] == method["label"], "accuracy"
        ].iloc[0]
        column = method["column"]
        rows.append(
            f"{method['label']} & "
            f"{accuracy:.2f} & "
            f"{sl_accuracy - accuracy:.2f} & "
            f"{per_class[column].std(ddof=0):.2f} & "
            f"{(per_class[column].max() - per_class[column].min()):.2f}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{lrrrr}",
            "\\toprule",
            "Method & Accuracy (\\%) & Gap to SL & Class std. & Class range\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "random_frozen_summary.tex").write_text(table, encoding="utf-8")

    table_rows = []
    for method in METHODS:
        accuracy = accuracy_summary.loc[
            accuracy_summary["method"] == method["label"], "accuracy"
        ].iloc[0]
        column = method["column"]
        table_rows.append(
            {
                "method": method["label"],
                "accuracy": accuracy,
                "gap_to_sl": sl_accuracy - accuracy,
                "class_std": per_class[column].std(ddof=0),
                "class_range": per_class[column].max() - per_class[column].min(),
            }
        )
    table_frame = pd.DataFrame(table_rows)
    table_frame.to_csv(TABLE_DIR / "random_frozen_summary.csv", index=False)


def draw_projection(ax: plt.Axes, experiment: str, title: str) -> None:
    projection = pd.read_csv(
        OUTPUT_ROOT / experiment / "artifacts" / "feature_projection.csv"
    )
    for class_name in CLASS_ORDER:
        points = projection.loc[projection["class_name"] == class_name]
        ax.scatter(
            points["x"],
            points["y"],
            s=4,
            alpha=0.20,
            color=COLORS[class_name],
            linewidths=0,
            label=class_name,
        )

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("projection x")
    ax.set_ylabel("projection y")
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(False)


def make_projection_and_accuracy_plot(accuracy_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.2, 2.65),
        gridspec_kw={"width_ratios": [0.85, 1, 1, 1]},
        constrained_layout=True,
    )

    ax = axes[0]
    ax.bar(
        accuracy_summary["method_short"],
        accuracy_summary["accuracy"],
        color=accuracy_summary["color"],
        width=0.64,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Overall accuracy")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    for index, row in accuracy_summary.iterrows():
        ax.text(
            index,
            row["accuracy"] + 2.0,
            f"{row['accuracy']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    for axis, method in zip(axes[1:], METHODS):
        draw_projection(axis, method["experiment"], method["projection_title"])

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=4,
            markerfacecolor=COLORS[class_name],
            markeredgecolor="none",
            label=class_name,
        )
        for class_name in CLASS_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=10,
        frameon=False,
        bbox_to_anchor=(0.55, -0.06),
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIG_DIR / "random_ssl_sl_projection_and_accuracy.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / "random_ssl_sl_projection_and_accuracy.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_class_stability_plot(per_class: pd.DataFrame) -> None:
    ordered = per_class.assign(
        random_rank=lambda frame: frame["random_accuracy"]
    ).sort_values("random_rank")
    y_positions = range(len(ordered))

    fig, ax = plt.subplots(figsize=(7.2, 3.35), constrained_layout=True)
    for y, row in zip(y_positions, ordered.itertuples(index=False)):
        values = [getattr(row, method["column"]) for method in METHODS]
        ax.plot(
            [min(values), max(values)],
            [y, y],
            color="#C7C7C7",
            linewidth=1.1,
            zorder=1,
        )
    for zorder, method in enumerate(METHODS, start=2):
        ax.scatter(
            ordered[method["column"]],
            y_positions,
            color=method["color"],
            s=34,
            label=method["label"],
            zorder=zorder,
        )

    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(ordered["class_name"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Per-class test accuracy (%)")
    ax.set_title("Random features are far from SL")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "random_ssl_sl_class_stability.pdf")
    fig.savefig(FIG_DIR / "random_ssl_sl_class_stability.png", dpi=200)
    plt.close(fig)


def main() -> None:
    accuracy_summary = load_accuracy_summary()
    per_class = load_per_class()
    write_summary_table(accuracy_summary, per_class)
    make_projection_and_accuracy_plot(accuracy_summary)
    make_class_stability_plot(per_class)


if __name__ == "__main__":
    main()
