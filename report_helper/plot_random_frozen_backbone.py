from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "latest"
FIG_DIR = ROOT / "report_helper" / "figures"
TABLE_DIR = ROOT / "report_helper" / "tables"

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
    random_summary = read_json(OUTPUT_ROOT / "random_frozen_backbone" / "summary.json")
    ssl_summary = read_json(OUTPUT_ROOT / "ssl_baseline" / "summary.json")
    return pd.DataFrame(
        [
            {
                "method": "Random frozen",
                "accuracy": random_summary["metrics"]["linear_probe_best_test_accuracy"],
            },
            {
                "method": "SSL encoder",
                "accuracy": ssl_summary["metrics"]["linear_probe_best_test_accuracy"],
            },
        ]
    )


def load_per_class() -> pd.DataFrame:
    random_per_class = pd.read_csv(
        OUTPUT_ROOT / "random_frozen_backbone" / "artifacts" / "per_class_metrics.csv"
    )[["class_name", "accuracy"]].rename(columns={"accuracy": "random_accuracy"})
    ssl_per_class = pd.read_csv(
        OUTPUT_ROOT / "ssl_baseline" / "artifacts" / "per_class_metrics.csv"
    )[["class_name", "accuracy"]].rename(columns={"accuracy": "ssl_accuracy"})
    return random_per_class.merge(ssl_per_class, on="class_name")


def write_summary_table(accuracy_summary: pd.DataFrame, per_class: pd.DataFrame) -> None:
    rows = []
    for method, column in [
        ("Random frozen", "random_accuracy"),
        ("SSL encoder", "ssl_accuracy"),
    ]:
        rows.append(
            f"{method} & "
            f"{accuracy_summary.loc[accuracy_summary['method'] == method, 'accuracy'].iloc[0]:.2f} & "
            f"{per_class[column].std(ddof=0):.2f} & "
            f"{(per_class[column].max() - per_class[column].min()):.2f}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{lrrr}",
            "\\toprule",
            "Method & Accuracy (\\%) & Class std. & Class range\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "random_frozen_summary.tex").write_text(table, encoding="utf-8")

    table_frame = pd.DataFrame(
        [
            {
                "method": method,
                "accuracy": accuracy_summary.loc[
                    accuracy_summary["method"] == method, "accuracy"
                ].iloc[0],
                "class_std": per_class[column].std(ddof=0),
                "class_range": per_class[column].max() - per_class[column].min(),
            }
            for method, column in [
                ("Random frozen", "random_accuracy"),
                ("SSL encoder", "ssl_accuracy"),
            ]
        ]
    )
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
        3,
        figsize=(7.2, 2.8),
        gridspec_kw={"width_ratios": [0.72, 1, 1]},
        constrained_layout=True,
    )

    ax = axes[0]
    ax.bar(
        accuracy_summary["method"],
        accuracy_summary["accuracy"],
        color=["#9E9E9E", "#4C78A8"],
        width=0.62,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Linear-probe accuracy (%)")
    ax.set_title("Accuracy gap")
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
    for label in ax.get_xticklabels():
        label.set_rotation(18)
        label.set_ha("right")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    draw_projection(axes[1], "random_frozen_backbone", "Random frozen features")
    draw_projection(axes[2], "ssl_baseline", "SSL encoder features")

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
    fig.savefig(FIG_DIR / "random_vs_ssl_projection_and_accuracy.pdf", bbox_inches="tight")
    fig.savefig(
        FIG_DIR / "random_vs_ssl_projection_and_accuracy.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_class_stability_plot(per_class: pd.DataFrame) -> None:
    ordered = per_class.assign(
        random_rank=lambda frame: frame["random_accuracy"]
    ).sort_values("random_rank")
    y_positions = range(len(ordered))

    random_std = ordered["random_accuracy"].std(ddof=0)
    ssl_std = ordered["ssl_accuracy"].std(ddof=0)
    random_range = ordered["random_accuracy"].max() - ordered["random_accuracy"].min()
    ssl_range = ordered["ssl_accuracy"].max() - ordered["ssl_accuracy"].min()

    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    for y, row in zip(y_positions, ordered.itertuples(index=False)):
        ax.plot(
            [row.random_accuracy, row.ssl_accuracy],
            [y, y],
            color="#C7C7C7",
            linewidth=1.1,
            zorder=1,
        )
    ax.scatter(
        ordered["random_accuracy"],
        y_positions,
        color="#9E9E9E",
        s=34,
        label="Random frozen",
        zorder=2,
    )
    ax.scatter(
        ordered["ssl_accuracy"],
        y_positions,
        color="#4C78A8",
        s=34,
        label="SSL encoder",
        zorder=3,
    )

    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(ordered["class_name"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Per-class linear-probe accuracy (%)")
    ax.set_title("Random features are less stable across classes")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")

    ax.text(
        2,
        len(ordered) - 0.25,
        f"Random std. {random_std:.2f}, range {random_range:.2f}",
        color="#555555",
        va="top",
    )
    ax.text(
        52,
        len(ordered) - 0.25,
        f"SSL std. {ssl_std:.2f}, range {ssl_range:.2f}",
        color="#2F5F93",
        va="top",
    )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "random_vs_ssl_class_stability.pdf")
    fig.savefig(FIG_DIR / "random_vs_ssl_class_stability.png", dpi=200)
    plt.close(fig)


def main() -> None:
    accuracy_summary = load_accuracy_summary()
    per_class = load_per_class()
    write_summary_table(accuracy_summary, per_class)
    make_projection_and_accuracy_plot(accuracy_summary)
    make_class_stability_plot(per_class)


if __name__ == "__main__":
    main()
