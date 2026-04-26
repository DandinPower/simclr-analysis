from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "latest"
FIG_DIR = ROOT / "report_helper" / "figures"
TABLE_DIR = ROOT / "report_helper" / "tables"

RUNS = [
    {
        "experiment": "ssl_baseline",
        "label": "Full augmentation",
        "short_label": "Full",
        "changed_transform": "none",
        "color": "#4C78A8",
    },
    {
        "experiment": "ssl_aug_no_blur",
        "label": "No Gaussian blur",
        "short_label": "No blur",
        "changed_transform": "blur off",
        "color": "#72B7B2",
    },
    {
        "experiment": "ssl_aug_weak_color",
        "label": "Weak color jitter",
        "short_label": "Weak color",
        "changed_transform": "color jitter half strength",
        "color": "#59A14F",
    },
    {
        "experiment": "ssl_aug_crop_flip_only",
        "label": "Crop and flip only",
        "short_label": "Crop+flip",
        "changed_transform": "no color, grayscale, or blur",
        "color": "#E45756",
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


def read_metric(summary_table: pd.DataFrame, metric_name: str) -> float:
    value = summary_table.loc[summary_table["metric"] == metric_name, "value"].iloc[0]
    return float(value)


def load_summary() -> pd.DataFrame:
    rows = []
    for run in RUNS:
        experiment_dir = OUTPUT_ROOT / run["experiment"]
        summary_table = pd.read_csv(experiment_dir / "artifacts" / "summary_table.csv")
        ssl_metrics = pd.read_csv(experiment_dir / "ssl_metrics.csv")

        rows.append(
            {
                **run,
                "final_ssl_loss": float(ssl_metrics["ssl_loss"].iloc[-1]),
                "best_knn_accuracy": read_metric(summary_table, "ssl_best_knn_accuracy"),
                "best_knn_epoch": int(read_metric(summary_table, "ssl_best_knn_epoch")),
                "linear_probe_accuracy": read_metric(
                    summary_table,
                    "linear_probe_best_test_accuracy",
                ),
                "linear_probe_epoch": int(
                    read_metric(summary_table, "linear_probe_best_epoch")
                ),
            }
        )

    summary = pd.DataFrame(rows)
    baseline_probe = summary.loc[
        summary["experiment"] == "ssl_baseline",
        "linear_probe_accuracy",
    ].iloc[0]
    summary["probe_delta"] = summary["linear_probe_accuracy"] - baseline_probe
    return summary


def write_summary_table(summary: pd.DataFrame) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary[
        [
            "label",
            "changed_transform",
            "final_ssl_loss",
            "best_knn_accuracy",
            "linear_probe_accuracy",
            "probe_delta",
        ]
    ].to_csv(TABLE_DIR / "augmentation_summary.csv", index=False)

    rows = []
    for _, row in summary.iterrows():
        rows.append(
            f"{row['label']} & {row['changed_transform']} & "
            f"{row['final_ssl_loss']:.3f} & {row['best_knn_accuracy']:.2f} & "
            f"{row['linear_probe_accuracy']:.2f} & {row['probe_delta']:+.2f}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            "Setting & Changed transform & SSL loss & Best kNN (\\%) & Probe (\\%) & Probe delta\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    (TABLE_DIR / "augmentation_summary.tex").write_text(table, encoding="utf-8")


def make_quality_overview(summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    ranked = summary.sort_values("linear_probe_accuracy", ascending=True)
    color_by_experiment = {
        row["experiment"]: row["color"]
        for _, row in summary.iterrows()
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.0),
        gridspec_kw={"width_ratios": [0.9, 1.25]},
        constrained_layout=True,
    )

    ax = axes[0]
    y_positions = range(len(ranked))
    ax.barh(
        list(y_positions),
        ranked["linear_probe_accuracy"],
        color=[color_by_experiment[name] for name in ranked["experiment"]],
        height=0.64,
    )
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(ranked["short_label"])
    ax.set_xlim(60, 91)
    ax.set_xlabel("Linear-probe accuracy (%)")
    ax.set_title("Final representation quality")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    for y, row in zip(y_positions, ranked.itertuples(index=False)):
        ax.text(
            row.linear_probe_accuracy + 0.35,
            y,
            f"{row.linear_probe_accuracy:.2f} ({row.probe_delta:+.2f})",
            va="center",
            ha="left",
            fontsize=7,
        )

    ax = axes[1]
    for run in RUNS:
        knn = pd.read_csv(
            OUTPUT_ROOT / run["experiment"] / "ssl_knn_metrics.csv"
        )
        ax.plot(
            knn["epoch"],
            knn["knn_accuracy"],
            color=run["color"],
            linewidth=1.6,
            label=run["short_label"],
        )
    ax.set_xlabel("SSL pretraining epoch")
    ax.set_ylabel("kNN monitor accuracy (%)")
    ax.set_title("Appearance transforms drive learning")
    ax.set_ylim(35, 91)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)

    for axis in axes:
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "augmentation_quality_overview.pdf")
    fig.savefig(FIG_DIR / "augmentation_quality_overview.png", dpi=200)
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    write_summary_table(summary)
    make_quality_overview(summary)


if __name__ == "__main__":
    main()
