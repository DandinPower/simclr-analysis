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
        "batch_size": 512,
        "label": "512",
        "color": "#4C78A8",
    },
    {
        "experiment": "ssl_batch_256",
        "batch_size": 256,
        "label": "256",
        "color": "#72B7B2",
    },
    {
        "experiment": "ssl_batch_128",
        "batch_size": 128,
        "label": "128",
        "color": "#59A14F",
    },
    {
        "experiment": "ssl_batch_64",
        "batch_size": 64,
        "label": "64",
        "color": "#F58518",
    },
    {
        "experiment": "ssl_batch_32",
        "batch_size": 32,
        "label": "32",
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


def first_epoch_reaching(knn: pd.DataFrame, threshold: float) -> object:
    reached = knn.loc[knn["knn_accuracy"] >= threshold, "epoch"]
    if reached.empty:
        return pd.NA
    return int(reached.iloc[0])


def format_epoch(value: object) -> str:
    if pd.isna(value):
        return "--"
    return str(int(value))


def load_summary() -> pd.DataFrame:
    rows = []
    for run in RUNS:
        experiment_dir = OUTPUT_ROOT / run["experiment"]
        summary_table = pd.read_csv(experiment_dir / "artifacts" / "summary_table.csv")
        ssl_metrics = pd.read_csv(experiment_dir / "ssl_metrics.csv")
        ssl_batch_losses = pd.read_csv(experiment_dir / "ssl_batch_losses.csv")
        knn = pd.read_csv(experiment_dir / "ssl_knn_metrics.csv")

        rows.append(
            {
                **run,
                "negatives_per_anchor": 2 * run["batch_size"] - 2,
                "ssl_updates": len(ssl_batch_losses),
                "ssl_updates_k": len(ssl_batch_losses) / 1000,
                "final_ssl_loss": float(ssl_metrics["ssl_loss"].iloc[-1]),
                "first_epoch_knn_80": first_epoch_reaching(knn, 80.0),
                "best_knn_accuracy": read_metric(
                    summary_table,
                    "ssl_best_knn_accuracy",
                ),
                "best_knn_epoch": int(
                    read_metric(summary_table, "ssl_best_knn_epoch")
                ),
                "linear_probe_accuracy": read_metric(
                    summary_table,
                    "linear_probe_best_test_accuracy",
                ),
            }
        )

    summary = pd.DataFrame(rows)
    baseline_probe = summary.loc[
        summary["batch_size"] == 512,
        "linear_probe_accuracy",
    ].iloc[0]
    summary["probe_delta"] = summary["linear_probe_accuracy"] - baseline_probe
    return summary


def write_summary_table(summary: pd.DataFrame) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    summary[
        [
            "batch_size",
            "negatives_per_anchor",
            "ssl_updates",
            "ssl_updates_k",
            "final_ssl_loss",
            "first_epoch_knn_80",
            "best_knn_accuracy",
            "best_knn_epoch",
            "linear_probe_accuracy",
            "probe_delta",
        ]
    ].to_csv(TABLE_DIR / "batch_size_summary.csv", index=False)

    rows = []
    for _, row in summary.sort_values("batch_size", ascending=False).iterrows():
        rows.append(
            f"{int(row['batch_size'])} & {int(row['negatives_per_anchor'])} & "
            f"{row['ssl_updates_k']:.1f} & {row['final_ssl_loss']:.3f} & "
            f"{format_epoch(row['first_epoch_knn_80'])} & "
            f"{row['best_knn_accuracy']:.2f} ({int(row['best_knn_epoch'])}) & "
            f"{row['linear_probe_accuracy']:.2f} & {row['probe_delta']:+.2f}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{rrrrrlrr}",
            "\\toprule",
            "Batch & Neg./anchor & Updates (k) & SSL loss & First 80\\% kNN & Best kNN (epoch) & Probe (\\%) & Delta\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    (TABLE_DIR / "batch_size_summary.tex").write_text(table, encoding="utf-8")


def make_tradeoff_plot(summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plot_summary = summary.sort_values("batch_size", ascending=True).reset_index(drop=True)
    x_positions = range(len(plot_summary))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.0),
        gridspec_kw={"width_ratios": [0.95, 1.25]},
        constrained_layout=True,
    )

    ax = axes[0]
    ax.plot(
        list(x_positions),
        plot_summary["linear_probe_accuracy"],
        color="#4C78A8",
        marker="o",
        linewidth=1.7,
        label="Linear probe",
    )
    ax.plot(
        list(x_positions),
        plot_summary["best_knn_accuracy"],
        color="#F58518",
        marker="s",
        linewidth=1.7,
        label="Best kNN",
    )
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(plot_summary["batch_size"])
    ax.set_xlabel("SSL batch size")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Middle batch sizes work best")
    ax.set_ylim(86.5, 90.0)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)

    best_probe = plot_summary.loc[plot_summary["linear_probe_accuracy"].idxmax()]
    best_knn = plot_summary.loc[plot_summary["best_knn_accuracy"].idxmax()]
    ax.annotate(
        f"best probe\n{best_probe['linear_probe_accuracy']:.2f}%",
        xy=(
            plot_summary.index[
                plot_summary["batch_size"] == best_probe["batch_size"]
            ][0],
            best_probe["linear_probe_accuracy"],
        ),
        xytext=(1.0, 89.72),
        arrowprops={"arrowstyle": "-|>", "color": "#4C78A8", "linewidth": 0.8},
        ha="center",
        va="bottom",
        color="#2F5F93",
        fontsize=8,
    )
    ax.annotate(
        f"best kNN\n{best_knn['best_knn_accuracy']:.2f}%",
        xy=(
            plot_summary.index[
                plot_summary["batch_size"] == best_knn["batch_size"]
            ][0],
            best_knn["best_knn_accuracy"],
        ),
        xytext=(2.9, 88.93),
        arrowprops={"arrowstyle": "-|>", "color": "#F58518", "linewidth": 0.8},
        ha="center",
        va="bottom",
        color="#9A4F00",
        fontsize=8,
    )

    ax = axes[1]
    for run in RUNS:
        knn = pd.read_csv(OUTPUT_ROOT / run["experiment"] / "ssl_knn_metrics.csv")
        ax.plot(
            knn["epoch"],
            knn["knn_accuracy"],
            color=run["color"],
            linewidth=1.45,
            label=f"B={run['label']}",
        )
    ax.axhline(80, color="#777777", linewidth=0.8, linestyle="--")
    ax.text(8, 80.8, "80% kNN", color="#555555", fontsize=7)
    ax.set_xlabel("SSL pretraining epoch")
    ax.set_ylabel("kNN monitor accuracy (%)")
    ax.set_title("Smaller batches get more updates per epoch")
    ax.set_ylim(45, 90)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    ax.set_axisbelow(True)

    for axis in axes:
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "batch_size_tradeoff.pdf")
    fig.savefig(FIG_DIR / "batch_size_tradeoff.png", dpi=200)
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    write_summary_table(summary)
    make_tradeoff_plot(summary)


if __name__ == "__main__":
    main()
