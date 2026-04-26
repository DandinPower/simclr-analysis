from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "latest"
FIG_DIR = ROOT / "report_helper" / "figures"
TABLE_DIR = ROOT / "report_helper" / "tables"

RUNS = [
    {
        "experiment": "ssl_temp_0_1",
        "temperature": 0.1,
        "label": r"$\tau=0.1$",
        "table_label": "0.1",
        "color": "#E45756",
    },
    {
        "experiment": "ssl_baseline",
        "temperature": 0.5,
        "label": r"$\tau=0.5$",
        "table_label": "0.5",
        "color": "#4C78A8",
    },
    {
        "experiment": "ssl_temp_5_0",
        "temperature": 5.0,
        "label": r"$\tau=5.0$",
        "table_label": "5.0",
        "color": "#59A14F",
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


def smooth(series: pd.Series, window: int = 15) -> pd.Series:
    return series.rolling(window=window, min_periods=1, center=True).mean()


def first_epoch_reaching(knn: pd.DataFrame, threshold: float) -> float:
    reached = knn.loc[knn["knn_accuracy"] >= threshold, "epoch"]
    if reached.empty:
        return pd.NA
    return int(reached.iloc[0])


def load_summary() -> pd.DataFrame:
    rows = []
    for run in RUNS:
        experiment_dir = OUTPUT_ROOT / run["experiment"]
        summary_table = pd.read_csv(experiment_dir / "artifacts" / "summary_table.csv")
        ssl_metrics = pd.read_csv(experiment_dir / "ssl_metrics.csv")
        knn = pd.read_csv(experiment_dir / "ssl_knn_metrics.csv")

        rows.append(
            {
                **run,
                "final_ssl_loss": float(ssl_metrics["ssl_loss"].iloc[-1]),
                "knn_epoch_15": float(
                    knn.loc[knn["epoch"] == 15, "knn_accuracy"].iloc[0]
                ),
                "best_knn_accuracy": read_metric(summary_table, "ssl_best_knn_accuracy"),
                "best_knn_epoch": int(read_metric(summary_table, "ssl_best_knn_epoch")),
                "first_epoch_knn_80": first_epoch_reaching(knn, 80.0),
                "linear_probe_accuracy": read_metric(
                    summary_table,
                    "linear_probe_best_test_accuracy",
                ),
            }
        )

    summary = pd.DataFrame(rows)
    baseline_probe = summary.loc[
        summary["temperature"] == 0.5,
        "linear_probe_accuracy",
    ].iloc[0]
    summary["probe_delta"] = summary["linear_probe_accuracy"] - baseline_probe
    return summary


def format_epoch(value: object) -> str:
    if pd.isna(value):
        return "--"
    return str(int(value))


def write_summary_table(summary: pd.DataFrame) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    summary[
        [
            "table_label",
            "final_ssl_loss",
            "knn_epoch_15",
            "first_epoch_knn_80",
            "best_knn_accuracy",
            "best_knn_epoch",
            "linear_probe_accuracy",
            "probe_delta",
        ]
    ].rename(columns={"table_label": "temperature"}).to_csv(
        TABLE_DIR / "temperature_summary.csv",
        index=False,
    )

    rows = []
    for _, row in summary.iterrows():
        rows.append(
            f"{row['table_label']} & {row['final_ssl_loss']:.3f} & "
            f"{row['knn_epoch_15']:.2f} & "
            f"{format_epoch(row['first_epoch_knn_80'])} & "
            f"{row['best_knn_accuracy']:.2f} ({int(row['best_knn_epoch'])}) & "
            f"{row['linear_probe_accuracy']:.2f} & {row['probe_delta']:+.2f}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{lrrrlrr}",
            "\\toprule",
            "Temp. & SSL loss & kNN@15 (\\%) & First 80\\% kNN & Best kNN (epoch) & Probe (\\%) & Delta\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    (TABLE_DIR / "temperature_summary.tex").write_text(table, encoding="utf-8")


def make_loss_knn_plot(summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.85),
        gridspec_kw={"width_ratios": [1.05, 0.9, 1.2]},
        constrained_layout=True,
    )

    ax = axes[0]
    for run in RUNS:
        ssl_metrics = pd.read_csv(OUTPUT_ROOT / run["experiment"] / "ssl_metrics.csv")
        ax.plot(
            ssl_metrics["epoch"],
            smooth(ssl_metrics["ssl_loss"]),
            color=run["color"],
            linewidth=1.6,
            label=run["label"],
        )
    ax.set_xlabel("SSL pretraining epoch")
    ax.set_ylabel("Smoothed NT-Xent loss")
    ax.set_title("Loss scale changes with temperature")
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="center right")
    ax.set_axisbelow(True)

    ax = axes[1]
    for run in RUNS:
        knn = pd.read_csv(OUTPUT_ROOT / run["experiment"] / "ssl_knn_metrics.csv")
        ax.plot(
            knn["epoch"],
            knn["knn_accuracy"],
            color=run["color"],
            linewidth=1.6,
            marker="o",
            markersize=2.5,
            label=run["label"],
        )
    ax.set_xlim(0, 55)
    ax.set_ylim(38, 78)
    ax.set_xlabel("SSL epoch")
    ax.set_ylabel("kNN accuracy (%)")
    ax.set_title(r"$\tau=0.1$ starts faster")
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)

    ax = axes[2]
    for run in RUNS:
        knn = pd.read_csv(OUTPUT_ROOT / run["experiment"] / "ssl_knn_metrics.csv")
        probe_accuracy = summary.loc[
            summary["experiment"] == run["experiment"],
            "linear_probe_accuracy",
        ].iloc[0]
        ax.plot(
            knn["epoch"],
            knn["knn_accuracy"],
            color=run["color"],
            linewidth=1.6,
            label=f"{run['label']}, probe {probe_accuracy:.2f}%",
        )
    ax.axhline(80, color="#777777", linewidth=0.8, linestyle="--")
    ax.text(8, 80.8, "80% kNN", color="#555555", fontsize=7)
    ax.set_xlabel("SSL pretraining epoch")
    ax.set_ylabel("kNN monitor accuracy (%)")
    ax.set_title("Default overtakes later")
    ax.set_ylim(35, 90)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)

    for axis in axes:
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "temperature_loss_knn_probe.pdf")
    fig.savefig(FIG_DIR / "temperature_loss_knn_probe.png", dpi=200)
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    write_summary_table(summary)
    make_loss_knn_plot(summary)


if __name__ == "__main__":
    main()
