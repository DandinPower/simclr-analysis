from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "latest"
FIG_DIR = ROOT / "report_helper" / "figures"
TABLE_DIR = ROOT / "report_helper" / "tables"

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


def smooth(series: pd.Series, window: int = 9) -> pd.Series:
    return series.rolling(window=window, min_periods=1, center=True).mean()


def write_summary_table(summary: pd.DataFrame) -> None:
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            f"{row['method']} & {row['training_signal']} & "
            f"{int(row['best_epoch'])} & {row['test_accuracy']:.2f}\\\\"
        )

    gap = (
        summary.loc[summary["method"] == "Supervised ResNet-18", "test_accuracy"].iloc[0]
        - summary.loc[summary["method"] == "SimCLR encoder + linear probe", "test_accuracy"].iloc[0]
    )
    relative = (
        summary.loc[summary["method"] == "SimCLR encoder + linear probe", "test_accuracy"].iloc[0]
        / summary.loc[summary["method"] == "Supervised ResNet-18", "test_accuracy"].iloc[0]
        * 100
    )

    table = "\n".join(
        [
            "\\begin{tabular}{llrr}",
            "\\toprule",
            "Method & Evaluation & Best epoch & Accuracy (\\%)\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "",
            f"\\vspace{{2pt}}\\par{{\\small Accuracy gap: {gap:.2f} percentage points. "
            f"The SSL linear probe reaches {relative:.1f}\\% of the supervised accuracy.}}",
        ]
    )
    (TABLE_DIR / "ssl_sl_summary.tex").write_text(table, encoding="utf-8")


def make_accuracy_and_class_gap_plot(summary: pd.DataFrame) -> None:
    ssl_predictions = pd.read_csv(
        OUTPUT_ROOT / "ssl_baseline" / "artifacts" / "predictions.csv"
    )
    sl_predictions = pd.read_csv(
        OUTPUT_ROOT / "sl_baseline" / "artifacts" / "predictions.csv"
    )

    def per_class_accuracy(predictions: pd.DataFrame, column: str) -> pd.DataFrame:
        scored = predictions.assign(correct=predictions["target"] == predictions["prediction"])
        return (
            scored.groupby("target_name", as_index=False)["correct"]
            .mean()
            .rename(columns={"target_name": "class_name", "correct": column})
            .assign(**{column: lambda frame: frame[column] * 100})
        )

    per_class = per_class_accuracy(ssl_predictions, "ssl_accuracy")
    per_class = per_class.merge(
        per_class_accuracy(sl_predictions, "sl_accuracy"),
        on="class_name",
    )
    per_class["sl_minus_ssl"] = per_class["sl_accuracy"] - per_class["ssl_accuracy"]
    per_class = per_class.sort_values("sl_minus_ssl", ascending=True)

    colors = ["#4C78A8", "#F58518"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.9),
        gridspec_kw={"width_ratios": [0.9, 1.35]},
        constrained_layout=True,
    )

    ax = axes[0]
    ax.bar(
        summary["method_short"],
        summary["test_accuracy"],
        color=colors,
        width=0.58,
    )
    ax.set_ylim(84, 94)
    ax.set_ylabel("CIFAR-10 test accuracy (%)")
    ax.set_title("Best downstream accuracy", fontsize=10)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    for index, row in summary.iterrows():
        ax.text(
            index,
            row["test_accuracy"] + 0.25,
            f"{row['test_accuracy']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax = axes[1]
    bar_colors = ["#54A24B" if value <= 0 else "#E45756" for value in per_class["sl_minus_ssl"]]
    ax.barh(per_class["class_name"], per_class["sl_minus_ssl"], color=bar_colors, height=0.72)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("SL accuracy minus SSL accuracy (points)")
    ax.set_title("Where supervision helps most", fontsize=10)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        axes[0].spines[spine].set_visible(False)
        axes[1].spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "ssl_sl_accuracy_and_class_gap.pdf")
    fig.savefig(FIG_DIR / "ssl_sl_accuracy_and_class_gap.png", dpi=200)
    plt.close(fig)


def make_ssl_training_signal_plot() -> None:
    ssl_metrics = pd.read_csv(OUTPUT_ROOT / "ssl_baseline" / "ssl_metrics.csv")
    knn = pd.read_csv(OUTPUT_ROOT / "ssl_baseline" / "ssl_knn_metrics.csv")
    probe = pd.read_csv(OUTPUT_ROOT / "ssl_baseline" / "linear_probe_metrics.csv")
    supervised = pd.read_csv(OUTPUT_ROOT / "sl_baseline" / "supervised_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)

    ax = axes[0]
    ax.plot(ssl_metrics["epoch"], smooth(ssl_metrics["ssl_loss"], 15), color="#4C78A8", linewidth=1.8)
    ax.set_xlabel("SSL pretraining epoch")
    ax.set_ylabel("Smoothed NT-Xent loss")
    ax.set_title("Contrastive loss keeps falling", fontsize=10)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.plot(knn["epoch"], knn["knn_accuracy"], color="#4C78A8", linewidth=1.8, label="SSL kNN monitor")
    ax.plot(probe["epoch"], probe["linear_probe_test_accuracy"], color="#72B7B2", linewidth=1.5, label="SSL linear probe")
    ax.plot(supervised["epoch"], supervised["test_accuracy"], color="#F58518", linewidth=1.8, label="SL test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy signals are not the same task", fontsize=10)
    ax.set_ylim(45, 95)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_axisbelow(True)

    for axis in axes:
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "ssl_sl_training_signals.pdf")
    fig.savefig(FIG_DIR / "ssl_sl_training_signals.png", dpi=200)
    plt.close(fig)


def make_encoder_probe_gain_plot(summary: pd.DataFrame) -> None:
    ssl_summary = read_json(OUTPUT_ROOT / "ssl_baseline" / "summary.json")
    sl_summary = read_json(OUTPUT_ROOT / "sl_baseline" / "summary.json")

    knn_accuracy = ssl_summary["metrics"]["ssl_best_knn_accuracy"]
    probe_accuracy = ssl_summary["metrics"]["linear_probe_best_test_accuracy"]
    sl_accuracy = sl_summary["metrics"]["supervised_best_test_accuracy"]
    probe_gain = probe_accuracy - knn_accuracy
    sl_gap = sl_accuracy - probe_accuracy

    fig, ax = plt.subplots(figsize=(6.7, 2.55))
    y = 0
    ax.hlines(y, knn_accuracy, probe_accuracy, color="#333333", linewidth=1.2)
    ax.scatter([knn_accuracy], [y], s=130, color="#4C78A8", zorder=3)
    ax.scatter([probe_accuracy], [y], s=130, color="#72B7B2", zorder=3)
    ax.plot([sl_accuracy, sl_accuracy], [-0.28, 0.28], color="#F58518", linewidth=2.8)

    ax.text(
        knn_accuracy - 0.06,
        y - 0.22,
        f"kNN monitor\n{knn_accuracy:.2f}%",
        ha="right",
        va="top",
        color="#2F5F93",
    )
    ax.text(
        probe_accuracy + 0.06,
        y - 0.22,
        f"linear probe\n{probe_accuracy:.2f}%",
        ha="left",
        va="top",
        color="#3F817C",
    )
    ax.annotate(
        f"+{probe_gain:.2f} points from probing",
        xy=((knn_accuracy + probe_accuracy) / 2, y + 0.23),
        xytext=((knn_accuracy + probe_accuracy) / 2, y + 0.48),
        arrowprops={"arrowstyle": "-|>", "color": "#333333", "linewidth": 0.8},
        ha="center",
        va="bottom",
        fontsize=8,
    )
    ax.annotate(
        f"SL end-to-end {sl_accuracy:.2f}%\n({sl_gap:.2f} points above SSL probe)",
        xy=(sl_accuracy, y + 0.30),
        xytext=(sl_accuracy - 0.8, y + 0.70),
        arrowprops={"arrowstyle": "-|>", "color": "#F58518", "linewidth": 0.8},
        ha="center",
        va="bottom",
        fontsize=8,
        color="#9A4F00",
    )

    ax.set_xlim(86.8, 93.6)
    ax.set_ylim(-0.55, 0.95)
    ax.set_yticks([])
    ax.set_xlabel("CIFAR-10 accuracy (%)")
    ax.set_title("Linear probing adds little after encoder pretraining", fontsize=10)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    fig.savefig(FIG_DIR / "ssl_encoder_probe_gain.pdf")
    fig.savefig(FIG_DIR / "ssl_encoder_probe_gain.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    ssl_summary = read_json(OUTPUT_ROOT / "ssl_baseline" / "summary.json")
    sl_summary = read_json(OUTPUT_ROOT / "sl_baseline" / "summary.json")

    summary = pd.DataFrame(
        [
            {
                "method": "SimCLR encoder + linear probe",
                "method_short": "SSL probe",
                "training_signal": "frozen encoder, linear probe",
                "best_epoch": ssl_summary["metrics"]["linear_probe_best_epoch"],
                "test_accuracy": ssl_summary["metrics"]["linear_probe_best_test_accuracy"],
            },
            {
                "method": "Supervised ResNet-18",
                "method_short": "SL",
                "training_signal": "end-to-end labels",
                "best_epoch": sl_summary["metrics"]["supervised_best_epoch"],
                "test_accuracy": sl_summary["metrics"]["supervised_best_test_accuracy"],
            },
        ]
    )

    summary.to_csv(TABLE_DIR / "ssl_sl_summary.csv", index=False)
    write_summary_table(summary)
    make_accuracy_and_class_gap_plot(summary)
    make_ssl_training_signal_plot()
    make_encoder_probe_gain_plot(summary)


if __name__ == "__main__":
    main()
