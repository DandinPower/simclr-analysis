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
        "label": "Default SimCLR",
        "short_label": "Default",
        "contrastive_output": "projector",
        "eval_feature": "encoder",
        "feature_dim": 512,
        "knn_metric": "ssl_best_knn_accuracy",
        "color": "#4C78A8",
    },
    {
        "experiment": "ssl_no_projector",
        "label": "No projector",
        "short_label": "No projector",
        "contrastive_output": "encoder",
        "eval_feature": "encoder",
        "feature_dim": 512,
        "knn_metric": "ssl_best_knn_accuracy",
        "color": "#E45756",
    },
    {
        "experiment": "ssl_projector_rep_eval",
        "label": "Projector representation",
        "short_label": "Projector rep.",
        "contrastive_output": "projector",
        "eval_feature": "projector",
        "feature_dim": 128,
        "knn_metric": "projector_knn_accuracy",
        "color": "#59A14F",
    },
]

ANIMAL_CLASSES = {"bird", "cat", "deer", "dog", "frog", "horse"}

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
        rows.append(
            {
                **run,
                "knn_accuracy": read_metric(summary_table, run["knn_metric"]),
                "linear_probe_accuracy": read_metric(
                    summary_table,
                    "linear_probe_best_test_accuracy",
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


def load_per_class_drops() -> pd.DataFrame:
    base = pd.read_csv(
        OUTPUT_ROOT / "ssl_baseline" / "artifacts" / "per_class_metrics.csv"
    )[["class_name", "accuracy"]].rename(columns={"accuracy": "baseline"})
    no_projector = pd.read_csv(
        OUTPUT_ROOT / "ssl_no_projector" / "artifacts" / "per_class_metrics.csv"
    )[["class_name", "accuracy"]].rename(columns={"accuracy": "no_projector"})
    projector_rep = pd.read_csv(
        OUTPUT_ROOT
        / "ssl_projector_rep_eval"
        / "artifacts"
        / "per_class_metrics.csv"
    )[["class_name", "accuracy"]].rename(columns={"accuracy": "projector_rep"})

    drops = base.merge(no_projector, on="class_name").merge(
        projector_rep,
        on="class_name",
    )
    drops["drop_no_projector"] = drops["baseline"] - drops["no_projector"]
    drops["drop_projector_rep"] = drops["baseline"] - drops["projector_rep"]
    drops["is_animal"] = drops["class_name"].isin(ANIMAL_CLASSES)
    drops["max_drop"] = drops[["drop_no_projector", "drop_projector_rep"]].max(axis=1)
    return drops.sort_values("max_drop", ascending=True).reset_index(drop=True)


def write_summary_table(summary: pd.DataFrame) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    summary[
        [
            "label",
            "contrastive_output",
            "eval_feature",
            "feature_dim",
            "knn_accuracy",
            "linear_probe_accuracy",
            "probe_delta",
        ]
    ].to_csv(TABLE_DIR / "projector_ablation_summary.csv", index=False)

    rows = []
    for _, row in summary.iterrows():
        rows.append(
            f"{row['label']} & {row['contrastive_output']} & "
            f"{row['eval_feature']} & {int(row['feature_dim'])} & "
            f"{row['knn_accuracy']:.2f} & {row['linear_probe_accuracy']:.2f} & "
            f"{row['probe_delta']:+.2f}\\\\"
        )

    table = "\n".join(
        [
            "\\begin{tabular}{llllrrr}",
            "\\toprule",
            "Setting & NT-Xent output & Eval feature & Dim. & kNN (\\%) & Probe (\\%) & Delta\\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    (TABLE_DIR / "projector_ablation_summary.tex").write_text(
        table,
        encoding="utf-8",
    )


def make_diagnostic_plot(summary: pd.DataFrame, drops: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 3.15),
        gridspec_kw={"width_ratios": [1.15, 0.9, 1.35]},
        constrained_layout=True,
    )

    ax = axes[0]
    for run in RUNS[:2]:
        knn = pd.read_csv(OUTPUT_ROOT / run["experiment"] / "ssl_knn_metrics.csv")
        ax.plot(
            knn["epoch"],
            knn["knn_accuracy"],
            color=run["color"],
            linewidth=1.55,
            label=run["short_label"],
        )
    ax.axhline(80, color="#777777", linewidth=0.8, linestyle="--")
    ax.text(10, 80.8, "80% kNN", color="#555555", fontsize=7)
    ax.set_xlabel("SSL pretraining epoch")
    ax.set_ylabel("kNN monitor accuracy (%)")
    ax.set_title("Projector improves encoder training")
    ax.set_ylim(40, 90)
    ax.grid(color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)

    ax = axes[1]
    x_positions = list(range(len(summary)))
    width = 0.34
    ax.bar(
        [x - width / 2 for x in x_positions],
        summary["knn_accuracy"],
        width=width,
        color="#F58518",
        label="kNN",
    )
    ax.bar(
        [x + width / 2 for x in x_positions],
        summary["linear_probe_accuracy"],
        width=width,
        color="#4C78A8",
        label="Probe",
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(summary["short_label"], rotation=25, ha="right")
    ax.set_ylim(82, 90)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Default encoder is best")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="upper right")
    ax.set_axisbelow(True)
    for x, row in zip(x_positions, summary.itertuples(index=False)):
        ax.text(
            x + width / 2,
            row.linear_probe_accuracy + 0.12,
            f"{row.linear_probe_accuracy:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#2F5F93",
        )

    ax = axes[2]
    y_positions = list(range(len(drops)))
    for y, is_animal in zip(y_positions, drops["is_animal"]):
        if is_animal:
            ax.axhspan(y - 0.45, y + 0.45, color="#F6E8D8", alpha=0.75, zorder=0)
    ax.barh(
        [y - 0.18 for y in y_positions],
        drops["drop_no_projector"],
        height=0.32,
        color="#E45756",
        alpha=0.92,
        label="No projector",
    )
    ax.barh(
        [y + 0.18 for y in y_positions],
        drops["drop_projector_rep"],
        height=0.32,
        color="#66A61E",
        alpha=0.78,
        label="Projector rep.",
    )
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(drops["class_name"])
    ax.set_xlabel("Accuracy drop from default (points)")
    ax.set_title("Animal classes lose more")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)

    animal_drop = drops.loc[drops["is_animal"], "drop_no_projector"].mean()
    other_drop = drops.loc[~drops["is_animal"], "drop_no_projector"].mean()
    ax.text(
        0.98,
        0.97,
        f"animal avg {animal_drop:.1f}\nother avg {other_drop:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color="#333333",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
    )

    for axis in axes:
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.savefig(FIG_DIR / "projector_ablation_diagnostics.pdf")
    fig.savefig(FIG_DIR / "projector_ablation_diagnostics.png", dpi=200)
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    drops = load_per_class_drops()
    write_summary_table(summary)
    make_diagnostic_plot(summary, drops)


if __name__ == "__main__":
    main()
