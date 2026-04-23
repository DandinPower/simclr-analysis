from pathlib import Path

import torch

from simclr_analysis.config import DataConfig, LinearProbeConfig, RecipeConfig, RuntimeConfig, TransferConfig
from simclr_analysis.recipes.suite import build_manifest, manifest_order, run_experiment, run_full_suite


def _fake_execute(spec, manifest, device, checkpoints_dir, artifacts_dir):
    del manifest, device, checkpoints_dir, artifacts_dir
    metrics = {"batch_size": spec.data.batch_size}
    if spec.experiment_type == "supervised":
        metrics["supervised_best_test_accuracy"] = 75.0
    else:
        metrics["linear_probe_best_test_accuracy"] = 66.0
        metrics["linear_probe_best_epoch"] = 1
    if spec.experiment_type == "ssl":
        metrics["ssl_best_knn_accuracy"] = 55.0
    if spec.experiment_type == "ssl_eval":
        metrics["projector_knn_accuracy"] = 54.0
    summary = {
        "experiment_name": spec.name,
        "experiment_type": spec.experiment_type,
        "description": spec.description,
        "objective": spec.objective,
        "dataset": spec.transfer.dataset_name if spec.experiment_type == "transfer_probe" else spec.data.dataset_name,
        "dependencies": list(spec.dependencies),
        "comparison_targets": list(spec.comparison_targets),
        "metrics": metrics,
    }
    evaluation_details = {
        "predictions": torch.tensor([0, 1]),
        "targets": torch.tensor([0, 1]),
        "confusion_matrix": torch.tensor([[1, 0], [0, 1]]),
        "per_class_metrics": [
            {"class_index": 0, "class_name": "zero", "correct": 1, "total": 1, "accuracy": 100.0},
            {"class_index": 1, "class_name": "one", "correct": 1, "total": 1, "accuracy": 100.0},
        ],
        "test_features": torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32),
        "test_labels": torch.tensor([0, 1]),
    }
    report_payload = {
        "summary": summary,
        "class_names": ("zero", "one"),
        "evaluation_details": evaluation_details,
    }
    if spec.experiment_type == "supervised":
        report_payload["supervised_history"] = [
            {"epoch": 1, "train_loss": 1.0, "train_accuracy": 50.0, "test_loss": 0.9, "test_accuracy": 75.0}
        ]
    else:
        report_payload["linear_probe_history"] = [
            {
                "epoch": 1,
                "linear_probe_loss": 0.9,
                "linear_probe_test_loss": 0.8,
                "linear_probe_test_accuracy": 66.0,
            }
        ]
    if spec.experiment_type == "ssl":
        report_payload["ssl_history"] = [{"epoch": 1, "ssl_loss": 1.2, "knn_accuracy": 55.0}]
    return summary, report_payload


def _build_base_config(tmp_path: Path) -> RecipeConfig:
    return RecipeConfig(
        data=DataConfig(data_dir=str(tmp_path / "data"), batch_size=64, num_workers=0, download=False),
        linear_probe=LinearProbeConfig(epochs=1),
        transfer=TransferConfig(data_dir=str(tmp_path / "data"), batch_size=64, num_workers=0, download=False),
        runtime=RuntimeConfig(output_dir=str(tmp_path / "outputs"), device="cpu", seed=123),
    )


def test_manifest_dependency_ordering(tmp_path: Path):
    manifest = build_manifest(_build_base_config(tmp_path), output_root=tmp_path / "outputs", batch_size_grid=[64, 32])
    ordered = manifest_order(manifest)
    assert ordered.index("ssl_baseline") < ordered.index("ssl_projector_rep_eval")
    assert manifest["ssl_projector_rep_eval"].dependencies == ("ssl_baseline",)
    assert manifest["transfer_stl10_ssl"].dependencies == ("ssl_baseline",)
    assert "ssl_batch_32" in manifest


def test_run_experiment_skip_resume_and_output_layout(monkeypatch, tmp_path: Path):
    manifest = build_manifest(_build_base_config(tmp_path), output_root=tmp_path / "outputs", batch_size_grid=[64, 32])
    calls = {"count": 0}

    def fake_execute(*args, **kwargs):
        calls["count"] += 1
        return _fake_execute(*args, **kwargs)

    monkeypatch.setattr("simclr_analysis.recipes.suite._execute_experiment", fake_execute)
    summary = run_experiment("ssl_baseline", manifest, force_rerun=False)
    experiment_dir = tmp_path / "outputs" / "ssl_baseline"
    assert summary["experiment_name"] == "ssl_baseline"
    assert (experiment_dir / "config.json").exists()
    assert (experiment_dir / "run_metadata.json").exists()
    assert (experiment_dir / "logs" / "run.log").exists()
    assert (experiment_dir / "artifacts" / "summary_table.csv").exists()
    assert (experiment_dir / "report.md").exists()

    run_experiment("ssl_baseline", manifest, force_rerun=False)
    assert calls["count"] == 1


def test_run_full_suite_writes_suite_index(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("simclr_analysis.recipes.suite._execute_experiment", _fake_execute)
    run_full_suite(
        _build_base_config(tmp_path),
        output_root=tmp_path / "outputs",
        batch_size_grid=[64, 32],
        force_rerun=False,
    )
    index_path = tmp_path / "outputs" / "index.md"
    content = index_path.read_text()
    assert "# Full Analysis Suite" in content
    assert "[ssl_baseline](ssl_baseline/report.md)" in content
    assert (tmp_path / "outputs" / "artifacts" / "transfer_comparison.png").exists()


def test_experiment_report_contains_markdown_tables_and_relative_artifacts(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("simclr_analysis.recipes.suite._execute_experiment", _fake_execute)
    manifest = build_manifest(_build_base_config(tmp_path), output_root=tmp_path / "outputs", batch_size_grid=[64])
    run_experiment("ssl_baseline", manifest, force_rerun=False)
    report = (tmp_path / "outputs" / "ssl_baseline" / "report.md").read_text()
    assert "## Configuration Table" in report
    assert "| parameter | value |" in report
    assert "(artifacts/" in report
