from __future__ import annotations

from pathlib import Path

import torch
from tqdm.auto import tqdm

from simclr_analysis.config import SSLConfig
from simclr_analysis.evaluation import compute_knn_accuracy
from simclr_analysis.losses import NTXentLoss
from simclr_analysis.utils import append_csv_row, save_checkpoint


def train_ssl(
    model,
    train_loader,
    train_eval_loader,
    test_eval_loader,
    config: SSLConfig,
    device: torch.device,
    checkpoints_dir: Path,
    metrics_path: Path | None = None,
    batch_loss_path: Path | None = None,
    knn_metrics_path: Path | None = None,
):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = NTXentLoss(temperature=config.temperature)

    history = []
    best_knn_accuracy = -1.0
    best_knn_epoch = 0
    global_step = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        progress_bar = tqdm(
            train_loader,
            desc=f"SSL epoch {epoch}/{config.epochs}",
            leave=False,
        )

        for batch_index, (views, _) in enumerate(progress_bar, start=1):
            view_a, view_b = views
            view_a = view_a.to(device, non_blocking=device.type == "cuda")
            view_b = view_b.to(device, non_blocking=device.type == "cuda")

            optimizer.zero_grad(set_to_none=True)
            _, projections_a = model(view_a)
            _, projections_b = model(view_b)
            loss = criterion(projections_a, projections_b)
            loss.backward()
            optimizer.step()

            batch_size = int(view_a.size(0))
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            global_step += 1
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

            if batch_loss_path is not None:
                append_csv_row(
                    batch_loss_path,
                    {
                        "epoch": epoch,
                        "batch": batch_index,
                        "global_step": global_step,
                        "loss": float(loss.item()),
                    },
                    fieldnames=["epoch", "batch", "global_step", "loss"],
                )

        average_loss = total_loss / total_examples
        row = {
            "epoch": epoch,
            "ssl_loss": average_loss,
            "knn_accuracy": None,
        }

        should_run_knn = epoch % config.knn_every == 0 or epoch == config.epochs
        if should_run_knn:
            knn_accuracy = compute_knn_accuracy(
                model,
                train_eval_loader,
                test_eval_loader,
                device,
                k=config.knn_k,
                representation_source="encoder",
            )
            row["knn_accuracy"] = knn_accuracy
            if knn_accuracy > best_knn_accuracy:
                best_knn_accuracy = knn_accuracy
                best_knn_epoch = epoch
                save_checkpoint(
                    checkpoints_dir / "ssl_best_knn.pt",
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "encoder_state_dict": model.encoder.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "metrics": row,
                    },
                )
            if knn_metrics_path is not None:
                append_csv_row(
                    knn_metrics_path,
                    {
                        "epoch": epoch,
                        "knn_accuracy": knn_accuracy,
                    },
                    fieldnames=["epoch", "knn_accuracy"],
                )

        save_checkpoint(
            checkpoints_dir / "ssl_last.pt",
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "encoder_state_dict": model.encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": row,
            },
        )
        history.append(row)
        if metrics_path is not None:
            append_csv_row(
                metrics_path,
                row,
                fieldnames=["epoch", "ssl_loss", "knn_accuracy"],
            )

    return history, {"best_knn_accuracy": best_knn_accuracy, "best_knn_epoch": best_knn_epoch}
