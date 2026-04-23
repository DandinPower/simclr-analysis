from pathlib import Path

import numpy as np
from PIL import Image
import torch

from simclr_analysis.config import DataConfig, LinearProbeConfig, SSLConfig, SupervisedConfig, TransferConfig
from simclr_analysis.data.cifar10 import build_ssl_transform
from simclr_analysis.data.stl10 import build_stl10_dataloaders, build_stl10_transform
from simclr_analysis.evaluation import compute_knn_accuracy, train_linear_probe
from simclr_analysis.losses import NTXentLoss
from simclr_analysis.models import CIFARResNet18Encoder, SimCLRModel, SupervisedClassifier
from simclr_analysis.trainers.supervised import train_supervised
from simclr_analysis.utils import append_csv_row


def test_cifar_resnet18_encoder_output_shape():
    encoder = CIFARResNet18Encoder()
    images = torch.randn(4, 3, 32, 32)
    features = encoder(images)
    assert features.shape == (4, 512)


def test_nt_xent_loss_returns_finite_scalar():
    loss_fn = NTXentLoss(temperature=0.5)
    projections_a = torch.randn(8, 128)
    projections_b = torch.randn(8, 128)
    loss = loss_fn(projections_a, projections_b)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_knn_monitor_handles_simple_separable_features():
    class IdentityEncoder(torch.nn.Module):
        def forward(self, inputs):
            return inputs

    train_features = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )
    train_labels = torch.tensor([0, 0, 1, 1])
    test_features = torch.tensor([[0.95, 0.05], [0.05, 0.95]])
    test_labels = torch.tensor([0, 1])

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_features, train_labels),
        batch_size=2,
        shuffle=False,
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(test_features, test_labels),
        batch_size=2,
        shuffle=False,
    )

    accuracy = compute_knn_accuracy(
        IdentityEncoder(),
        train_loader,
        test_loader,
        device=torch.device("cpu"),
        k=1,
    )
    assert accuracy == 100.0


def test_simclr_model_shapes_and_no_projector():
    model = SimCLRModel(CIFARResNet18Encoder(), hidden_dim=512, projection_dim=128)
    representations, projections = model(torch.randn(2, 3, 32, 32))
    assert representations.shape == (2, 512)
    assert projections.shape == (2, 128)

    no_projector = SimCLRModel(
        CIFARResNet18Encoder(),
        hidden_dim=512,
        projection_dim=128,
        use_projector=False,
    )
    representations_no_head, projections_no_head = no_projector(torch.randn(2, 3, 32, 32))
    assert representations_no_head.shape == (2, 512)
    assert projections_no_head.shape == (2, 512)


def test_stl10_transform_resizes_and_normalizes():
    image = Image.fromarray(np.full((96, 96, 3), 128, dtype=np.uint8))
    transformed = build_stl10_transform(32)(image)
    assert transformed.shape == (3, 32, 32)
    assert torch.isfinite(transformed).all()


def test_ssl_transform_returns_tensor():
    image = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
    transformed = build_ssl_transform(32, DataConfig().augmentation)(image)
    assert transformed.shape == (3, 32, 32)
    assert torch.isfinite(transformed).all()


def test_build_stl10_dataloaders_uses_resize(monkeypatch, tmp_path: Path):
    class FakeSTL10(torch.utils.data.Dataset):
        def __init__(self, root, split, transform, download):
            del root, split, download
            self.transform = transform
            self.items = [Image.fromarray(np.full((96, 96, 3), 128, dtype=np.uint8)) for _ in range(4)]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            image = self.items[index]
            return self.transform(image), index % 2

    monkeypatch.setattr("simclr_analysis.data.stl10.datasets.STL10", FakeSTL10)
    loaders = build_stl10_dataloaders(
        TransferConfig(data_dir=str(tmp_path), batch_size=2, num_workers=0),
        device_type="cpu",
    )
    images, labels = next(iter(loaders.train))
    assert images.shape == (2, 3, 32, 32)
    assert labels.shape == (2,)


def test_linear_probe_supports_projector_representations(tmp_path: Path):
    model = SimCLRModel(CIFARResNet18Encoder(), hidden_dim=64, projection_dim=16)
    train_images = torch.randn(8, 3, 32, 32)
    train_labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    test_images = torch.randn(4, 3, 32, 32)
    test_labels = torch.tensor([0, 1, 0, 1])
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_images, train_labels),
        batch_size=4,
        shuffle=False,
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(test_images, test_labels),
        batch_size=4,
        shuffle=False,
    )
    history, summary, evaluation = train_linear_probe(
        model,
        train_loader,
        test_loader,
        LinearProbeConfig(epochs=1, representation_source="projector"),
        batch_size=4,
        device=torch.device("cpu"),
        checkpoints_dir=tmp_path,
        class_names=("a", "b"),
    )
    assert len(history) == 1
    assert summary["representation_source"] == "projector"
    assert evaluation["test_features"].shape[1] == 16


def test_supervised_trainer_returns_expected_summary(tmp_path: Path):
    model = SupervisedClassifier(CIFARResNet18Encoder(), num_classes=2)
    train_images = torch.randn(8, 3, 32, 32)
    train_labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    test_images = torch.randn(4, 3, 32, 32)
    test_labels = torch.tensor([0, 1, 0, 1])
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_images, train_labels),
        batch_size=4,
        shuffle=False,
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(test_images, test_labels),
        batch_size=4,
        shuffle=False,
    )
    history, summary, evaluation = train_supervised(
        model,
        train_loader,
        test_loader,
        SupervisedConfig(epochs=1),
        device=torch.device("cpu"),
        checkpoints_dir=tmp_path,
        class_names=("zero", "one"),
    )
    assert len(history) == 1
    assert "best_test_accuracy" in summary
    assert evaluation["confusion_matrix"].shape == (2, 2)


def test_append_csv_row_writes_header_once(tmp_path: Path):
    destination = tmp_path / "metrics.csv"

    append_csv_row(
        destination,
        {"epoch": 1, "ssl_loss": 1.23, "knn_accuracy": None},
        fieldnames=["epoch", "ssl_loss", "knn_accuracy"],
    )
    append_csv_row(
        destination,
        {"epoch": 2, "ssl_loss": 0.87, "knn_accuracy": 45.6},
        fieldnames=["epoch", "ssl_loss", "knn_accuracy"],
    )

    assert destination.read_text() == (
        "epoch,ssl_loss,knn_accuracy\n"
        "1,1.23,\n"
        "2,0.87,45.6\n"
    )
