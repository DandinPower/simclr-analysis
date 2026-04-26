from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

REPRESENTATION_SOURCES = ("encoder", "projector")


def validate_representation_source(source: str) -> str:
    if source not in REPRESENTATION_SOURCES:
        options = ", ".join(REPRESENTATION_SOURCES)
        raise ValueError(f"representation_source must be one of: {options}")
    return source


@dataclass(slots=True)
class AugmentationConfig:
    crop_min_scale: float = 0.2
    horizontal_flip_probability: float = 0.5
    color_jitter_brightness: float = 0.8
    color_jitter_contrast: float = 0.8
    color_jitter_saturation: float = 0.8
    color_jitter_hue: float = 0.2
    color_jitter_probability: float = 0.8
    grayscale_probability: float = 0.2
    gaussian_blur_probability: float = 0.5
    use_color_jitter: bool = True
    use_grayscale: bool = True
    use_gaussian_blur: bool = True


@dataclass(slots=True)
class DataConfig:
    dataset_name: str = "cifar10"
    data_dir: str = "data"
    batch_size: int = 512
    num_workers: int = 4
    image_size: int = 32
    download: bool = True
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


@dataclass(slots=True)
class SSLConfig:
    epochs: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 1e-6
    temperature: float = 0.5
    projector_hidden_dim: int = 512
    projection_dim: int = 128
    knn_k: int = 20
    knn_every: int = 5
    use_projector: bool = True


@dataclass(slots=True)
class LinearProbeConfig:
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    batch_size: int = 512
    representation_source: str = "encoder"

    def __post_init__(self) -> None:
        validate_representation_source(self.representation_source)


@dataclass(slots=True)
class SupervisedConfig:
    epochs: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 1e-6


@dataclass(slots=True)
class TransferConfig:
    dataset_name: str = "stl10"
    data_dir: str = "data"
    batch_size: int = 512
    num_workers: int = 4
    image_size: int = 32
    download: bool = True


@dataclass(slots=True)
class ReportConfig:
    embedding_max_samples: int = 2000
    embedding_seed: int = 42
    augmentation_preview_samples: int = 6


@dataclass(slots=True)
class RuntimeConfig:
    output_dir: str = "outputs/ssl_resnet18"
    device: str = "cuda"
    seed: int = 42


@dataclass(slots=True)
class RecipeConfig:
    data: DataConfig = field(default_factory=DataConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)
    linear_probe: LinearProbeConfig = field(default_factory=LinearProbeConfig)
    supervised: SupervisedConfig = field(default_factory=SupervisedConfig)
    transfer: TransferConfig = field(default_factory=TransferConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n")


@dataclass(slots=True)
class ExperimentSpec:
    name: str
    experiment_type: str
    description: str
    objective: str
    data: DataConfig = field(default_factory=DataConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)
    linear_probe: LinearProbeConfig = field(default_factory=LinearProbeConfig)
    supervised: SupervisedConfig = field(default_factory=SupervisedConfig)
    transfer: TransferConfig = field(default_factory=TransferConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    dependencies: tuple[str, ...] = ()
    comparison_targets: tuple[str, ...] = ()
    pretrained_experiment: str | None = None
    pretrained_checkpoint: str | None = None
    evaluation_representation_source: str = "encoder"
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_representation_source(self.evaluation_representation_source)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n")


SSLResNet18RecipeConfig = RecipeConfig
