from simclr_analysis.evaluation.classification import (
    compute_confusion_matrix,
    compute_per_class_metrics,
    evaluate_classifier,
)
from simclr_analysis.evaluation.features import (
    RepresentationExtractor,
    extract_features,
    infer_representation_dim,
    project_features_to_2d,
    sample_feature_indices,
)
from simclr_analysis.evaluation.knn import compute_knn_accuracy
from simclr_analysis.evaluation.linear_probe import train_linear_probe

__all__ = [
    "RepresentationExtractor",
    "compute_confusion_matrix",
    "compute_knn_accuracy",
    "compute_per_class_metrics",
    "evaluate_classifier",
    "extract_features",
    "infer_representation_dim",
    "project_features_to_2d",
    "sample_feature_indices",
    "train_linear_probe",
]
