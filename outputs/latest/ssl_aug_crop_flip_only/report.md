# ssl_aug_crop_flip_only

## Objective
Measure how removing color and blur augmentations affects SSL learning curves and final probe accuracy.

## Dependency Context
None

## Configuration Table
| parameter | value |
| --- | --- |
| dataset | cifar10 |
| batch_size | 512 |
| ssl_epochs | 600 |
| linear_probe_epochs | 100 |
| linear_probe_batch_size | 512 |
| supervised_epochs | 200 |
| temperature | 0.5000 |
| use_projector | True |
| representation_source | encoder |
| transfer_dataset | stl10 |
| transfer_batch_size | 512 |
| crop_min_scale | 0.2000 |
| use_color_jitter | False |
| use_grayscale | False |
| use_gaussian_blur | False |
| color_jitter_brightness | 0.8000 |
| color_jitter_contrast | 0.8000 |
| color_jitter_saturation | 0.8000 |
| color_jitter_hue | 0.2000 |

## Result Summary Table
| metric | value |
| --- | --- |
| batch_size | 512 |
| linear_probe_batch_size | 512 |
| temperature | 0.5000 |
| use_projector | True |
| ssl_best_knn_accuracy | 61.2300 |
| ssl_best_knn_epoch | 600 |
| linear_probe_best_test_accuracy | 66.6600 |
| linear_probe_best_epoch | 40 |
| linear_probe_representation_source | encoder |

## Comparison Table
| experiment | primary_metric | secondary_metric | dataset |
| --- | --- | --- | --- |
| ssl_aug_crop_flip_only | 66.6600 | 61.2300 | cifar10 |
| ssl_baseline | 88.6600 | 87.9000 | cifar10 |

## Figures
- Figure 1: [SSL loss curve](artifacts/ssl_loss_curve.png)
- Figure 2: [kNN monitor curve](artifacts/ssl_knn_curve.png)
- Figure 3: [Linear probe loss curves](artifacts/linear_probe_loss_curve.png)
- Figure 4: [Linear probe accuracy curve](artifacts/linear_probe_accuracy_curve.png)
- Figure 5: [Confusion matrix](artifacts/confusion_matrix.png)
- Figure 6: [Per-class accuracy](artifacts/per_class_accuracy.png)
- Figure 7: [Feature projection](artifacts/feature_projection.png)
- Figure 8: [Augmentation preview](artifacts/augmentation_preview.png)

## Manual Discussion Prompts
- Which figures best explain the performance gap relative to the comparison targets?
- Do the learning curves and final metrics tell a consistent story for this experiment?
- What result here was expected, and what result needs more explanation in the final write-up?
