# random_frozen_backbone

## Objective
Measure the linear-probe lower bound from a randomly initialized frozen encoder.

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

## Result Summary Table
| metric | value |
| --- | --- |
| batch_size | 512 |
| linear_probe_batch_size | 512 |
| linear_probe_best_test_accuracy | 40.8500 |
| linear_probe_best_epoch | 99 |
| linear_probe_representation_source | encoder |

## Comparison Table
| experiment | primary_metric | secondary_metric | dataset |
| --- | --- | --- | --- |
| random_frozen_backbone | 40.8500 |  | cifar10 |
| ssl_baseline | 88.6600 | 87.9000 | cifar10 |

## Figures
- Figure 1: [Linear probe loss curves](artifacts/linear_probe_loss_curve.png)
- Figure 2: [Linear probe accuracy curve](artifacts/linear_probe_accuracy_curve.png)
- Figure 3: [Confusion matrix](artifacts/confusion_matrix.png)
- Figure 4: [Per-class accuracy](artifacts/per_class_accuracy.png)
- Figure 5: [Feature projection](artifacts/feature_projection.png)

## Manual Discussion Prompts
- Which figures best explain the performance gap relative to the comparison targets?
- Do the learning curves and final metrics tell a consistent story for this experiment?
- What result here was expected, and what result needs more explanation in the final write-up?
