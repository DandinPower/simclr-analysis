# transfer_stl10_sl

## Objective
Measure transfer performance on stl10 using the frozen supervised encoder.

## Dependency Context
sl_baseline

## Configuration Table
| parameter | value |
| --- | --- |
| dataset | cifar10 |
| batch_size | 512 |
| ssl_epochs | 600 |
| linear_probe_epochs | 100 |
| linear_probe_batch_size | 512 |
| supervised_epochs | 600 |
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
| linear_probe_best_test_accuracy | 79.0625 |
| linear_probe_best_epoch | 93 |
| linear_probe_representation_source | encoder |

## Comparison Table
| experiment | primary_metric | secondary_metric | dataset |
| --- | --- | --- | --- |
| transfer_stl10_sl | 79.0625 |  | stl10 |
| transfer_stl10_ssl | 75.5875 |  | stl10 |
| transfer_stl10_random | 35.7125 |  | stl10 |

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
