# transfer_food101_sl

## Objective
Measure transfer performance on food101 using the frozen supervised encoder.

## Dependency Context
sl_baseline

## Configuration Table
| parameter | value |
| --- | --- |
| dataset | cifar10 |
| batch_size | 512 |
| ssl_epochs | 600 |
| linear_probe_epochs | 500 |
| linear_probe_batch_size | 512 |
| supervised_epochs | 600 |
| temperature | 0.5000 |
| use_projector | True |
| representation_source | encoder |
| transfer_dataset | food101 |
| transfer_batch_size | 512 |

## Result Summary Table
| metric | value |
| --- | --- |
| batch_size | 512 |
| linear_probe_batch_size | 512 |
| linear_probe_best_test_accuracy | 22.5347 |
| linear_probe_best_epoch | 207 |
| linear_probe_representation_source | encoder |

## Comparison Table
| experiment | primary_metric | secondary_metric | dataset |
| --- | --- | --- | --- |
| transfer_food101_sl | 22.5347 |  | food101 |
| transfer_food101_ssl | 21.2119 |  | food101 |
| transfer_food101_random | 8.1188 |  | food101 |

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
