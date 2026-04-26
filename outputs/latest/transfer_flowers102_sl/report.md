# transfer_flowers102_sl

## Objective
Measure transfer performance on flowers102 using the frozen supervised encoder.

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
| transfer_dataset | flowers102 |
| transfer_batch_size | 512 |

## Result Summary Table
| metric | value |
| --- | --- |
| batch_size | 512 |
| linear_probe_batch_size | 512 |
| linear_probe_best_test_accuracy | 38.6079 |
| linear_probe_best_epoch | 460 |
| linear_probe_representation_source | encoder |

## Comparison Table
| experiment | primary_metric | secondary_metric | dataset |
| --- | --- | --- | --- |
| transfer_flowers102_sl | 38.6079 |  | flowers102 |
| transfer_flowers102_ssl | 35.5505 |  | flowers102 |
| transfer_flowers102_random | 19.2877 |  | flowers102 |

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
