# Reading the evaluation results

The app shows a prediction for the current image and a separate panel of fixed historical scores. Changing a threshold or loading different weights leaves the saved scores unchanged.

## Which images did each model see?

| Model | Split | Images | Accuracy |
| --- | --- | ---: | ---: |
| MViTv2-Tiny, phase 2 | [Test](results/test_classification_report_phase2.csv) | 10,905 | 93.96% |
| MViTv2-Tiny, phase 2 | [Validation](results/val_classification_report_phase2.csv) | 39,428 | 98.50% |
| VGG-16, final run | [Validation](results/eval_final_report.txt) | 39,428 | 96.11% |
| EfficientNet-B3 | [Validation](results/classification_report.txt) | 39,428 | 91.33% |

Validation guided model selection. Only MViTv2 has a corresponding two-class test report here. Its accuracy fell by 4.54 percentage points between validation and test. Comparing one model's test score to another's validation score would give a misleading ranking.

**VGG-16 also failed a separate evaluation.** The [unseen-data report](results/eval_unseen_report.txt) records 2,997 examples labelled fake, no examples labelled real and 0% accuracy. Every fake was missed. ROC AUC is undefined with only one class. The report alone cannot identify the cause or establish performance on a mixed population. The 96.98% figure from an earlier validation run predates retraining.

## How much does the threshold matter?

The [MViTv2 notebook](../notebooks/deepfake_mvitv2.ipynb) applies softmax to two model outputs and takes the second probability as the fake score. The original phase-two evaluation used a threshold of 0.50 without temperature scaling.

We counted the saved test scores at [four thresholds](results/mvitv2_thresholds.csv). Each row uses the same 5,413 real and 5,492 fake images. The decision rule is `fake_score >= threshold`.

| Threshold | Real flagged as fake | Fake labelled real |
| ---: | ---: | ---: |
| 0.30 | 582 | 91 |
| 0.50 | 561 | 98 |
| 0.70 | 543 | 101 |
| 0.90 | 505 | 112 |

At 0.50, the model classified 4,852 real and 5,394 fake images correctly. Dividing 10,246 by 10,905 gives 93.96%. A higher threshold reduced false accusations at the cost of more missed fakes. To choose a threshold for a new application, use separate validation data.

| Errors at 0.50 | Behaviour across thresholds |
| --- | --- |
| ![Normalised MViTv2 test confusion matrix with 90% real recall and 98% fake recall after rounding](results/cm_phase2_test.png) | ![MViTv2 test ROC curve with an area under the curve of 0.989](results/roc_phase2_test.png) |

## What the interface measures

The [app](../app.py) uses a sigmoid for VGG-16’s single output and softmax for the two-output models. It reports the chosen class's score as confidence. With a threshold of 0.70, for example, a fake score of 0.60 produces a real label with 40% confidence.

MViTv2 also supports temperature scaling. The saved [temperature](../outputs/calibration/temperature.json) of about 315.27 strongly pulls scores toward 50%. When enabled, the uncertainty band stays centred at 50% even if the decision threshold moves. Calibration defaults to off. The saved reports do not establish an improvement in calibration or that this temperature fits other checkpoints.

Macro precision, recall and F1 give the real and fake classes equal weight. The app uses the MViTv2 and EfficientNet-B3 reports and derives VGG-16 macro values from the counts in its [confusion matrix](results/eval_final_confusion_matrix.png). The [EfficientNet-B3 matrix](results/confusion_final_epochbest.png) also shows the imbalance in errors between classes.

The app resizes and centre-crops inputs. Some notebook evaluation paths resize directly. Reproducing a saved score requires matching the original preprocessing, split and weights. These experiments cannot establish authenticity for an unfamiliar face, compression method or image generator.
