# Contributors

This repository is a fresh snapshot of a 2025 university team project. We developed three classifiers and brought them together in a shared Streamlit application.

- **[Jeremy Chin (@zwahoc)](https://github.com/zwahoc)** built the [MViTv2 pipeline](notebooks/deepfake_mvitv2.ipynb), including dataset manifests, staged training, evaluation and temperature scaling. He built the [Streamlit app](app.py), integrated all three checkpoints and added batch uploads, decision controls and image navigation.
- **[@Cstan0824](https://github.com/Cstan0824)** developed and retrained the [VGG-16 classifier](notebooks/deepfake_vgg16.ipynb), added the residual filtering stage, produced the evaluation reports and updated checkpoint loading.
- **[@Wa1tonGan](https://github.com/Wa1tonGan)** developed the [EfficientNet-B3 pipeline](notebooks/deepfake_efficientB3.ipynb), including staged fine-tuning, checkpoint generation and validation plots.

These credits describe the work recorded in the original project history. Research, testing and discussion outside Git may have involved other shared work.
