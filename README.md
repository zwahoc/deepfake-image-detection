<h1 align="center">Deepfake Image Detection</h1>

<p align="center"><strong>Explore how three image classifiers judge the same face and how a threshold changes the verdict.</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13.7-3776AB?labelColor=24292f" alt="Tested with Python 3.13.7">
  <img src="https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?labelColor=24292f" alt="Tested with PyTorch 2.8.0">
  <img src="https://img.shields.io/badge/Streamlit-1.49.1-FF4B4B?labelColor=24292f" alt="Tested with Streamlit 1.49.1">
  <img src="https://img.shields.io/badge/Tested-macOS%20ARM64-147C78?labelColor=24292f" alt="Inference tested on Apple Silicon running macOS">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-328645?labelColor=24292f" alt="Original code licensed under MIT"></a>
</p>

<p align="center">
  <img src="docs/detector.png" width="900" alt="Streamlit app with MViTv2-Tiny selected, a 0.50 decision threshold, optional calibration and a multi-image uploader">
</p>

How often does a detector flag a real photograph as fake? We built this university project to study that question with a vision transformer and two convolutional networks. In the local Streamlit app, you can upload several face images, switch models and inspect each prediction alongside its score.

**Jeremy Chin** built the MViTv2 training and evaluation pipeline and integrated all three models into the app. [Meet the team](CONTRIBUTORS.md).

## What changes when you move the threshold?

On 10,905 test images, raising MViTv2’s threshold from 0.50 to 0.90 would have prevented **56 false alarms** while missing **14 more fakes**.

| Threshold | Real images flagged as fake | Fakes missed |
| --- | ---: | ---: |
| 0.50 | 561 | 98 |
| 0.90 | 505 | 112 |

We applied both thresholds to the same saved scores. [Explore the evaluation](docs/evaluation.md) for all four thresholds, the validation results and a separate VGG-16 run that missed every fake.

## From an upload to a prediction

1. The app converts each image to RGB, resizes it and takes a centre crop sized for the selected model.
2. PyTorch processes up to 64 images per forward pass. VGG-16 produces one score. MViTv2-Tiny and EfficientNet-B3 each produce two. [The app](app.py) converts both formats to a probability for the fake class.
3. A score at or above the threshold triggers a fake label. With optional MViTv2 calibration enabled, the app can also flag scores near 50% as uncertain.

A prediction alone cannot establish whether a photograph is authentic. The app processes still images and expects a face already in frame.

## Run locally

**All three trained models are included** (about 190 MiB total). You can start with MViTv2-Tiny using your own image. VGG-16 may download additional torchvision weights on first use. No training data or separate file share is required.

From the project root on macOS with Python 3.13 installed, run the following commands.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local app](http://127.0.0.1:8501), choose a model and upload a JPG or PNG you have permission to use. The [setup guide](docs/setup.md) covers the included weights, optional HEIC support and training notebooks.

## Verification

We checked all three models on CPU and through Streamlit on Apple Silicon using two solid-colour images. The bundled weights also produced identical CPU scores and labels to the original checkpoints on those two images and two random noise images at thresholds of 0.50 and 0.90. The [accuracy figures](docs/evaluation.md) come from the original experiments. We have not repeated training or verified CUDA inference in this setup.

## Licence

The [MIT licence](LICENSE) covers the team's original code in `app.py` and the [notebooks](notebooks/). It grants no rights to datasets, face images, model weights, media or evaluation artifacts. See [model and dataset credits](docs/setup.md#model-and-dataset-credits) for the sources and licensing details. Third-party libraries retain their own terms.
