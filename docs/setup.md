# Running the detector and training the models

## Inference

The three checkpoints are included. Supply an image you have permission to process. Inference does not require the training dataset, a Kaggle account or an API key. To review the experiments without running the app, open the [saved evaluation](evaluation.md).

Use the [README commands](../README.md#run-locally) from the repository root. The existing environment used for verification had Python 3.13.7, PyTorch 2.8.0, torchvision 0.23.0, timm 1.0.19, Albumentations 2.0.8 and Streamlit 1.49.1. The original [pip requirements](../requirements.txt) leave versions open. A new install may resolve different versions. The original [Conda environment](../environment.yml) specifies Python 3.10 and was not retested.

### Included weights

Each file contains the trained model tensors used for inference. Training state such as optimizer history is excluded. The app looks for these exact filenames.

| Model | Path from repository root | Crop |
| --- | --- | ---: |
| MViTv2-Tiny | `outputs/checkpoints/mvitv2_phase2_best.pt` | 224 × 224 |
| EfficientNet-B3 | `B3-checkpoint/best_efficientnet_b3.pth` | 300 × 300 |
| VGG-16 | `VGG16-checkpoint/deepfake_cnn.pt` | 244 × 244 |

- The selector always lists all three models. If the default MViTv2 file is missing, choose a model with a local checkpoint in the sidebar. A missing file stops that model's run.
- VGG-16 requests torchvision's ImageNet feature weights before loading the local checkpoint. First use may require a download. The local check used cached weights.
- Inspect the sidebar after loading. The loader allows partial matches. If it reports missing or unexpected keys, verify the checkpoint and architecture before interpreting predictions.
- The app selects Apple MPS, then CUDA, then CPU in order of availability. A CPU can run inference. Start with a small batch because the app prepares all images in memory before splitting them into groups of up to 64.
- For HEIC or HEIF, install `pillow-heif` in the same environment and restart Streamlit. JPG and PNG work without this add-on.

### Check the interface

Start with calibration off and a threshold of 0.50. Upload two permitted images and move between them with the gallery controls. Confirm the model name and crop size in **Technical Details**. Moving the threshold can change a label while the **Saved evaluation** values stay fixed.

The app keeps uploads in the Streamlit session. Start a new session to clear previous selections. Keep the server bound to localhost when working with private images.

## Model and dataset credits

The [project team](../CONTRIBUTORS.md) trained the classifiers using Manjil Karki’s [Deepfake and Real Images on Kaggle](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images). The uploader identifies [OpenForensics](https://doi.org/10.5281/zenodo.5528418) as the source of the processed face images. No training photographs are included here.

Trung-Nghia Le, Huy H. Nguyen, Junichi Yamagishi and Isao Echizen introduced the dataset in [OpenForensics, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Le_OpenForensics_Large-Scale_Challenging_Dataset_for_Multi-Face_Forgery_Detection_and_Segmentation_ICCV_2021_paper.pdf). The [dataset record](https://zenodo.org/records/5528418) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), while the [authors’ project page](https://sites.google.com/view/ltnghia/research/openforensics) lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Neither page explicitly addresses distribution of trained model weights.

The [MIT licence](../LICENSE) covers the team's original code only. No separate licence for the trained weights is granted here. Check the applicable permissions before reusing or redistributing them.

## Training

Use a separate working copy for training. The notebooks can overwrite the bundled checkpoints and calibration file. To resume an interrupted training run, use the training checkpoint from that run.

From the project root, activate the environment, then run `jupyter notebook`. Open a notebook under `notebooks/` with its kernel working in that directory. Paths below are relative to the **repository root**. Use separate training, validation and test images, keeping the original splits if comparing to the saved reports.

### MViTv2-Tiny

[Open the notebook](../notebooks/deepfake_mvitv2.ipynb). Put `real/` and `fake/` folders under each of `data/raw/train/`, `data/raw/val/` and `data/raw/test/`. Run the inventory and manifest cells first. Check the counts, then regenerate `data/manifests/` on the machine doing the training so the path separators match.

The first phase trains the classifier head. The second unfreezes the last backbone stage and uses separate learning rates. Skip the resume cells on a fresh run. The final evaluation reloads the best phase-two checkpoint. The calibration cell writes `outputs/calibration/temperature.json`. Keep that file paired with the weights you evaluated and leave calibration off for unrelated checkpoints.

### EfficientNet-B3 and VGG-16

- [EfficientNet-B3](../notebooks/deepfake_efficientB3.ipynb) expects `Real/` and `Fake/` under `Dataset/Train/` and `Dataset/Validation/`. Its configuration also names `Dataset/Test/`. The single code cell runs training and writes checkpoints and graphs. Its final evaluation uses the validation loader.
- [VGG-16](../notebooks/deepfake_vgg16.ipynb) reads the same split directories with lowercase `real/` and `fake/` class names. On case-sensitive systems use lowercase for the loader and skip the optional uppercase `Real/` preview. Create `VGG16-checkpoint/` before training. Skip the inline pip installation cells if the environment is already configured.

Training can download pretrained backbones and write large checkpoints. Review device settings, available memory and batch sizes before starting. The notebooks contain interactive and recovery cells. Run the sections relevant to your experiment and clear image outputs before sharing.
