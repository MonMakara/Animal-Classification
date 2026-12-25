# Animal Image Classification (90 Species)

## Overview

This project classifies animal photos into 90 species using PyTorch and transfer learning. It compares a majority-class baseline against three pretrained vision models (`ResNet50`, `EfficientNet-B0`, and `ConvNeXt-Tiny`) using Top-1 Accuracy, Top-5 Accuracy, and Macro F1-score.

## Objectives

- Inspect all 5,400 animal images for broken files, color modes, image sizes, and exact duplicate files.
- Create a clean stratified 70:15:15 train, validation, and test split without data leakage.
- Fine-tune and compare `ResNet50`, `EfficientNet-B0`, and `ConvNeXt-Tiny` on GPU using mixed precision, `AdamW`, cosine learning-rate scheduling, and label smoothing.
- Evaluate the best model on 810 unseen test images, analyze confused animal pairs, and predict Top-5 species on new photos locally.

## Dataset

The original dataset contains **5,400 RGB `.jpg` images** across **90 balanced animal species** (60 images per species) with resolutions ranging from `145 x 120` up to `4,928 x 4,064` pixels and 0 broken files.

An MD5 duplicate check caught **1 conflicting duplicate file** (`35ea12b897.jpg`) appearing in both `mouse` and `rat`. Removing both copies in memory (without changing `Dataset/` on disk) left **5,398 unique images**, split with stratification (`random_state=21`):

| Split | Images | Images per Species |
|---|---:|---:|
| Train (70%) | 3,778 | 41–42 |
| Validation (15%) | 810 | 9 |
| Test (15%) | 810 | 9 |
| **Total** | **5,398** | **59–60** |

### Input Features

- RGB animal images resized to `224 x 224` pixels and normalized with ImageNet channel statistics.

### Target Variable

- 90 animal species (`antelope` to `zebra`).

### Dataset Source and License

- Dataset: [Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals)
- Author: Sourav Banerjee (`iamsouravbanerjee`)
- Platform: Kaggle
- License: Other (specified in Kaggle description; compiled from Google Images for educational use)

The `Dataset/` folder is excluded from GitHub in `.gitignore` and must be downloaded separately from Kaggle into `Dataset/animals/`. The dataset license applies only to the dataset and is kept separate from any license chosen for the project code.

## Technologies Used

- Python
- PyTorch and Torchvision (`ResNet50`, `EfficientNet-B0`, `ConvNeXt-Tiny`)
- NumPy, Pandas, and Scikit-learn
- Matplotlib, Seaborn, Pillow, tqdm, and ipywidgets
- Jupyter Notebook

## Methodology

1. Data understanding: image integrity checks, resolution stats, color modes, and MD5 duplicate detection across all 90 folders
2. Data cleaning in memory: removing the conflicting `mouse`/`rat` duplicate without touching `Dataset/`
3. Exploratory data analysis: resolution histograms, IQR dimension outlier check, and sample grid across 16 species
4. Preprocessing: stratified 70:15:15 split (`random_state=21`), `224 x 224` resizing, ImageNet normalization, and training-only augmentation (`RandomResizedCrop`, horizontal flip, rotation, color jitter)
5. Model training: fine-tuning `ResNet50`, `EfficientNet-B0`, and `ConvNeXt-Tiny` for 8 epochs with `AdamW`, `CosineAnnealingLR`, label smoothing (`0.1`), and mixed precision
6. Model selection by validation Macro F1-score, followed by one-time evaluation on the 810 unseen test images
7. Per-species error analysis, most confused animal pairs, local checkpoint saving (`models/best_classification.pth`), Top-5 inference, and an interactive `ipywidgets` upload cell

## Model Comparison

| Model | Val Top-1 Accuracy | Val Top-5 Accuracy | Val Macro F1-Score |
|---|---:|---:|---:|
| ConvNeXt-Tiny | **96.67%** | **99.88%** | **0.9668** |
| ResNet50 | 95.19% | 99.63% | 0.9514 |
| EfficientNet-B0 | 91.98% | 98.77% | 0.9200 |
| Baseline (Most Frequent) | 1.11% | — | 0.0002 |

## Final Results

### Classification: ConvNeXt-Tiny (Held-Out Test Set, 810 Images)

| Metric | Value |
|---|---:|
| Top-1 Accuracy | **95.06%** (770 / 810) |
| Top-5 Accuracy | **99.75%** (808 / 810) |
| Macro Precision | 95.91% |
| Macro Recall | 95.06% |
| Macro F1-Score | **95.01%** |

ConvNeXt-Tiny achieved a perfect `1.0000` F1-score on **45 out of 90 species** and missed the Top-5 on only 2 images out of 810.

## Error Analysis

Out of 810 test images, 40 were misclassified at Top-1. The most common mistakes occurred between closely related lookalike animals:
- `rat` predicted as `mouse` (5 cases)
- `coyote` predicted as `fox` (2 cases)
- `whale` predicted as `dolphin` (2 cases)
- `possum` predicted as `mouse` (2 cases)

## Project Structure

```text
Animal-Classification/
├── Dataset/
│   └── animals/
├── models/
│   └── best_classification.pth
├── results/
│   ├── classification_comparison.csv
│   ├── classification_evaluation.csv
│   └── classification_per_class_metrics.csv
├── Animal_Classification.ipynb
├── README.md
├── Reference.txt
├── requirements.txt
└── .gitignore
```

The notebook creates the `models` and `results` folders if needed and generates the saved checkpoint and CSV result files when run.

## Installation

Open a terminal in the downloaded or cloned project folder.

Create and activate a virtual environment (or use your shared Conda/Miniforge environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

*(For NVIDIA GPU support, install a CUDA-enabled PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/).)*

## Usage

1. Download the dataset from Kaggle and place the 90 species folders inside `Dataset/animals/`.
2. Start Jupyter Notebook from the project root:

```bash
jupyter notebook
```

3. Open `Animal_Classification.ipynb` and run all cells in order.

After saving to `models/best_classification.pth`, Section 13 runs completely locally and offline, including an interactive `ipywidgets` upload button to test your own animal photos.

## Limitations

- Each animal class has only 59 to 60 images total (9 test images per species), so one mistake noticeably shifts per-class recall.
- Photos were compiled from Google Images and have not been tested on blurry camera-trap images, night scenes, or species outside these 90 classes.
- Training used a fixed 8-epoch schedule without systematic hyperparameter tuning.

This project is for learning and portfolio purposes.

## Conclusion

Fine-tuned **ConvNeXt-Tiny** outperformed both **ResNet50** and **EfficientNet-B0** across 90 animal species, reaching **96.68% validation Macro F1** and **95.06% Top-1 Accuracy** (**99.75% Top-5 Accuracy**, **0.9501 Macro F1**) on 810 unseen test images.

## References

- Sourav Banerjee. [Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals). Kaggle.
- See [Reference.txt](Reference.txt) for library documentation.