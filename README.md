# Mpox Cross-Dataset Validation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Reproducible Research](https://img.shields.io/badge/Reproducible-Research-green.svg)](#reproducibility)

## Overview

This repository supports the manuscript:

**Cross-Dataset External Validation of Deep Learning for Mpox Skin Lesion Recognition: Generalization Limits and Screening Performance**

The project evaluates the generalization of deep-learning models for four-class skin-image recognition and independent Mpox-versus-non-Mpox screening.

## Authors

- Zainab Atef
- Mostafa R. Kaseb
- Mohamed Hassan Farrag
- Ahmed Abdelhafeez (corresponding author)

Correspondence: `ahmed.abdelhafeez@iu.edu.eg`

## Main study design

### Development task

Four classes:

- Mpox
- Chickenpox
- Measles
- Normal skin

Verified cleaned development split:

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Mpox | 221 | 28 | 28 | 277 |
| Chickenpox | 85 | 10 | 11 | 106 |
| Measles | 72 | 9 | 9 | 90 |
| Normal | 234 | 29 | 29 | 292 |
| **Total** | **612** | **76** | **77** | **765** |

### External validation

MSLD v2.0 original-image set:

| Class | Images |
|---|---:|
| Mpox | 284 |
| Chickenpox | 75 |
| Measles | 55 |
| Cowpox | 66 |
| HFMD | 161 |
| Healthy/Normal | 114 |
| **Total** | **755** |

Two external tasks are supported:

1. Four-class evaluation on the 528 overlapping images.
2. Binary Mpox-versus-non-Mpox evaluation on all 755 images.

## Verified external results

### Four-class external validation

- Accuracy: 0.6534
- Balanced accuracy: 0.4141
- Macro F1: 0.3992
- MCC: 0.3988
- Macro ROC-AUC: 0.8155
- NLL: 0.9457

### Binary external validation

- Accuracy: 0.6000
- Balanced accuracy: 0.6486
- Sensitivity: 0.8451
- Specificity: 0.4522
- F1: 0.6138
- MCC: 0.3039
- ROC-AUC: 0.7365
- PR-AUC: 0.6081

### Cowpox-excluded sensitivity analysis

- Accuracy: 0.6546
- Balanced accuracy: 0.6830
- Sensitivity: 0.8451
- Specificity: 0.5210
- F1: 0.6685
- MCC: 0.3732
- ROC-AUC: 0.7851
- PR-AUC: 0.7174

## Repository structure

```text
Mpox-CrossDataset-Validation/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── .gitignore
├── notebooks/
├── src/
├── configs/
├── docs/
├── results/
├── figures/
├── model/
└── manuscript/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## External validation

Edit the paths at the top of:

```text
src/external_validation.py
```

Then run:

```bash
python src/external_validation.py
```

The script discovers original images recursively, harmonizes class names, evaluates saved Keras models, and exports metrics, predictions, confusion matrices, ROC curves, and a JSON summary.

## Model weights

Large `.keras` and `.h5` files are intentionally excluded from the ordinary Git repository. Upload the reconstructed model as one of the following:

- GitHub Release asset
- Kaggle Model/Dataset
- Zenodo record

See `model/README.md`.

## Reproducibility

See:

- `docs/dataset_links.md`
- `docs/reproduction.md`
- `docs/model_description.md`

## Citation

Use the repository citation generated from `CITATION.cff`.

## License

MIT License.
