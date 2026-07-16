# Reproduction guide

## 1. Create the environment

```bash
conda env create -f environment.yml
conda activate mpox-cross-dataset-validation
```

or:

```bash
python -m venv .venv
pip install -r requirements.txt
```

## 2. Download datasets

Follow `docs/dataset_links.md`.

## 3. Obtain model weights

Download the reconstructed DenseNet201 focal model or the original weights-only checkpoint.

The expected head is:

```text
DenseNet201 backbone
→ GlobalAveragePooling2D
→ Dense(256, ReLU)
→ Dropout(0.30)
→ Dense(4, Softmax)
```

The original output order is:

```text
0 = Monkeypox
1 = Chickenpox
2 = Measles
3 = Normal
```

## 4. Run external validation

Edit paths in `src/external_validation.py`, then run:

```bash
python src/external_validation.py
```

## 5. Expected external dataset sizes

- Four-class overlapping set: 528 images
- Six-class binary set: 755 images
- Cowpox-excluded binary set: 689 images

## 6. Verify manuscript metrics

Compare generated CSV files against the verified values in the root `README.md`.
