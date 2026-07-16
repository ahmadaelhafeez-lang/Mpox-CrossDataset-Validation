# Model description

## Selected model

DenseNet201 trained with focal loss.

## Architecture

- Input: RGB image
- Final external inference resolution: 384 × 384
- Pixel preprocessing: divide by 255
- Backbone: DenseNet201
- Pooling: GlobalAveragePooling2D
- Hidden layer: Dense(256), ReLU
- Dropout: 0.30
- Output: Dense(4), softmax

## Training output order

1. Monkeypox
2. Chickenpox
3. Measles
4. Normal

## Large-file storage

Do not commit the reconstructed `.keras` file to the normal repository history.

Recommended options:

1. GitHub Release asset
2. Zenodo
3. Kaggle Model/Dataset
