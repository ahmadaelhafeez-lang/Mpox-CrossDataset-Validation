"""
External validation of 4-class MSID-trained Keras models on MSLD v2.0.

Primary analysis:
    Four overlapping classes:
    Mpox, Chickenpox, Measles, Healthy/Normal.

Secondary analysis:
    Binary Mpox-vs-non-Mpox using all six MSLD v2.0 classes.
    Cowpox and HFMD are valid non-Mpox cases in this analysis.

Outputs:
    dataset_inventory.csv
    excluded_from_4class.csv
    per_image_predictions_*.csv
    metrics_4class.csv
    metrics_binary_all6.csv
    classification_report_*.csv
    confusion_matrix_*.csv/.png
    roc_curves_*.png
    external_validation_summary.json
"""

import os
import re
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    log_loss,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

# ============================================================
# 1. EDIT ONLY THESE SETTINGS
# ============================================================

# Kaggle MSLD v2.0 dataset root.
# The script searches recursively, so this can point to the dataset's top folder.
EXTERNAL_DATA_DIR = Path(
    "/kaggle/input/mpox-skin-lesion-dataset-version-20-msld-v20"
)

# Folder containing your final saved Keras models (.keras or .h5).
# It can also be a single model file.
MODEL_PATH = Path(
    "/kaggle/input/YOUR-SAVED-MODELS-DATASET"
)

OUTPUT_DIR = Path("/kaggle/working/msld_v2_external_validation")

# IMPORTANT: order must match the output neurons used during original training.
# Based on the previous MSID workflow:
# 0=Chickenpox, 1=Measles, 2=Monkeypox, 3=Normal
TRAINING_CLASS_NAMES = ["Chickenpox", "Measles", "Monkeypox", "Normal"]

BATCH_SIZE = 32
SEED = 42

# Use None to infer model input resolution.
# Set e.g. (224, 224) only if inference fails.
FORCE_IMAGE_SIZE = None

# True only when the saved model does NOT already contain preprocessing.
# Most tf.keras.applications pipelines either embed preprocessing or use
# model-specific preprocessing before model.fit. See PREPROCESSING below.
APPLY_EXTERNAL_PREPROCESSING = False

# Used only when APPLY_EXTERNAL_PREPROCESSING=True.
# Choices: "rescale_01", "densenet", "efficientnet", "convnext", "none"
PREPROCESSING = "rescale_01"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 3. LABEL NORMALIZATION
# ============================================================

def clean_token(text):
    text = str(text).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


ALIASES = {
    "Monkeypox": {
        "monkeypox", "monkey pox", "mpox", "monkeypox skin lesion",
        "monkey pox skin lesion"
    },
    "Chickenpox": {
        "chickenpox", "chicken pox", "varicella"
    },
    "Measles": {
        "measles", "measle"
    },
    "Normal": {
        "normal", "healthy", "healthy skin", "normal skin", "health"
    },
    "Cowpox": {
        "cowpox", "cow pox"
    },
    "HFMD": {
        "hfmd", "hand foot mouth", "hand foot and mouth",
        "hand foot mouth disease", "hand foot and mouth disease"
    },
}


def canonicalize_label(folder_name):
    token = clean_token(folder_name)
    for canonical, aliases in ALIASES.items():
        if token in aliases:
            return canonical

    # Conservative substring fallback.
    if "monkey" in token and "pox" in token:
        return "Monkeypox"
    if token == "mpox" or token.startswith("mpox "):
        return "Monkeypox"
    if "chicken" in token and "pox" in token:
        return "Chickenpox"
    if "measle" in token:
        return "Measles"
    if "cow" in token and "pox" in token:
        return "Cowpox"
    if "healthy" in token or "normal" in token:
        return "Normal"
    if "hfmd" in token or (
        "hand" in token and "foot" in token and "mouth" in token
    ):
        return "HFMD"
    return None


def infer_label_from_path(image_path, root):
    relative_parts = image_path.relative_to(root).parts[:-1]

    # Search nearest parent first.
    for part in reversed(relative_parts):
        label = canonicalize_label(part)
        if label is not None:
            return label, part
    return None, None


# ============================================================
# 4. DATASET DISCOVERY AND VALIDATION
# ============================================================

def is_readable_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def discover_external_images(root):
    if not root.exists():
        raise FileNotFoundError(
            f"External dataset path does not exist:\n{root}\n"
            "Open the Kaggle Data panel, copy the exact folder path, "
            "and update EXTERNAL_DATA_DIR."
        )

    records = []
    unreadable = []
    unknown = []

    image_paths = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(f"No images found recursively under: {root}")

    for path in image_paths:
        label, source_folder = infer_label_from_path(path, root)

        if label is None:
            unknown.append(str(path))
            continue

        if not is_readable_image(path):
            unreadable.append(str(path))
            continue

        records.append({
            "filepath": str(path),
            "filename": path.name,
            "source_folder": source_folder,
            "canonical_label": label,
        })

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError(
            "Images were found, but no class folders could be mapped. "
            "Inspect the folder names and extend ALIASES."
        )

    if unknown:
        pd.DataFrame({"filepath": unknown}).to_csv(
            OUTPUT_DIR / "unknown_label_paths.csv", index=False
        )
    if unreadable:
        pd.DataFrame({"filepath": unreadable}).to_csv(
            OUTPUT_DIR / "unreadable_images.csv", index=False
        )

    return df


# ============================================================
# 5. MODEL DISCOVERY AND LOADING
# ============================================================

def discover_models(path):
    if path.is_file() and path.suffix.lower() in {".keras", ".h5"}:
        return [path]

    if not path.exists():
        raise FileNotFoundError(
            f"Model path does not exist:\n{path}\n"
            "Attach the Kaggle dataset containing the saved models and "
            "update MODEL_PATH."
        )

    models = sorted(
        list(path.rglob("*.keras")) + list(path.rglob("*.h5"))
    )

    # Avoid accidentally loading optimizer checkpoints when a final model exists.
    models = [
        p for p in models
        if not any(x in p.name.lower() for x in ["optimizer", "history"])
    ]

    if not models:
        raise RuntimeError(f"No .keras or .h5 model found under: {path}")
    return models


def safe_model_name(path):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)
    return name[:100]


def load_keras_model(path):
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as first_error:
        # Often helps with models saved using custom losses/metrics.
        try:
            return tf.keras.models.load_model(
                path, compile=False, safe_mode=False
            )
        except Exception as second_error:
            raise RuntimeError(
                f"Could not load model: {path}\n"
                f"First error: {first_error}\n"
                f"Second error: {second_error}"
            )


def infer_image_size(model):
    if FORCE_IMAGE_SIZE is not None:
        return tuple(FORCE_IMAGE_SIZE)

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError(
                "This script expects a single-image-input model. "
                f"Received input shapes: {input_shape}"
            )
        input_shape = input_shape[0]

    if len(input_shape) != 4:
        raise ValueError(f"Expected rank-4 image input, got {input_shape}")

    # Supports channels-last and channels-first.
    if input_shape[-1] in (1, 3, 4):
        height, width = input_shape[1], input_shape[2]
    else:
        height, width = input_shape[2], input_shape[3]

    if height is None or width is None:
        raise ValueError(
            "Model input spatial dimensions are dynamic. "
            "Set FORCE_IMAGE_SIZE explicitly."
        )
    return int(height), int(width)


# ============================================================
# 6. IMAGE PIPELINE
# ============================================================

def external_preprocess(x):
    x = tf.cast(x, tf.float32)

    if not APPLY_EXTERNAL_PREPROCESSING or PREPROCESSING == "none":
        return x
    if PREPROCESSING == "rescale_01":
        return x / 255.0
    if PREPROCESSING == "densenet":
        return tf.keras.applications.densenet.preprocess_input(x)
    if PREPROCESSING == "efficientnet":
        return tf.keras.applications.efficientnet.preprocess_input(x)
    if PREPROCESSING == "convnext":
        return tf.keras.applications.convnext.preprocess_input(x)

    raise ValueError(f"Unknown PREPROCESSING option: {PREPROCESSING}")


def decode_image(path, label, image_size):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(
        image, image_size, method=tf.image.ResizeMethod.BILINEAR,
        antialias=True
    )
    image = external_preprocess(image)
    return image, label


def make_dataset(df, image_size):
    paths = df["filepath"].astype(str).values
    labels = np.arange(len(df), dtype=np.int32)  # row indices

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(
        lambda p, i: decode_image(p, i, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    ds = ds.batch(BATCH_SIZE, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ============================================================
# 7. PROBABILITY HANDLING
# ============================================================

def to_probabilities(raw_predictions):
    raw = np.asarray(raw_predictions)

    if raw.ndim == 1:
        raw = raw[:, None]

    if raw.shape[1] == 1:
        # Binary sigmoid model.
        p = raw[:, 0]
        if np.any((p < 0) | (p > 1)):
            p = 1.0 / (1.0 + np.exp(-p))
        return np.column_stack([1.0 - p, p])

    row_sums = raw.sum(axis=1)
    looks_like_probability = (
        np.all(raw >= -1e-6)
        and np.all(raw <= 1.0 + 1e-6)
        and np.allclose(row_sums, 1.0, atol=1e-3)
    )

    if looks_like_probability:
        probs = np.clip(raw, 1e-7, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    # Treat as logits.
    return tf.nn.softmax(raw, axis=1).numpy()


def predict_model(model, df, image_size):
    ds = make_dataset(df, image_size)
    raw = model.predict(ds, verbose=1)
    probs = to_probabilities(raw)

    if probs.shape[1] != len(TRAINING_CLASS_NAMES):
        raise ValueError(
            f"Model produces {probs.shape[1]} outputs, but "
            f"TRAINING_CLASS_NAMES has {len(TRAINING_CLASS_NAMES)} classes. "
            "Correct TRAINING_CLASS_NAMES and its order."
        )
    return probs


# ============================================================
# 8. METRICS
# ============================================================

def multiclass_metrics(y_true, probs, labels):
    y_pred = np.argmax(probs, axis=1)

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=np.arange(len(labels)),
            average="macro", zero_division=0
        )
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=np.arange(len(labels)),
            average="weighted", zero_division=0
        )
    )

    y_bin = label_binarize(y_true, classes=np.arange(len(labels)))
    try:
        auc_macro_ovr = roc_auc_score(
            y_bin, probs, average="macro", multi_class="ovr"
        )
    except ValueError:
        auc_macro_ovr = np.nan

    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_macro,
        "macro_recall": recall_macro,
        "macro_f1": f1_macro,
        "weighted_precision": precision_weighted,
        "weighted_recall": recall_weighted,
        "weighted_f1": f1_weighted,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "macro_roc_auc_ovr": auc_macro_ovr,
        "nll": log_loss(
            y_true, probs, labels=np.arange(len(labels))
        ),
    }


def binary_metrics(y_true_binary, p_mpox):
    y_pred_binary = (p_mpox >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_binary, y_pred_binary, average="binary", zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true_binary, y_pred_binary, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan

    try:
        roc_auc = roc_auc_score(y_true_binary, p_mpox)
    except ValueError:
        roc_auc = np.nan

    probs_2 = np.column_stack([1.0 - p_mpox, p_mpox])

    return {
        "n": len(y_true_binary),
        "accuracy": accuracy_score(y_true_binary, y_pred_binary),
        "balanced_accuracy": balanced_accuracy_score(
            y_true_binary, y_pred_binary
        ),
        "sensitivity_recall": recall,
        "specificity": specificity,
        "precision_ppv": precision,
        "npv": npv,
        "f1": f1,
        "mcc": matthews_corrcoef(y_true_binary, y_pred_binary),
        "roc_auc": roc_auc,
        "nll": log_loss(y_true_binary, probs_2, labels=[0, 1]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 9. PLOTS
# ============================================================

def save_confusion_matrix(cm, class_names, title, output_path):
    fig = plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=35, ha="right")
    plt.yticks(ticks, class_names)

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_multiclass_roc(y_true, probs, class_names, output_path, title):
    y_bin = label_binarize(
        y_true, classes=np.arange(len(class_names))
    )
    fig = plt.figure(figsize=(7, 6))

    plotted = False
    for i, class_name in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        class_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_name} (AUC={class_auc:.3f})")
        plotted = True

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title(title)
    if plotted:
        plt.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_binary_roc(y_true, p_mpox, output_path, title):
    fig = plt.figure(figsize=(7, 6))
    fpr, tpr, _ = roc_curve(y_true, p_mpox)
    score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Mpox vs non-Mpox (AUC={score:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 10. EXTERNAL VALIDATION
# ============================================================

def evaluate_one_model(model_path, all_df):
    model_name = safe_model_name(model_path)
    print("\n" + "=" * 80)
    print(f"Loading: {model_path}")
    model = load_keras_model(model_path)
    image_size = infer_image_size(model)
    print(f"Model name: {model_name}")
    print(f"Inferred input size: {image_size}")
    print(f"Training output order: {TRAINING_CLASS_NAMES}")

    # Predict once on all six classes.
    probs_all = predict_model(model, all_df, image_size)

    pred_all = all_df.copy().reset_index(drop=True)
    for i, class_name in enumerate(TRAINING_CLASS_NAMES):
        pred_all[f"prob_{class_name}"] = probs_all[:, i]

    pred_indices = probs_all.argmax(axis=1)
    pred_all["predicted_4class_label"] = [
        TRAINING_CLASS_NAMES[i] for i in pred_indices
    ]
    pred_all["model"] = model_name

    # --------------------------------------------------------
    # Primary: overlapping four-class external validation
    # --------------------------------------------------------
    overlap_classes = TRAINING_CLASS_NAMES.copy()
    overlap_mask = pred_all["canonical_label"].isin(overlap_classes)
    df4 = pred_all.loc[overlap_mask].copy().reset_index(drop=True)
    probs4 = df4[
        [f"prob_{c}" for c in TRAINING_CLASS_NAMES]
    ].to_numpy()

    class_to_index = {
        name: index for index, name in enumerate(TRAINING_CLASS_NAMES)
    }
    y4 = df4["canonical_label"].map(class_to_index).to_numpy()
    y4_pred = probs4.argmax(axis=1)

    metrics4 = multiclass_metrics(
        y4, probs4, TRAINING_CLASS_NAMES
    )
    metrics4.update({
        "model": model_name,
        "model_path": str(model_path),
        "input_height": image_size[0],
        "input_width": image_size[1],
        "analysis": "overlapping_4class",
    })

    report4 = pd.DataFrame(
        classification_report(
            y4, y4_pred,
            labels=np.arange(len(TRAINING_CLASS_NAMES)),
            target_names=TRAINING_CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
    ).T
    report4.to_csv(
        OUTPUT_DIR / f"classification_report_4class_{model_name}.csv"
    )

    cm4 = confusion_matrix(
        y4, y4_pred,
        labels=np.arange(len(TRAINING_CLASS_NAMES))
    )
    pd.DataFrame(
        cm4,
        index=[f"true_{x}" for x in TRAINING_CLASS_NAMES],
        columns=[f"pred_{x}" for x in TRAINING_CLASS_NAMES],
    ).to_csv(OUTPUT_DIR / f"confusion_matrix_4class_{model_name}.csv")

    save_confusion_matrix(
        cm4,
        TRAINING_CLASS_NAMES,
        f"MSLD v2.0 external validation: {model_name}",
        OUTPUT_DIR / f"confusion_matrix_4class_{model_name}.png",
    )
    save_multiclass_roc(
        y4, probs4, TRAINING_CLASS_NAMES,
        OUTPUT_DIR / f"roc_curves_4class_{model_name}.png",
        f"MSLD v2.0 four-class ROC: {model_name}",
    )

    df4["true_class_index"] = y4
    df4["predicted_class_index"] = y4_pred
    df4["correct_4class"] = (y4 == y4_pred).astype(int)
    df4.to_csv(
        OUTPUT_DIR / f"per_image_predictions_4class_{model_name}.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Secondary: all-six-class binary Mpox vs non-Mpox
    # --------------------------------------------------------
    mpox_index = class_to_index["Monkeypox"]
    p_mpox = probs_all[:, mpox_index]

    y_binary = (
        pred_all["canonical_label"].eq("Monkeypox").astype(int).to_numpy()
    )
    pred_binary = (p_mpox >= 0.5).astype(int)

    metrics_bin = binary_metrics(y_binary, p_mpox)
    metrics_bin.update({
        "model": model_name,
        "model_path": str(model_path),
        "input_height": image_size[0],
        "input_width": image_size[1],
        "analysis": "all_6_classes_collapsed_binary",
        "positive_class": "Monkeypox",
        "negative_classes": "Chickenpox;Measles;Normal;Cowpox;HFMD",
        "threshold": 0.5,
    })

    pred_all["true_binary_label"] = y_binary
    pred_all["prob_Mpox_binary"] = p_mpox
    pred_all["predicted_binary_label"] = pred_binary
    pred_all["predicted_binary_name"] = np.where(
        pred_binary == 1, "Monkeypox", "Non-Monkeypox"
    )
    pred_all["correct_binary"] = (
        y_binary == pred_binary
    ).astype(int)

    report_bin = pd.DataFrame(
        classification_report(
            y_binary, pred_binary,
            labels=[0, 1],
            target_names=["Non-Monkeypox", "Monkeypox"],
            output_dict=True,
            zero_division=0,
        )
    ).T
    report_bin.to_csv(
        OUTPUT_DIR / f"classification_report_binary_all6_{model_name}.csv"
    )

    cm_bin = confusion_matrix(y_binary, pred_binary, labels=[0, 1])
    pd.DataFrame(
        cm_bin,
        index=["true_Non-Monkeypox", "true_Monkeypox"],
        columns=["pred_Non-Monkeypox", "pred_Monkeypox"],
    ).to_csv(
        OUTPUT_DIR / f"confusion_matrix_binary_all6_{model_name}.csv"
    )

    save_confusion_matrix(
        cm_bin,
        ["Non-Monkeypox", "Monkeypox"],
        f"MSLD v2.0 binary external validation: {model_name}",
        OUTPUT_DIR / f"confusion_matrix_binary_all6_{model_name}.png",
    )
    save_binary_roc(
        y_binary, p_mpox,
        OUTPUT_DIR / f"roc_curve_binary_all6_{model_name}.png",
        f"MSLD v2.0 binary ROC: {model_name}",
    )

    pred_all.to_csv(
        OUTPUT_DIR / f"per_image_predictions_all6_{model_name}.csv",
        index=False,
    )

    # Free GPU memory before loading next model.
    del model
    tf.keras.backend.clear_session()

    return metrics4, metrics_bin


def main():
    print("TensorFlow:", tf.__version__)
    print("External dataset:", EXTERNAL_DATA_DIR)
    print("Model path:", MODEL_PATH)
    print("Output folder:", OUTPUT_DIR)

    all_df = discover_external_images(EXTERNAL_DATA_DIR)

    inventory = (
        all_df.groupby("canonical_label")
        .size()
        .rename("n_images")
        .reset_index()
        .sort_values("canonical_label")
    )
    inventory.to_csv(OUTPUT_DIR / "dataset_inventory.csv", index=False)

    print("\nDetected MSLD v2.0 images:")
    print(inventory.to_string(index=False))
    print(f"Total readable mapped images: {len(all_df)}")

    required_overlap = set(TRAINING_CLASS_NAMES)
    detected = set(all_df["canonical_label"].unique())
    missing = sorted(required_overlap - detected)
    if missing:
        raise RuntimeError(
            f"Missing required overlapping external classes: {missing}. "
            "Check folder names and ALIASES."
        )

    excluded4 = all_df[
        ~all_df["canonical_label"].isin(TRAINING_CLASS_NAMES)
    ].copy()
    excluded4["exclusion_reason"] = (
        "No corresponding output class in the original four-class model"
    )
    excluded4.to_csv(
        OUTPUT_DIR / "excluded_from_4class.csv", index=False
    )

    model_paths = discover_models(MODEL_PATH)
    print("\nModels discovered:")
    for path in model_paths:
        print(" -", path)

    all_metrics4 = []
    all_metrics_bin = []
    failures = []

    for model_path in model_paths:
        try:
            metrics4, metrics_bin = evaluate_one_model(
                model_path, all_df
            )
            all_metrics4.append(metrics4)
            all_metrics_bin.append(metrics_bin)
        except Exception as error:
            print(f"\nFAILED: {model_path}\n{error}")
            failures.append({
                "model_path": str(model_path),
                "error": str(error),
            })

    if not all_metrics4:
        pd.DataFrame(failures).to_csv(
            OUTPUT_DIR / "model_failures.csv", index=False
        )
        raise RuntimeError(
            "No model completed evaluation. Open model_failures.csv."
        )

    metrics4_df = pd.DataFrame(all_metrics4).sort_values(
        "macro_f1", ascending=False
    )
    metrics_bin_df = pd.DataFrame(all_metrics_bin).sort_values(
        "roc_auc", ascending=False
    )

    metrics4_df.to_csv(
        OUTPUT_DIR / "metrics_4class.csv", index=False
    )
    metrics_bin_df.to_csv(
        OUTPUT_DIR / "metrics_binary_all6.csv", index=False
    )

    if failures:
        pd.DataFrame(failures).to_csv(
            OUTPUT_DIR / "model_failures.csv", index=False
        )

    summary = {
        "external_dataset_root": str(EXTERNAL_DATA_DIR),
        "models_root": str(MODEL_PATH),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "training_class_order": TRAINING_CLASS_NAMES,
        "detected_class_counts": dict(
            zip(inventory["canonical_label"], inventory["n_images"])
        ),
        "primary_analysis": {
            "name": "overlapping_4class",
            "included_classes": TRAINING_CLASS_NAMES,
            "excluded_classes": sorted(
                set(all_df["canonical_label"]) -
                set(TRAINING_CLASS_NAMES)
            ),
            "reason": (
                "External classes absent from the original model output "
                "space cannot be included in four-class accuracy."
            ),
        },
        "secondary_analysis": {
            "name": "all_6_classes_collapsed_binary",
            "positive": "Monkeypox",
            "negative": [
                "Chickenpox", "Measles", "Normal", "Cowpox", "HFMD"
            ],
            "threshold": 0.5,
        },
        "successful_models": len(all_metrics4),
        "failed_models": len(failures),
    }

    with open(
        OUTPUT_DIR / "external_validation_summary.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 80)
    print("FOUR-CLASS EXTERNAL VALIDATION")
    print(metrics4_df.round(4).to_string(index=False))

    print("\nALL-SIX-CLASS BINARY EXTERNAL VALIDATION")
    print(metrics_bin_df.round(4).to_string(index=False))

    print("\nOutputs saved to:", OUTPUT_DIR)
    print(
        "\nTo download everything in Kaggle, run:\n"
        "import shutil\n"
        "shutil.make_archive('/kaggle/working/msld_v2_external_validation', "
        "'zip', '/kaggle/working/msld_v2_external_validation')"
    )


if __name__ == "__main__":
    main()
