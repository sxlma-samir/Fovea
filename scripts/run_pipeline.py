import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import train_test_split


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABELS = ["left", "right"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

#sort images while keeping only the png. jps, etc. extns
def list_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])

#builds the csv containing paths and labels
def build_manifest(raw_dir: Path, out_dir: Path, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    left_dir = raw_dir / "left"
    right_dir = raw_dir / "right"
    if (not left_dir.exists()) or (not right_dir.exists()):
        raise RuntimeError("COULDNT FIND THE DIRECTORIES WE WANTTT")

    left_imgs = list_images(left_dir)
    right_imgs = list_images(right_dir)
    total = len(left_imgs) + len(right_imgs)
    if total < 1000:
        raise RuntimeError(f"beep beep u violated a project requirement beep beep u got less than 1000 pics")

    #assemble all the image paths into a df (path, label, )
    rows = [(str(p), "left", 0) for p in left_imgs] + [(str(p), "right", 1) for p in right_imgs]
    df = pd.DataFrame(rows, columns=["image_path", "label_name", "label_idx"])

    #split the training  set
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["label_idx"])
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["label_idx"]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "manifest_train.csv", index=False)
    val_df.to_csv(out_dir / "manifest_val.csv", index=False)
    test_df.to_csv(out_dir / "manifest_test.csv", index=False)
    (out_dir / "class_map.json").write_text(json.dumps({"labels": LABELS}, indent=2))
    return train_df, val_df, test_df, {"left": len(left_imgs), "right": len(right_imgs)}


def make_dataset(
    df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    augment: bool,
    shuffle: bool,
    normalization: str,
) -> tf.data.Dataset:
    paths = df["image_path"].tolist()
    labels = df["label_idx"].astype(np.int32).tolist()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle: #different every epoch. dataset: u aint never met a girl like me 
        ds = ds.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)

    #random transforms to validate that u aint never met a dataset like mee
    aug = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomZoom(height_factor=(-0.15, 0.0), width_factor=(-0.15, 0.0)),
            tf.keras.layers.RandomBrightness(0.25),
        ],
        name="augment",
    )

    def _load(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.read_file(path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, [image_size, image_size])
        image = tf.cast(image, tf.float32)
        if normalization == "zero_one":
            image = image / 255.0
        elif normalization == "mobilenet_v2":
            image = tf.keras.applications.mobilenet_v2.preprocess_input(image)  # [-1, 1]
        else:
            raise ValueError(f"Unknown normalization: {normalization}")
        if augment:
            image = aug(image, training=True)
        return image, tf.one_hot(label, depth=2)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_scratch_model(image_size: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.layers.Conv2D(32, 3, padding="same")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="scratch_cnn")

def build_transfer_model(image_size: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    base = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    x = base.output
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    model = tf.keras.Model(base.input, outputs, name="transfer_mobilenetv2")
    return model, base


def compile_model(model: tf.keras.Model, lr: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int,
    save_path: Path,
    class_weight: Dict[int, float] | None,
) -> Tuple[Dict[str, List[float]], float]:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(save_path), monitor="val_accuracy", save_best_only=True, mode="max"
        )
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight, callbacks=callbacks)
    history = {
        "train_acc": [float(v) for v in hist.history["accuracy"]],
        "val_acc": [float(v) for v in hist.history["val_accuracy"]],
        "train_loss": [float(v) for v in hist.history["loss"]],
        "val_loss": [float(v) for v in hist.history["val_loss"]],
    }
    return history, float(max(history["val_acc"]))


def evaluate_model(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    normalization: str,
) -> Tuple[Dict[str, float], List[float], List[float], List[float], np.ndarray, np.ndarray, float]:
    test_ds = make_dataset(
        test_df,
        image_size=image_size,
        batch_size=batch_size,
        augment=False,
        shuffle=False,
        normalization=normalization,
    )
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(axis=1)
    y_true = test_df["label_idx"].astype(int).to_numpy()
    # Binary "right" probability for ROC/AUC (LABELS[1] == "right")
    y_score = probs[:, 1]

    acc = accuracy_score(y_true, y_pred)
    precision_pc, recall_pc, f1_pc, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    roc_auc = float(auc(fpr, tpr))
    metrics = {
        "accuracy": float(acc),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "roc_auc": float(roc_auc),
    }
    return metrics, precision_pc.tolist(), recall_pc.tolist(), f1_pc.tolist(), cm, y_score, roc_auc


def plot_curves(history: Dict[str, List[float]], prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    ep = range(1, len(history["train_acc"]) + 1)

    plt.figure()
    plt.plot(ep, history["train_acc"], label="train")
    plt.plot(ep, history["val_acc"], label="val")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(str(prefix) + "_acc.png", dpi=140)
    plt.close()

    plt.figure()
    plt.plot(ep, history["train_loss"], label="train")
    plt.plot(ep, history["val_loss"], label="val")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(str(prefix) + "_loss.png", dpi=140)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close()


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close()


def trainable_params(model: tf.keras.Model) -> int:
    return int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, default="data/raw/mpiigaze_left_right_10k")
    parser.add_argument("--output-dir", type=str, default=".")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scratch-epochs", type=int, default=8)
    parser.add_argument("--transfer-head-epochs", type=int, default=4)
    parser.add_argument("--transfer-finetune-epochs", type=int, default=4)
    args = parser.parse_args()

    set_seed(args.seed)
    print("Using TensorFlow backend.")

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    models_dir = output_dir / "models"
    plots_dir = output_dir / "results" / "plots"
    metrics_dir = output_dir / "results" / "metrics"
    processed_dir = output_dir / "data" / "processed"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, class_counts = build_manifest(raw_dir, processed_dir, args.seed)
    (metrics_dir / "class_balance.json").write_text(json.dumps(class_counts, indent=2))
    (metrics_dir / "class_map.json").write_text(json.dumps({"labels": LABELS}, indent=2))
    print("Class balance:", class_counts)

    # Beginner-friendly: always use inverse-frequency class weights.
    # If classes are balanced, weights will be ~1 and have minimal effect.
    counts = np.array([class_counts["left"], class_counts["right"]], dtype=np.float32)
    total = float(np.sum(counts))
    class_weight = {
        0: float(total / (2.0 * max(1.0, counts[0]))),
        1: float(total / (2.0 * max(1.0, counts[1]))),
    }
    print(f"Using class weights (inverse frequency): {class_weight}")

    scratch_train_ds = make_dataset(
        train_df, args.image_size, args.batch_size, augment=True, shuffle=True, normalization="zero_one"
    )
    scratch_val_ds = make_dataset(
        val_df, args.image_size, args.batch_size, augment=False, shuffle=False, normalization="zero_one"
    )
    transfer_train_ds = make_dataset(
        train_df, args.image_size, args.batch_size, augment=True, shuffle=True, normalization="mobilenet_v2"
    )
    transfer_val_ds = make_dataset(
        val_df, args.image_size, args.batch_size, augment=False, shuffle=False, normalization="mobilenet_v2"
    )

    # Scratch CNN
    scratch = build_scratch_model(args.image_size)
    compile_model(scratch, lr=1e-3)
    scratch_params = trainable_params(scratch)
    t0 = time.time()
    scratch_hist, scratch_best_val = train_model(
        scratch,
        scratch_train_ds,
        scratch_val_ds,
        args.scratch_epochs,
        models_dir / "best_scratch.keras",
        class_weight,
    )
    scratch_time = time.time() - t0
    plot_curves(scratch_hist, plots_dir / "scratch")
    scratch_best = tf.keras.models.load_model(models_dir / "best_scratch.keras")
    scratch_m, scratch_p, scratch_r, scratch_f, scratch_cm, scratch_scores, scratch_auc = evaluate_model(
        scratch_best, test_df, args.image_size, args.batch_size, normalization="zero_one"
    )
    plot_confusion_matrix(scratch_cm, LABELS, plots_dir / "scratch_confusion_matrix.png")
    plot_roc_curve(
        test_df["label_idx"].astype(int).to_numpy(),
        scratch_scores,
        plots_dir / "scratch_roc_curve.png",
        title="Scratch CNN ROC curve",
    )

    # Transfer learning manual: freeze then unfreeze
    transfer, base = build_transfer_model(args.image_size)
    base.trainable = False
    compile_model(transfer, lr=1e-3)
    t0 = time.time()
    transfer_h1, transfer_b1 = train_model(
        transfer,
        transfer_train_ds,
        transfer_val_ds,
        args.transfer_head_epochs,
        models_dir / "best_transfer_phase1.keras",
        class_weight,
    )

    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    compile_model(transfer, lr=1e-4)
    transfer_h2, transfer_b2 = train_model(
        transfer,
        transfer_train_ds,
        transfer_val_ds,
        args.transfer_finetune_epochs,
        models_dir / "best_transfer.keras",
        class_weight,
    )
    transfer_time = time.time() - t0
    plot_curves(transfer_h1, plots_dir / "transfer_phase1")
    plot_curves(transfer_h2, plots_dir / "transfer_phase2")
    transfer_best = tf.keras.models.load_model(models_dir / "best_transfer.keras")
    transfer_params = trainable_params(transfer_best)
    transfer_m, transfer_p, transfer_r, transfer_f, transfer_cm, transfer_scores, transfer_auc = evaluate_model(
        transfer_best, test_df, args.image_size, args.batch_size, normalization="mobilenet_v2"
    )
    plot_confusion_matrix(transfer_cm, LABELS, plots_dir / "transfer_confusion_matrix.png")
    plot_roc_curve(
        test_df["label_idx"].astype(int).to_numpy(),
        transfer_scores,
        plots_dir / "transfer_roc_curve.png",
        title="Transfer (MobileNetV2) ROC curve",
    )

    pd.DataFrame({"label": LABELS, "precision": scratch_p, "recall": scratch_r, "f1": scratch_f}).to_csv(
        metrics_dir / "scratch_per_class_metrics.csv", index=False
    )
    pd.DataFrame({"label": LABELS, "precision": transfer_p, "recall": transfer_r, "f1": transfer_f}).to_csv(
        metrics_dir / "transfer_per_class_metrics.csv", index=False
    )

    comparison = pd.DataFrame(
        [
            {
                "model": "scratch_cnn",
                "train_acc_last_epoch": float(scratch_hist["train_acc"][-1]),
                "val_acc_best": float(scratch_best_val),
                "training_time_seconds": float(scratch_time),
                "num_trainable_params": int(scratch_params),
                "test_accuracy": scratch_m["accuracy"],
                "test_precision_macro": scratch_m["precision_macro"],
                "test_recall_macro": scratch_m["recall_macro"],
                "test_f1_macro": scratch_m["f1_macro"],
                "test_roc_auc": float(scratch_auc),
            },
            {
                "model": "transfer_mobilenetv2",
                "train_acc_last_epoch": float(transfer_h2["train_acc"][-1]),
                "val_acc_best": float(max(transfer_b1, transfer_b2)),
                "training_time_seconds": float(transfer_time),
                "num_trainable_params": int(transfer_params),
                "test_accuracy": transfer_m["accuracy"],
                "test_precision_macro": transfer_m["precision_macro"],
                "test_recall_macro": transfer_m["recall_macro"],
                "test_f1_macro": transfer_m["f1_macro"],
                "test_roc_auc": float(transfer_auc),
            },
        ]
    )
    comparison.to_csv(metrics_dir / "comparison_table.csv", index=False)
    (metrics_dir / "summary_metrics.json").write_text(
        json.dumps(
            {
                "labels": LABELS,
                "image_size": args.image_size,
                "normalization": {
                    "scratch": {"scheme": "zero_one", "range": "[0, 1]"},
                    "transfer": {"scheme": "mobilenet_v2_preprocess_input", "range": "[-1, 1]"},
                },
                "scratch": {
                    "best_val_acc": scratch_best_val,
                    "train_time_seconds": scratch_time,
                    "test": scratch_m,
                },
                "transfer": {
                    "best_val_acc": max(transfer_b1, transfer_b2),
                    "train_time_seconds": transfer_time,
                    "test": transfer_m,
                },
            },
            indent=2,
        )
    )

    print("\n=== Final comparison ===")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

