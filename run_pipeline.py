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
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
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


def make_dataset(df: pd.DataFrame, image_size: int, batch_size: int, augment: bool, shuffle: bool) -> tf.data.Dataset:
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
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image) #scale to -1,1 so mobilenet can understand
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

#def build_transfer_model()

#def compile_model()

#def train_model()

#def evaluate_model()