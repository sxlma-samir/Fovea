import json
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image


@st.cache_data
def load_run_artifacts(metrics_dir: Path):
    summary_path = metrics_dir / "summary_metrics.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            "Missing `results/metrics/summary_metrics.json`. "
            "Run `python run_pipeline.py ...` first."
        )

    summary = json.loads(summary_path.read_text())
    labels = summary["labels"]
    image_size = int(summary["image_size"])
    return labels, image_size


def main():
    st.set_page_config(page_title="Eye-gaze classifier", layout="centered")
    st.title("Eye-gaze direction classifier")

    models_dir = Path("models")
    metrics_dir = Path("results/metrics")

    try:
        labels, image_size = load_run_artifacts(metrics_dir)
    except Exception as e:
        st.error(str(e))
        st.stop()

    best_transfer_path = models_dir / "best_transfer.keras"
    if not best_transfer_path.exists():
        st.warning("`models/best_transfer.keras` not found. Run the pipeline first.")
        st.stop()

    model = tf.keras.models.load_model(best_transfer_path)

    uploaded = st.file_uploader("Upload an eye image", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if uploaded is None:
        st.info("Upload an image to get a gaze-direction prediction.")
        return

    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input image", use_column_width=True)

    arr = np.array(img.resize((image_size, image_size)), dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    probs = model.predict(arr, verbose=0)[0].tolist()

    top_idx = int(np.argmax(probs))
    top_label = labels[top_idx]

    st.subheader(f"Prediction: {top_label}")
    st.write("Class probabilities:")
    for lab, p in zip(labels, probs):
        st.write(f"- {lab}: {p:.4f}")


if __name__ == "__main__":
    main()

