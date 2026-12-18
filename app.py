"""Streamlit app for African vs. Asian elephant classification (MobileNetV2)."""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model

APP_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = APP_DIR / "best_mobilenetv2.weights.h5"
CLASS_INDICES_PATH = APP_DIR / "class_indices.json"
IMAGE_SIZE = (224, 224)


@st.cache_resource
def load_artifacts():
    """Rebuild the tuned MobileNetV2 classifier and load saved weights and labels."""
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Missing weights file: {WEIGHTS_PATH.name}")
    if not CLASS_INDICES_PATH.is_file():
        raise FileNotFoundError(f"Missing class indices file: {CLASS_INDICES_PATH.name}")

    with CLASS_INDICES_PATH.open("r", encoding="utf-8") as f:
        class_indices = json.load(f)

    idx_to_class = {int(idx): label for label, idx in class_indices.items()}
    num_classes = len(idx_to_class)

    # weights=None avoids downloading ImageNet weights before loading local weights
    base = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights=None,
    )
    base.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    # Matches the best KerasTuner hyperparameters (dense_units=256, dropout_rate=0.3)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    model.load_weights(WEIGHTS_PATH)

    return model, idx_to_class


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """Convert an image to RGB, resize to 224x224, and scale pixels to [0, 1]."""
    rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = rgb_img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def main():
    st.set_page_config(page_title="Elephant Classifier", layout="centered")

    st.title("Elephant Classifier")
    st.write(
        "Upload an elephant photo to predict whether it is an **African** or "
        "**Asian** elephant (tuned MobileNetV2 model)."
    )

    try:
        model, idx_to_class = load_artifacts()
    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Choose an elephant image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        return

    try:
        pil_img = Image.open(uploaded_file)
        pil_img.load()
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be opened as a valid image.")
        st.stop()

    display_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    st.image(display_img, caption="Uploaded image", use_container_width=True)

    batch = preprocess_image(display_img)
    with st.spinner("Running prediction..."):
        probs = model.predict(batch, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_class = idx_to_class[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0

    st.subheader(f"Prediction: **{pred_class}**")
    st.write(f"Model confidence (softmax probability): **{confidence:.2f}%**")

    st.markdown("**Class probabilities**")
    for idx in sorted(idx_to_class):
        label = idx_to_class[idx]
        p = float(probs[idx])
        st.progress(min(max(p, 0.0), 1.0), text=f"{label}: {p * 100.0:.2f}%")

    st.caption(
        "Note: Confidence reflects the model's predicted probability, not guaranteed "
        "accuracy on a given photo. Results vary with lighting, angle, and image quality."
    )


if __name__ == "__main__":
    main()
