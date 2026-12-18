"""Streamlit app for African vs. Asian elephant classification (saved Xception model)."""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess
from tensorflow.keras.models import load_model

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "elephant_model_xc.h5"
CLASS_INDICES_PATH = APP_DIR / "class_indices.json"
IMAGE_SIZE = (299, 299)


@st.cache_resource
def load_artifacts():
    """Load the saved Xception Keras model and class index mapping."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH.name}")
    if not CLASS_INDICES_PATH.is_file():
        raise FileNotFoundError(f"Missing class indices file: {CLASS_INDICES_PATH.name}")

    model = load_model(MODEL_PATH, compile=False)

    with CLASS_INDICES_PATH.open("r", encoding="utf-8") as f:
        class_indices = json.load(f)

    idx_to_class = {int(idx): label for label, idx in class_indices.items()}
    return model, idx_to_class


def preprocess_image(pil_img: Image.Image, mode: str) -> np.ndarray:
    """Convert to RGB, resize to 299x299, and apply the selected normalization."""
    rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    resized = rgb_img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if mode == "xception":
        arr = xception_preprocess(arr)
    else:
        arr = arr / 255.0

    return np.expand_dims(arr, axis=0)


def main():
    st.set_page_config(page_title="Elephant Classifier (Xception)", layout="centered")

    st.title("Elephant Classifier (Xception)")
    st.write(
        "Upload an elephant photo to predict whether it is an **African** or "
        "**Asian** elephant using `elephant_model_xc.h5`."
    )

    prep_choice = st.sidebar.radio(
        "Input preprocessing",
        options=["Rescale 1/255 (default)", "Xception preprocess_input (-1 to 1)"],
        index=0,
        help=(
            "The visible notebook training cell applies rescale=1./255 to Xception "
            "even though xception.preprocess_input is imported. Switch here if your "
            "saved .h5 model was trained with preprocess_input instead."
        ),
    )
    prep_mode = "xception" if "preprocess_input" in prep_choice else "rescale"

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

    batch = preprocess_image(display_img, mode=prep_mode)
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
