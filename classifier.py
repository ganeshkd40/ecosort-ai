"""
EcoSort AI — TerraCycle Vision
Classifier: EfficientNetV2B0 backbone with waste-stream mapping
"""

import numpy as np
from PIL import Image
import streamlit as st
from config import IMAGENET_TO_WASTE, WASTE_CATEGORIES, MODEL_CONFIG

# ── Lazy-load heavy deps ──────────────────────────────────────────────────────

def _load_tf():
    import tensorflow as tf
    return tf

def _load_keras_app():
    from tensorflow.keras.applications import EfficientNetV2B0
    from tensorflow.keras.applications.efficientnet_v2 import (
        preprocess_input, decode_predictions
    )
    return EfficientNetV2B0, preprocess_input, decode_predictions


# ── Model Singleton ───────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    """Load EfficientNetV2B0 with ImageNet weights (cached across sessions)."""
    EfficientNetV2B0, _, _ = _load_keras_app()
    model = EfficientNetV2B0(
        weights=MODEL_CONFIG["weights"],
        include_top=True,
    )
    return model


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """Resize → preprocess → batch dim."""
    _, preprocess_input, _ = _load_keras_app()
    img = pil_image.convert("RGB").resize(MODEL_CONFIG["input_size"])
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ── Prediction Pipeline ───────────────────────────────────────────────────────

def predict(pil_image: Image.Image) -> dict:
    """
    Run full classification pipeline.

    Returns
    -------
    dict with keys:
        waste_category   : str
        confidence       : float  (0-1)
        recyclable       : bool
        imagenet_label   : str
        imagenet_conf    : float
        top5             : list[dict]  — top ImageNet predictions
        disposal_tip     : str
        co2_saved        : float  (kg per item)
        category_info    : dict
    """
    tf = _load_tf()
    _, _, decode_predictions = _load_keras_app()

    model = load_model()
    x = preprocess_image(pil_image)

    preds = model.predict(x, verbose=0)
    decoded = decode_predictions(preds, top=MODEL_CONFIG["top_k"])[0]

    # ── Map top prediction to waste category ──────────────────────────────────
    waste_cat, best_label, best_conf = _map_to_waste(decoded)
    cat_info = WASTE_CATEGORIES[waste_cat]

    # Build top-5 list with waste mapping
    top5 = []
    for _, label, conf in decoded:
        mapped = IMAGENET_TO_WASTE.get(label, None)
        top5.append({
            "imagenet_label": label.replace("_", " ").title(),
            "confidence": float(conf),
            "waste_category": mapped if mapped else "General Waste",
        })

    return {
        "waste_category": waste_cat,
        "confidence": float(best_conf),
        "recyclable": cat_info["recyclable"],
        "imagenet_label": best_label.replace("_", " ").title(),
        "imagenet_conf": float(best_conf),
        "top5": top5,
        "disposal_tip": cat_info["disposal"],
        "co2_saved": cat_info["co2_saved_kg"],
        "category_info": cat_info,
    }


def _map_to_waste(decoded_preds) -> tuple[str, str, float]:
    """
    Walk top-k predictions and return the first matched waste category.
    Falls back to 'General Waste' with the top prediction's label.
    """
    for _, label, conf in decoded_preds:
        if label in IMAGENET_TO_WASTE:
            return IMAGENET_TO_WASTE[label], label, conf

    # No mapping → heuristic fallback using label keywords
    top_label = decoded_preds[0][1]
    top_conf = float(decoded_preds[0][2])
    fallback = _keyword_fallback(top_label)
    return fallback, top_label, top_conf


def _keyword_fallback(label: str) -> str:
    """Keyword-based heuristic when ImageNet label isn't in our mapping."""
    label = label.lower()
    organic_kw = {"fruit", "vegetable", "food", "plant", "leaf", "flower",
                  "grass", "tree", "wood", "meat", "fish", "egg"}
    plastic_kw = {"bottle", "container", "bag", "bucket", "tub", "box"}
    metal_kw   = {"can", "tin", "steel", "iron", "wire", "pipe"}
    paper_kw   = {"paper", "book", "card", "envelope", "box", "carton"}
    glass_kw   = {"glass", "jar", "vase", "cup", "mug", "bowl"}
    ewaste_kw  = {"phone", "laptop", "computer", "cable", "electronic",
                  "battery", "screen", "keyboard", "circuit"}
    hazard_kw  = {"chemical", "paint", "oil", "fuel", "gas", "spray",
                  "medicine", "pill", "syringe"}

    for kw in organic_kw:
        if kw in label: return "Organic"
    for kw in plastic_kw:
        if kw in label: return "Plastic"
    for kw in metal_kw:
        if kw in label: return "Metal"
    for kw in paper_kw:
        if kw in label: return "Paper"
    for kw in glass_kw:
        if kw in label: return "Glass"
    for kw in ewaste_kw:
        if kw in label: return "E-Waste"
    for kw in hazard_kw:
        if kw in label: return "Hazardous"

    return "General Waste"


# ── Fine-tuning Recipe (reference — not called at runtime) ────────────────────

def build_finetune_model(num_classes: int = 8):
    """
    Build a fine-tunable EfficientNetV2B0 for the 8 waste categories.
    Call model.fit() with your labelled waste dataset to get production accuracy.

    Dataset suggestion: TrashNet, TACO, or WasteNet on HuggingFace.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import EfficientNetV2B0

    base = EfficientNetV2B0(weights="imagenet", include_top=False,
                            input_shape=(224, 224, 3))
    base.trainable = False  # Phase 1: train head only

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
