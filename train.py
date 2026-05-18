"""
EcoSort AI — TerraCycle Vision
train.py: Fine-tune EfficientNetV2B0 on a labelled waste dataset.

Usage
-----
    python train.py --data_dir ./data/waste_dataset --epochs 20 --batch 32

Dataset Structure Expected
--------------------------
    data/waste_dataset/
    ├── train/
    │   ├── Plastic/
    │   ├── Paper/
    │   ├── Glass/
    │   ├── Metal/
    │   ├── Organic/
    │   ├── E-Waste/
    │   ├── Hazardous/
    │   └── General Waste/
    └── val/
        └── (same structure)

Recommended Open Datasets
--------------------------
  - TrashNet (GitHub: garythung/trashnet) – 2,527 images, 6 classes
  - TACO Dataset (tacodataset.org) – 1,500+ annotated images
  - WasteNet (HuggingFace: wastedetection) – 12,000+ images, 8 classes
  - Kaggle Waste Classification (asknicedeveloper/garbage-classification)
"""

import argparse
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import WASTE_CATEGORIES

# ── Constants ─────────────────────────────────────────────────────────────────

CLASS_NAMES = list(WASTE_CATEGORIES.keys())   # 8 categories
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS_HEAD = 10    # Phase 1: train classification head only
EPOCHS_FINE = 15    # Phase 2: fine-tune top layers of backbone
LR_HEAD     = 1e-3
LR_FINE     = 1e-5


# ── Data Pipeline ─────────────────────────────────────────────────────────────

def build_data_generators(data_dir: str):
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_ds = train_gen.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        classes=CLASS_NAMES,
        shuffle=True,
    )
    val_ds = val_gen.flow_from_directory(
        os.path.join(data_dir, "val"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        classes=CLASS_NAMES,
        shuffle=False,
    )
    return train_ds, val_ds


# ── Model Builder ─────────────────────────────────────────────────────────────

def build_model(num_classes: int = 8, trainable_backbone: bool = False):
    base = EfficientNetV2B0(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    base.trainable = trainable_backbone

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs, name="EcoSort_EfficientNetV2B0")
    return model, base


# ── Callbacks ─────────────────────────────────────────────────────────────────

def make_callbacks(output_dir: str, phase: str):
    os.makedirs(output_dir, exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, f"ecosort_{phase}_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=os.path.join(output_dir, "logs", phase),
            histogram_freq=1,
        ),
        callbacks.CSVLogger(
            filename=os.path.join(output_dir, f"history_{phase}.csv"),
        ),
    ]


# ── Training Loop ─────────────────────────────────────────────────────────────

def train(data_dir: str, output_dir: str = "./models",
          epochs_head: int = EPOCHS_HEAD, epochs_fine: int = EPOCHS_FINE):

    print("\n" + "="*60)
    print("  EcoSort AI — TerraCycle Vision — Training")
    print("="*60)

    train_ds, val_ds = build_data_generators(data_dir)
    num_classes = len(CLASS_NAMES)
    print(f"\nClasses: {CLASS_NAMES}")
    print(f"Train batches: {len(train_ds)} | Val batches: {len(val_ds)}\n")

    # ── Phase 1: Train head ───────────────────────────────────────────────────
    print("[Phase 1] Training classification head (backbone frozen)…")
    model, base = build_model(num_classes=num_classes, trainable_backbone=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_HEAD),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_head,
        callbacks=make_callbacks(output_dir, "phase1"),
    )

    # ── Phase 2: Fine-tune top backbone layers ────────────────────────────────
    print("\n[Phase 2] Fine-tuning top backbone layers…")
    # Unfreeze top 30 layers of backbone
    for layer in base.layers[-30:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_FINE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_fine,
        callbacks=make_callbacks(output_dir, "phase2"),
    )

    # ── Save final model ──────────────────────────────────────────────────────
    final_path = os.path.join(output_dir, "ecosort_final.keras")
    model.save(final_path)
    print(f"\n✅ Final model saved → {final_path}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n[Evaluation] Running on validation set…")
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"  Val Loss: {loss:.4f}  |  Val Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    return model


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EcoSort AI waste classifier")
    parser.add_argument("--data_dir",  type=str, required=True,  help="Path to dataset root")
    parser.add_argument("--output_dir",type=str, default="./models", help="Where to save models")
    parser.add_argument("--epochs_head", type=int, default=EPOCHS_HEAD)
    parser.add_argument("--epochs_fine", type=int, default=EPOCHS_FINE)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs_head=args.epochs_head,
        epochs_fine=args.epochs_fine,
    )
