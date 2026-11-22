import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2


# =====================================================
# 1. PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "PlantVillage-Dataset" / "raw" / "color"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "plant_disease_38class.keras"
LABELS_PATH = MODEL_DIR / "class_names_38.json"


# =====================================================
# 2. SETTINGS
# =====================================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42


# =====================================================
# 3. CHECK DATASET
# =====================================================

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found:\n{DATASET_DIR}"
    )

print("\nDataset path:")
print(DATASET_DIR)


# =====================================================
# 4. LOAD DATASET
# =====================================================

print("\nLoading dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)


class_names = train_ds.class_names
num_classes = len(class_names)

print("\nNumber of classes:", num_classes)

print("\nClasses:")
for i, name in enumerate(class_names):
    print(f"{i}: {name}")


# =====================================================
# 5. SAVE CLASS NAMES
# =====================================================

with open(LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=4)

print("\nClass names saved to:")
print(LABELS_PATH)


# =====================================================
# 6. IMPROVE DATA PIPELINE
# =====================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)


# =====================================================
# 7. DATA AUGMENTATION
# =====================================================

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
], name="data_augmentation")


# =====================================================
# 8. MOBILE NET V2
# =====================================================

base_model = MobileNetV2(
    input_shape=IMAGE_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False


# =====================================================
# 9. BUILD MODEL
# =====================================================

inputs = keras.Input(shape=IMAGE_SIZE + (3,))

x = data_augmentation(inputs)

x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.2)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = keras.Model(inputs, outputs)


# =====================================================
# 10. COMPILE
# =====================================================

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


# =====================================================
# 11. SHOW MODEL
# =====================================================

print("\nModel summary:")
model.summary()


# =====================================================
# 12. TRAIN
# =====================================================

print("\n========================================")
print("STARTING TRAINING")
print("========================================\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)


# =====================================================
# 13. SAVE MODEL
# =====================================================

model.save(MODEL_PATH)

print("\n========================================")
print("TRAINING COMPLETE")
print("========================================")

print("\nModel saved to:")
print(MODEL_PATH)

print("\nClass labels saved to:")
print(LABELS_PATH)

print("\nFinal training accuracy:",
      history.history["accuracy"][-1])

print("Final validation accuracy:",
      history.history["val_accuracy"][-1])