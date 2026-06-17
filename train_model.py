import tensorflow as tf
from tensorflow.keras import layers, models


# ==========================================
# Settings
# ==========================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


# ==========================================
# Load Dataset
# ==========================================

train_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_data.class_names
print("Classes:", class_names)


# ==========================================
# Dataset Performance Optimization
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_data = (
    train_data
    .cache()
    .shuffle(1000)
    .prefetch(buffer_size=AUTOTUNE)
)

val_data = (
    val_data
    .cache()
    .prefetch(buffer_size=AUTOTUNE)
)


# ==========================================
# Build Base Model
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False


# ==========================================
# Build Full Model
# ==========================================

model = models.Sequential([

    # Preprocessing
    layers.Rescaling(1.0 / 255),

    # Data Augmentation
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),

    # Transfer Learning Base
    base_model,

    # Classification Head
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dense(len(class_names), activation="softmax")
])


# ==========================================
# Compile Model
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# Phase 1 - Train Classifier Head
# ==========================================

print("\n--- Phase 1: Training Head ---")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)


# ==========================================
# Phase 2 - Fine Tuning
# ==========================================

print("\n--- Phase 2: Fine-tuning ---")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)


# ==========================================
# Save Model
# ==========================================

model.save("trash_model.keras")

print("\nModel Saved Successfully!")
print(
    f"Final Val Accuracy: "
    f"{max(history_fine.history['val_accuracy']) * 100:.2f}%"
)