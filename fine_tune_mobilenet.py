import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20

# =====================
# DATA
# =====================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(
    "data/casia_split/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_gen = val_datagen.flow_from_directory(
    "data/casia_split/val",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# =====================
# LOAD BASE MODEL
# =====================
model = load_model("models/mobilenet_base.keras")

# =====================
# UNFREEZE LAST LAYERS
# =====================
model.trainable = True

# Freeze early layers, unfreeze deeper ones
for layer in model.layers[:-80]:
    layer.trainable = False

# =====================
# COMPILE
# =====================
model.compile(
    optimizer=Adam(1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# =====================
# CALLBACKS
# =====================
os.makedirs("models", exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_auc', patience=3, factor=0.3, mode='max'),
    ModelCheckpoint(
        "models/mobilenet_finetuned.keras",
        monitor='val_auc',
        save_best_only=True,
        mode='max'
    )
]

# =====================
# TRAIN
# =====================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("MobileNet fine-tuning complete.")
