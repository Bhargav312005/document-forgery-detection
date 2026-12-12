import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import os

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
BATCH_SIZE = 8          # smaller batch (better for small data)
EPOCHS = 20

# =====================
# LOAD MODEL
# =====================
model = load_model("models/resnet_base_highacc.keras")

# =====================
# UNFREEZE MORE LAYERS
# =====================
model.trainable = True

for layer in model.layers[:-20]:   # train more layers now
    layer.trainable = False

# =====================
# COMPILE (LOW LR)
# =====================
model.compile(
    optimizer=Adam(1e-6),   # VERY IMPORTANT (small dataset)
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# =====================
# DATA AUGMENTATION (CRITICAL)
# =====================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.1,
    brightness_range=[0.8, 1.2],
    horizontal_flip=False
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(
    "data_indian/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_gen = val_datagen.flow_from_directory(
    "data_indian/val",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# =====================
# CALLBACKS
# =====================
os.makedirs("models", exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_auc', patience=3, factor=0.3, mode='max'),
    ModelCheckpoint(
        "models/resnet_indian_improved.keras",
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

print("Improved Indian training complete!")