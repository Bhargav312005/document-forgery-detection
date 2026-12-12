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
BATCH_SIZE = 16
EPOCHS = 10

# =====================
# LOAD PRETRAINED MODEL
# =====================
model = load_model("models/resnet_base_highacc.keras")

# =====================
# FREEZE MOST LAYERS
# =====================
for layer in model.layers[:-50]:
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
# DATA
# =====================
train_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
    "data_indian/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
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
    EarlyStopping(monitor='val_auc', patience=4, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_auc', patience=2, factor=0.3, mode='max'),
    ModelCheckpoint("models/resnet_indian.keras",
                    monitor='val_auc',
                    save_best_only=True,
                    mode='max')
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

print("Phase 2 (Indian dataset) training complete!")