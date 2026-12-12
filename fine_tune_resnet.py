import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input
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
train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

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
model = load_model("models/resnet_base_highacc.keras")

# =====================
# UNFREEZE LAST 140 LAYERS
# =====================
for layer in model.layers:
    layer.trainable = True

for layer in model.layers[:-140]:
    layer.trainable = False

# =====================
# COMPILE
# =====================
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# =====================
# CALLBACKS
# =====================
callbacks = [
    EarlyStopping(
        monitor='val_auc',
        patience=5,
        restore_best_weights=True,
        mode='max'
    ),
    ReduceLROnPlateau(
        monitor='val_auc',
        patience=3,
        factor=0.3,
        mode='max'
    ),
    ModelCheckpoint(
        "models/resnet_finetuned_highacc.keras",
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

print("High-accuracy fine-tuning complete.")