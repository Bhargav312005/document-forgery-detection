import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score

import joblib
import os

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
BATCH_SIZE = 16

# =====================
# DATA GENERATOR
# =====================
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = datagen.flow_from_directory(
    "data/casia_split/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

val_gen = datagen.flow_from_directory(
    "data/casia_split/val",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# =====================
# FEATURE EXTRACTOR (EfficientNet)
# =====================
print("Loading EfficientNet for feature extraction...")

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    pooling='avg',
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# =====================
# FEATURE EXTRACTION
# =====================
print("Extracting train features...")
train_features = base_model.predict(train_gen, verbose=1)
train_labels = train_gen.classes

print("Extracting validation features...")
val_features = base_model.predict(val_gen, verbose=1)
val_labels = val_gen.classes

# =====================
# RANDOM FOREST (TUNED)
# =====================
print("Tuning Random Forest...")

rf = RandomForestClassifier(random_state=42)

param_dist = {
    "n_estimators": [200, 300, 500],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

random_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=10,              # increase if you want more accuracy
    cv=3,
    verbose=2,
    n_jobs=-1
)

random_search.fit(train_features, train_labels)

best_rf = random_search.best_estimator_

print("\nBest Parameters:")
print(random_search.best_params_)

# =====================
# VALIDATION PERFORMANCE
# =====================
val_preds = best_rf.predict(val_features)

print("\nValidation Accuracy:", accuracy_score(val_labels, val_preds))

print("\nClassification Report:\n")
print(classification_report(val_labels, val_preds, target_names=["forged", "genuine"]))

# =====================
# SAVE MODEL
# =====================
os.makedirs("models", exist_ok=True)

joblib.dump(best_rf, "models/random_forest_advanced.pkl")

print("\nOptimized Random Forest model saved!")