import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
BATCH_SIZE = 16

# =====================
# LOAD LOCKED MODEL
# =====================
model = load_model("models/resnet_casia_general.keras")

# =====================
# LOAD TEST DATA
# =====================
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

test_gen = test_datagen.flow_from_directory(
    "data/casia_split/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# =====================
# EVALUATE
# =====================
test_loss, test_acc, test_auc = model.evaluate(test_gen)
print("\nTest Accuracy:", round(test_acc * 100, 2), "%")
print("Test AUC:", round(test_auc, 4))

# =====================
# PREDICTIONS
# =====================
pred_probs = model.predict(test_gen)
pred_classes = (pred_probs > 0.5).astype("int32")

true_classes = test_gen.classes
class_labels = list(test_gen.class_indices.keys())

# =====================
# CLASSIFICATION REPORT
# =====================
print("\nClassification Report:")
print(classification_report(true_classes, pred_classes, target_names=class_labels))

# =====================
# CONFUSION MATRIX
# =====================
cm = confusion_matrix(true_classes, pred_classes)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()