import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
BATCH_SIZE = 16

# =====================
# LOAD DATA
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
# LOAD MODEL
# =====================
model = load_model("models/efficientnet_finetuned.keras")

# =====================
# EVALUATE
# =====================
loss, accuracy, auc = model.evaluate(test_gen)

print("\nTest Accuracy: {:.2f}%".format(accuracy * 100))
print("Test AUC: {:.3f}".format(auc))

# =====================
# PREDICTIONS
# =====================
y_pred = model.predict(test_gen)
y_pred = (y_pred > 0.5).astype(int)

y_true = test_gen.classes

# =====================
# REPORT
# =====================
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["forged", "genuine"]))

# =====================
# CONFUSION MATRIX
# =====================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["forged", "genuine"],
            yticklabels=["forged", "genuine"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("EfficientNet Confusion Matrix")
plt.show()