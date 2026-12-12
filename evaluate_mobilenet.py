import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ======================
# CONFIG
# ======================
IMG_SIZE = 224
BATCH_SIZE = 16

# ======================
# LOAD TEST DATA
# ======================
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

test_gen = test_datagen.flow_from_directory(
    "data/casia_split/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# ======================
# LOAD MODEL
# ======================
model = load_model("models/mobilenet_finetuned.keras")

# ======================
# EVALUATE
# ======================
loss, accuracy, auc = model.evaluate(test_gen)

print("\nTest Accuracy: {:.2f}%".format(accuracy * 100))
print("Test AUC: {:.3f}".format(auc))

# ======================
# PREDICTIONS
# ======================
pred_probs = model.predict(test_gen)
predictions = (pred_probs > 0.5).astype(int).flatten()

true_labels = test_gen.classes

print("\nClassification Report:")
print(classification_report(true_labels, predictions, target_names=["forged", "genuine"]))

# ======================
# CONFUSION MATRIX
# ======================
cm = confusion_matrix(true_labels, predictions)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["forged", "genuine"],
            yticklabels=["forged", "genuine"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("MobileNetV2 Confusion Matrix")
plt.show()
