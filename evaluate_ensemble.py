import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
BATCH_SIZE = 16

RESNET_PATH = "models/resnet_base_highacc.keras"
EFFNET_PATH = "models/efficientnet_finetuned.keras"

W_RESNET = 0.7   # give more weight to stronger model
W_EFFNET = 0.3

# =====================
# LOAD MODELS
# =====================
print("Loading models...")
resnet_model = load_model(RESNET_PATH)
effnet_model = load_model(EFFNET_PATH)

# =====================
# LOAD TEST DATA
# =====================
test_gen = ImageDataGenerator().flow_from_directory(
    "data/casia_split/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# =====================
# PREDICTIONS
# =====================
y_true = test_gen.classes
y_pred_probs = []

print("Running ensemble predictions...")

for i in range(len(test_gen)):
    batch_images, _ = test_gen[i]

    # ResNet input
    resnet_input = resnet_preprocess(batch_images.copy())

    # EfficientNet input
    effnet_input = effnet_preprocess(batch_images.copy())

    # Predictions
    pred_resnet = resnet_model.predict(resnet_input, verbose=0)
    pred_effnet = effnet_model.predict(effnet_input, verbose=0)

    # Weighted average
    final_pred = (W_RESNET * pred_resnet) + (W_EFFNET * pred_effnet)

    y_pred_probs.extend(final_pred.flatten())

# =====================
# FINAL METRICS
# =====================
y_pred_probs = np.array(y_pred_probs)
y_pred = (y_pred_probs > 0.5).astype(int)

accuracy = accuracy_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_pred_probs)

print("\n===== ENSEMBLE RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"AUC: {auc:.3f}")

# =====================
# REPORT
# =====================
print("\nClassification Report:\n")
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
plt.title("Ensemble Confusion Matrix")
plt.show()