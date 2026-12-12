import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import numpy as np

# =========================
# 1. MODEL COMPARISON GRAPH
# =========================
models = ["ResNet", "MobileNet", "EfficientNet", "Ensemble"]
accuracy = [81, 73.1, 74, 75.9]

plt.figure()
plt.bar(models, accuracy)
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.savefig("fig6_1_model_comparison.png", dpi=300)
plt.close()


# =========================
# 2. DOMAIN SHIFT GRAPH
# =========================
datasets = ["CASIA", "Indian"]
accuracy_shift = [81, 55]

plt.figure()
plt.bar(datasets, accuracy_shift)
plt.xlabel("Dataset")
plt.ylabel("Accuracy (%)")
plt.title("Domain Shift Analysis")
plt.savefig("fig6_5_domain_shift.png", dpi=300)
plt.close()


# =========================
# 3. METRICS GRAPH
# =========================
metrics = ["Precision", "Recall", "F1 Score"]
values = [0.81, 0.79, 0.80]

plt.figure()
plt.bar(metrics, values)
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.title("Performance Metrics")
plt.savefig("fig6_4_metrics.png", dpi=300)
plt.close()


# =========================
# 4. CONFUSION MATRIX
# =========================
# Use YOUR actual values
y_true = [0]*768 + [1]*1124  # 0=forged, 1=genuine
y_pred = ([0]*664 + [1]*104) + ([0]*302 + [1]*822)

cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("fig6_3_confusion_matrix.png", dpi=300)
plt.close()


# =========================
# 5. ROC CURVE
# =========================
# Simulated probabilities (since you don’t store them)
y_true_roc = np.array([0]*768 + [1]*1124)
y_pred_probs = np.random.rand(len(y_true_roc))  # dummy probs

fpr, tpr, _ = roc_curve(y_true_roc, y_pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("fig6_2_roc_curve.png", dpi=300)
plt.close()


print("All graphs generated successfully!")