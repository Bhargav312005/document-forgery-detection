import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

# =====================
# CONFIG
# =====================
IMG_SIZE = 224

RESNET_PATH = "models/resnet_base_highacc.keras"
EFFNET_PATH = "models/efficientnet_finetuned.keras"

# Weights (ResNet stronger → higher weight)
W_RESNET = 0.6
W_EFFNET = 0.4

# =====================
# LOAD MODELS
# =====================
print("Loading models...")
resnet_model = load_model(RESNET_PATH)
effnet_model = load_model(EFFNET_PATH)

# =====================
# PREDICT FUNCTION
# =====================
def predict_ensemble(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)

    # Prepare for ResNet
    resnet_input = np.expand_dims(img_array.copy(), axis=0)
    resnet_input = resnet_preprocess(resnet_input)

    # Prepare for EfficientNet
    effnet_input = np.expand_dims(img_array.copy(), axis=0)
    effnet_input = effnet_preprocess(effnet_input)

    # Predictions
    pred_resnet = resnet_model.predict(resnet_input)[0][0]
    pred_effnet = effnet_model.predict(effnet_input)[0][0]

    # Weighted average
    final_pred = (W_RESNET * pred_resnet) + (W_EFFNET * pred_effnet)

    # Decision
    if final_pred > 0.5:
        label = "GENUINE"
        confidence = final_pred
    else:
        label = "FORGED"
        confidence = 1 - final_pred

    print("\n===== ENSEMBLE RESULT =====")
    print(f"ResNet Prediction: {pred_resnet:.4f}")
    print(f"EfficientNet Prediction: {pred_effnet:.4f}")
    print(f"Final Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")

# =====================
# MAIN
# =====================
if __name__ == "__main__":
    img_path = input("Enter image path: ")
    predict_ensemble(img_path)