import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
MODEL_PATH = "models/efficientnet_finetuned.keras"

# =====================
# LOAD MODEL
# =====================
model = load_model(MODEL_PATH)

# =====================
# PREDICT FUNCTION
# =====================
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        label = "GENUINE"
        confidence = prediction
    else:
        label = "FORGED"
        confidence = 1 - prediction

    print("\n===== EfficientNet Prediction =====")
    print("Prediction:", label)
    print("Confidence: {:.2f}%".format(confidence * 100))


# =====================
# MAIN
# =====================
if __name__ == "__main__":
    img_path = input("Enter image path: ")
    predict_image(img_path)