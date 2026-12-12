import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# ========= CONFIG =========
IMG_SIZE = 224
MODEL_PATH = "models/mobilenet_finetuned.keras"

# ========= LOAD MODEL =========
model = load_model(MODEL_PATH)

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

    print("\n===== MobileNet Prediction =====")
    print("Prediction:", label)
    print("Confidence: {:.2f}%".format(confidence * 100))


if __name__ == "__main__":
    img_path = input("Enter image path: ")

    if os.path.exists(img_path):
        predict_image(img_path)
    else:
        print("Invalid file path.")