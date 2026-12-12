import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

model = tf.keras.models.load_model("models/resnet_finetuned_highacc.keras")

img_path = sys.argv[1]

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = preprocess_input(img_array)
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]

if prediction > 0.5:
    print("FORGED DOCUMENT")
else:
    print("GENUINE DOCUMENT")