import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("model/carelens_model.h5")

classes = ["Normal", "Cataract", "Glaucoma", "Diabetic Retinopathy"]

def predict_image(img_path):
    img = Image.open(img_path).resize((224,224))
    img = np.array(img) / 255.0
    img = img.reshape(1,224,224,3)

    prediction = model.predict(img)
    return classes[np.argmax(prediction)]
