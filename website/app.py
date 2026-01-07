#✅ PART 4 — Create Website (Streamlit)

#Inside website/app.py, paste this:

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

eye_model = tf.keras.models.load_model("../model/eye_model.h5")
drowsy_model = tf.keras.models.load_model("../model/drowsy_model.h5")

st.title("CareLens AI 👁️")
st.subheader("Eye Disease + Drowsiness Detection")

uploaded = st.file_uploader("Upload an image of the eye or face", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image")

    # Eye disease prediction
    eye_img = img.resize((128, 128))
    eye_pred = eye_model.predict(np.expand_dims(np.array(eye_img)/255, axis=0))
    eye_class = np.argmax(eye_pred)

    # Drowsiness prediction
    d_img = img.resize((64, 64))
    d_pred = drowsy_model.predict(np.expand_dims(np.array(d_img)/255, axis=0))
    d_class = np.argmax(d_pred)

    st.write("### 🩺 Eye Disease Result:")
    st.write(f"Prediction class index: {eye_class}")

    st.write("### 😴 Drowsiness Result:")
    st.write("Eyes Open" if d_class == 0 else "Eyes Closed")