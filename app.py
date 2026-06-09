import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
model = load_model("model.h5")

st.title("Lung Cancer Detection System 🫁")

uploaded_file = st.file_uploader("Upload Lung X-ray Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocessing
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    prediction = model.predict(img)[0][0]

    # 👉 Show raw prediction (IMPORTANT)
    st.write("Prediction value:", prediction)

    # 👉 Result
    if prediction < 0.5:
        st.error(f"⚠️ Lung Cancer Detected ({(1-prediction)*100:.2f}%)")
    else:
        st.success(f"✅ Normal Lung ({prediction*100:.2f}%)")