import streamlit as st
from PIL import Image
import numpy as np

st.title("✍️ Handwritten OCR System")

st.write(
    "Upload an image containing handwritten text and the model will convert it into digital text."
)

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert image to numpy
    img = np.array(image)

    # Call your OCR pipeline
    # Example: run.py or model inference
    from run import predict

    result = predict(img)

    st.subheader("Detected Text")
    st.write(result)