import streamlit as st
from PIL import Image
import numpy as np
from inference import CRNNPredictor

st.title("✍️ Handwritten OCR System")

st.write(
    "Upload an image containing handwritten text and the model will convert it into digital text."
)

@st.cache_resource
def load_predictor() -> CRNNPredictor:
    return CRNNPredictor(model_path="best_model.pth", vocab_path="vocab.txt")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert image to numpy
    img = np.array(image)

    predictor = load_predictor()
    result = predictor.predict_page(img)

    st.subheader("Detected Text")
    st.write(result)