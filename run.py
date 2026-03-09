import streamlit as st
from PIL import Image
import numpy as np

st.title("✍️ Handwritten OCR System")

st.write("Upload an image and the model will detect handwritten text.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = np.array(image)

    # TEMP DEMO (until we connect model)
    import pytesseract
    text = pytesseract.image_to_string(img)

    st.subheader("Detected Text")
    st.write(text)