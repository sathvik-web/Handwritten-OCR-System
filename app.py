import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch
import easyocr

from src.preprocess import preprocess_image
from src.segmentation import segment_lines

st.set_page_config(
    page_title="VisionOCR AI",
    page_icon="✍️",
    layout="wide"
)

st.title("VisionOCR AI ✍️")
st.write(
    "Upload handwritten images and convert them into digital text using AI OCR models."
)

# Sidebar
st.sidebar.title("OCR Settings")

model_choice = st.sidebar.radio(
    "Choose OCR Engine",
    ["TrOCR Transformer", "EasyOCR Lightweight"]
)

denoise_strength = st.sidebar.slider(
    "Denoise Strength",
    0,
    5,
    1
)

use_preprocessed = st.sidebar.checkbox(
    "Use Image Preprocessing",
    True
)

uploaded_file = st.file_uploader(
    "Upload Handwritten Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, width="stretch")

    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    processed = preprocess_image(
        image_bgr,
        denoise_strength=denoise_strength
    )

    with col2:
        st.subheader("Preprocessed Image")
        st.image(processed, width="stretch", channels="GRAY")

    if st.button("Run OCR"):

        full_text = ""

        ocr_input = processed if use_preprocessed else image_np

        # ---------- TROCR ----------
        if model_choice == "TrOCR Transformer":

            from transformers import (
                TrOCRProcessor,
                VisionEncoderDecoderModel
            )

            from PIL import Image as PILImage

            device = "cuda" if torch.cuda.is_available() else "cpu"

            @st.cache_resource
            def load_trocr():

                processor = TrOCRProcessor.from_pretrained(
                    "microsoft/trocr-base-handwritten"
                )

                model = VisionEncoderDecoderModel.from_pretrained(
                    "microsoft/trocr-base-handwritten"
                ).to(device)

                return processor, model

            processor, model = load_trocr()

            def run_trocr(img):

                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

                pil = PILImage.fromarray(img)

                pixel = processor(
                    images=pil,
                    return_tensors="pt"
                ).pixel_values.to(device)

                ids = model.generate(pixel)

                text = processor.batch_decode(
                    ids,
                    skip_special_tokens=True
                )[0]

                return text

            with st.spinner("Running TrOCR model..."):

                lines = segment_lines(ocr_input)

                if not lines:
                    lines = [ocr_input]

                results = []

                progress = st.progress(0)

                for i, line in enumerate(lines):

                    results.append(run_trocr(line))

                    progress.progress((i + 1) / len(lines))

                full_text = "\n".join(results)

        # ---------- EASYOCR ----------
        else:

            @st.cache_resource
            def load_easyocr():
                return easyocr.Reader(
                    ['en'],
                    gpu=torch.cuda.is_available()
                )

            reader = load_easyocr()

            with st.spinner("Running EasyOCR..."):

                results = reader.readtext(
                    ocr_input,
                    paragraph=True
                )

                results = sorted(
                    results,
                    key=lambda r: r[0][0][1]
                )

                full_text = "\n".join([r[1] for r in results])

        # ---------- RESULTS ----------

        st.success("OCR Completed")

        edited_text = st.text_area(
            "Extracted Text",
            full_text,
            height=300
        )

        st.download_button(
            "Download Text",
            edited_text,
            file_name="ocr_output.txt"
        )

else:

    st.info(
        "Upload a handwritten image to start OCR."
    )