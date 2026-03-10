import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch
import os

from inference import CRNNPredictor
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
    ["Custom CRNN (trained)", "TrOCR Transformer", "EasyOCR Lightweight"]
)

use_line_segmentation = st.sidebar.checkbox(
    "Segment Into Text Lines",
    True
)

model_path = st.sidebar.text_input("CRNN model path", "best_model.pth")
vocab_path = st.sidebar.text_input("CRNN vocab path", "vocab.txt")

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

        # ---------- CUSTOM CRNN ----------
        if model_choice == "Custom CRNN (trained)":

            @st.cache_resource
            def load_crnn(model_fp: str, vocab_fp: str):
                if not os.path.exists(model_fp):
                    raise FileNotFoundError(
                        f"Model file not found: {model_fp}. Run training first via run.py or src/train.py."
                    )
                return CRNNPredictor(model_path=model_fp, vocab_path=vocab_fp)

            with st.spinner("Running custom CRNN model..."):
                try:
                    predictor = load_crnn(model_path, vocab_path)
                    if use_line_segmentation:
                        lines = segment_lines(ocr_input)
                        if not lines:
                            lines = [ocr_input]

                        results = []
                        progress = st.progress(0)
                        for i, line in enumerate(lines):
                            results.append(predictor.predict_line(line, apply_preprocess=use_preprocessed))
                            progress.progress((i + 1) / len(lines))
                        full_text = "\n".join(results)
                    else:
                        full_text = predictor.predict_page(
                            ocr_input,
                            apply_preprocess=use_preprocessed,
                        )
                except Exception as e:
                    st.error(str(e))
                    st.stop()

        # ---------- TROCR ----------
        elif model_choice == "TrOCR Transformer":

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
                import easyocr
                return easyocr.Reader(['en'], gpu=torch.cuda.is_available())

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