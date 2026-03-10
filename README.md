# Handwritten OCR System

This project is a Handwritten OCR System that uses a CRNN (CNN + BiLSTM + CTC) architecture to recognize text from scanned handwritten documents.

## Features
- **Image Preprocessing**: Grayscale conversion, denoising, thresholding, and skew correction.
- **Deep Learning Model**: CRNN for sequence-to-sequence text recognition.
- **Web Interface**: A Streamlit app to upload images and view OCR results.
- **Evaluation**: Metrics like CER and WER included.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate synthetic data and train a stronger baseline model:
   ```bash
   python run.py --epochs 20 --samples 2500 --img_width 256 --skip_app
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Notes
- In the app, pick `Custom CRNN (trained)` to use your local trained model (`best_model.pth` + `vocab.txt`).
- You can also choose TrOCR or EasyOCR for comparison.
