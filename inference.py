import os
from typing import Optional

import cv2
import numpy as np
import torch

from src.model import CRNN
from src.preprocess import preprocess_image
from src.segmentation import segment_lines
from src.utils import LabelEncoder


class CRNNPredictor:
    def __init__(
        self,
        model_path: str = "best_model.pth",
        vocab_path: str = "vocab.txt",
        img_height: int = 32,
        img_width: int = 256,
        device: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
            ckpt_vocab = checkpoint.get("vocab", "")
            self.img_height = int(checkpoint.get("img_height", img_height))
            self.img_width = int(checkpoint.get("img_width", img_width))
        else:
            state_dict = checkpoint
            ckpt_vocab = ""
            self.img_height = img_height
            self.img_width = img_width

        if ckpt_vocab:
            vocab = ckpt_vocab
        else:
            if not os.path.exists(vocab_path):
                raise FileNotFoundError(f"Vocab file not found: {vocab_path}")
            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab = f.read().strip()

        self.encoder = LabelEncoder(vocab)
        num_classes = len(self.encoder.characters) + 1
        self.model = CRNN(img_height=self.img_height, num_classes=num_classes).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _resize_and_pad(self, gray_image: np.ndarray) -> np.ndarray:
        h, w = gray_image.shape
        if h <= 0 or w <= 0:
            return np.ones((self.img_height, self.img_width), dtype=np.uint8) * 255

        scale = self.img_height / float(h)
        new_w = max(1, int(w * scale))
        resized = cv2.resize(gray_image, (new_w, self.img_height), interpolation=cv2.INTER_AREA)

        if new_w < self.img_width:
            canvas = np.ones((self.img_height, self.img_width), dtype=np.uint8) * 255
            canvas[:, :new_w] = resized
            return canvas

        return resized[:, : self.img_width]

    def _to_model_tensor(self, image: np.ndarray) -> torch.Tensor:
        gray = image
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        normalized = self._resize_and_pad(gray).astype(np.float32) / 255.0
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device)

    def predict_line(self, image: np.ndarray, apply_preprocess: bool = True) -> str:
        if apply_preprocess:
            image = preprocess_image(image)

        input_tensor = self._to_model_tensor(image)
        with torch.no_grad():
            logits = self.model(input_tensor)
        return self.encoder.decode_greedy(logits)[0]

    def predict_page(self, image: np.ndarray, apply_preprocess: bool = True) -> str:
        lines = segment_lines(image)
        if not lines:
            lines = [image]

        preds = []
        for line in lines:
            pred = self.predict_line(line, apply_preprocess=apply_preprocess)
            if pred.strip():
                preds.append(pred)
        return "\n".join(preds)
