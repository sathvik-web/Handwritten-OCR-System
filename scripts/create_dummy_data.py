import argparse
import os
import random
import string
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COMMON_WORDS = [
    "hello", "world", "sample", "project", "model", "training", "vision", "handwritten",
    "system", "streamlit", "python", "network", "line", "word", "text", "reader",
    "document", "note", "image", "scan", "school", "college", "science", "history",
    "weather", "morning", "evening", "friend", "family", "travel", "market", "office",
    "meeting", "invoice", "number", "address", "street", "country", "city", "report",
    "quality", "better", "faster", "accuracy", "result", "correct", "random", "dataset",
    "engine", "recognition", "future", "present", "simple", "advanced", "digital", "paper"
]


def create_directory(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def discover_fonts() -> list[str]:
    candidates = []
    windows_fonts = Path("C:/Windows/Fonts")
    if windows_fonts.exists():
        for name in [
            "arial.ttf",
            "calibri.ttf",
            "times.ttf",
            "timesbd.ttf",
            "cour.ttf",
            "consola.ttf",
            "cambria.ttc",
            "georgia.ttf",
            "tahoma.ttf",
            "verdana.ttf",
            "segoeui.ttf",
        ]:
            fp = windows_fonts / name
            if fp.exists():
                candidates.append(str(fp))
    return candidates


def random_text(max_words: int = 3) -> str:
    if random.random() < 0.25:
        token_len = random.randint(3, 10)
        return "".join(random.choices(string.ascii_lowercase + string.digits, k=token_len))

    words = random.randint(1, max_words)
    selected = random.choices(COMMON_WORDS, k=words)
    if random.random() < 0.2:
        selected.append(str(random.randint(1, 9999)))
    return " ".join(selected)


def apply_augmentations(image: np.ndarray) -> np.ndarray:
    h, w = image.shape

    # Random affine rotation/translation.
    if random.random() < 0.9:
        angle = random.uniform(-7.0, 7.0)
        tx = random.uniform(-0.03, 0.03) * w
        ty = random.uniform(-0.06, 0.06) * h
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        image = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    # Mild blur to mimic scanner/camera softness.
    if random.random() < 0.4:
        k = random.choice([3, 5])
        image = cv2.GaussianBlur(image, (k, k), random.uniform(0.3, 1.2))

    # Add gaussian noise without uint8 overflow.
    if random.random() < 0.8:
        sigma = random.uniform(4.0, 14.0)
        noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return image


def generate_image(text: str, width: int, height: int, fonts: list[str]) -> np.ndarray:
    background = random.randint(238, 255)
    img = Image.new("L", (width, height), color=background)
    draw = ImageDraw.Draw(img)

    font_size = random.randint(int(height * 0.45), int(height * 0.75))
    if fonts:
        font_path = random.choice(fonts)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except OSError:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Left-biased placement helps CTC learn variable-length prefixes.
    x = random.randint(2, max(2, width - text_w - 2)) if text_w < width - 4 else 2
    y = max(1, (height - text_h) // 2 + random.randint(-2, 2))

    ink = random.randint(5, 60)
    stroke_width = random.choice([0, 0, 1])
    draw.text((x, y), text, fill=ink, font=font, stroke_width=stroke_width, stroke_fill=ink)

    img_np = np.array(img)
    img_np = apply_augmentations(img_np)
    return img_np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data/dummy")
    parser.add_argument("--num_samples", type=int, default=2500)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--max_words", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    create_directory(args.output_dir)
    labels_file = os.path.join(args.output_dir, "labels.txt")
    fonts = discover_fonts()

    with open(labels_file, "w", encoding="utf-8") as f:
        for i in range(args.num_samples):
            text = random_text(max_words=args.max_words)
            filename = f"sample_{i:05d}.png"
            filepath = os.path.join(args.output_dir, filename)

            img = generate_image(text=text, width=args.width, height=args.height, fonts=fonts)
            cv2.imwrite(filepath, img)

            f.write(f"{filename} {text}\n")

    print(f"Generated {args.num_samples} synthetic samples in {args.output_dir}")


if __name__ == "__main__":
    main()
