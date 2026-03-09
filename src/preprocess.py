import cv2
import numpy as np
from deskew import determine_skew


# ---------- BASIC OPERATIONS ----------

def grayscale(image: np.ndarray) -> np.ndarray:
    """Convert image to grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    Improves contrast using CLAHE.
    Helpful for faded handwriting.
    """
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )
    return clahe.apply(image)


def denoise(image: np.ndarray, strength: int = 1) -> np.ndarray:
    """
    Apply Gaussian blur multiple times for stronger denoising.
    """
    for _ in range(strength):
        image = cv2.GaussianBlur(image,(5,5),0)
    return image


# ---------- THRESHOLDING ----------

def threshold(image: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Binarize the image."""

    if method == "otsu":

        _,binary = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    elif method == "adaptive":

        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

    else:

        _,binary = cv2.threshold(
            image,
            127,
            255,
            cv2.THRESH_BINARY
        )

    return binary


# ---------- MORPHOLOGICAL CLEANING ----------

def morphological_cleanup(image: np.ndarray) -> np.ndarray:
    """
    Removes small noise and strengthens text strokes.
    """

    kernel = np.ones((2,2), np.uint8)

    cleaned = cv2.morphologyEx(
        image,
        cv2.MORPH_CLOSE,
        kernel
    )

    return cleaned


# ---------- SKEW CORRECTION ----------

def correct_skew(image: np.ndarray) -> np.ndarray:
    """
    Detect and correct rotation in scanned notes.
    """

    angle = determine_skew(image)

    if angle is None:
        return image

    h,w = image.shape[:2]

    center = (w//2,h//2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        image,
        matrix,
        (w,h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return rotated


# ---------- BORDER REMOVAL ----------

def remove_borders(image: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """
    Removes scanning borders or spiral binding edges.
    """

    h,w = image.shape[:2]

    x_start = int(w * margin)
    x_end = int(w * (1 - margin))

    y_start = int(h * (margin/2))
    y_end = int(h * (1 - (margin/2)))

    return image[y_start:y_end, x_start:x_end]


# ---------- FULL PIPELINE ----------

def preprocess_image(
    image: np.ndarray,
    denoise_strength: int = 1,
    apply_skew: bool = False
) -> np.ndarray:
    """
    Complete OCR preprocessing pipeline.

    Steps:
    1. Grayscale
    2. Contrast Enhancement
    3. Denoising
    4. Thresholding
    5. Morphological cleanup
    6. Optional skew correction
    """

    # 1. Grayscale
    gray = grayscale(image)

    # 2. Enhance contrast
    gray = enhance_contrast(gray)

    # 3. Denoise
    gray = denoise(gray, denoise_strength)

    # 4. Threshold
    binary = threshold(gray, method="adaptive")

    # 5. Clean noise
    binary = morphological_cleanup(binary)

    # 6. Optional skew correction
    if apply_skew:
        binary = correct_skew(binary)

    return binary