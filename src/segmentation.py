import cv2
import numpy as np
from typing import List
from .preprocess import threshold, grayscale


# ---------------- PROJECTION FUNCTIONS ----------------

def horizontal_projection(image: np.ndarray) -> np.ndarray:
    """Compute horizontal projection profile."""
    return np.sum(image, axis=1)


def vertical_projection(image: np.ndarray) -> np.ndarray:
    """Compute vertical projection profile."""
    return np.sum(image, axis=0)


# ---------------- PEAK DETECTION ----------------

def find_peaks(projection: np.ndarray, threshold_val: float) -> List[tuple]:
    """
    Detect continuous peak regions in a projection profile.
    Returns list of (start, end).
    """
    peaks = []
    start = None

    for i, val in enumerate(projection):

        if val > threshold_val and start is None:
            start = i

        elif val <= threshold_val and start is not None:
            peaks.append((start, i))
            start = None

    if start is not None:
        peaks.append((start, len(projection)))

    return peaks


# ---------------- LINE SEGMENTATION ----------------

def segment_lines(image: np.ndarray) -> List[np.ndarray]:
    """
    Segment page into individual text lines.
    """

    gray = grayscale(image)
    binary = threshold(gray, method="adaptive")

    # invert so text becomes white
    binary_inv = cv2.bitwise_not(binary)

    proj = horizontal_projection(binary_inv)

    max_val = np.max(proj)

    if max_val == 0:
        return []

    threshold_val = max_val * 0.02

    peaks = find_peaks(proj, threshold_val)

    lines = []

    for start, end in peaks:

        if (end - start) < 10:
            continue

        pad = 3

        y1 = max(0, start - pad)
        y2 = min(image.shape[0], end + pad)

        line = image[y1:y2, :]

        lines.append(line)

    return lines


# ---------------- WORD SEGMENTATION ----------------

def segment_words(line_image: np.ndarray) -> List[np.ndarray]:
    """
    Segment a text line into words.
    """

    gray = grayscale(line_image)

    binary = threshold(gray, method="adaptive")

    binary_inv = cv2.bitwise_not(binary)

    proj = vertical_projection(binary_inv)

    max_val = np.max(proj)

    if max_val == 0:
        return []

    threshold_val = max_val * 0.05

    peaks = find_peaks(proj, threshold_val)

    words = []

    for start, end in peaks:

        if (end - start) < 5:
            continue

        pad = 2

        x1 = max(0, start - pad)
        x2 = min(line_image.shape[1], end + pad)

        word = line_image[:, x1:x2]

        words.append(word)

    return words


# ---------------- OPTIONAL DEBUG TOOL ----------------

def visualize_segmentation(image: np.ndarray) -> np.ndarray:
    """
    Draw detected line bounding boxes (for debugging).
    """

    lines = segment_lines(image)

    debug_img = image.copy()

    y = 0

    for line in lines:

        h = line.shape[0]

        cv2.rectangle(
            debug_img,
            (0, y),
            (debug_img.shape[1], y + h),
            (0, 255, 0),
            2
        )

        y += h

    return debug_img