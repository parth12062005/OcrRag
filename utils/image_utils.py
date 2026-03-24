"""
Image preprocessing utilities for the OCR-RAG pipeline.

Preprocessing pipeline (in order):
  1. Grayscale conversion
  2. Denoising (Gaussian + non-local means)
  3. Contrast enhancement (CLAHE)
  4. Deskewing (Hough line based)
  5. Optional: adaptive binarization
  6. Optional: line segmentation for TrOCR
"""

import cv2
import numpy as np
from typing import List, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    PREPROCESS_MAX_DIM,
    PREPROCESS_DENOISE_STRENGTH,
    PREPROCESS_CLAHE_CLIP,
    PREPROCESS_CLAHE_TILE,
    PREPROCESS_BINARIZE_BLOCK,
    PREPROCESS_BINARIZE_C,
    LINE_SEG_MIN_LINE_HEIGHT,
    LINE_SEG_MIN_LINE_GAP,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Core Functions
# ═══════════════════════════════════════════════════════════════════════════════

def load_image(path: str) -> np.ndarray:
    """Load an image from disk in BGR format."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def resize_if_large(img: np.ndarray,
                    max_dim: int = PREPROCESS_MAX_DIM) -> np.ndarray:
    """Resize image if either dimension exceeds max_dim, preserving ratio."""
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 1: Grayscale
# ═══════════════════════════════════════════════════════════════════════════════

def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 2: Denoising
# ═══════════════════════════════════════════════════════════════════════════════

def denoise(img: np.ndarray,
            strength: int = PREPROCESS_DENOISE_STRENGTH) -> np.ndarray:
    """
    Apply Gaussian blur followed by non-local means denoising.
    Gaussian removes high-freq noise; NLM preserves edges.
    """
    # Light Gaussian blur first
    blurred = cv2.GaussianBlur(img, (3, 3), 0)

    # Non-local means denoising
    if len(blurred.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(blurred, None, strength, strength)
    return cv2.fastNlMeansDenoising(blurred, None, strength)


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 3: Contrast Enhancement (CLAHE)
# ═══════════════════════════════════════════════════════════════════════════════

def enhance_contrast(img: np.ndarray,
                     clip_limit: float = PREPROCESS_CLAHE_CLIP,
                     tile_size: int = PREPROCESS_CLAHE_TILE) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    gray = to_grayscale(img) if len(img.shape) == 3 else img
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
                            tileGridSize=(tile_size, tile_size))
    return clahe.apply(gray)


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 4: Deskewing
# ═══════════════════════════════════════════════════════════════════════════════

def deskew(img: np.ndarray) -> np.ndarray:
    """
    Correct slight rotation in document images.
    Uses Hough line detection to find the dominant skew angle.
    Critical for handwritten notes that may be scanned at an angle.
    """
    gray = to_grayscale(img) if len(img.shape) == 3 else img
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=100, minLineLength=100, maxLineGap=10)
    if lines is None:
        return img

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 15:  # Only near-horizontal lines
            angles.append(angle)

    if not angles:
        return img

    median_angle = np.median(angles)
    if abs(median_angle) < 0.3:  # Skip negligible rotation
        return img

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(img, matrix, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 5: Binarization (optional, for line segmentation)
# ═══════════════════════════════════════════════════════════════════════════════

def binarize(img: np.ndarray,
             block_size: int = PREPROCESS_BINARIZE_BLOCK,
             c: int = PREPROCESS_BINARIZE_C) -> np.ndarray:
    """Apply adaptive Gaussian thresholding for binarization."""
    gray = to_grayscale(img) if len(img.shape) == 3 else img
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, c)


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 6: Line Segmentation (for TrOCR — it works line-by-line)
# ═══════════════════════════════════════════════════════════════════════════════

def segment_lines(img: np.ndarray,
                  min_line_height: int = LINE_SEG_MIN_LINE_HEIGHT,
                  min_gap: int = LINE_SEG_MIN_LINE_GAP
                  ) -> List[Tuple[np.ndarray, int]]:
    """
    Segment a page image into individual text line images.
    TrOCR works best on single-line crops.
    
    Uses horizontal projection profile: sum pixel values per row,
    find continuous dark regions (text) separated by white gaps.
    
    Args:
        img: Preprocessed page image (grayscale).
        min_line_height: Lines shorter than this are skipped (noise).
        min_gap: Minimum white gap between text lines.
    
    Returns:
        List of (line_image, y_position) tuples, sorted top-to-bottom.
    """
    gray = to_grayscale(img) if len(img.shape) == 3 else img
    h, w = gray.shape

    # Binarize (inverted: text=white, bg=black)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # Horizontal projection: sum white pixels per row
    h_proj = np.sum(binary, axis=1) / 255

    # Threshold: rows with enough text pixels
    threshold = w * 0.01  # At least 1% of width has ink
    is_text = h_proj > threshold

    # Find contiguous text regions
    lines = []
    in_text = False
    start = 0

    for y in range(h):
        if is_text[y] and not in_text:
            start = y
            in_text = True
        elif not is_text[y] and in_text:
            end = y
            line_height = end - start
            if line_height >= min_line_height:
                # Add padding above and below
                pad = max(5, int(line_height * 0.15))
                y_start = max(0, start - pad)
                y_end = min(h, end + pad)
                line_img = img[y_start:y_end, :]
                lines.append((line_img, start))
            in_text = False

    # Handle case where text extends to bottom of image
    if in_text:
        end = h
        line_height = end - start
        if line_height >= min_line_height:
            pad = max(5, int(line_height * 0.15))
            y_start = max(0, start - pad)
            line_img = img[y_start:end, :]
            lines.append((line_img, start))

    return lines


# ═══════════════════════════════════════════════════════════════════════════════
#  Full Preprocessing Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_pipeline(img: np.ndarray) -> np.ndarray:
    """
    Run the complete preprocessing pipeline:
      1. Resize if too large
      2. Grayscale
      3. Denoise
      4. Contrast enhancement (CLAHE)
      5. Deskew
    
    Returns a clean grayscale image ready for line segmentation + TrOCR.
    """
    img = resize_if_large(img)
    gray = to_grayscale(img)
    denoised = denoise(gray)
    enhanced = enhance_contrast(denoised)
    deskewed = deskew(enhanced)
    return deskewed
