"""
Page boundary detection module.

Detects the vertical divider between two side-by-side pages in a single
scanned image and splits them into separate page images.
"""

import cv2
import numpy as np
from typing import List

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BOUNDARY_MIN_LINE_LENGTH_RATIO, BOUNDARY_CENTER_TOLERANCE
from utils.image_utils import to_grayscale


def detect_vertical_divider(img: np.ndarray) -> int | None:
    """
    Detect the x-coordinate of the vertical divider between two pages.
    
    Uses morphological operations to find strong vertical lines near
    the center of the image.
    
    Returns:
        x-coordinate of the divider, or None if no divider found.
    """
    h, w = img.shape[:2]
    gray = to_grayscale(img)

    # Apply slight blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Create a tall, narrow kernel to detect vertical lines
    vertical_kernel_height = max(int(h * 0.1), 50)
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, vertical_kernel_height)
    )

    # Morphological operations to isolate vertical lines
    vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vertical_kernel)

    # Focus on the center region of the image
    center_x = w // 2
    tolerance = int(w * BOUNDARY_CENTER_TOLERANCE)
    left_bound = max(0, center_x - tolerance)
    right_bound = min(w, center_x + tolerance)

    # Crop to center region
    center_region = vertical_lines[:, left_bound:right_bound]

    # Sum vertically to find the column with the strongest vertical line
    col_sums = np.sum(center_region, axis=0)

    if col_sums.max() == 0:
        return None

    # The divider is the column with the highest sum
    min_line_strength = h * BOUNDARY_MIN_LINE_LENGTH_RATIO * 255
    best_col = np.argmax(col_sums)

    if col_sums[best_col] < min_line_strength:
        # Also try: look at the projection profile of the grayscale image
        # A divider region will have consistently dark (or light) pixels
        center_gray = gray[:, left_bound:right_bound]
        col_variance = np.var(center_gray, axis=0)
        # Low variance columns are likely blank dividers
        low_var_cols = np.where(col_variance < np.percentile(col_variance, 10))[0]

        if len(low_var_cols) > 0:
            # Pick the one closest to center
            center_of_region = (right_bound - left_bound) // 2
            best_col = low_var_cols[
                np.argmin(np.abs(low_var_cols - center_of_region))
            ]
        else:
            return None

    divider_x = left_bound + best_col
    return divider_x


def split_pages(img: np.ndarray, num_pages: int = 0, margin: int = 10) -> List[np.ndarray]:
    """
    Split a scanned image into individual page images.
    
    Args:
        img: Input image (BGR or grayscale).
        num_pages: Expected number of pages (1 or 2). If 0, auto-detects.
        margin: Pixels to trim from the split edge to remove artifacts.
    
    Returns:
        List of page images. Returns [img] if no divider is found (single page).
    """
    if num_pages == 1:
        return [img]

    h, w = img.shape[:2]
    divider_x = detect_vertical_divider(img)

    if divider_x is None:
        if num_pages == 2:
            # Fallback to splitting in half if explicitly asked for 2 pages
            divider_x = w // 2
        else:
            # No divider found — treat as single page
            return [img]

    # Validate the split isn't too extreme (each page should be >20% of width)
    # Only enforce this validation if we are auto-detecting
    if num_pages != 2 and (divider_x < w * 0.2 or divider_x > w * 0.8):
        return [img]

    # Split into left and right pages
    left_page = img[:, :max(0, divider_x - margin)]
    right_page = img[:, min(w, divider_x + margin):]

    pages = []
    if left_page.shape[1] > 50:  # Minimum width sanity check
        pages.append(left_page)
    if right_page.shape[1] > 50:
        pages.append(right_page)

    return pages if pages else [img]


def trim_margins(img: np.ndarray, threshold: int = 240,
                 min_margin: int = 5) -> np.ndarray:
    """
    Trim white/near-white margins from a page image.
    
    Args:
        img: Page image.
        threshold: Pixel value above which is considered 'white'.
        min_margin: Minimum pixels to keep as margin.
    
    Returns:
        Cropped image with margins removed.
    """
    gray = to_grayscale(img)
    h, w = gray.shape

    # Find rows and columns that contain content
    row_means = np.mean(gray, axis=1)
    col_means = np.mean(gray, axis=0)

    content_rows = np.where(row_means < threshold)[0]
    content_cols = np.where(col_means < threshold)[0]

    if len(content_rows) == 0 or len(content_cols) == 0:
        return img  # All white or all content — return as is

    top = max(0, content_rows[0] - min_margin)
    bottom = min(h, content_rows[-1] + min_margin)
    left = max(0, content_cols[0] - min_margin)
    right = min(w, content_cols[-1] + min_margin)

    return img[top:bottom, left:right]
