"""
OCR engine module — wraps Microsoft TrOCR for line-by-line text extraction.

TrOCR is a transformer-based OCR model that works on single text line images.
It excels at handwritten text recognition.

Pipeline:
  preprocessed page → line segmentation → TrOCR per line → structured results
"""

import numpy as np
from PIL import Image
from typing import List, Tuple

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TROCR_MODEL, TROCR_MAX_LENGTH, TROCR_DEVICE
from utils.image_utils import preprocess_pipeline, segment_lines


# ─── Lazy-loaded model globals ────────────────────────────────────────────────
_processor = None
_model = None
_device = None


def _load_model():
    """Lazy-initialize the TrOCR model and processor."""
    global _processor, _model, _device

    if _processor is not None:
        return

    print(f"   🧠 Loading TrOCR model: {TROCR_MODEL} ...")

    _processor = TrOCRProcessor.from_pretrained(TROCR_MODEL)
    _model = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL)

    # Device selection
    if TROCR_DEVICE == "cuda" and torch.cuda.is_available():
        _device = torch.device("cuda")
    else:
        _device = torch.device("cpu")

    _model.to(_device)
    _model.eval()
    print(f"   ✅ TrOCR loaded on {_device}")


def _numpy_to_pil(img: np.ndarray) -> Image.Image:
    """Convert a numpy image (BGR or grayscale) to PIL RGB Image."""
    if len(img.shape) == 2:
        # Grayscale → RGB
        return Image.fromarray(img).convert("RGB")
    else:
        # BGR → RGB
        import cv2
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)


def ocr_single_line(line_img: np.ndarray) -> str:
    """
    Run TrOCR on a single text line image.
    
    Args:
        line_img: Cropped image of one text line (numpy array).
    
    Returns:
        Recognized text string.
    """
    _load_model()

    pil_img = _numpy_to_pil(line_img)

    # Process the image
    pixel_values = _processor(images=pil_img, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(_device)

    # Generate text
    with torch.no_grad():
        generated_ids = _model.generate(
            pixel_values,
            max_length=TROCR_MAX_LENGTH,
        )

    text = _processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def run_ocr(img: np.ndarray,
            preprocess: bool = True
            ) -> List[Tuple[str, int]]:
    """
    Run the full OCR pipeline on a page image.
    
    Steps:
      1. Preprocess the image (grayscale, denoise, CLAHE, deskew)
      2. Segment into text lines
      3. Run TrOCR on each line
    
    Args:
        img: Input page image (BGR).
        preprocess: Whether to run the preprocessing pipeline.
    
    Returns:
        List of (text, y_position) tuples, sorted top-to-bottom.
        y_position is the vertical position of the line in the original image.
    """
    _load_model()

    # Step 1: Preprocess
    if preprocess:
        processed = preprocess_pipeline(img)
    else:
        processed = img

    # Step 2: Segment into lines
    line_segments = segment_lines(processed)

    if not line_segments:
        # Fallback: try OCR on the whole image
        text = ocr_single_line(processed)
        return [(text, 0)] if text else []

    # Step 3: OCR each line
    results = []
    for line_img, y_pos in line_segments:
        text = ocr_single_line(line_img)
        if text:  # Skip empty results
            results.append((text, y_pos))

    return results


def extract_text_simple(img: np.ndarray, preprocess: bool = True) -> str:
    """
    Extract all text from an image as a single string.
    Convenience wrapper around run_ocr.
    """
    results = run_ocr(img, preprocess=preprocess)
    return "\n".join(text for text, _ in results)
