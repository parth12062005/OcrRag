"""
Text structuring and cleaning module.

Takes TrOCR output (text lines with y-positions) and produces clean,
structured markdown documents.
"""

import os
import re
from typing import List, Tuple

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import PARAGRAPH_GAP_THRESHOLD, PROCESSED_DIR
from utils.text_utils import clean_text


def structure_ocr_results(
    ocr_results: List[Tuple[str, int]],
    source_name: str = "document",
    page_number: int = 1,
) -> str:
    """
    Convert TrOCR line results into structured markdown text.
    
    Groups lines into paragraphs based on vertical spacing,
    detects headings heuristically, and cleans the text.
    
    Args:
        ocr_results: List of (text, y_position) from TrOCR.
        source_name: Name of the source document.
        page_number: Page number.
    
    Returns:
        Structured markdown string.
    """
    if not ocr_results:
        return ""

    # Calculate average line gap for paragraph detection
    gaps = []
    for i in range(1, len(ocr_results)):
        gap = ocr_results[i][1] - ocr_results[i - 1][1]
        if gap > 0:
            gaps.append(gap)

    avg_gap = sum(gaps) / len(gaps) if gaps else 30
    para_threshold = avg_gap * PARAGRAPH_GAP_THRESHOLD

    # Build paragraphs
    paragraphs = []
    current_para_lines = [ocr_results[0][0]]

    for i in range(1, len(ocr_results)):
        text, y_pos = ocr_results[i]
        prev_y = ocr_results[i - 1][1]
        gap = y_pos - prev_y

        if gap > para_threshold:
            # Large gap → new paragraph
            paragraphs.append(current_para_lines)
            current_para_lines = [text]
        else:
            current_para_lines.append(text)

    paragraphs.append(current_para_lines)

    # Convert to markdown
    md_parts = []
    for para_lines in paragraphs:
        if not para_lines:
            continue

        # Heading heuristic: short single line, likely a title
        if (len(para_lines) == 1
                and len(para_lines[0]) < 60
                and not para_lines[0].endswith((".", ",", ";", ":"))):
            md_parts.append(f"\n## {para_lines[0].strip()}\n")
        else:
            # Join lines into paragraph text
            para_text = " ".join(line.strip() for line in para_lines if line.strip())
            if para_text:
                md_parts.append(para_text)

    full_text = "\n\n".join(md_parts)
    full_text = clean_text(full_text)

    return full_text


def save_structured_document(
    text: str,
    source_name: str,
    page_number: int = 1,
    output_dir: str = None,
) -> str:
    """
    Save structured text as a markdown file.
    
    Returns:
        Path to the saved file.
    """
    if output_dir is None:
        output_dir = PROCESSED_DIR

    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(source_name))[0]
    filename = f"{base_name}_page{page_number}.md"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"# {base_name} — Page {page_number}\n\n")
        f.write(text)
        f.write("\n")

    return filepath
