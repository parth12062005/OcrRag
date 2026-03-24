"""
Text cleaning and utility functions for post-OCR processing.
"""

import re


# Common OCR substitution errors
OCR_CORRECTIONS = {
    "¢": "c",
    "©": "c",
    "®": "R",
    "«": '"',
    "»": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
}


def fix_common_ocr_errors(text: str) -> str:
    """Fix frequently misrecognized characters."""
    for wrong, right in OCR_CORRECTIONS.items():
        text = text.replace(wrong, right)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/tabs into single space, strip lines."""
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines)


def remove_garbage(text: str) -> str:
    """Remove lines that are likely OCR noise (very short, mostly symbols)."""
    cleaned_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        alnum_count = sum(1 for c in stripped if c.isalnum())
        if len(stripped) <= 2 and alnum_count == 0:
            continue
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def merge_hyphenated_words(text: str) -> str:
    """Rejoin words split across lines with a hyphen."""
    return re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)


def clean_text(text: str) -> str:
    """Apply all text cleaning steps in order."""
    text = fix_common_ocr_errors(text)
    text = normalize_whitespace(text)
    text = remove_garbage(text)
    text = merge_hyphenated_words(text)
    return text.strip()
