import sys
import os
import cv2
import argparse
from pathlib import Path

# Add the project root to the path so we can import from pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.ocr_engine import extract_text_simple

def main():
    parser = argparse.ArgumentParser(description="Run the OCR engine on a single image.")
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument("--no-preprocess", action="store_true", help="Disable the preprocessing step")
    
    args = parser.parse_args()
    
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image '{image_path}' not found.")
        sys.exit(1)
        
    print(f"Reading image from '{image_path}'...")
    img = cv2.imread(str(image_path))
    
    if img is None:
        print(f"Error: Could not read image at '{image_path}'. Ensure it is a valid image file.")
        sys.exit(1)
        
    print(f"Running OCR Engine (Preprocessing: {not args.no_preprocess})...")
    print("-" * 50)
    
    try:
        # Run OCR
        extracted_text = extract_text_simple(img, preprocess=not args.no_preprocess)
        
        # Print results
        print("EXTRACTION RESULT:")
        print("-" * 50)
        print(extracted_text)
        print("-" * 50)
        print("Done.")
        
    except Exception as e:
        print(f"An error occurred during OCR extraction: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
