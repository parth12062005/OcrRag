"""
Centralized configuration for the OCR-RAG pipeline.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_DIR = os.path.join(DATA_DIR, "input_images")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
CHROMA_DIR = os.path.join(DATA_DIR, "chromadb")

# ─── Preprocessing ────────────────────────────────────────────────────────────
PREPROCESS_MAX_DIM = 3000              # Resize if larger
PREPROCESS_DENOISE_STRENGTH = 10       # Non-local means denoising strength
PREPROCESS_CLAHE_CLIP = 2.0            # CLAHE contrast clip limit
PREPROCESS_CLAHE_TILE = 8              # CLAHE tile grid size
PREPROCESS_BINARIZE_BLOCK = 11         # Adaptive threshold block size
PREPROCESS_BINARIZE_C = 2              # Adaptive threshold constant

# ─── Boundary Detection ──────────────────────────────────────────────────────
BOUNDARY_MIN_LINE_LENGTH_RATIO = 0.4   # Min vertical line height ratio
BOUNDARY_CENTER_TOLERANCE = 0.3        # How far from center a divider can be

# ─── TrOCR Settings ──────────────────────────────────────────────────────────
TROCR_MODEL = "microsoft/trocr-base-handwritten"  # Good for handwritten text
# Alternative: "microsoft/trocr-base-printed" for printed text
TROCR_MAX_LENGTH = 512                 # Max tokens per line
TROCR_DEVICE = "cuda"                  # "cuda" or "cpu"

# ─── Line Segmentation ───────────────────────────────────────────────────────
LINE_SEG_MIN_LINE_HEIGHT = 15          # Min pixel height for a text line
LINE_SEG_MIN_LINE_GAP = 5             # Min gap between lines

# ─── Text Cleaning ────────────────────────────────────────────────────────────
PARAGRAPH_GAP_THRESHOLD = 2.0          # Multiplier of avg line height for paragraph gap

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE = 512                       # Characters per chunk
CHUNK_OVERLAP = 100                    # Overlap between chunks

# ─── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # sentence-transformers model
CHROMA_COLLECTION = "ocr_documents"

# ─── Groq LLM ────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"  # Fast + capable model on Groq
LLM_TEMPERATURE = 0.2
RAG_TOP_K = 5                          # Number of chunks to retrieve

# ─── Create directories if they don't exist ──────────────────────────────────
for d in [INPUT_DIR, PROCESSED_DIR, CHROMA_DIR]:
    os.makedirs(d, exist_ok=True)
