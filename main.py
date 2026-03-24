#!/usr/bin/env python3
"""
OCR-RAG Pipeline — CLI Entry Point

Uses TrOCR for OCR, LangChain for the RAG pipeline, and Groq for LLM.

Usage:
    python main.py ingest <image_path_or_directory>   Ingest images into the RAG store
    python main.py query  "<question>"                Query ingested documents (Groq LLM)
    python main.py search "<question>"                Search without LLM (retrieval only)
    python main.py show                               Show all ingested documents
    python main.py clear                              Clear all ingested data
"""

import argparse
import os
import glob
import time

from pipeline.boundary_detector import split_pages, trim_margins
from pipeline.ocr_engine import run_ocr
from pipeline.text_cleaner import structure_ocr_results, save_structured_document
from pipeline.document_store import DocumentStore
from pipeline.rag_query import RAGQueryEngine
from utils.image_utils import load_image


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}


def _find_images(path: str) -> list:
    """Find all supported image files in a path (file or directory)."""
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            return [path]
        else:
            print(f"⚠️  Unsupported file type: {ext}")
            return []
    elif os.path.isdir(path):
        images = []
        for ext in SUPPORTED_EXTENSIONS:
            images.extend(glob.glob(os.path.join(path, f"*{ext}")))
            images.extend(glob.glob(os.path.join(path, f"*{ext.upper()}")))
        return sorted(set(images))
    else:
        print(f"❌ Path not found: {path}")
        return []


def cmd_ingest(args):
    """Ingest images: detect pages → preprocess → TrOCR → clean → store."""
    images = _find_images(args.path)
    if not images:
        print("No images found to process.")
        return

    print(f"📄 Found {len(images)} image(s) to process.")
    print(f"   Using TrOCR model for OCR\n")

    store = DocumentStore()
    total_chunks = 0

    for img_path in images:
        print(f"{'─' * 60}")
        print(f"📷 Processing: {os.path.basename(img_path)}")

        try:
            # Step 1: Load image
            img = load_image(img_path)
            print(f"   Image size: {img.shape[1]}x{img.shape[0]}")

            # Step 2: Detect and split pages
            t0 = time.time()
            pages = split_pages(img, num_pages=args.pages)
            print(f"   📑 Detected {len(pages)} page(s) ({time.time()-t0:.1f}s)")

            for page_num, page_img in enumerate(pages, 1):
                # Trim margins
                page_img = trim_margins(page_img)

                # Step 3: OCR (includes preprocessing + line segmentation + TrOCR)
                t0 = time.time()
                ocr_results = run_ocr(page_img)
                print(f"   🔍 Page {page_num}: {len(ocr_results)} text lines "
                      f"({time.time()-t0:.1f}s)")

                if not ocr_results:
                    print(f"   ⚠️  No text detected on page {page_num}")
                    continue

                # Step 4: Structure and clean text
                structured_text = structure_ocr_results(
                    ocr_results,
                    source_name=os.path.basename(img_path),
                    page_number=page_num,
                )

                # Step 5: Save structured document
                saved_path = save_structured_document(
                    structured_text,
                    source_name=os.path.basename(img_path),
                    page_number=page_num,
                )
                print(f"   💾 Saved: {saved_path}")

                # Step 6: Add to vector store (LangChain + ChromaDB)
                n_chunks = store.add_document(
                    structured_text,
                    source_name=os.path.basename(img_path),
                    page_number=page_num,
                )
                total_chunks += n_chunks
                print(f"   📦 Indexed: {n_chunks} chunks")

        except Exception as e:
            print(f"   ❌ Error processing {img_path}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'═' * 60}")
    print(f"✅ Ingestion complete! Total chunks indexed: {total_chunks}")
    stats = store.get_stats()
    print(f"   📚 Documents in store: {stats['total_documents']}")


def cmd_query(args):
    """Query documents using LangChain RAG chain + Groq LLM."""
    engine = RAGQueryEngine()
    print(f"🔎 Question: {args.question}\n")
    print("⏳ Generating answer with Groq...\n")

    try:
        result = engine.query(args.question)
    except ValueError as e:
        print(f"❌ {e}")
        return
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    print(f"📝 Answer:\n{result['answer']}\n")
    if result["sources"]:
        print("📌 Sources:")
        for src in result["sources"]:
            print(f"   • {src['source']} (Page {src['page']})")


def cmd_search(args):
    """Search without LLM — vector similarity retrieval only."""
    engine = RAGQueryEngine()
    print(f"🔎 Search: {args.question}\n")

    result = engine.search_only(args.question)

    if not result["chunks"]:
        print("No matching documents found.")
        return

    print(f"Found {len(result['chunks'])} relevant chunks:\n")
    for i, chunk in enumerate(result["chunks"], 1):
        print(f"{'─' * 50}")
        print(f"#{i} | {chunk['source']} (Page {chunk['page']}) "
              f"| Score: {chunk['score']}")
        # Show first 300 chars of each chunk
        text_preview = chunk['text'][:300]
        if len(chunk['text']) > 300:
            text_preview += "..."
        print(f"{text_preview}")
        print()


def cmd_show(args):
    """Show all ingested documents."""
    store = DocumentStore()
    stats = store.get_stats()

    if stats["total_documents"] == 0:
        print("📭 No documents ingested yet.")
        print("   Run: python main.py ingest <image_path>")
        return

    print(f"📚 Document Store Statistics:")
    print(f"   Total chunks: {stats['total_chunks']}")
    print(f"   Total documents: {stats['total_documents']}\n")

    print(f"{'Source':<40} {'Page':<8} {'Chunks':<10}")
    print(f"{'─' * 58}")
    for doc in stats["documents"]:
        print(f"{doc['source']:<40} {doc['page']:<8} {doc['total_chunks']:<10}")


def cmd_clear(args):
    """Clear all ingested data."""
    confirm = input("⚠️  This will delete ALL ingested data. Continue? [y/N]: ")
    if confirm.lower() != "y":
        print("Cancelled.")
        return

    store = DocumentStore()
    store.clear()
    print("🗑️  All data cleared.")


def main():
    parser = argparse.ArgumentParser(
        description="OCR-RAG Pipeline — TrOCR + LangChain + Groq",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Ingest images into RAG store")
    p_ingest.add_argument("path", help="Image file or directory path")
    p_ingest.add_argument("--pages", type=int, choices=[0, 1, 2], default=0,
                          help="Expected number of pages per image (1 or 2). 0 to auto-detect.")
    p_ingest.set_defaults(func=cmd_ingest)

    # query
    p_query = subparsers.add_parser("query", help="Ask a question (RAG + Groq)")
    p_query.add_argument("question", help="Your question")
    p_query.set_defaults(func=cmd_query)

    # search
    p_search = subparsers.add_parser("search", help="Search (retrieval only, no LLM)")
    p_search.add_argument("question", help="Search query")
    p_search.set_defaults(func=cmd_search)

    # show
    p_show = subparsers.add_parser("show", help="Show ingested documents")
    p_show.set_defaults(func=cmd_show)

    # clear
    p_clear = subparsers.add_parser("clear", help="Clear all data")
    p_clear.set_defaults(func=cmd_clear)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
