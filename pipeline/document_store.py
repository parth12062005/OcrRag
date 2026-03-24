"""
Document store module — uses LangChain + ChromaDB for chunking,
embedding, and vector storage.
"""

import os
import hashlib
from typing import List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    CHROMA_DIR,
    CHROMA_COLLECTION,
)


class DocumentStore:
    """
    LangChain-based document store with ChromaDB vector backend.
    
    Handles:
      - Text chunking (recursive character splitter)
      - Embedding (sentence-transformers via LangChain)
      - Storage & retrieval (ChromaDB)
    """

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # sentence-transformers embeddings via LangChain
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )

        # ChromaDB via LangChain
        self.vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )

    def add_document(
        self,
        text: str,
        source_name: str,
        page_number: int = 1,
        extra_metadata: Optional[dict] = None,
    ) -> int:
        """
        Chunk text and store in ChromaDB.
        
        Args:
            text: Structured document text.
            source_name: Original source filename.
            page_number: Page number within the source.
            extra_metadata: Additional metadata dict.
        
        Returns:
            Number of chunks added.
        """
        if not text.strip():
            return 0

        # Create LangChain Document with metadata
        metadata = {
            "source": source_name,
            "page": page_number,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        # Split into chunks as LangChain Documents
        doc = Document(page_content=text, metadata=metadata)
        chunks = self.text_splitter.split_documents([doc])

        if not chunks:
            return 0

        # Add chunk index to each chunk's metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = len(chunks)

        # Add to ChromaDB
        self.vectorstore.add_documents(chunks)

        return len(chunks)

    def as_retriever(self, top_k: int = 5):
        """
        Get a LangChain retriever for use in chains.
        
        Args:
            top_k: Number of documents to retrieve.
        
        Returns:
            LangChain retriever object.
        """
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

    def similarity_search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Direct similarity search.
        
        Returns:
            List of LangChain Document objects.
        """
        return self.vectorstore.similarity_search(query, k=top_k)

    def similarity_search_with_score(
        self, query: str, top_k: int = 5
    ) -> List[tuple]:
        """
        Similarity search with relevance scores.
        
        Returns:
            List of (Document, score) tuples.
        """
        return self.vectorstore.similarity_search_with_score(query, k=top_k)

    def list_documents(self) -> List[dict]:
        """List all unique source documents in the store."""
        collection = self.vectorstore._collection
        all_data = collection.get()
        metadatas = all_data.get("metadatas", [])

        if not metadatas:
            return []

        seen = set()
        docs = []
        for meta in metadatas:
            key = f"{meta.get('source', 'unknown')}_p{meta.get('page', 0)}"
            if key not in seen:
                seen.add(key)
                docs.append({
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 0),
                    "total_chunks": meta.get("total_chunks", 0),
                })

        docs.sort(key=lambda d: (d["source"], d["page"]))
        return docs

    def get_stats(self) -> dict:
        """Get statistics about the document store."""
        collection = self.vectorstore._collection
        count = collection.count()
        docs = self.list_documents()
        return {
            "total_chunks": count,
            "total_documents": len(docs),
            "documents": docs,
        }

    def clear(self):
        """Delete all documents from the store."""
        collection = self.vectorstore._collection
        # Delete all by getting all IDs
        all_data = collection.get()
        ids = all_data.get("ids", [])
        if ids:
            collection.delete(ids=ids)
