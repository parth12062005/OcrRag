"""
RAG query module — uses LangChain LCEL chains with Groq LLM
for retrieval-augmented generation.
"""

from typing import Optional

from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema import StrOutputParser

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import GROQ_API_KEY, GROQ_MODEL, LLM_TEMPERATURE, RAG_TOP_K
from pipeline.document_store import DocumentStore


# ─── RAG Prompt ───────────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on document context extracted via OCR from scanned images.

Rules:
- Answer based ONLY on the provided context
- Cite which source document and page the information comes from
- If the context is insufficient, say so clearly
- Be concise and accurate
- If text seems garbled (OCR artifacts), try to interpret the intended meaning"""

RAG_USER_PROMPT = """Context from documents:
{context}

Question: {question}

Answer:"""


def _format_docs(docs) -> str:
    """Format retrieved documents into a context string."""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[{i}] Source: {source}, Page: {page}\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)


class RAGQueryEngine:
    """
    LangChain LCEL-based RAG engine with Groq LLM.
    
    Uses:
      - ChromaDB retriever for document search
      - ChatGroq for fast LLM generation
      - LCEL chain for composing retrieval + prompting + generation
    """

    def __init__(self, store: Optional[DocumentStore] = None):
        self.store = store or DocumentStore()

        if not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_api_key_here":
            self._llm = None
        else:
            self._llm = ChatGroq(
                api_key=GROQ_API_KEY,
                model_name=GROQ_MODEL,
                temperature=LLM_TEMPERATURE,
            )

        # Build the prompt template
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_USER_PROMPT),
        ])

    def _build_chain(self, top_k: int = None):
        """Build the LCEL RAG chain."""
        if self._llm is None:
            raise ValueError(
                "Groq API key not set. "
                "Set GROQ_API_KEY in your .env file. "
                "Get a key from https://console.groq.com/keys"
            )

        top_k = top_k or RAG_TOP_K
        retriever = self.store.as_retriever(top_k=top_k)

        chain = (
            {
                "context": retriever | _format_docs,
                "question": RunnablePassthrough(),
            }
            | self._prompt
            | self._llm
            | StrOutputParser()
        )
        return chain, retriever

    def query(
        self,
        question: str,
        top_k: int = None,
    ) -> dict:
        """
        Answer a question using RAG (retrieval + Groq LLM).
        
        Args:
            question: The user's question.
            top_k: Number of chunks to retrieve.
        
        Returns:
            Dict with 'answer', 'sources', and 'context'.
        """
        top_k = top_k or RAG_TOP_K

        # Get retrieved docs for source info
        retrieved_docs = self.store.similarity_search(question, top_k=top_k)

        if not retrieved_docs:
            return {
                "answer": "No documents found. Please ingest some documents first.",
                "sources": [],
                "context": "",
            }

        context = _format_docs(retrieved_docs)

        # Build and invoke chain
        chain, _ = self._build_chain(top_k=top_k)
        answer = chain.invoke(question)

        # Extract unique sources
        sources = []
        seen = set()
        for doc in retrieved_docs:
            key = f"{doc.metadata.get('source', '?')}_p{doc.metadata.get('page', 0)}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", 0),
                })

        return {
            "answer": answer,
            "sources": sources,
            "context": context,
        }

    def search_only(
        self,
        question: str,
        top_k: int = None,
    ) -> dict:
        """
        Retrieve relevant chunks without LLM generation.
        Works without a Groq API key.
        """
        top_k = top_k or RAG_TOP_K
        results = self.store.similarity_search_with_score(
            question, top_k=top_k
        )

        chunks = []
        for doc, score in results:
            chunks.append({
                "text": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", 0),
                "score": round(score, 4),
            })

        return {
            "question": question,
            "chunks": chunks,
        }
