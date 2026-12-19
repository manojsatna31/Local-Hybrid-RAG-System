"""
Chunk Service

Splits LangChain documents into smaller chunks
ready for embedding and storage in ChromaDB.
"""

import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from logging_setup import get_logger

logger = get_logger(__name__)


class ChunkService:
    """
    Split LangChain documents into overlap-aware chunks with stable metadata.

    Chunk overlap preserves local context across boundaries, while index and
    chunk IDs allow retrieval results to be traced back to their source pages.
    """

    def __init__(self):

        # Size and overlap are character-based values; overlap is bounded by
        # the splitter implementation and should remain smaller than chunk size.
        self.chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "1000"))

        self.chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def split_documents(
        self,
        documents: list,
    ) -> list:
        """
        Split documents into chunks.

        Args:
            documents: LangChain documents

        Returns:
            Chunked LangChain documents
        """

        if not documents:
            logger.warning("No documents supplied for chunking.")

            return []

        logger.info(f"Chunking {len(documents)} documents")

        # Recursive splitting prefers natural boundaries and falls back to
        # smaller character splits when no separator is available.
        chunks = self.text_splitter.split_documents(documents)

        # Keep provenance and identity on every chunk. These fields are later
        # persisted in Chroma metadata and used for sources and deduplication.
        for index, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            file_name = Path(source).name

            chunk.metadata.update(
                {
                    "chunk_index": index,
                    "chunk_id": f"{file_name}_chunk_{index}",
                    "source_file": file_name,
                    "document_type": chunk.metadata.get("document_type", "unknown"),
                }
            )

        logger.info(f"Created {len(chunks)} chunks")

        return chunks

    def split_document(
        self,
        document,
    ) -> list:
        """
        Split a single document.

        Args:
            document: LangChain Document

        Returns:
            Chunked documents
        """

        return self.split_documents([document])
