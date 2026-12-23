"""
Chunk Service

Splits LangChain documents into smaller chunks
ready for embedding and storage in ChromaDB.
"""

# Standard library imports
import os
from pathlib import Path

# Third-party imports
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Local application imports
from logging_setup import get_logger

logger = get_logger(__name__)


class ChunkService:
    """
    Split LangChain documents into overlap-aware chunks with stable metadata.

    Chunk overlap preserves local context across boundaries, while index and
    chunk IDs allow retrieval results to be traced back to their source pages.

    Attributes:
        chunk_size: Maximum characters per chunk (default 600).
        chunk_overlap: Characters of overlap between adjacent chunks
            (default 150).
        text_splitter: Configured ``RecursiveCharacterTextSplitter`` instance.
    """

    def __init__(self):
        """Initialise the ChunkService from environment variables.

        Reads ``RAG_CHUNK_SIZE`` and ``RAG_CHUNK_OVERLAP`` from the
        environment, falling back to 600 and 150 characters respectively.
        """
        # Size and overlap are character-based values; overlap is bounded by
        # the splitter implementation and should remain smaller than chunk size.
        self.chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "600"))

        self.chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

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
        Split a list of LangChain documents into overlap-aware chunks.

        Each chunk is annotated with stable metadata
        (``chunk_index``, ``chunk_id``, ``source_file``, ``document_type``)
        so retrieval results can be traced back to their source pages.

        Args:
            documents: LangChain documents to chunk.

        Returns:
            List of chunked LangChain documents with enriched metadata.
            Returns an empty list when no documents are supplied.
        """

        if not documents:
            logger.warning("No documents supplied for chunking.")

            return []

        logger.info(f"Chunking {len(documents)} documents")

        # Recursive splitting prefers natural boundaries (paragraphs, lines,
        # words) and falls back to smaller character splits when no separator
        # is available.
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
        Split a single LangChain document into chunks.

        A convenience wrapper around :meth:`split_documents` that accepts one
        document instead of a list.

        Args:
            document: LangChain Document to chunk.

        Returns:
            List of chunked LangChain documents with enriched metadata.
        """

        return self.split_documents([document])
