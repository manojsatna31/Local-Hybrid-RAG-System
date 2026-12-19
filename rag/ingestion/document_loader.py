"""
Document Loader

Loads PDF documents using PyMuPDFLoader.

Returns LangChain Document objects because
the existing RAG ingestion pipeline already
works with them.
"""

import hashlib
from pathlib import Path

from langchain_pymupdf_layout import PyMuPDFLayoutLoader

from logging_setup import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """
    Load PDFs into page-oriented LangChain Document objects.

    Keeping PDF parsing here allows ingestion and chunking to operate on the
    same LangChain document type regardless of the source loader.
    """

    def load_pdf(
        self,
        file_path: str,
    ) -> list:
        """
        Load a single PDF.

        Returns:
            List[LangChain Document]
        """

        logger.info(f"Loading PDF: {file_path}")

        loader = PyMuPDFLayoutLoader(file_path=file_path)

        documents = loader.load()

        logger.info(f"Loaded {len(documents)} pages from {Path(file_path).name}")

        return documents

    def load_directory(
        self,
        directory: str,
    ) -> list:
        """
        Load all PDFs from a directory.

        Returns:
            List[LangChain Document]
        """

        documents = []

        pdf_files = sorted(Path(directory).rglob("*.pdf"))

        logger.info(f"Found {len(pdf_files)} PDF files")

        success_count = 0
        failed_count = 0

        for pdf_file in pdf_files:
            try:
                # Continue directory ingestion even if one PDF is malformed or
                # unavailable; collect a summary instead of failing the batch.
                pdf_documents = self.load_pdf(str(pdf_file))

                documents.extend(pdf_documents)

                success_count += 1

            except Exception:
                failed_count += 1

                logger.exception(f"Failed to load PDF: {pdf_file}")

        logger.info(
            f"PDF Load Summary | "
            f"Success={success_count} "
            f"Failed={failed_count} "
            f"Pages={len(documents)}"
        )

        return documents


# ==========================================================
# FILE HASHING
# ==========================================================

# These hash helpers remain in the loader module for compatibility. New ingestion
# code should import document_hash utilities from rag.metadata.document_hash.


def calculate_document_hash(
    file_path: str,
    chunk_size: int = 8192,
) -> str:
    """
    Generate SHA256 hash for a file.

    Args:
        file_path:
            Full path to document.

        chunk_size:
            Bytes to read at a time.

    Returns:
        SHA256 hash string.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    sha256 = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as fp:
        while True:
            chunk = fp.read(chunk_size)

            if not chunk:
                break

            sha256.update(chunk)

    document_hash = sha256.hexdigest()

    logger.debug(f"Document hash calculated for {path.name}")

    return document_hash


# ==========================================================
# TEXT HASHING
# ==========================================================


def calculate_text_hash(
    text: str,
) -> str:
    """
    Generate deterministic hash for text.

    Used for:
        - Chunk deduplication
        - Context validation

    Args:
        text:
            Chunk text.

    Returns:
        SHA256 hash string.
    """

    normalized_text = text.strip().replace("\r\n", "\n").replace("\r", "\n")

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


# ==========================================================
# CHUNK HASHING
# ==========================================================


def calculate_chunk_hash(
    chunk_text: str,
) -> str:
    """
    Generate hash for a chunk.

    Wrapper around text hashing
    for future flexibility.

    Args:
        chunk_text:
            Chunk content.

    Returns:
        Chunk hash.
    """

    return calculate_text_hash(chunk_text)


# ==========================================================
# FILE COMPARISON
# ==========================================================


def documents_are_equal(
    file_path_a: str,
    file_path_b: str,
) -> bool:
    """
    Compare two documents using hashes.

    Args:
        file_path_a:
            First document.

        file_path_b:
            Second document.

    Returns:
        True if identical.
    """

    return calculate_document_hash(file_path_a) == calculate_document_hash(file_path_b)


# ==========================================================
# HASH SHORTENER
# ==========================================================


def short_hash(
    hash_value: str,
    length: int = 12,
) -> str:
    """
    Short display version of hash.

    Example:

        a8d92f5aa8d2

    Args:
        hash_value:
            Full SHA hash.

        length:
            Visible characters.

    Returns:
        Short hash.
    """

    return hash_value[:length]
