"""
Document Loader

Loads PDF documents using PyMuPDFLoader.

Returns LangChain Document objects because
the existing RAG ingestion pipeline already
works with them.
"""

# Standard library imports
import hashlib
from pathlib import Path

# Third-party imports
from langchain_pymupdf_layout import PyMuPDFLayoutLoader

# Local application imports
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
        Load a single PDF into page-oriented LangChain Document objects.

        Each page of the PDF becomes one LangChain Document, preserving the
        source path in metadata so chunks can later be traced back.

        Args:
            file_path: Path to the PDF file to load.

        Returns:
            List of LangChain Document objects, one per PDF page.

        Raises:
            Exception: Any error raised by ``PyMuPDFLayoutLoader`` (e.g.
                missing or corrupt PDF) propagates to the caller.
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
        Load all PDFs from a directory into LangChain Document objects.

        Recursively finds ``*.pdf`` files under ``directory`` and loads each
        one. A single malformed or unreadable PDF does not abort the whole
        batch; failures are logged and counted in the summary.

        Args:
            directory: Path to the directory containing PDF files.

        Returns:
            List of LangChain Document objects from all successfully loaded
            PDFs.
        """

        documents = []

        # Sort for deterministic ordering across runs.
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
    Generate a SHA256 hash for a file.

    Reads the file in ``chunk_size``-byte blocks so large documents do not
    need to be fully loaded into memory.

    Args:
        file_path:
            Full path to the document to hash.
        chunk_size:
            Number of bytes to read at a time (default 8192).

    Returns:
        SHA256 hash string of the file contents.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    sha256 = hashlib.sha256()

    # Stream the file in blocks to keep memory usage bounded for large files.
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
    Generate a deterministic SHA256 hash for a text string.

    Used for chunk deduplication and context validation. Text is normalized
    (stripped and line-ending unified) before hashing so equivalent content
    produces the same hash regardless of platform line endings.

    Args:
        text:
            Chunk text to hash.

    Returns:
        SHA256 hash string of the normalized text.
    """

    # Normalize line endings and strip whitespace so equivalent content hashes
    # identically across platforms.
    normalized_text = text.strip().replace("\r\n", "\n").replace("\r", "\n")

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


# ==========================================================
# CHUNK HASHING
# ==========================================================


def calculate_chunk_hash(
    chunk_text: str,
) -> str:
    """
    Generate a SHA256 hash for a chunk of text.

    A thin wrapper around :func:`calculate_text_hash` kept for future
    flexibility (e.g. adding chunk metadata to the hash input).

    Args:
        chunk_text:
            Chunk content to hash.

    Returns:
        Chunk hash string.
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
    Compare two documents by their SHA256 file hashes.

    Args:
        file_path_a:
            Path to the first document.
        file_path_b:
            Path to the second document.

    Returns:
        True if both documents have identical contents, False otherwise.

    Raises:
        FileNotFoundError: If either file path does not exist.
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
    Return a shortened display version of a hash string.

    Useful for logging and UI display where the full hash is too verbose.

    Args:
        hash_value:
            Full SHA hash string.
        length:
            Number of visible characters to keep (default 12).

    Returns:
        The first ``length`` characters of the hash.
    """

    return hash_value[:length]
