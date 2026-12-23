"""Create stable SHA-256 hashes for documents and text chunks.

Document hashes identify exact file contents. Chunk hashes identify normalized
text so duplicate or unchanged text can be detected consistently.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from logging_setup import get_logger

logger = get_logger(__name__)


def calculate_document_hash(
    file_path: str,
    chunk_size: int = 8192,
) -> str:
    """Calculate a SHA-256 hash from a file's raw bytes.

    The file is read in blocks to avoid loading large documents into memory.
    The hash represents the original bytes, not parsed text. Therefore, any
    byte-level change produces a different document hash.

    Args:
        file_path: Path to the document.
        chunk_size: Number of bytes to read in each block.

    Returns:
        A 64-character hexadecimal SHA-256 hash.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    # Reading one block at a time keeps memory usage low while preserving
    # the exact byte order used to build the digest.
    sha256 = hashlib.sha256()

    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(chunk_size)

            if not chunk:
                break

            sha256.update(chunk)

    digest = sha256.hexdigest()

    logger.debug(f"Document hash calculated for {path.name}")

    return digest


def calculate_text_hash(
    text: str,
) -> str:
    """Calculate a SHA-256 hash for normalized text.

    Line endings and surrounding whitespace are normalized first. The text's
    remaining characters determine the hash.

    Args:
        text: Text to hash.

    Returns:
        A 64-character hexadecimal SHA-256 hash.
    """
    # Convert all line-ending styles to one form and ignore whitespace added
    # only at the beginning or end of the text.
    normalized_text = text.strip().replace("\r\n", "\n").replace("\r", "\n")

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def calculate_chunk_hash(
    chunk_text: str,
) -> str:
    """Generate a normalized SHA-256 hash for one text chunk.

    This function is a chunk-specific name for the shared text hashing logic.

    Args:
        chunk_text: Content of the text chunk.

    Returns:
        A 64-character hexadecimal SHA-256 hash.
    """
    return calculate_text_hash(chunk_text)


def documents_are_equal(
    file_path_a: str,
    file_path_b: str,
) -> bool:
    """Return whether two files contain identical bytes.

    Args:
        file_path_a: Path to the first document.
        file_path_b: Path to the second document.

    Returns:
        ``True`` when both files have the same SHA-256 hash; otherwise ``False``.
    """
    hash_a = calculate_document_hash(file_path_a)
    hash_b = calculate_document_hash(file_path_b)
    return hash_a == hash_b


def short_hash(
    hash_value: str,
    length: int = 12,
) -> str:
    """Return a shortened hash for logs or user interface labels.

    Shortened hashes are display aids only. Do not use them for identity,
    deduplication, or any other comparison that requires unique values.

    Args:
        hash_value: Full hash to shorten.
        length: Maximum number of characters to return.

    Returns:
        The first ``length`` characters of ``hash_value``.
    """
    return hash_value[:length]
