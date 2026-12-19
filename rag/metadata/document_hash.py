"""
Document Hash Utilities

Provides stable hashing functions used for:

- Duplicate Document Detection
- Registry Management
- Reindex Validation
- Change Detection

Hashing Strategy
----------------

Document Hash
    SHA256(file_bytes)

Chunk Hash
    SHA256(chunk_text)

The document hash uniquely identifies
a specific version of a file.

If file contents change,
the hash changes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from logging_setup import get_logger

logger = get_logger(__name__)


# ==========================================================
# FILE HASHING
# ==========================================================


def calculate_document_hash(
    file_path: str,
    chunk_size: int = 8192,
) -> str:
    """
    Generate a deterministic SHA-256 digest from the file's raw bytes.

    Reading in fixed-size blocks avoids loading large PDFs or other documents
    entirely into memory. The document hash represents exact file contents,
    not the parsed text, so formatting or encoding changes also change identity.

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

    # Incrementally feeding the digest preserves byte order and makes the
    # result independent of the host machine's available memory.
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
    Generate a deterministic SHA-256 digest for normalized text.

    Used for:
        - Chunk deduplication
        - Context validation

    Args:
        text:
            Chunk text.

    Returns:
        SHA256 hash string.
    """

    # Normalize line endings before hashing while leaving other text content
    # unchanged. Trimming surrounding whitespace avoids false differences
    # from indentation or chunk boundary padding.
    normalized_text = text.strip().replace("\r\n", "\n").replace("\r", "\n")

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


# ==========================================================
# CHUNK HASHING
# ==========================================================


def calculate_chunk_hash(
    chunk_text: str,
) -> str:
    """
    Generate a stable hash for one text chunk.

    This wrapper preserves a semantic chunk-specific API while delegating all
    normalization and digest behavior to calculate_text_hash.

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
    Compare two files by their SHA-256 document digests.

    Args:
        file_path_a:
            First document.

        file_path_b:
            Second document.

    Returns:
        True if identical.
    """

    # Hashing both files avoids retaining or comparing their full contents.
    return calculate_document_hash(file_path_a) == calculate_document_hash(file_path_b)


# ==========================================================
# HASH SHORTENER
# ==========================================================


def short_hash(
    hash_value: str,
    length: int = 12,
) -> str:
    """
    Return a shortened hash for logs and human-readable UI labels.

    Short hashes are display aids only and must not be used for identity,
    deduplication, or collision-sensitive comparisons.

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
