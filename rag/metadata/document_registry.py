"""
Document Registry

Maintains a registry of indexed documents.

Responsibilities:
    - Track indexed documents
    - Prevent duplicate ingestion
    - Support document removal
    - Support document re-indexing
    - Provide document statistics

Storage:
    document_registry.json
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from logging_setup import get_logger

logger = get_logger(__name__)


class DocumentRegistry:
    """
    Persistent document registry.
    """

    def __init__(self, registry_path: str = "rag/metadata/document_registry.json"):
        self.registry_path = Path(registry_path)

        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.registry_path.exists():
            self._save({"documents": []})

    # ======================================================
    # Internal
    # ======================================================

    def _load(self) -> dict:
        """
        Load registry file.
        """

        try:
            with open(
                self.registry_path,
                "r",
                encoding="utf-8",
            ) as fp:
                return json.load(fp)

        except Exception:
            logger.exception("Failed to load registry.")

            return {"documents": []}

    def _save(
        self,
        data: dict,
    ) -> None:
        """
        Save registry file.
        """

        with open(
            self.registry_path,
            "w",
            encoding="utf-8",
        ) as fp:
            json.dump(
                data,
                fp,
                indent=2,
            )

    # ======================================================
    # Queries
    # ======================================================

    def exists(
        self,
        document_hash: str,
    ) -> bool:
        """
        Check if document hash is already indexed.
        """

        registry = self._load()

        return any(
            doc.get("document_hash") == document_hash for doc in registry["documents"]
        )

    def get_document(
        self,
        document_hash: str,
    ) -> dict | None:
        """
        Find a document by hash.
        """

        registry = self._load()

        for document in registry["documents"]:
            if document.get("document_hash") == document_hash:
                return document

        return None

    def get_document_by_name(
        self,
        file_name: str,
    ) -> dict | None:
        """
        Find a document by name.
        """

        registry = self._load()

        for document in registry["documents"]:
            if document.get("file_name") == file_name:
                return document

        return None

    def list_documents(
        self,
    ) -> list[dict]:
        """
        Return all indexed documents.
        """

        registry = self._load()

        return sorted(
            registry.get("documents", []),
            key=lambda x: x.get("file_name", ""),
        )

    def total_documents(
        self,
    ) -> int:
        """
        Total indexed documents.
        """

        return len(self.list_documents())

    # ======================================================
    # Mutations
    # ======================================================

    def register_document(
        self,
        *,
        file_name: str,
        file_path: str,
        document_hash: str,
        chunk_count: int,
    ) -> None:
        """
        Register a newly indexed document.
        """

        registry = self._load()

        if self.exists(document_hash):
            logger.info(f"Document already registered: {file_name}")

            return

        registry["documents"].append(
            {
                "file_name": file_name,
                "file_path": file_path,
                "document_hash": document_hash,
                "chunk_count": chunk_count,
                "indexed_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
            }
        )

        self._save(registry)

        logger.info(f"Registered document: {file_name}")

    def unregister_document(
        self,
        document_hash: str,
    ) -> bool:
        """
        Remove document from registry.
        """

        registry = self._load()

        original_count = len(registry["documents"])

        registry["documents"] = [
            doc
            for doc in registry["documents"]
            if doc.get("document_hash") != document_hash
        ]

        self._save(registry)

        removed = len(registry["documents"]) != original_count

        if removed:
            logger.info(f"Removed registry entry for hash {document_hash}")

        return removed

    def unregister_document_by_name(
        self,
        file_name: str,
    ) -> bool:
        """
        Remove document by file name.
        """

        registry = self._load()

        original_count = len(registry["documents"])

        registry["documents"] = [
            doc for doc in registry["documents"] if doc.get("file_name") != file_name
        ]

        self._save(registry)

        removed = len(registry["documents"]) != original_count

        if removed:
            logger.info(f"Removed registry entry for {file_name}")

        return removed

    # ======================================================
    # Statistics
    # ======================================================

    def stats(
        self,
    ) -> dict:
        """
        Registry statistics.
        """

        documents = self.list_documents()

        return {
            "document_count": len(documents),
            "total_chunks": sum(
                d.get(
                    "chunk_count",
                    0,
                )
                for d in documents
            ),
        }
