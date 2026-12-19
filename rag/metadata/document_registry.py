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
    JSON-backed source of truth for which documents and chunks are indexed.

    Registry entries are keyed in application logic by a stable document hash
    or, where UI operations require it, by the document file name.
    """

    def __init__(self, registry_path: str = "rag/metadata/document_registry.json"):
        # Resolve relative paths from the process working directory and create
        # the parent directory before the first read or write.
        self.registry_path = Path(registry_path)

        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.registry_path.exists():
            # Initialize a valid empty registry so later query methods can rely
            # on the "documents" collection being present.
            self._save({"documents": []})

    # ======================================================
    # Internal
    # ======================================================

    def _load(self) -> dict:
        """
        Load the registry and recover to a known-good empty state.

        Missing, empty, or unreadable JSON data is recreated automatically so
        ingestion and UI queries do not fail due to a transient registry state.
        """

        default_registry = {"documents": []}

        try:
            # Handle deletion between initialization and this load.
            if not self.registry_path.exists():
                self._save(default_registry)

                return default_registry

            # A whitespace-only file is effectively empty and is not valid JSON.
            content = self.registry_path.read_text(encoding="utf-8").strip()

            if not content:
                logger.warning("Registry file is empty. Creating a new registry.")

                self._save(default_registry)

                return default_registry

            return json.loads(content)

        except Exception:
            logger.exception("Registry corrupted. Recreating registry.")

            self._save(default_registry)

            return default_registry

    def _save(
        self,
        data: dict,
    ) -> None:
        """
        Persist a complete registry snapshot using JSON formatting.

        Callers load the file, modify the returned in-memory structure, and pass
        that complete structure back here to avoid partial-entry writes.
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
        Return whether the hash identifies an already registered document.

        This guards duplicate ingestion before a second set of vector chunks is
        added to the knowledge base.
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
        Find the registry entry for a document hash, if present.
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
        Find the registry entry for an exact file name.

        This lookup is primarily used by UI actions and reindex operations.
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
        Return indexed documents sorted alphabetically for stable UI output.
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
        Add a newly indexed document unless that hash is already registered.

        The UTC timestamp is stored without timezone suffix for a consistent,
        JSON-friendly ISO-8601 value used in the existing registry format.
        """

        registry = self._load()

        if self.exists(document_hash):
            # Registry hash checks prevent duplicate entries even if ingestion
            # reaches this method more than once.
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
        Remove the entry matching a document hash and report whether it existed.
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
