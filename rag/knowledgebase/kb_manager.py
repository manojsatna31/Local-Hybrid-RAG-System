"""
Knowledge base lifecycle manager.

This module coordinates loading, rebuilding, resetting, and document-level
operations for the RAG knowledge base.
"""

import os
import threading
from pathlib import Path

from logging_setup import get_logger
from rag.ingestion.ingestion_service import IngestionService
from rag.knowledgebase.chroma_repository import ChromaRepository
from rag.metadata.document_registry import DocumentRegistry

logger = get_logger(__name__)


class KBManager:
    """
    Manage the knowledge base and its document lifecycle.

    A lock prevents concurrent initial loads. The ``ready`` and ``loading``
    flags report the current state to callers and the user interface.
    """

    def __init__(self):
        """Initialize the repository, ingestion service, and document registry."""

        self.documents_path = os.getenv("RAG_DOCUMENTS_PATH", "./knowledge")

        # Share one repository instance so ingestion and deletion operate on
        # the same Chroma collection.
        self.repository = ChromaRepository()
        self.ingestion_service = IngestionService(chroma_repository=self.repository)

        self.ready = False
        self.loading = False

        self._lock = threading.Lock()
        self.registry = DocumentRegistry()

    def list_documents(self) -> list[dict]:
        """
        Return the documents known to the metadata registry.

        Returns:
            list[dict]: Registry entries for indexed documents.
        """
        return self.registry.list_documents()

    def registry_stats(self) -> dict:
        """
        Return document and chunk totals from the metadata registry.

        Returns:
            dict: Registry statistics.
        """
        return self.registry.stats()

    def add_document(self, file_path: str) -> dict:
        """
        Add one document to the existing knowledge base.

        Args:
            file_path: Path to the document to ingest.

        Returns:
            dict: Status and ingestion details returned by the ingestion service.
        """
        logger.info(f"Adding document: {file_path}")
        result = self.ingestion_service.ingest_file(file_path)
        return result

    def remove_document(self, file_name: str, delete_file: bool = False) -> dict:
        """
        Remove a document from the registry and vector store.

        Args:
            file_name: File name used to find the registered document.
            delete_file: Whether to delete the source file from disk.

        Returns:
            dict: Deletion status, removed chunk count, and source-file status.
        """
        document = self.registry.get_document_by_name(file_name)

        if not document:
            return {"status": "not_found"}

        file_path = document.get("file_path")
        file_deleted = False
        document_hash = document["document_hash"]

        deleted_chunks = self.repository.delete_document_chunks(document_hash)

        self.registry.unregister_document(document_hash)

        logger.info(f"Deleted {deleted_chunks} chunks from {file_name}")

        if delete_file and file_path:
            # Delete the source at the path saved in the document registry.
            source_path = Path(file_path)
            if source_path.exists():
                source_path.unlink()
                file_deleted = True
                logger.info(f"Deleted file: {source_path}")

        return {
            "status": "deleted",
            "chunks": deleted_chunks,
            "file_deleted": file_deleted,
        }

    def reindex_document(self, file_name: str) -> dict:
        """
        Remove and ingest one document again.

        Args:
            file_name: File name of the document to reindex.

        Returns:
            dict: ``not_found`` when the registry has no matching document,
            otherwise the result returned by the ingestion service.
        """
        document = self.registry.get_document_by_name(file_name)

        if not document:
            return {"status": "not_found"}

        file_path = document["file_path"]

        self.remove_document(file_name)

        return self.add_document(file_path)

    def ensure_loaded(self) -> bool:
        """
        Load the knowledge base if it is not already ready.

        If the vector store already contains chunks, the existing collection is
        reused. Otherwise, documents in ``documents_path`` are ingested.

        Returns:
            bool: ``True`` when loading is complete or the base is already
            ready; ``False`` when loading conflicts with another operation or
            fails.
        """
        with self._lock:
            if self.ready:
                return True

            if self.loading:
                return False

            self.loading = True

        try:
            count = self.repository.count()

            if count > 0:
                logger.info(f"Knowledge base already loaded. Chunks={count}")

                self.ready = True
                return True

            logger.info("Knowledge base not found. Building from source documents.")

            self.ingestion_service.ingest_directory(self.documents_path)

            self.ready = True

            logger.info("Knowledge base loaded successfully.")

            return True

        except Exception:
            logger.exception("Failed to load knowledge base.")

            self.ready = False
            return False

        finally:
            self.loading = False

    def rebuild(self) -> bool:
        """
        Delete and rebuild the complete knowledge base.

        Returns:
            bool: ``True`` on success; ``False`` if rebuilding fails.
        """
        try:
            logger.info("Rebuilding knowledge base.")

            self.ready = False

            self.ingestion_service.rebuild_knowledge_base(self.documents_path)

            self.ready = True

            logger.info("Knowledge base rebuild completed.")

            return True

        except Exception:
            logger.exception("Knowledge base rebuild failed.")

            self.ready = False
            return False

    def reset(self) -> None:
        """
        Mark the knowledge base as not ready without deleting stored data.
        """
        self.ready = False

        logger.info("Knowledge base reset.")

    def stats(self) -> dict:
        """
        Return a combined view of runtime and registry statistics.

        Returns:
            dict: Readiness, loading state, collection details, chunk totals,
            source path, and indexed document count.
        """
        registry_stats = self.registry.stats()

        return {
            "ready": self.ready,
            "loading": self.loading,
            "chunk_count": self.repository.count(),
            "collection": (self.repository.collection_name),
            "documents_path": (self.documents_path),
            "indexed_documents": registry_stats["document_count"],
            "registry_chunks": registry_stats["total_chunks"],
        }

    @property
    def chunk_count(self) -> int:
        """
        Return the number of document chunks in Chroma.

        Returns:
            int: Chunk count in the configured collection.
        """
        return self.repository.count()
