"""
Knowledge Base Manager

Responsible for managing the lifecycle
of the RAG knowledge base.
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
    Coordinate knowledge-base loading and document lifecycle operations.

    The lock prevents duplicate concurrent initial loads, while the ready and
    loading flags expose state to the RAG service and UI.
    """

    def __init__(self):
        self.documents_path = os.getenv("RAG_DOCUMENTS_PATH", "./knowledge")

        # The repository and ingestion service share one Chroma instance so
        # writes, counts, deletes, and retrieval see the same collection.
        self.repository = ChromaRepository()
        self.ingestion_service = IngestionService(chroma_repository=self.repository)

        self.ready = False
        self.loading = False

        self._lock = threading.Lock()
        self.registry = DocumentRegistry()

    def list_documents(self) -> list[dict]:
        """
        Return all indexed documents.
        """
        return self.registry.list_documents()

    def registry_stats(self) -> dict:
        """
        Registry statistics.
        """

        return self.registry.stats()

    def add_document(self, file_path: str) -> dict:
        """
        Add a new document without
            rebuilding the knowledge base.
        """
        logger.info(f"Adding document: {file_path}")
        result = self.ingestion_service.ingest_file(file_path)
        return result

    def remove_document(self, file_name: str, delete_file: bool = False) -> dict:
        """
        Remove a document from:

        - Registry
        - ChromaDB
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
            # Prefer the registry's stored path for deletion, but retain a
            # knowledge-directory fallback for older or migrated entries.
            pdf_path = Path("knowledge") / file_name
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            pdf_path = Path(file_path)
            if pdf_path.exists():
                pdf_path.unlink()
                file_deleted = True
                logger.info(f"Deleted file: {pdf_path}")

        return {
            "status": "deleted",
            "chunks": deleted_chunks,
            "file_deleted": file_deleted,
        }

    def reindex_document(self, file_name: str) -> dict:
        """
        Rebuild a single document.
        """

        document = self.registry.get_document_by_name(file_name)

        if not document:
            return {"status": "not_found"}

        file_path = document["file_path"]

        self.remove_document(file_name)

        return self.add_document(file_path)

    def ensure_loaded(self) -> bool:
        """
        Load knowledge base if empty.

        Returns:
            bool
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
        Completely rebuild the knowledge base.

        Returns:
            bool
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
        Clear readiness state.
        """
        self.ready = False

        logger.info("Knowledge base reset.")

    def stats(self) -> dict:
        """
        Knowledge base statistics.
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
        Total chunks in ChromaDB.
        """
        return self.repository.count()
