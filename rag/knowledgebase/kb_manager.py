"""
Knowledge Base Manager

Responsible for managing the lifecycle
of the RAG knowledge base.
"""

import os
import threading
from pathlib import Path

from dotenv import load_dotenv

from logging_setup import get_logger, setup_logging
from rag.ingestion.ingestion_service import IngestionService
from rag.knowledgebase.chroma_repository import ChromaRepository

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")
# logger = get_logger(__name__)


class KBManager:
    """
    Knowledge Base Manager.

    Handles:

    - Initial load
    - Reload
    - Rebuild
    - Status
    """

    def __init__(self):
        self.documents_path = os.getenv("RAG_DOCUMENTS_PATH", "./knowledge")

        self.repository = ChromaRepository()
        self.ingestion_service = IngestionService(chroma_repository=self.repository)

        self.ready = False
        self.loading = False

        self._lock = threading.Lock()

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
        return {
            "ready": self.ready,
            "loading": self.loading,
            "chunk_count": self.repository.count(),
            "collection": (self.repository.collection_name),
            "documents_path": (self.documents_path),
        }

    @property
    def chunk_count(self) -> int:
        """
        Total chunks in ChromaDB.
        """
        return self.repository.count()
