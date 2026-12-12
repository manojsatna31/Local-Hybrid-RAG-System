"""
Chroma Repository

Handles all ChromaDB operations.

Storage Flow:

LangChain Documents
        ↓
Embeddings
        ↓
ChromaDB
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma

from logging_setup import get_logger, setup_logging
from rag.ingestion.embedding_service import (
    EmbeddingService,
)

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")
# logger = get_logger(__name__)


class ChromaRepository:
    """
    Chroma persistence layer.
    """

    def __init__(self):

        self.persist_directory = os.getenv("RAG_CHROMA_PATH", "./chroma_db")

        self.collection_name = os.getenv("RAG_COLLECTION_NAME", "knowledge_base")

        self.embedding_service = EmbeddingService()

        logger.info(f"Initializing Chroma collection: {self.collection_name}")

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_service.embeddings,
            persist_directory=self.persist_directory,
        )

    # --------------------------------------------------
    # Storage
    # --------------------------------------------------

    def add_chunks(
        self,
        chunks: list,
    ) -> None:
        """
        Add chunked LangChain documents.

        Args:
            chunks: List[Document]
        """

        if not chunks:
            return

        batch_size = 50

        total = len(chunks)

        logger.info(f"Indexing {total} chunks")

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)

            batch = chunks[start:end]

            logger.info(f"Processing batch {start}-{end}")

            self.vector_store.add_documents(batch)

        logger.info("Indexing completed")

    # --------------------------------------------------
    # Retrieval
    # --------------------------------------------------

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ):
        """
        Semantic similarity search.

        Returns:
            List[(Document, score)]
        """

        return self.vector_store.similarity_search_with_score(query=query, k=k)

    # --------------------------------------------------
    # Metadata
    # --------------------------------------------------

    def count(self) -> int:
        """
        Number of stored chunks.
        """

        try:
            return self.vector_store._collection.count()

        except Exception:
            logger.exception("Failed to count chunks")

            return 0

    def get_collection(self):
        """
        Expose underlying Chroma collection.

        Used by BM25 retriever.
        """

        return self.vector_store._collection

    def get_collection_info(
        self,
    ) -> dict:

        return {
            "collection_name": self.collection_name,
            "documents": self.count(),
            "persist_directory": self.persist_directory,
        }

    # --------------------------------------------------
    # Maintenance
    # --------------------------------------------------

    def clear(self) -> None:
        """
        Remove all chunks.
        """

        try:
            collection = self.get_collection()

            result = collection.get()

            ids = result.get("ids", [])

            if ids:
                collection.delete(ids=ids)

                logger.info(f"Deleted {len(ids)} chunks")

        except Exception:
            logger.exception("Failed to clear collection")
