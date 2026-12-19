"""
Chroma Repository

Handles:

- Storage
- Retrieval
- Document Management
- Chunk Management
- Vector Search
"""

from __future__ import annotations

import os

from langchain_chroma import Chroma

from logging_setup import get_logger
from rag.ingestion.embedding_service import EmbeddingService

logger = get_logger(__name__)


class ChromaRepository:
    """
    Persistence and vector-search adapter around a LangChain Chroma collection.

    It keeps collection creation, batching, document filtering, and chunk deletion
    behind one repository interface for ingestion and retrieval callers.
    """

    def __init__(self):

        # Persist directory and collection name determine the physical vector store
        # shared across process restarts.
        self.persist_directory = os.getenv(
            "RAG_CHROMA_PATH",
            "./chroma_db",
        )

        self.collection_name = os.getenv(
            "RAG_COLLECTION_NAME",
            "knowledge_base",
        )

        self.embedding_service = EmbeddingService()

        logger.info(f"Initializing Chroma collection: {self.collection_name}")

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_service.embeddings,
            persist_directory=self.persist_directory,
        )

    # ==================================================
    # Collection Access
    # ==================================================

    def get_collection(self):
        """
        Return underlying Chroma collection.
        """

        return self.vector_store._collection

    # ==================================================
    # Chunk Storage
    # ==================================================

    def add_chunks(
        self,
        chunks: list,
    ) -> None:
        """
        Add chunks to Chroma.
        """

        if not chunks:
            logger.warning("No chunks supplied for storage.")

            return

        # Small batches reduce memory spikes and make large ingestion jobs easier
        # to log and recover from without changing the final collection.
        batch_size = 50
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self.vector_store.add_documents(batch)
            logger.info(f"Indexed {min(start + batch_size, len(chunks))}/{len(chunks)}")

        logger.info(f"Stored {len(chunks)} chunks")

    # ==================================================
    # Search
    # ==================================================

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ):
        """
        Semantic similarity search.
        """

        return self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
        )

    # ==================================================
    # Document Existence
    # ==================================================

    def document_exists(
        self,
        document_hash: str,
    ) -> bool:
        """
        Check if document hash exists.
        """

        collection = self.get_collection()

        result = collection.get(
            where={"document_hash": document_hash},
            limit=1,
        )

        return len(result.get("ids", [])) > 0

    # ==================================================
    # Document Chunks
    # ==================================================

    def get_document_chunks(
        self,
        document_hash: str,
    ) -> dict:
        """
        Return chunks for a document.
        """

        collection = self.get_collection()

        return dict(collection.get(where={"document_hash": document_hash}))

    def delete_document_chunks(
        self,
        document_hash: str,
    ) -> int:
        """
        Delete all chunks that
        belong to a document.
        """

        collection = self.get_collection()

        existing = collection.get(where={"document_hash": document_hash})

        ids = existing.get("ids", [])

        if not ids:
            logger.info(f"No chunks found for hash: {document_hash}")

            return 0

        collection.delete(ids=ids)

        logger.info(f"Deleted {len(ids)} chunks")

        return len(ids)

    # ==================================================
    # Document Utilities
    # ==================================================

    def list_document_hashes(
        self,
    ) -> list[str]:
        """
        Return unique document hashes.
        """

        collection = self.get_collection()

        result = collection.get(include=["metadatas"])

        hashes = set()

        for metadata in result.get("metadatas", []) or []:
            if not metadata:
                continue

            document_hash = metadata.get("document_hash")

            if document_hash:
                hashes.add(document_hash)

        return sorted(hashes)

    def get_document_stats(
        self,
        document_hash: str,
    ) -> dict:
        """
        Statistics for a document.
        """

        chunks = self.get_document_chunks(document_hash)

        ids = chunks.get("ids", [])

        metadata = {}

        metadatas = chunks.get("metadatas", [])

        if metadatas:
            metadata = metadatas[0]

        return {
            "document_hash": document_hash,
            "chunk_count": len(ids),
            "file_name": metadata.get("file_name"),
            "source": metadata.get("source"),
        }

    # ==================================================
    # Collection Information
    # ==================================================

    def count(self) -> int:
        """
        Total chunks.
        """

        try:
            return self.get_collection().count()

        except Exception:
            logger.exception("Failed to count chunks")

            return 0

    def get_collection_info(
        self,
    ) -> dict:

        return {
            "collection_name": self.collection_name,
            "documents": self.count(),
            "persist_directory": self.persist_directory,
        }

    # ==================================================
    # Collection Maintenance
    # ==================================================

    def clear(self):
        """
        Remove all chunks.
        """

        collection = self.get_collection()

        result = collection.get()

        ids = result.get("ids", [])

        if ids:
            collection.delete(ids=ids)

            logger.info(f"Deleted {len(ids)} chunks")

    def clear_document(
        self,
        document_hash: str,
    ) -> int:
        """
        Wrapper around
        delete_document_chunks().
        """

        return self.delete_document_chunks(document_hash)
