"""
Chroma Repository.

Purpose:
- Store LangChain document chunks in a persistent Chroma vector database.
- Retrieve chunks and similarity scores for semantic search queries.
- Manage document metadata and remove one document or the whole collection.
- Batch large ingestion work to avoid sending every chunk to Chroma at once.
"""

# from __future__ import annotations enables forward-reference-friendly annotations on
# Python versions that support postponed evaluation, so classes need not exist yet.
from __future__ import annotations

# os reads environment variables and supplies operating-system-independent path values.
import os

# Chroma is LangChain's adapter for creating and querying a persistent Chroma collection.
from langchain_chroma import Chroma

# get_logger creates/retrieves a configured logger for repository status and errors.
from logging_setup import get_logger
# EmbeddingService owns the embedding model used to convert text and queries to vectors.
from rag.ingestion.embedding_service import EmbeddingService

# Create one module-level logger; __name__ identifies this module in log output.
logger = get_logger(__name__)


class ChromaRepository:
    """
    Persistence and vector-search adapter around one LangChain Chroma collection.

    This class centralizes collection creation, batching, metadata filtering,
    document statistics, search, and deletion behind one repository interface.
    """

    def __init__(self):
        """Initialize configuration, embeddings, and the persistent Chroma store."""

        # os.getenv reads RAG_CHROMA_PATH; this expression provides "./chroma_db" when it is missing.
        self.persist_directory = os.getenv(
            "RAG_CHROMA_PATH",
            "./chroma_db",
        )

        # os.getenv reads RAG_COLLECTION_NAME; "knowledge_base" is the fallback collection name.
        self.collection_name = os.getenv(
            "RAG_COLLECTION_NAME",
            "knowledge_base",
        )

        # EmbeddingService creates the embedding model and exposes it for Chroma indexing/search.
        self.embedding_service = EmbeddingService()

        # f-string interpolation inserts the collection name into an informational startup log.
        logger.info(f"Initializing Chroma collection: {self.collection_name}")

        # Chroma(config) constructs or opens the collection and binds it to embeddings and disk storage.
        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_service.embeddings,
            persist_directory=self.persist_directory,
        )

    # ==================================================
    # Collection Access
    # ==================================================

    def get_collection(self):
        """Return the underlying native Chroma collection for metadata and direct CRUD operations."""

        # _collection is LangChain's native collection object, which exposes get(), delete(), and count().
        return self.vector_store._collection

    # ==================================================
    # Chunk Storage
    # ==================================================

    def add_chunks(
        self,
        chunks: list,
    ) -> None:
        """Validate input and add chunks to Chroma in bounded batches."""

        # An empty iterable has no documents to index, so avoid a Chroma call and warn the caller.
        if not chunks:
            logger.warning("No chunks supplied for storage.")

            # return with no value exits add_chunks() immediately because there is no work to perform.
            return

        # Fifty is the fixed batch size; it limits memory use and request pressure for large ingestion jobs.
        batch_size = 50
        # range(start, stop, step) starts at 0 and advances 50 indexes until all chunks are covered.
        for start in range(0, len(chunks), batch_size):
            # Slicing copies this batch from start through start + batch_size - 1.
            batch = chunks[start : start + batch_size]
            # add_documents() embeds each LangChain Document and inserts it into the collection.
            self.vector_store.add_documents(batch)
            # min() reports the actual indexed count for the final partial batch and logs progress.
            logger.info(f"Indexed {min(start + batch_size, len(chunks))}/{len(chunks)}")

        # len(chunks) reports the total number successfully submitted after all batches finish.
        logger.info(f"Stored {len(chunks)} chunks")

    # ==================================================
    # Search
    # ==================================================

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ):
        """Embed a text query and return up to k documents with similarity scores."""

        # similarity_search_with_score() embeds the query, searches nearest vectors, and returns scored matches.
        return self.vector_store.similarity_search_with_score(
            query=query,  # Pass the user text to LangChain for embedding and vector comparison.
            k=k,          # Limit the answer to this many nearest documents.
        )

    # ==================================================
    # Document Existence
    # ==================================================

    def document_exists(
        self,
        document_hash: str,
    ) -> bool:
        """Return True only when at least one chunk has the supplied document_hash metadata."""

        # get_collection() returns the native collection needed for direct metadata filtering.
        collection = self.get_collection()

        # get() filters metadata by document_hash and returns at most one ID for existence checking.
        result = collection.get(
            where={"document_hash": document_hash},
            limit=1,
        )

        # result.get() safely returns [] if ids is absent; len(...) > 0 converts the check to bool.
        return len(result.get("ids", [])) > 0

    # ==================================================
    # Document Chunks
    # ==================================================

    def get_document_chunks(
        self,
        document_hash: str,
    ) -> dict:
        """Return every native Chroma record for chunks sharing document_hash."""

        # get_collection() obtains the native collection that supports a metadata where-filter.
        collection = self.get_collection()

        # dict() converts Chroma's response mapping into a normal dictionary for consistent callers.
        return dict(collection.get(where={"document_hash": document_hash}))

    def delete_document_chunks(
        self,
        document_hash: str,
    ) -> int:
        """Find and delete every chunk belonging to document_hash, then return its deletion count."""

        # get_collection() obtains direct collection access for get() and delete() operations.
        collection = self.get_collection()

        # get() returns all records whose metadata document_hash matches the supplied value.
        existing = collection.get(where={"document_hash": document_hash})

        # ids provides the vector-store record identifiers; fallback [] prevents a missing-key error.
        ids = existing.get("ids", [])

        # Without IDs, no matching chunks exist, so no delete call is made.
        if not ids:
            logger.info(f"No chunks found for hash: {document_hash}")

            # Return zero to tell the caller that no chunks were removed.
            return 0

        # delete(ids=ids) removes exactly the matching record IDs from Chroma.
        collection.delete(ids=ids)

        # len(ids) reports the number removed in an informational completion log.
        logger.info(f"Deleted {len(ids)} chunks")

        # Return the count to callers that need to report or verify the cleanup.
        return len(ids)

    # ==================================================
    # Document Utilities
    # ==================================================

    def list_document_hashes(
        self,
    ) -> list[str]:
        """Return a sorted list containing each unique document_hash in the collection."""

        # get_collection() obtains the native collection for metadata-only retrieval.
        collection = self.get_collection()

        # include=["metadatas"] requests only metadata, avoiding IDs and embeddings for efficiency.
        result = collection.get(include=["metadatas"])

        # set() is used here because it automatically removes duplicate document hashes.
        hashes = set()

        # metadatas may contain None or missing values, so the expression safely supplies an empty list.
        for metadata in result.get("metadatas", []) or []:
            # Skip entries that have no metadata dictionary instead of calling .get() on None.
            if not metadata:
                continue

            # get() extracts document_hash only if that metadata key exists.
            document_hash = metadata.get("document_hash")

            # Truthy hashes are valid IDs and are added to the set; empty values are ignored.
            if document_hash:
                hashes.add(document_hash)

        # sorted() deterministically orders hashes and list() is not needed because sorted returns a list.
        return sorted(hashes)

    def get_document_stats(
        self,
        document_hash: str,
    ) -> dict:
        """Summarize chunk count and representative file/source metadata for one document."""

        # get_document_chunks() applies the document_hash filter and returns all matching records.
        chunks = self.get_document_chunks(document_hash)

        # ids contains one identifier per stored chunk, allowing the chunk count to be measured.
        ids = chunks.get("ids", [])

        # metadata starts empty so metadata lookups remain safe when no chunk metadata exists.
        metadata = {}

        # metadatas is a list of metadata dictionaries corresponding to retrieved chunks.
        metadatas = chunks.get("metadatas", [])

        # Use only the first chunk's metadata because file_name and source should match across chunks.
        if metadatas:
            metadata = metadatas[0]

        # The dictionary packages document identity, chunk count, and common metadata into one result.
        return {
            "document_hash": document_hash,  # Preserve the queried identifier.
            "chunk_count": len(ids),         # Count all IDs belonging to the document.
            "file_name": metadata.get("file_name"),  # Return the original file name when present.
            "source": metadata.get("source"),        # Return the source location when present.
        }

    # ==================================================
    # Collection Information
    # ==================================================

    def count(self) -> int:
        """Return the total number of chunks stored in the collection, or 0 on failure."""

        # try protects the repository from an exception that can occur while querying Chroma.
        try:
            # get_collection().count() asks Chroma for the number of stored vector records.
            return self.get_collection().count()

        # Exception catches count failures such as an unavailable database or malformed collection.
        except Exception:
            # logger.exception() records the error message and stack trace for diagnostics.
            logger.exception("Failed to count chunks")

            # A zero fallback keeps callers and UI code from receiving an exception.
            return 0

    def get_collection_info(
        self,
    ) -> dict:
        """Return configuration and live collection details as a caller-friendly dictionary."""

        # The dictionary combines persistent configuration with the current total chunk count.
        return {
            "collection_name": self.collection_name,  # Identify the active Chroma collection.
            "documents": self.count(),                # Measure the live number of stored chunks.
            "persist_directory": self.persist_directory,  # Show where Chroma persists its files.
        }

    # ==================================================
    # Collection Maintenance
    # ==================================================

    def clear(self):
        """Remove every chunk in the collection while preserving the collection object itself."""

        # get_collection() retrieves the native collection needed to enumerate and delete records.
        collection = self.get_collection()

        # collection.get() with no filters requests all currently stored record IDs and metadata.
        result = collection.get()

        # ids contains every record ID in the collection; [] avoids a missing-key failure.
        ids = result.get("ids", [])

        # Only call delete() when at least one record exists.
        if ids:
            # delete(ids=ids) removes all listed chunk records from this collection.
            collection.delete(ids=ids)

            # len(ids) reports how many chunks were removed.
            logger.info(f"Deleted {len(ids)} chunks")

    def clear_document(
        self,
        document_hash: str,
    ) -> int:
        """Provide a clear public alias that delegates document deletion to the repository method."""

        # Delegation reuses delete_document_chunks() so logging, ID lookup, and counting stay consistent.
        return self.delete_document_chunks(document_hash)
