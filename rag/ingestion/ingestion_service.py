"""
Ingestion Service

Responsible for:

- Loading documents
- Duplicate detection
- Chunk generation
- Chroma ingestion
- Registry management
"""

from pathlib import Path

from logging_setup import get_logger
from rag.ingestion.chunk_service import ChunkService
from rag.ingestion.document_loader import DocumentLoader
from rag.knowledgebase.chroma_repository import ChromaRepository
from rag.metadata.document_hash import calculate_document_hash
from rag.metadata.document_registry import DocumentRegistry

logger = get_logger(__name__)


class IngestionService:
    """
    Orchestrate PDF loading, chunking, embedding-backed storage, and registry updates.

    Dependencies are injectable for tests or alternate loaders/repositories.
    """

    def __init__(
        self,
        document_loader=None,
        chunk_service=None,
        chroma_repository=None,
    ):
        # Construct defaults only when no implementation was injected.
        self.document_loader = document_loader or DocumentLoader()

        self.chunk_service = chunk_service or ChunkService()

        self.chroma_repository = chroma_repository or ChromaRepository()

        self.registry = DocumentRegistry()

    # ==================================================
    # Directory Ingestion
    # ==================================================

    def ingest_directory(
        self,
        directory: str,
    ) -> dict:
        """
        Ingest all PDFs in a folder.

        Duplicate files are skipped.
        """

        documents_processed = 0
        chunks_created = 0
        documents_skipped = 0

        pdf_files = sorted(Path(directory).rglob("*.pdf"))

        logger.info(f"Found {len(pdf_files)} PDFs")

        for pdf_file in pdf_files:
            # Aggregate per-file status so a directory can report documents,
            # chunks, and duplicates after all PDFs are attempted.
            result = self.ingest_file(str(pdf_file))

            documents_processed += result.get("documents", 0)

            chunks_created += result.get("chunks", 0)

            documents_skipped += result.get("skipped", 0)

        final_result = {
            "documents": documents_processed,
            "chunks": chunks_created,
            "skipped": documents_skipped,
        }

        logger.info(
            "ingestion.complete file=%s chunks=%s",
            [pdf.name for pdf in pdf_files],
            chunks_created,
        )

        return final_result

    # ==================================================
    # Single File Ingestion
    # ==================================================

    def ingest_file(
        self,
        file_path: str,
    ) -> dict:
        """
        Ingest a single PDF.

        Performs duplicate checking
        before indexing.
        """

        file_name = Path(file_path).name

        logger.info(f"Ingesting file: {file_name}")

        #
        # Hash the original bytes so a duplicate is detected before loading or
        # re-embedding pages.
        #
        document_hash = calculate_document_hash(file_path)

        #
        # Skip duplicate documents.
        #
        if self.registry.exists(document_hash):
            logger.info(f"Skipping already indexed document: {file_name}")

            return {
                "documents": 0,
                "chunks": 0,
                "skipped": 1,
            }

        #
        # Load document.
        #
        documents = self.document_loader.load_pdf(file_path)

        #
        # Add metadata.
        #
        for doc in documents:
            doc.metadata["document_hash"] = document_hash

            doc.metadata["file_name"] = file_name

        #
        # Create chunks.
        #
        chunks = self.chunk_service.split_documents(documents)

        #
        # Add hash metadata to chunks.
        #
        for chunk in chunks:
            chunk.metadata["document_hash"] = document_hash

            chunk.metadata["file_name"] = file_name

        #
        # Store in Chroma.
        #
        self.chroma_repository.add_chunks(chunks)

        #
        # Register document.
        #
        self.registry.register_document(
            file_name=file_name,
            file_path=file_path,
            document_hash=document_hash,
            chunk_count=len(chunks),
        )

        logger.info(f"Indexed document {file_name} chunks={len(chunks)}")

        return {
            "documents": 1,
            "chunks": len(chunks),
            "skipped": 0,
        }

    # ==================================================
    # Full Rebuild
    # ==================================================

    def rebuild_knowledge_base(
        self,
        directory: str,
    ) -> dict:
        """
        Full rebuild.

        Clears:
        - Chroma Collection
        - Registry

        Then rebuilds from scratch.
        """

        logger.info("Rebuilding knowledge base")

        #
        # Clear vector store.
        #
        self.chroma_repository.clear()

        #
        # Reset registry.
        #
        self.registry._save({"documents": []})

        return self.ingest_directory(directory)
