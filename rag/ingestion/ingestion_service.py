"""
Ingestion Service

Responsible for:

- Loading documents
- Duplicate detection
- Chunk generation
- Chroma ingestion
- Registry management
"""

# Standard library imports
from pathlib import Path

# Third-party imports

# Local application imports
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

    The pipeline is: load PDF → deduplicate by hash → split into chunks → store
    in Chroma → register the document. Duplicate files are skipped before any
    expensive loading or embedding work.

    Dependencies are injectable for tests or alternate loaders/repositories.

    Attributes:
        document_loader: Loads PDFs into LangChain Document objects.
        chunk_service: Splits documents into overlap-aware chunks.
        chroma_repository: Stores chunks in the Chroma vector store.
        registry: Tracks ingested documents and their hashes for dedup.
    """

    def __init__(
        self,
        document_loader=None,
        chunk_service=None,
        chroma_repository=None,
    ):
        """Initialise the IngestionService.

        Dependencies default to concrete implementations but can be injected
        for tests or alternate loaders/repositories.
        """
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

        Each file is processed via :meth:`ingest_file`, so duplicates are
        skipped and results are aggregated across the directory.

        Args:
            directory: Path to the folder containing PDF files.

        Returns:
            Dict with ``documents``, ``chunks``, and ``skipped`` counts.
        """

        documents_processed = 0
        chunks_created = 0
        documents_skipped = 0

        # Sort for deterministic ordering across runs.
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

        Performs duplicate checking by file hash before any loading or
        embedding work, then indexes the document's chunks in Chroma and
        records it in the registry.

        Args:
            file_path: Path to the PDF file to ingest.

        Returns:
            Dict with ``documents`` (1 or 0), ``chunks`` count, and
            ``skipped`` (1 if duplicate, else 0).
        """

        file_name = Path(file_path).name

        logger.info(f"Ingesting file: {file_name}")

        # Hash the original bytes so a duplicate is detected before loading or
        # re-embedding pages.
        document_hash = calculate_document_hash(file_path)

        # Skip duplicate documents that are already in the registry.
        if self.registry.exists(document_hash):
            logger.info(f"Skipping already indexed document: {file_name}")

            return {
                "documents": 0,
                "chunks": 0,
                "skipped": 1,
            }

        # Load the PDF into page-oriented LangChain documents.
        documents = self.document_loader.load_pdf(file_path)

        # Tag every page with the document hash and file name for provenance.
        for doc in documents:
            doc.metadata["document_hash"] = document_hash

            doc.metadata["file_name"] = file_name

        # Split pages into overlap-aware chunks.
        chunks = self.chunk_service.split_documents(documents)

        # Tag every chunk with the document hash and file name so retrieval
        # results can be traced back to the source document.
        for chunk in chunks:
            chunk.metadata["document_hash"] = document_hash

            chunk.metadata["file_name"] = file_name

        # Persist the chunks in the Chroma vector store.
        self.chroma_repository.add_chunks(chunks)

        # Record the document in the registry for future duplicate detection.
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
