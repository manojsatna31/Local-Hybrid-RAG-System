"""
Ingestion Service

Responsible for building and updating the
knowledge base from source documents.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

from logging_setup import get_logger, setup_logging
from rag.ingestion.chunk_service import ChunkService
from rag.ingestion.document_loader import DocumentLoader
from rag.knowledgebase.chroma_repository import ChromaRepository

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")


class IngestionService:
    """
    Document ingestion pipeline.

    Flow:
        Load Documents
            ↓
        Create Chunks
            ↓
        Store In Chroma
    """

    def __init__(
        self,
        document_loader: DocumentLoader | None = None,
        chunk_service: ChunkService | None = None,
        chroma_repository: ChromaRepository | None = None,
    ):
        self.document_loader = document_loader or DocumentLoader()

        self.chunk_service = chunk_service or ChunkService()

        self.chroma_repository = chroma_repository or ChromaRepository()

    def ingest_directory(self, directory: str) -> dict:
        """
        Load all documents from a directory
        and store them in ChromaDB.

        Args:
            directory: Directory containing PDFs.

        Returns:
            Statistics dictionary.
        """
        logger.info(f"Starting ingestion from directory: {directory}")

        documents = self.document_loader.load_directory(directory)

        chunks = self.chunk_service.split_documents(documents)
        logger.info(f"Total chunks created: {len(chunks)}")

        self.chroma_repository.add_chunks(chunks)

        result = {
            "documents": len(documents),
            "chunks": len(chunks),
        }

        logger.info(
            f"Ingestion completed. "
            f"Documents={result['documents']} "
            f"Chunks={result['chunks']}"
        )

        return result

    def ingest_file(self, file_path: str) -> dict:
        """
        Load a single document and store it.

        Args:
            file_path: PDF file path.

        Returns:
            Statistics dictionary.
        """
        logger.info(f"Starting ingestion for file: {file_path}")

        document = self.document_loader.load_pdf(file_path)

        chunks = self.chunk_service.split_document(document)

        self.chroma_repository.add_chunks(chunks)

        result = {
            "documents": 1,
            "chunks": len(chunks),
        }

        logger.info(f"File ingestion completed. Chunks={result['chunks']}")

        return result

    def rebuild_knowledge_base(
        self,
        directory: str,
    ) -> dict:
        """
        Rebuild the entire knowledge base.

        Args:
            directory: Source document directory.

        Returns:
            Statistics dictionary.
        """
        logger.info("Rebuilding knowledge base")

        self.chroma_repository.clear()

        return self.ingest_directory(directory)
