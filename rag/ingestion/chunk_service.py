"""
Chunk Service

Splits LangChain documents into smaller chunks
ready for embedding and storage in ChromaDB.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from logging_setup import get_logger, setup_logging

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")


class ChunkService:
    """
    Chunking service.

    Input:
        List[Document]

    Output:
        List[Document]
    """

    def __init__(self):

        self.chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "1000"))

        self.chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def split_documents(
        self,
        documents: list,
    ) -> list:
        """
        Split documents into chunks.

        Args:
            documents: LangChain documents

        Returns:
            Chunked LangChain documents
        """

        if not documents:
            logger.warning("No documents supplied for chunking.")

            return []

        logger.info(f"Chunking {len(documents)} documents")

        chunks = self.text_splitter.split_documents(documents)

        #
        # Add chunk index
        #
        for index, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            file_name = Path(source).name

            chunk.metadata.update(
                {
                    "chunk_index": index,
                    "chunk_id": f"{file_name}_chunk_{index}",
                    "source_file": file_name,
                    "document_type": chunk.metadata.get("document_type", "unknown"),
                    #                 "document_type":"pdf"
                }
            )

        #             chunk.metadata["chunk_index" ] = index
        #             chunk.metadata[ "chunk_id" ] = f"chunk_{index}"

        logger.info(f"Created {len(chunks)} chunks")

        return chunks

    def split_document(
        self,
        document,
    ) -> list:
        """
        Split a single document.

        Args:
            document: LangChain Document

        Returns:
            Chunked documents
        """

        return self.split_documents([document])
