"""
Embedding Service

Responsible for generating embeddings using Ollama.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

from logging_setup import get_logger, setup_logging

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")


class EmbeddingService:
    """
    Wrapper around Ollama Embeddings.
    """

    def __init__(self):
        self.model_name = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")

        self.base_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")

        logger.info(
            f"Initializing embedding URL: {self.base_url}, model: {self.model_name}"
        )

        self.embeddings = OllamaEmbeddings(
            model=self.model_name,
            base_url=self.base_url,
        )

    def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate embedding for a single text.mira

        Args:
            text: Input text.

        Returns:
            Embedding vector.
        """
        return self.embeddings.embed_query(text)

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            return []

        logger.info(f"Generating embeddings for {len(texts)} chunks")

        return self.embeddings.embed_documents(texts)
