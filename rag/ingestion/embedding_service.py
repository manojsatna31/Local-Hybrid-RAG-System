"""
Embedding Service

Responsible for generating embeddings using Ollama.
"""

import os

from langchain_ollama import OllamaEmbeddings

from logging_setup import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """
    Wrap Ollama embedding configuration for Chroma query and document vectors.

    Query and batch methods intentionally remain separate because they serve
    different stages: one vector for retrieval and vectors for indexed chunks.
    """

    def __init__(self):
        # Environment overrides permit switching embedding models or Ollama hosts
        # without changing repository or retriever code.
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
