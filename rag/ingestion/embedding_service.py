"""
Embedding Service

Responsible for generating embeddings using Ollama.

NOTE:
    Below method are not used -- this is just for the demonstration purpose only
    - def embed_text(self, text: str, ) -> list[float]:
    - def embed_texts(self,texts: list[str],) -> list[list[float]]:

    ChromaRepository uses Chroma's embedding_function directly —
    Chroma calls embed_query()/embed_documents() on the OllamaEmbeddings
    object without going through this method. This is retained for
    non-Chroma code paths (tests, custom retrievers)
    for more details raad docs/embedding-internals.md
"""

# Standard library imports
import os

# Third-party imports
from langchain_ollama import OllamaEmbeddings

# Local application imports
from logging_setup import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """
    Wrap Ollama embedding configuration for Chroma query and document vectors.

    Query and batch methods intentionally remain separate because they serve
    different stages: one vector for retrieval and vectors for indexed chunks.

    Attributes:
        model_name: Ollama embedding model name (default "nomic-embed-text").
        base_url: Ollama host URL (default "http://localhost:11434").
        embeddings: Configured ``OllamaEmbeddings`` instance.
    """

    def __init__(self):
        """Initialise the EmbeddingService from environment variables.

        Reads ``RAG_EMBEDDING_MODEL`` and ``OLLAMA_HOST`` from the
        environment, falling back to local-Ollama-friendly defaults.
        """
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
        Generate an embedding vector for a single text.

        This is a thin wrapper around ``OllamaEmbeddings.embed_query`` and is
        retained for non-Chroma code paths (tests, custom retrievers). Chroma
        itself calls ``embed_query``/``embed_documents`` directly.

        Args:
            text: Input text to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        return self.embeddings.embed_query(text)

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embedding vectors for multiple texts.

        Returns an empty list for an empty input instead of calling the
        backend with no documents.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors, one per input text.
        """
        if not texts:
            return []

        logger.info(f"Generating embeddings for {len(texts)} chunks")

        return self.embeddings.embed_documents(texts)
