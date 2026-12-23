"""Data model for a chunk returned by hybrid retrieval."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """Store a retrieval candidate and its available ranking scores.

    The vector and BM25 scores come from separate retrieval methods. The
    hybrid score combines them, while the rerank score is populated when a
    reranking step processes this candidate.

    Attributes:
        chunk_id: Unique identifier of the retrieved text chunk.
        document_id: Identifier of the source document.
        text: Text content of the chunk.
        vector_score: Score produced by vector similarity search.
        bm25_score: Score produced by keyword search.
        hybrid_score: Combined score from hybrid retrieval.
        rerank_score: Optional score assigned by a reranking model.
        metadata: Additional information associated with the chunk.
    """

    chunk_id: str
    document_id: str
    text: str

    vector_score: float = 0.0
    bm25_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: float = 0.0

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert this retrieval result into a JSON-serializable dictionary.

        Returns:
            dict: Candidate fields using their attribute names as keys.
        """
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "vector_score": self.vector_score,
            "bm25_score": self.bm25_score,
            "hybrid_score": self.hybrid_score,
            "rerank_score": self.rerank_score,
            "metadata": self.metadata,
        }
