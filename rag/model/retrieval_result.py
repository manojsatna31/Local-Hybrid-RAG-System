"""
Retrieval Result

Represents a candidate chunk returned from
hybrid retrieval before reranking.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """
    Hybrid retrieval candidate.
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
