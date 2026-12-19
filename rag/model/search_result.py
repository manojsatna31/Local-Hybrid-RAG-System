"""
Search result model returned by the retriever.

Represents a chunk retrieved from the vector database
along with its similarity score and metadata.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchResult:
    """
    Represents a retrieved chunk.

    Attributes:
        chunk_id: Unique chunk identifier.
        document_id: Parent document identifier.
        text: Retrieved chunk text.
        score: Similarity score returned by vector search.
        metadata: Chunk metadata.
    """

    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "score": self.score,
            "metadata": self.metadata,
        }
