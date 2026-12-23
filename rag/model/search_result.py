"""Data model for a ranked chunk returned by the retriever."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchResult:
    """Represent one chunk retrieved from the vector database.

    Attributes:
        chunk_id: Unique chunk identifier.
        document_id: Identifier of the source document.
        text: Retrieved chunk text.
        score: Similarity score returned by vector search.
        metadata: Additional information associated with the chunk.
    """

    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert this search result into a JSON-serializable dictionary.

        Returns:
            dict: Search-result fields using the field names as keys.
        """
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "score": self.score,
            "metadata": self.metadata,
        }
