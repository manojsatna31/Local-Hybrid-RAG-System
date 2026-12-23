"""Data model for a text chunk produced by document ingestion."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """Represent one text chunk extracted from a source document.

    Attributes:
        id: Unique chunk identifier.
        document_id: Identifier of the source document.
        text: Chunk content.
        metadata: Additional information associated with the chunk.
    """

    id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert this chunk into a JSON-serializable dictionary.

        Returns:
            dict: Chunk fields using the field names as keys.
        """
        return {
            "id": self.id,
            "document_id": self.document_id,
            "text": self.text,
            "metadata": self.metadata,
        }
