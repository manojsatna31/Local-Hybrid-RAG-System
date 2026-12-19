"""
Chunk model used by the RAG pipeline.

Represents a chunk generated from a source document.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """
    Represents a chunk of text extracted from a document.

    Attributes:
        id: Unique chunk identifier.
        document_id: Parent document identifier.
        text: Chunk content.
        metadata: Chunk metadata.
    """

    id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "text": self.text,
            "metadata": self.metadata,
        }
