"""
Document model used during ingestion.

Represents a source document before chunking.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """
    Represents a loaded document.

    Attributes:
        id: Unique document identifier.
        source: Original file path or file name.
        content: Full extracted text.
        metadata: Additional document metadata.
    """

    id: str
    source: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "content": self.content,
            "metadata": self.metadata,
        }
