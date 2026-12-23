"""Data model for a source document before text chunking."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """Represent a document and its extracted content.

    Attributes:
        id: Unique document identifier.
        source: Original file path or file name.
        content: Complete text extracted from the source.
        metadata: Additional information associated with the document.
    """

    id: str
    source: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert this document into a JSON-serializable dictionary.

        Returns:
            dict: Document fields using the field names as keys.
        """
        return {
            "id": self.id,
            "source": self.source,
            "content": self.content,
            "metadata": self.metadata,
        }
