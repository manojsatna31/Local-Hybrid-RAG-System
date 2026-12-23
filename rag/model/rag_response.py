"""Data model for the final response returned by the RAG pipeline."""

from dataclasses import dataclass, field

from rag.model.search_result import SearchResult


@dataclass
class RagResponse:
    """Represent an answer together with the sources used to produce it.

    Attributes:
        question: User question.
        answer: Generated answer.
        sources: Retrieved search results that support the answer.
    """

    question: str
    answer: str
    sources: list[SearchResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert this response into a JSON-serializable dictionary.

        Returns:
            dict: Response fields; each source is converted to a dictionary.
        """
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
        }
