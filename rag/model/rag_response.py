"""
RAG response model.

Represents the final response returned by the RAG pipeline,
including the generated answer and supporting sources.
"""

from dataclasses import dataclass, field

from rag.model.search_result import SearchResult


@dataclass
class RagResponse:
    """
    Final RAG response.

    Attributes:
        question: User question.
        answer: Generated answer.
        sources: Retrieved search results used to generate the answer.
    """

    question: str
    answer: str
    sources: list[SearchResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
        }
