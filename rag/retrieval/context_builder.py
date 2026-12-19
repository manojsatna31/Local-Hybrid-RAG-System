"""
Context Builder

Builds the final context sent to the LLM.

Responsibilities:

1. Apply relevance threshold
2. Select top-ranked chunks
3. Limit context size
4. Build source references
5. Generate final context text
"""

import os
from pathlib import Path

from logging_setup import get_logger
from rag.model.retrieval_result import RetrievalResult

logger = get_logger(__name__)


class ContextBuilder:
    """
    Converts reranked candidates into bounded, source-attributed LLM context.

    Environment variables determine how many chunks may be included and the
    minimum rerank score required for a chunk to be considered relevant.
    """

    def __init__(self):

        # Limit prompt size by chunk count in addition to filtering weak matches.
        self.max_chunks = int(os.getenv("RAG_MAX_CONTEXT_CHUNKS", "5"))

        # Chunks below this rerank score are excluded from the final context.
        self.min_rerank_score = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.20"))

    def build(
        self,
        results: list[RetrievalResult],
    ) -> str:
        """
        Build the final context supplied to the LLM.

        The generated context contains:

        - Source file name
        - Page number
        - Chunk identifier
        - Retrieved text

        This metadata helps:
        - answer grounding
        - source citation
        - debugging
        - future agent capabilities

        Args:
            results:
                Reranked retrieval results.

        Returns:
            Formatted context string.
        """

        filtered_results = self.filter_results(results)

        if not filtered_results:
            return ""

        context_parts = []

        # Number documents in context order to make source boundaries and
        # citation debugging explicit in the prompt.
        for index, result in enumerate(
            filtered_results,
            start=1,
        ):
            # Prefer an explicit display name; otherwise normalize an absolute
            # or relative source path to the filename only.
            file_name = (
                result.metadata.get("file_name")
                or Path(result.metadata.get("source", "unknown")).name
            )
            page = result.metadata.get("page", "?")

            chunk_id = result.metadata.get("chunk_id", "?")

            context_parts.append(
                f"""
    [Document {index}]
    Source: {file_name}
    Page: {page}
    Chunk: {chunk_id}

    {result.text}
    """.strip()
            )

        context = "\n\n---\n\n".join(context_parts)

        logger.info(f"Built context using {len(filtered_results)} chunks")

        return context

    def filter_results(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Remove weak rerank matches and cap the number of prompt chunks.

        Args:
            results: Reranked retrieval candidates.

        Returns:
            Relevant results ordered as received, limited to max_chunks.
        """

        if not results:
            return []

        # Filtering preserves reranker order; it does not rerank or resort results.
        filtered = [
            result for result in results if result.rerank_score >= self.min_rerank_score
        ]

        if not filtered:
            logger.warning("No results passed rerank threshold")

            return []

        return filtered[: self.max_chunks]

    def has_relevant_context(
        self,
        results: list[RetrievalResult],
    ) -> bool:
        """
        Determine whether retrieved results
        are relevant enough for RAG.

        Args:
            results: Retrieval results.

        Returns:
            True if valid context exists.
        """

        filtered = self.filter_results(results)

        return len(filtered) > 0

    def get_sources(
        self,
        results: list[RetrievalResult],
    ) -> list[dict]:
        """
        Return unique file/page pairs for UI or citation display.

        Returns:
            [
                {
                    "file_name": "...",
                    "page": 12
                }
            ]
        """

        unique = {}

        # Use file and page as the source identity so repeated chunks from the
        # same page are represented once.
        for result in results:
            file_name = result.metadata.get(
                "file_name", result.metadata.get("source", "unknown")
            )

            page = result.metadata.get("page", "-")

            key = (file_name, page)

            unique[key] = {
                "file_name": file_name,
                "page": page,
            }

        return list(unique.values())
