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

from dotenv import load_dotenv

from logging_setup import get_logger, setup_logging
from rag.model.retrieval_result import RetrievalResult

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")
# logger = get_logger(__name__)


class ContextBuilder:
    """
    Builds LLM-ready context from
    reranked retrieval results.
    """

    def __init__(self):

        self.max_chunks = int(os.getenv("RAG_MAX_CONTEXT_CHUNKS", "5"))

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

        for index, result in enumerate(
            filtered_results,
            start=1,
        ):
            file_name = result.metadata.get("file_name") or  Path(  result.metadata.get("source", "unknown")).name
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
        Apply score filtering and chunk limits.

        Args:
            results: Retrieval results.

        Returns:
            Filtered retrieval results.
        """

        if not results:
            return []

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
        Return unique sources for UI display.

        Returns:
            [
                {
                    "file_name": "...",
                    "page": 12
                }
            ]
        """

        unique = {}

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
