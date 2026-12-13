"""
FlashRank ReRanker

Responsible for reranking hybrid retrieval results
using FlashRank.

Flow:

HybridRetriever
        ↓
RetrievalResult[]
        ↓
FlashRank
        ↓
Reranked RetrievalResult[]
"""

import os

from flashrank import Ranker, RerankRequest

from logging_setup import get_logger
from rag.model.retrieval_result import RetrievalResult

logger = get_logger(__name__)


class FlashRankReranker:
    """
    Reorder hybrid candidates using a FlashRank cross-encoder-style model.

    The reranker assigns a relevance score to each query/passage pair and
    returns passages in relevance order rather than producing new text.
    """

    def __init__(self):

        # Keep the model configurable so deployments can select a lighter or
        # higher-quality FlashRank model without changing application code.
        self.model_name = os.getenv("FLASHRANK_MODEL", "ms-marco-MiniLM-L-12-v2")

        logger.info(f"Initializing FlashRank model: {self.model_name}")

        self.ranker = Ranker(model_name=self.model_name)

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Score and reorder retrieval candidates for the supplied query.

        Args:
            query: Natural-language user question.
            results: Candidates returned by hybrid retrieval.

        Returns:
            The original result objects with rerank scores, ordered by relevance.
        """

        if not results:
            return []

        try:
            passages = []

            # FlashRank needs only stable chunk IDs and passage text. Metadata
            # remains attached to the original RetrievalResult objects.
            for result in results:
                passages.append(
                    {
                        "id": result.chunk_id,
                        "text": result.text,
                    }
                )

            rerank_request = RerankRequest(
                query=query,
                passages=passages,
            )

            reranked = self.ranker.rerank(rerank_request)

            # Map reranker IDs back to the original objects so hybrid scores,
            # document IDs, text, and metadata are not lost.
            lookup = {result.chunk_id: result for result in results}

            final_results = []

            for item in reranked:
                chunk_id = str(item["id"])

                score = float(item["score"])

                result = lookup.get(chunk_id)

                if not result:
                    continue

                result.rerank_score = score

                final_results.append(result)

            logger.info(f"FlashRank reranked {len(final_results)} results")

            return final_results

        except Exception:
            logger.exception("FlashRank reranking failed")

            # Preserve availability: on reranker failure, return the original
            # hybrid ordering rather than failing the entire RAG pipeline.
            return results

    def top_k(
        self,
        query: str,
        results: list[RetrievalResult],
        k: int,
    ) -> list[RetrievalResult]:
        """
        Rerank candidates and return only the requested number of highest-ranked results.

        Args:
            query: Natural-language user question.
            results: Candidates to rerank.
            k: Maximum number of reranked candidates to return.

        Returns:
            Top-k reranked results
        """

        ranked = self.rerank(
            query=query,
            results=results,
        )

        return ranked[:k]
