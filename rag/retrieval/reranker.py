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
from pathlib import Path

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest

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


class FlashRankReranker:
    """
    FlashRank reranker.

    Uses a cross-encoder style reranker to
    improve relevance ordering.
    """

    def __init__(self):

        self.model_name = os.getenv("FLASHRANK_MODEL", "ms-marco-MiniLM-L-12-v2")

        logger.info(f"Initializing FlashRank model: {self.model_name}")

        self.ranker = Ranker(model_name=self.model_name)

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Rerank retrieval candidates.

        Args:
            query: User question
            results: Hybrid retrieval results

        Returns:
            Reranked retrieval results
        """

        if not results:
            return []

        try:
            passages = []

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

            #
            # Fail gracefully.
            # Return hybrid results.
            #
            return results

    def top_k(
        self,
        query: str,
        results: list[RetrievalResult],
        k: int,
    ) -> list[RetrievalResult]:
        """
        Rerank and return top-k.

        Args:
            query: User question
            results: Retrieval results
            k: Number of results

        Returns:
            Top-k reranked results
        """

        ranked = self.rerank(
            query=query,
            results=results,
        )

        return ranked[:k]
