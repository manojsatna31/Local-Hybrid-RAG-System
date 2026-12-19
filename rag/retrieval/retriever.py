"""
Hybrid Retriever

Combines:

1. Vector Search (Chroma)
2. BM25 Keyword Search

Returns merged retrieval candidates that will
later be re-ranked using FlashRank.
"""

import hashlib
import os
from typing import Any

from rank_bm25 import BM25Okapi

from logging_setup import get_logger
from rag.knowledgebase.chroma_repository import ChromaRepository
from rag.model.retrieval_result import RetrievalResult

logger = get_logger(__name__)


class HybridRetriever:
    """
    Runs semantic and keyword retrieval, then combines both result sets.

    Environment variables control the candidate limits and relative weight of
    each retrieval branch without requiring code changes.
    """

    def __init__(
        self,
        chroma_repository: ChromaRepository | None = None,
    ):
        # Allow a repository to be injected for tests or alternate backends.
        self.repository = chroma_repository or ChromaRepository()

        # Candidate limits keep the reranking stage and BM25 index reasonably small.
        self.vector_top_k = int(
            os.getenv(
                "RAG_VECTOR_TOP_K",
                "10",
            )
        )

        self.bm25_top_k = int(
            os.getenv(
                "RAG_BM25_TOP_K",
                "10",
            )
        )

        self.vector_weight = float(
            os.getenv(
                "RAG_VECTOR_WEIGHT",
                "0.7",
            )
        )

        self.keyword_weight = float(
            os.getenv(
                "RAG_BM25_WEIGHT",
                "0.3",
            )
        )
        # Retained for configuration compatibility; filtering is applied later
        # only when an explicit threshold policy is enabled.
        self.min_hybrid_score = float(
            os.getenv(
                "RAG_MIN_HYBRID_SCORE",
                "0.20",
            )
        )

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def retrieve(
        self,
        query: str,
    ) -> list[RetrievalResult]:
        """
        Retrieve candidates with vector and BM25 search, then merge and rank them.

        Args:
            query: Natural-language user question.

        Returns:
            Deduplicated retrieval candidates sorted by descending hybrid score.
        """
        logger.info(f"Hybrid retrieval started for query: {query}")

        vector_results = self._vector_search(query=query)

        bm25_results = self._bm25_search(query=query)

        merged_results = self._merge_results(
            vector_results=vector_results,
            bm25_results=bm25_results,
        )

        logger.info(f"Vector Results: {len(vector_results)}")
        logger.info(f"BM25 Results: {len(bm25_results)}")
        logger.info(f"After Dedupe: {len(merged_results)}")

        logger.info(f"Hybrid retrieval produced {len(merged_results)} candidates")

        return merged_results

    # --------------------------------------------------
    # Vector Search
    # --------------------------------------------------

    def _vector_search(
        self,
        query: str,
    ) -> list[RetrievalResult]:
        """
        Retrieve the closest chunks by semantic similarity.

        Args:
            query: Natural-language user question.

        Returns:
            Candidate chunks with vector similarity scores.
        """
        try:
            search_results = self.repository.similarity_search(
                query=query,
                k=self.vector_top_k,
            )

            results: list[RetrievalResult] = []

            for doc, distance in search_results:
                metadata = doc.metadata if doc.metadata else {}

                # Chroma supplies a distance, while the rest of the pipeline uses
                # similarity scores. This conversion keeps zero distance at 1.0
                # and asymptotically approaches zero for larger distances.
                similarity = 1.0 / (1.0 + float(distance))

                results.append(
                    RetrievalResult(
                        chunk_id=metadata.get(
                            "chunk_id",
                            "",
                        ),
                        document_id=metadata.get(
                            "document_id",
                            "",
                        ),
                        text=doc.page_content,
                        vector_score=similarity,
                        metadata=metadata,
                    )
                )

            logger.info(f"Vector search returned {len(results)} results")

            return results

        except Exception:
            logger.exception("Vector search failed")
            return []

    # --------------------------------------------------
    # BM25 Search
    # --------------------------------------------------

    def _bm25_search(
        self,
        query: str,
    ) -> list[RetrievalResult]:
        """
        Retrieve chunks using BM25 over the collection's full text.

        Args:
            query: Natural-language user question.

        Returns:
            Top BM25 candidates for the query.
        """
        try:
            collection = self.repository.get_collection()

            collection_data = collection.get()

            documents = collection_data.get("documents", [])

            metadatas = collection_data.get("metadatas", [])

            ids = collection_data.get("ids", [])

            if not documents:
                return []

            # The in-memory index mirrors the complete Chroma collection.
            # Lowercasing and whitespace splitting provide consistent, lightweight tokenization.
            tokenized_docs = [document.lower().split() for document in documents]

            bm25 = BM25Okapi(tokenized_docs)

            query_tokens = query.lower().split()

            scores = bm25.get_scores(query_tokens)

            ranked_results = sorted(
                enumerate(scores),
                key=lambda x: x[1],
                reverse=True,
            )

            results: list[RetrievalResult] = []

            for index, score in ranked_results[: self.bm25_top_k]:
                metadata: dict[str, Any] = (
                    dict(metadatas[index]) if metadatas and metadatas[index] else {}
                )
                document_id_value = metadata.get("document_id", "")
                document_id = (
                    document_id_value if isinstance(document_id_value, str) else ""
                )

                results.append(
                    RetrievalResult(
                        chunk_id=ids[index],
                        document_id=document_id,
                        text=documents[index],
                        bm25_score=float(score),
                        metadata=metadata,
                    )
                )

            logger.info(f"BM25 search returned {len(results)} results")

            return results

        except Exception:
            logger.exception("BM25 search failed")
            return []

    # --------------------------------------------------
    # Text Normalization
    # --------------------------------------------------
    def _normalize_text(
        self,
        text: str,
    ) -> str:
        """Collapse whitespace and casing before generating a deduplication key."""
        return " ".join(text.lower().split())

    def _create_dedupe_key(
        self,
        result: RetrievalResult,
    ) -> str:
        """Build a stable identity from source, page, and normalized chunk text."""
        source = result.metadata.get("source", "unknown")
        page = result.metadata.get("page", -1)
        text_hash = hashlib.md5(
            self._normalize_text(result.text).encode("utf-8")
        ).hexdigest()
        return f"{source}|{page}|{text_hash}"

    # --------------------------------------------------
    # Hybrid Merge
    # --------------------------------------------------

    def _merge_results(
        self,
        vector_results: list[RetrievalResult],
        bm25_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Deduplicate retrieval results and combine vector/BM25 scores.

        Args:
            vector_results: Semantic candidates.
            bm25_results: Keyword candidates.

        Returns:
            Unique candidates sorted by descending weighted hybrid score.
        """
        merged: dict[
            str,
            RetrievalResult,
        ] = {}

        # Vector hits seed the merge and retain rich semantic score metadata.
        for result in vector_results:
            key = self._create_dedupe_key(result)
            merged[key] = result

        # Repeated BM25 hits are merged with existing chunks instead of creating
        # duplicate candidates. The strongest keyword score is retained.
        for result in bm25_results:
            key = self._create_dedupe_key(result)
            if key in merged:
                existing = merged[key]
                if not hasattr(existing, "bm25_score"):
                    existing.bm25_score = 0.0
                existing.bm25_score = max(existing.bm25_score, result.bm25_score)
            else:
                merged[key] = result

        # BM25 scores use raw corpus-dependent values, so normalize them relative
        # to the strongest score in this merged result set.
        max_bm25 = max(
            (result.bm25_score for result in merged.values()),
            default=1.0,
        )

        final_results = []

        for result in merged.values():
            normalized_bm25 = result.bm25_score / max_bm25 if max_bm25 > 0 else 0.0

            result.hybrid_score = (self.vector_weight * result.vector_score) + (
                self.keyword_weight * normalized_bm25
            )

            final_results.append(result)

        final_results.sort(
            key=lambda x: x.hybrid_score,
            reverse=True,
        )

        logger.info(f"Merged into {len(final_results)} hybrid results")

        return final_results
