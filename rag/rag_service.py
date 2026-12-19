"""
Retrieval-Augmented Generation (RAG) Service

Public facade used by:

- Flask APIs
- AI Agents
- MCP Servers
- CLI Tools

Pipeline:

Question
    ↓
Hybrid Retriever
    ↓
FlashRank Reranker
    ↓
Context Builder
    ↓
Answer Generator
"""

import os
from typing import Any, cast

from logging_setup import get_logger
from rag.generation.answer_generator import AnswerGenerator
from rag.knowledgebase.kb_manager import KBManager
from rag.model.rag_response import RagResponse
from rag.retrieval.context_builder import ContextBuilder
from rag.retrieval.reranker import FlashRankReranker
from rag.retrieval.retriever import HybridRetriever

logger = get_logger(__name__)


class RAGService:
    """
    Coordinate loading, retrieval, reranking, context building, and generation.

    This facade keeps clients independent from individual RAG implementation
    classes and also provides compatibility helpers for readiness and document
    management.
    """

    def __init__(self):

        # Share the same Chroma repository with retrieval so all pipeline stages
        # observe the same collection instance and persisted state.
        self.kb_manager = KBManager()

        self.retriever = HybridRetriever(chroma_repository=self.kb_manager.repository)

        self.reranker = FlashRankReranker()

        self.context_builder = ContextBuilder()

        self.answer_generator = AnswerGenerator()
        self.model = os.getenv("MODEL", "llama3.1:latest")

    # --------------------------------------------------
    # Compatibility APIs
    # --------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.kb_manager.ready

    @property
    def doc_count(self) -> int:
        return self.kb_manager.chunk_count

    def configure_model(self, model: str) -> None:
        """
        Configure the LLM model used for generation.

        Args:
            model: Model name
        """
        self.answer_generator.model = model

    def ensure_loaded(self) -> bool:
        """
        Load KB if required.
        """
        return self.kb_manager.ensure_loaded()

    def reset(self) -> None:
        """
        Reset KB state.
        """
        self.kb_manager.reset()

    def reload(self) -> bool:
        """
        Rebuild the KB.
        """
        return self.kb_manager.rebuild()

    def status(self) -> dict:
        """
        Current KB status.
        """
        kb_stats = self.kb_manager.stats()
        registry_stats = self.kb_manager.registry_stats()

        return {
            **kb_stats,
            "indexed_documents": registry_stats["document_count"],
            "registry_chunks": registry_stats["total_chunks"],
        }

    # --------------------------------------------------
    # Retrieval APIs
    # --------------------------------------------------

    def search(self, query: str):
        """
        Retrieval only.

        Returns reranked results.
        """

        if not self.ready:
            logger.warning("RAG not ready")
            return []

        # Retrieval does not generate an answer; this API is useful for
        # diagnostics and applications that want ranked source candidates.
        retrieval_results = self.retriever.retrieve(query=query)

        return self.reranker.rerank(
            query=query,
            results=retrieval_results,
        )

    def generate_answer(self, question: str, context: str, reranked_results: list) -> RagResponse:
        """
        Generate answer using the provided context.

        Args:
            question: User question
            context: Context from KB
            reranked_results: List of reranked retrieval results

        Returns:
            Generated answer
        """

        answer = self.answer_generator.generate(
            question=question,
            context=context,
        )
        return RagResponse(
            question=question,
            answer=answer.strip() if answer else "",
            sources=cast(list[Any], reranked_results),
        )

    # --------------------------------------------------
    # RAG APIs
    # --------------------------------------------------

    def query(self, question: str) -> RagResponse:
        """
        Full RAG flow.

        Args:
            question: User question

        Returns:
            RagResponse
        """

        if not self.ready:
            logger.warning("RAG queried before knowledge base loaded.")

            return RagResponse(
                question=question,
                answer=("Knowledge base is not loaded."),
                sources=[],
            )

        try:
            # First retrieve candidates by semantic and keyword matching.
            retrieval_results = self.retriever.retrieve(query=question)

            # Re-ranking improves result ordering, then the low floor removes
            # weak matches before context relevance is evaluated.
            reranked_results = self.reranker.rerank(
                query=question,
                results=retrieval_results,
            )
            reranked_results = [r for r in reranked_results if r.rerank_score >= 0.05]

            # Do not send an answer prompt if the configured context builder
            # finds no sufficiently relevant chunks.
            has_context = self.context_builder.has_relevant_context(reranked_results)

            if not has_context:
                logger.info("No relevant context found.")

                answer = self.answer_generator.generate_without_context(question)

                return RagResponse(
                    question=question,
                    answer=answer,
                    sources=[],
                )

            #
            # Build context
            #
            context = self.context_builder.build(reranked_results)

            #
            # Generate answer
            #
            answer = self.answer_generator.generate(
                question=question,
                context=context,
            )

            return RagResponse(
                question=question,
                answer=answer,
                sources=cast(list[Any], reranked_results),
            )

        except Exception:
            logger.exception("RAG query failed")

            return RagResponse(
                question=question,
                answer=("Unable to generate answer."),
                sources=[],
            )

    def retrieve_context(
        self,
        question: str,
    ) -> tuple[str, list[dict]]:
        """
        Retrieve context without generating the final answer.
        Returns:
        (
            context,
            sources
        )
        """
        if not self.ready:
            logger.warning("RAG queried before knowledge base loaded.")
            return "", []

        retrieval_results = self.retriever.retrieve(query=question)
        reranked_results = self.reranker.rerank(
            query=question,
            results=retrieval_results,
        )
        for i, result in enumerate(
            reranked_results[:10],
            start=1,
        ):
            logger.info(
                f"""
        Rank: {i}

        Hybrid: {result.hybrid_score:.4f}

        Rerank: {result.rerank_score:.4f}

        File: {result.metadata.get("file_name")}

        Page: {result.metadata.get("page")}

        Text:

        {result.text[:500]}
        """
            )
        if not self.context_builder.has_relevant_context(reranked_results):
            logger.info("No relevant context found.")
        context = self.context_builder.build(reranked_results)
        filtered_results = self.context_builder.filter_results(reranked_results)
        sources = []
        for result in filtered_results:
            sources.append(
                {
                    "filename": result.metadata.get("file_name", "unknown"),
                    "page": result.metadata.get("page", "-"),
                    "chunk_id": result.metadata.get("chunk_id", "-"),
                    "hybrid_score": round(result.hybrid_score, 4),
                    "rerank_score": round(result.rerank_score, 4),
                }
            )
        return context, sources

    # ==================================================
    # Document Management
    # ==================================================

    def add_document(self, file_path: str) -> dict:
        """
        Add a single document to the
        knowledge base.

        Duplicate detection is handled
        by the ingestion service.

        Args:
            file_path:
                Full PDF path.

        Returns:
            Operation result.
        """

        return self.kb_manager.add_document(file_path)

    def remove_document(self, file_name: str, delete_file: bool = False) -> dict:
        """
        Remove a single document and
        all associated chunks.

        Args:
            file_name:
                Document file name.
            delete_file:
                Whether to delete the file from disk.

        Returns:
            Operation result.
        """

        return self.kb_manager.remove_document(file_name, delete_file=delete_file)

    def reindex_document(self, file_name: str) -> dict:
        """
        Rebuild a single document.

        Existing chunks are removed
        before re-ingestion.

        Args:
            file_name:
                Document file name.

        Returns:
            Operation result.
        """

        return self.kb_manager.reindex_document(file_name)

    def list_documents(self) -> list[dict]:
        """
        Return all indexed documents.
        """

        return self.kb_manager.list_documents()

    def document_stats(self) -> dict:
        """
        Registry statistics.
        """

        return self.kb_manager.registry_stats()
