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
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv

from logging_setup import get_logger, setup_logging
from rag.generation.answer_generator import AnswerGenerator
from rag.knowledgebase.kb_manager import KBManager
from rag.model.rag_response import RagResponse
from rag.retrieval.context_builder import ContextBuilder
from rag.retrieval.reranker import FlashRankReranker
from rag.retrieval.retriever import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/agent.log"),
    project_root=PROJECT_ROOT,
)
logger = get_logger("agent-ui")
# logger = get_logger(__name__)


class RAGService:
    """
    Main public RAG entry point.

    Existing usages continue to work:

    rag = RAGService()

    rag.ensure_loaded()

    rag.ready

    rag.doc_count

    rag.reset()
    """

    def __init__(self):

        self.kb_manager = KBManager()

        self.retriever = HybridRetriever(chroma_repository=self.kb_manager.repository)

        self.reranker = FlashRankReranker()

        self.context_builder = ContextBuilder()

        self.answer_generator = AnswerGenerator()

    # --------------------------------------------------
    # Compatibility APIs
    # --------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.kb_manager.ready

    @property
    def doc_count(self) -> int:
        return self.kb_manager.chunk_count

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
        return self.kb_manager.stats()

    # --------------------------------------------------
    # Retrieval APIs
    # --------------------------------------------------

    def search(
        self,
        query: str,
    ):
        """
        Retrieval only.

        Returns reranked results.
        """

        if not self.ready:
            logger.warning("RAG not ready")
            return []

        retrieval_results = self.retriever.retrieve(query=query)

        return self.reranker.rerank(
            query=query,
            results=retrieval_results,
        )

    # --------------------------------------------------
    # RAG APIs
    # --------------------------------------------------

    def query(
        self,
        question: str,
    ) -> RagResponse:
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
            #
            # Retrieval
            #
            retrieval_results = self.retriever.retrieve(query=question)

            #
            # Re-ranking
            #
            reranked_results = self.reranker.rerank(
                query=question,
                results=retrieval_results,
            )
            reranked_results = [r for r in reranked_results if r.rerank_score >= 0.05]

            #
            # Context validation
            #
            has_context = self.context_builder.has_relevant_context(reranked_results)

            #
            # No relevant documents
            #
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

        File: {result.metadata.get('file_name')}

        Page: {result.metadata.get('page')}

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
