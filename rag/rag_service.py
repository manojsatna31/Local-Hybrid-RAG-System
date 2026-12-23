"""Public facade for retrieval-augmented generation operations.

The service coordinates knowledge-base loading, hybrid retrieval, reranking,
context selection, answer generation, and document management.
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
    """Coordinate all components in the RAG pipeline.

    This class provides a stable interface for API, UI, agent, and command-line
    callers. It keeps the individual retrieval and generation components
    isolated from external applications.
    """

    def __init__(self):
        """Initialize the knowledge base and RAG pipeline components."""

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
        """Return whether the knowledge base is ready for queries."""
        return self.kb_manager.ready

    @property
    def doc_count(self) -> int:
        """Return the number of chunks stored in the vector database."""
        return self.kb_manager.chunk_count

    def configure_model(self, model: str) -> None:
        """Configure the language model used to generate answers.

        Args:
            model: Model name or identifier understood by the answer generator.
        """
        self.answer_generator.model = model

    def ensure_loaded(self) -> bool:
        """Load the knowledge base if it has not already been loaded.

        Returns:
            bool: ``True`` when loading succeeds or the base is already ready.
        """
        return self.kb_manager.ensure_loaded()

    def reset(self) -> None:
        """Reset the ready state without deleting stored documents."""
        self.kb_manager.reset()

    def reload(self) -> bool:
        """Rebuild the knowledge base from its configured source directory.

        Returns:
            bool: ``True`` on success; ``False`` if rebuilding fails.
        """
        return self.kb_manager.rebuild()

    def status(self) -> dict:
        """Return knowledge-base runtime and registry status.

        Returns:
            dict: Combined runtime, collection, and document statistics.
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
        """Retrieve and rerank matching chunks without generating an answer.

        Args:
            query: Search query or user question.

        Returns:
            list: Reranked retrieval candidates, or an empty list when the
            knowledge base is not ready.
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
        """Generate an answer from a question and already-built context.

        Args:
            question: User question to answer.
            context: Text context assembled from indexed documents.
            reranked_results: Reranked retrieval results used as sources.

        Returns:
            RagResponse: Generated answer with supporting source candidates.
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
        """Run the complete retrieval, reranking, and answer pipeline.

        Args:
            question: User question to answer.

        Returns:
            RagResponse: An answer and its supporting sources. If the knowledge
            base is unavailable or generation fails, the response explains the
            failure and contains no sources.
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

            # Assemble the accepted matches into text passed to the model.
            context = self.context_builder.build(reranked_results)

            # Send the question and selected context to the answer generator.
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
        """Retrieve and assemble context without calling the answer generator.

        Args:
            question: User question used for retrieval.

        Returns:
            tuple[str, list[dict]]: The assembled context text and a list of
            source metadata dictionaries.
        """
        if not self.ready:
            logger.warning("RAG queried before knowledge base loaded.")
            return "", []

        retrieval_results = self.retriever.retrieve(query=question)
        reranked_results = self.reranker.rerank(
            query=question,
            results=retrieval_results,
        )
        # Log the ten highest-ranked candidates for diagnostics.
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
        # Keep only matches accepted by the context builder for source output.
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
        """Add one document to the knowledge base.

        Args:
            file_path: Path to the document to ingest.

        Returns:
            dict: Status and ingestion details from the knowledge-base manager.
        """

        return self.kb_manager.add_document(file_path)

    def remove_document(self, file_name: str, delete_file: bool = False) -> dict:
        """Remove one document and all of its vector chunks.

        Args:
            file_name: Name of the registered document.
            delete_file: Whether to delete the source file from disk.

        Returns:
            dict: Deletion status and details.
        """

        return self.kb_manager.remove_document(file_name, delete_file=delete_file)

    def reindex_document(self, file_name: str) -> dict:
        """Remove and ingest one document again.

        Args:
            file_name: Name of the document to rebuild.

        Returns:
            dict: Reindexing status and ingestion details.
        """

        return self.kb_manager.reindex_document(file_name)

    def list_documents(self) -> list[dict]:
        """Return all documents registered in the knowledge base.

        Returns:
            list[dict]: Registered document entries.
        """

        return self.kb_manager.list_documents()

    def document_stats(self) -> dict:
        """Return document and chunk totals from the registry.

        Returns:
            dict: Registry statistics.
        """

        return self.kb_manager.registry_stats()
