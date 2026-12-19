"""
Basic RAG Test
"""

import threading
import time

from rag.rag_service import RAGService

print(dir(RAGService))


def main():

    print("=" * 80)
    print("RAG TEST")
    print("=" * 80)

    rag = RAGService()
    # rag.ensure_loaded()

    print("\nLoading Knowledge Base...\n")

    loader_thread = threading.Thread(
        target=rag.ensure_loaded, daemon=True, name="rag-loader"
    )

    loader_thread.start()

    while not rag.ready:
        print(f"Loading... Documents={rag.doc_count}")
        time.sleep(2)

    print("\nKnowledge Base Ready")
    print(f"Chunks Loaded: {rag.doc_count}")

    while True:
        question = input("\nAsk Question (q to quit): ")

        if question.lower() in ("q", "quit", "exit"):
            break

        print("\nSearching...\n")

        response = rag.query(question=question)

        print("=" * 80)
        print("ANSWER")
        print("=" * 80)

        print(response.answer)

        print("\n")

        print("=" * 80)
        print(" SOURCES")
        print("=" * 80)

        if not response.sources:
            print("No sources used")

        else:
            for i, source in enumerate(response.sources, start=1):
                file_name = source.metadata.get("source", "unknown")

                print(f"{i}. {file_name}")

                hybrid_score = getattr(source, "hybrid_score", 0.0)
                rerank_score = getattr(source, "rerank_score", 0.0)

                print(f"   Hybrid : {hybrid_score:.4f}")

                print(f"   Rerank : {rerank_score:.4f}")

                print(f"   Chunk  : {source.chunk_id}")

    print("\nRAG Test Completed")


if __name__ == "__main__":
    main()
