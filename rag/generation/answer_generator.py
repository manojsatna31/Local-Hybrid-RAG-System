"""
Answer Generator

Responsible for generating the final answer
using the retrieved RAG context and LLM.
"""

import os

from openai import OpenAI

from logging_setup import get_logger

logger = get_logger(__name__)


class AnswerGenerator:
    """
    Generate grounded or fallback answers through an OpenAI-compatible LLM API.

    The client targets Ollama by default but can be pointed at any compatible
    BASE_URL and API_KEY configuration.
    """

    def __init__(self):

        # RAG-specific defaults keep the API compatible with local Ollama while
        # allowing deployment overrides through environment variables.
        self.base_url = os.getenv("BASE_URL", "http://localhost:11434/v1")

        self.api_key = os.getenv("API_KEY", "ollama")

        self.model = os.getenv("MODEL", "llama3.1:latest")

        self.temperature = float(os.getenv("RAG_TEMPERATURE", "0.2"))

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
        )

    # --------------------------------------------------
    # RAG Answer
    # --------------------------------------------------

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Generate answer using RAG context.

        Args:
            question: User question
            context: Retrieved context

        Returns:
            Generated answer
        """

        prompt = f"""
You are answering questions from educational content.

Use the provided context to answer the user's question.

Do not repeat instructions unless the question asks for a procedure.

If the context contains a reason, explanation, definition, or conclusion, provide that information directly.

Context:
{context}

Question:
{question}
"""

        try:
            # Record generation inputs and routing at debug/info level to help
            # trace which model and endpoint handled a request.
            logger.info(f"Generating answer using context {context}")
            logger.info(f"Generating answer using question {question}")
            logger.info(f"Model:{self.model} URL:{self.base_url}")
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {
                        "role": "system",
                        "content": ("Answer using the provided context."),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )

            answer = response.choices[0].message.content

            return answer.strip() if answer else ""

        except Exception:
            logger.exception("RAG answer generation failed")

            return "Unable to generate answer."

    # --------------------------------------------------
    # Fallback Answer
    # --------------------------------------------------

    def generate_without_context(
        self,
        question: str,
    ) -> str:
        """
        Generate answer using model knowledge
        when no KB match is found.

        Args:
            question: User question

        Returns:
            Generated answer
        """

        prompt = f"""
Answer the following question using
your general knowledge.

Question:
{question}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.5,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            answer = response.choices[0].message.content

            return answer.strip() if answer else ""

        except Exception:
            logger.exception("Fallback generation failed")

            return "Unable to generate answer."
