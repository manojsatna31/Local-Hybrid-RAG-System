"""
Answer Generator

Responsible for generating the final answer
using the retrieved RAG context and LLM.
"""

# Standard library imports
import os

# Third-party imports
from openai import OpenAI

# Local application imports
from logging_setup import get_logger

logger = get_logger(__name__)


class AnswerGenerator:
    """
    Generate grounded or fallback answers through an OpenAI-compatible LLM API.

    The client targets Ollama by default but can be pointed at any compatible
    BASE_URL and API_KEY configuration.

    Attributes:
        base_url: LLM endpoint base URL (defaults to local Ollama).
        api_key: API key for the LLM endpoint (defaults to "ollama").
        model: Default model name (defaults to "llama3.1:latest").
        temperature: Sampling temperature for generation (defaults to 0.2).
        client: OpenAI-compatible client used to call the LLM.
    """

    def __init__(self):
        """Initialise the AnswerGenerator from environment variables.

        Reads BASE_URL, API_KEY, MODEL, and RAG_TEMPERATURE from the
        environment, falling back to local-Ollama-friendly defaults when they
        are not set.
        """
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
        Generate a grounded answer using the retrieved RAG context.

        Builds a prompt that instructs the LLM to answer from the provided
        context, calls the OpenAI-compatible chat completion API, and returns
        the stripped answer text.

        Args:
            question: User question to answer.
            context: Retrieved context to ground the answer in.

        Returns:
            Generated answer string, or an empty string if the model returns
            no content.

        Raises:
            Exception: Propagates as a graceful fallback message
                ``"Unable to generate answer."`` instead of raising to the
                caller; the exception is logged for diagnostics.
        """

        # Compose the RAG prompt: system instruction + retrieved context +
        # user question. The model is told to answer directly from the context
        # and not to repeat instructions unless asked for a procedure.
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
            # Log generation inputs/routing for traceability of which model
            # and endpoint handled the request.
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

            # Strip surrounding whitespace; return empty string for no content.
            return answer.strip() if answer else ""

        except Exception:
            logger.exception("RAG answer generation failed")

            # Graceful fallback so callers always receive a string.
            return "Unable to generate answer."

    # --------------------------------------------------
    # Fallback Answer
    # --------------------------------------------------

    def generate_without_context(
        self,
        question: str,
    ) -> str:
        """
        Generate an answer using the model's general knowledge.

        Used when no knowledge-base match is found for the question. Uses a
        slightly higher temperature (0.5) than the grounded path to allow
        more creative responses from model memory.

        Args:
            question: User question to answer from general knowledge.

        Returns:
            Generated answer string, or an empty string if the model returns
            no content.

        Raises:
            Exception: Propagates as a graceful fallback message
                ``"Unable to generate answer."`` instead of raising to the
                caller; the exception is logged for diagnostics.
        """

        # Compose a general-knowledge prompt. No context is supplied, so the
        # model must rely on its own training data.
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

            # Strip surrounding whitespace; return empty string for no content.
            return answer.strip() if answer else ""

        except Exception:
            logger.exception("Fallback generation failed")

            # Graceful fallback so callers always receive a string.
            return "Unable to generate answer."
