"""LLM service using Google Gemini API."""

import logging
from typing import List, Dict, Any, Optional
import google.generativeai as genai

logger = logging.getLogger(__name__)


class LLMService:
    """Service for generating answers using Google Gemini API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-pro",
        temperature: float = 0.7,
        max_tokens: int = 500,
    ):
        """
        Initialize the LLM service.

        Args:
            api_key: Google Gemini API key
            model: Model name to use
            temperature: Temperature for generation
            max_tokens: Maximum tokens in response
        """
        self.api_key = api_key
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model: Optional[genai.GenerativeModel] = None

        # Configure the API
        genai.configure(api_key=api_key)

    def initialize(self) -> None:
        """Initialize the Gemini model."""
        try:
            logger.info(f"Initializing Gemini model: {self.model_name}")
            self.model = genai.GenerativeModel(self.model_name)
            logger.info("Gemini model initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing Gemini model: {str(e)}")
            raise

    def generate_answer(
        self, question: str, context_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate an answer to a question using retrieved context.

        Args:
            question: User's question
            context_chunks: List of retrieved context chunks with text and metadata

        Returns:
            Dictionary with answer, sources, and confidence
        """
        if not self.model:
            self.initialize()

        try:
            # Construct prompt with context
            prompt = self._construct_prompt(question, context_chunks)

            logger.info(f"Generating answer for question: {question[:50]}...")

            # Generate response
            generation_config = genai.types.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            )

            response = self.model.generate_content(
                prompt,
                generation_config=generation_config,
            )

            answer = response.text if response.text else "No answer generated."

            # Extract sources from context chunks
            sources = [
                {
                    "url": chunk.get("metadata", {}).get("url", ""),
                    "chunk_text": chunk.get("text", "")[:200] + "...",
                    "similarity": chunk.get("similarity", 0.0),
                }
                for chunk in context_chunks
            ]

            # Calculate confidence based on average similarity
            avg_similarity = (
                sum(chunk.get("similarity", 0.0) for chunk in context_chunks)
                / len(context_chunks)
                if context_chunks
                else 0.0
            )

            result = {
                "answer": answer,
                "sources": sources,
                "confidence": round(avg_similarity, 2),
            }

            logger.info("Answer generated successfully")
            return result

        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            raise

    def _construct_prompt(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Construct a prompt with question and context.

        Args:
            question: User's question
            context_chunks: Retrieved context chunks

        Returns:
            Formatted prompt string
        """
        context_text = "\n\n".join(
            [
                f"[Source {i+1} from {chunk.get('metadata', {}).get('url', 'unknown')}]:\n{chunk.get('text', '')}"
                for i, chunk in enumerate(context_chunks)
            ]
        )

        prompt = f"""You are a helpful assistant that answers questions based only on the provided context from a crawled website.

Context from the website:
{context_text}

Question: {question}

Instructions:
- Answer the question based ONLY on the information provided in the context above.
- If the context does not contain enough information to answer the question, say so clearly.
- Cite the sources you used in your answer.
- Be concise and accurate.

Answer:"""

        return prompt

