"""Embedding generation service using sentence-transformers."""

import logging
import os
from pathlib import Path
from typing import List, Optional
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings using sentence-transformers."""

    def __init__(self, model_name: str, cache_dir: str = "./model_cache"):
        """
        Initialize the embedding service.

        Args:
            model_name: Name of the sentence-transformer model
            cache_dir: Directory to cache the model
        """
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model: Optional[SentenceTransformer] = None

    def load_model(self) -> SentenceTransformer:
        """
        Load the embedding model, using cache if available.

        Returns:
            Loaded SentenceTransformer model
        """
        if self.model is not None:
            return self.model

        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            logger.info(f"Cache directory: {self.cache_dir}")

            # Load model with cache directory
            self.model = SentenceTransformer(
                self.model_name,
                cache_folder=str(self.cache_dir),
            )

            logger.info("Model loaded successfully")
            return self.model

        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        if self.model is None:
            self.load_model()

        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

            # Convert numpy arrays to lists
            embeddings_list = embeddings.tolist()

            logger.info(f"Generated {len(embeddings_list)} embeddings")
            return embeddings_list

        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text string to embed

        Returns:
            Embedding vector
        """
        embeddings = self.generate_embeddings([text])
        return embeddings[0] if embeddings else []

