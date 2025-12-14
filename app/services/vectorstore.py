"""Vector store service using ChromaDB."""

import logging
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Service for managing vector embeddings in ChromaDB."""

    def __init__(self, persist_directory: str = "./vector_db", collection_name: str = "documents"):
        """
        Initialize the vector store service.

        Args:
            persist_directory: Directory to persist the ChromaDB database
            collection_name: Name of the ChromaDB collection
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client: Optional[chromadb.ClientAPI] = None
        self.collection: Optional[chromadb.Collection] = None

    def initialize(self, embedding_function=None) -> None:
        """
        Initialize ChromaDB client and collection.

        Args:
            embedding_function: Optional custom embedding function
                (if None, uses default sentence-transformers)
        """
        try:
            logger.info(f"Initializing ChromaDB at {self.persist_directory}")

            # Create persistent client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )

            # Get or create collection
            # Note: ChromaDB will handle embeddings if we use their default function
            # But we're generating embeddings ourselves, so we'll store them directly
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

            logger.info(f"ChromaDB collection '{self.collection_name}' ready")

        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {str(e)}")
            raise

    def add_documents(
        self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]]
    ) -> None:
        """
        Add documents to the vector store.

        Args:
            texts: List of text chunks
            embeddings: List of embedding vectors
            metadatas: List of metadata dictionaries
        """
        if not self.collection:
            self.initialize()

        if len(texts) != len(embeddings) or len(texts) != len(metadatas):
            raise ValueError("Texts, embeddings, and metadatas must have the same length")

        try:
            logger.info(f"Adding {len(texts)} documents to vector store")

            # Generate IDs for documents
            ids = [f"doc_{i}" for i in range(len(texts))]

            # Add to collection with embeddings
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            logger.info(f"Successfully added {len(texts)} documents")

        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            raise

    def search(
        self, query_embedding: List[float], top_k: int = 5, threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            threshold: Minimum similarity threshold

        Returns:
            List of result dictionaries with text, metadata, and distance
        """
        if not self.collection:
            self.initialize()

        try:
            # Check collection count
            collection_count = self.collection.count()
            logger.info(f"Searching in collection with {collection_count} documents")
            
            if collection_count == 0:
                logger.warning("Collection is empty, cannot search")
                return []

            # Query the collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, collection_count),  # Don't request more than available
            )

            # Debug logging
            num_results = len(results.get("ids", [[]])[0]) if results.get("ids") else 0
            logger.info(f"ChromaDB query returned {num_results} results")
            
            # Format results
            formatted_results = []
            if results.get("ids") and len(results["ids"][0]) > 0:
                for i in range(len(results["ids"][0])):
                    # ChromaDB returns distances (lower is better for cosine)
                    # Convert to similarity score (1 - distance)
                    distance = results["distances"][0][i] if results.get("distances") else 1.0
                    similarity = 1.0 - distance
                    
                    logger.debug(f"Result {i}: distance={distance:.4f}, similarity={similarity:.4f}, threshold={threshold}")

                    if similarity >= threshold:
                        result = {
                            "text": results["documents"][0][i],
                            "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                            "similarity": similarity,
                            "distance": distance,
                        }
                        formatted_results.append(result)
                    else:
                        logger.debug(f"Result {i} filtered out: similarity {similarity:.4f} < threshold {threshold}")

            logger.info(f"Found {len(formatted_results)} similar documents (after threshold filter of {threshold})")
            
            # If no results after threshold, return top results anyway with lower threshold
            if len(formatted_results) == 0 and results.get("ids") and len(results["ids"][0]) > 0:
                logger.warning(f"No results met threshold {threshold}, returning top {min(3, len(results['ids'][0]))} results anyway")
                for i in range(min(3, len(results["ids"][0]))):  # Return top 3 at least
                    distance = results["distances"][0][i] if results.get("distances") else 1.0
                    similarity = 1.0 - distance
                    result = {
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                        "similarity": similarity,
                        "distance": distance,
                    }
                    formatted_results.append(result)
                    logger.info(f"Including result {i} with similarity {similarity:.4f} (below threshold but best available)")

            return formatted_results

        except Exception as e:
            logger.error(f"Error searching vector store: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def get_status(self) -> Dict[str, Any]:
        """
        Get status of the vector store.

        Returns:
            Dictionary with status information
        """
        if not self.collection:
            return {
                "initialized": False,
                "total_documents": 0,
            }

        try:
            count = self.collection.count()
            return {
                "initialized": True,
                "total_documents": count,
                "collection_name": self.collection_name,
            }
        except Exception as e:
            logger.error(f"Error getting status: {str(e)}")
            return {
                "initialized": False,
                "total_documents": 0,
                "error": str(e),
            }

    def clear(self) -> None:
        """Clear all documents from the vector store."""
        if not self.collection:
            return

        try:
            # Delete the collection and recreate it
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Vector store cleared")
        except Exception as e:
            logger.error(f"Error clearing vector store: {str(e)}")
            raise

