"""Text chunking utility using docling's HybridChunker."""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from docling.chunking import HybridChunker

logger = logging.getLogger(__name__)


class TextChunker:
    """Utility for chunking DoclingDocuments using docling's HybridChunker."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the text chunker with docling's HybridChunker.

        Args:
            model_name: Name of the embedding model (used to get matching tokenizer)
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of tokens to overlap between chunks
        """
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunker: Optional[HybridChunker] = None

    def _initialize_chunker(self) -> None:
        """Initialize the HybridChunker using sentence-transformers model name."""
        if self.chunker is not None:
            return

        try:
            logger.info(f"Initializing HybridChunker with model: {self.model_name}")
            
            # HybridChunker can accept the model name directly (sentence-transformers model)
            # It will handle tokenization internally using the model's tokenizer
            self.chunker = HybridChunker(
                tokenizer=self.model_name,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            
            logger.info("HybridChunker initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing HybridChunker: {str(e)}")
            raise

    def chunk_docling_document(
        self, docling_document, metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Chunk a DoclingDocument using docling's HybridChunker.

        Args:
            docling_document: DoclingDocument object to chunk
            metadata: Metadata to attach to each chunk (e.g., url, timestamp)

        Returns:
            List of chunk dictionaries with text and metadata
        """
        if docling_document is None:
            return []

        if self.chunker is None:
            self._initialize_chunker()

        metadata = metadata or {}
        chunks = []

        try:
            # Use docling's HybridChunker to chunk the document
            chunk_objects = list(self.chunker.chunk(dl_doc=docling_document))

            for idx, chunk_obj in enumerate(chunk_objects):
                # Extract text from chunk
                chunk_text = chunk_obj.text if hasattr(chunk_obj, 'text') else str(chunk_obj)

                chunk_data = {
                    "text": chunk_text,
                    "chunk_index": idx,
                    "metadata": {
                        **metadata,
                        "timestamp": datetime.utcnow().isoformat(),
                    },
                }
                chunks.append(chunk_data)

            logger.info(f"Created {len(chunks)} chunks from DoclingDocument")
            return chunks

        except Exception as e:
            logger.error(f"Error chunking DoclingDocument: {str(e)}")
            # Fallback: export document to text and create a single chunk
            try:
                text = docling_document.export_to_markdown()
                if text and text.strip():
                    chunk_data = {
                        "text": text,
                        "chunk_index": 0,
                        "metadata": {
                            **metadata,
                            "timestamp": datetime.utcnow().isoformat(),
                        },
                    }
                    return [chunk_data]
            except Exception as fallback_error:
                logger.error(f"Fallback chunking also failed: {str(fallback_error)}")
            
            return []

    def chunk_pages(
        self, pages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Chunk DoclingDocuments from multiple pages.

        Args:
            pages: List of page dictionaries with 'docling_document' and 'url' keys

        Returns:
            List of chunk dictionaries
        """
        if self.chunker is None:
            self._initialize_chunker()

        all_chunks = []

        for page in pages:
            docling_document = page.get("docling_document")
            url = page.get("url", "")

            if docling_document is None:
                logger.warning(f"No DoclingDocument found for {url}, skipping")
                continue

            metadata = {
                "url": url,
                "source": "crawled_website",
            }

            chunks = self.chunk_docling_document(docling_document, metadata)
            all_chunks.extend(chunks)

        logger.info(f"Created {len(all_chunks)} total chunks from {len(pages)} pages")
        return all_chunks

