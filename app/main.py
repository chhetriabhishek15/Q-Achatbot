"""FastAPI main application."""

import logging
import asyncio
import sys
import platform
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router, app_state
from app.utils.config import load_config, get_settings
from app.services.crawler import CrawlerService
from app.services.cleaner import CleanerService
from app.utils.chunking import TextChunker
from app.services.embeddings import EmbeddingService
from app.services.vectorstore import VectorStoreService
from app.services.llm import LLMService

# Fix for Windows asyncio subprocess issue with Python 3.13
if platform.system() == "Windows" and sys.version_info >= (3, 13):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Load configuration
config = load_config()
settings = get_settings()

# Initialize services
crawler_service = CrawlerService(
    max_depth=config.get("crawling", {}).get("max_depth", 2),
    timeout=config.get("crawling", {}).get("timeout", 30),
    max_pages=config.get("crawling", {}).get("max_pages", 100),
)

cleaner_service = CleanerService()

chunker = TextChunker(
    model_name=settings.embedding_model,
    chunk_size=config.get("chunking", {}).get("chunk_size", 500),
    chunk_overlap=config.get("chunking", {}).get("chunk_overlap", 50),
)

embedding_service = EmbeddingService(
    model_name=settings.embedding_model,
    cache_dir=settings.model_cache_dir,
)

vectorstore_service = VectorStoreService(
    persist_directory=settings.chroma_persist_dir,
)

# Validate API key before initializing LLM service
settings.validate_api_key()

llm_service = LLMService(
    api_key=settings.gemini_api_key,
    model=config.get("llm", {}).get("model", "gemini-pro"),
    temperature=config.get("llm", {}).get("temperature", 0.7),
    max_tokens=config.get("llm", {}).get("max_tokens", 500),
)

# Initialize FastAPI app
app = FastAPI(
    title="RAG Q&A Support Bot",
    description="A Q&A support bot using Retrieval Augmented Generation",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(router)


@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup."""
    try:
        # Ensure event loop policy is set for Windows Python 3.13+
        if platform.system() == "Windows" and sys.version_info >= (3, 13):
            loop = asyncio.get_event_loop()
            if not isinstance(loop, asyncio.ProactorEventLoop):
                # Create new loop with ProactorEventLoopPolicy
                policy = asyncio.WindowsProactorEventLoopPolicy()
                asyncio.set_event_loop_policy(policy)
                logger.info("Set Windows ProactorEventLoopPolicy for subprocess support")
        
        logger.info("Initializing services...")

        # Load embedding model
        embedding_service.load_model()

        # Initialize vector store
        vectorstore_service.initialize()

        # Initialize LLM service
        llm_service.initialize()

        logger.info("All services initialized successfully")
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        raise


async def index_website(url: str, max_depth: int = 2, max_pages: int = 100) -> None:
    """
    Index a website by crawling, cleaning, chunking, and storing embeddings.

    Args:
        url: URL to crawl
        max_depth: Maximum crawl depth
        max_pages: Maximum pages to crawl
    """
    try:
        logger.info(f"Starting indexing for {url}")

        # Step 1: Crawl website
        pages = await crawler_service.crawl_url(url, max_depth, max_pages)
        logger.info(f"Crawled {len(pages)} pages")

        if not pages:
            app_state["indexing_in_progress"] = False
            logger.warning("No pages crawled")
            return

        # Step 2: Convert HTML to DoclingDocuments
        docling_pages = cleaner_service.clean_pages_to_documents(pages)
        # Filter out pages that failed to convert
        valid_docling_pages = [p for p in docling_pages if p.get("docling_document") is not None]
        logger.info(f"Converted {len(valid_docling_pages)} pages to DoclingDocuments (out of {len(pages)} total)")

        if not valid_docling_pages:
            app_state["indexing_in_progress"] = False
            logger.warning("No valid DoclingDocuments created")
            return

        # Step 3: Chunk DoclingDocuments using HybridChunker
        chunks = chunker.chunk_pages(valid_docling_pages)
        logger.info(f"Created {len(chunks)} chunks")

        if not chunks:
            app_state["indexing_in_progress"] = False
            logger.warning("No chunks created")
            return

        # Step 4: Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embedding_service.generate_embeddings(texts)
        logger.info(f"Generated {len(embeddings)} embeddings")

        # Step 5: Store in vector database
        metadatas = [chunk["metadata"] for chunk in chunks]

        # Clear existing data before adding new
        vectorstore_service.clear()

        vectorstore_service.add_documents(texts, embeddings, metadatas)
        logger.info("Stored documents in vector database")

        # Update app state
        app_state["indexing_in_progress"] = False
        app_state["total_pages"] = len(docling_pages)
        app_state["total_chunks"] = len(chunks)
        app_state["last_updated"] = datetime.utcnow().isoformat()
        app_state["last_crawl_result"] = {
            "url": url,
            "pages": len(docling_pages),
            "chunks": len(chunks),
        }

        logger.info("Indexing completed successfully")

    except Exception as e:
        import traceback
        logger.error(f"Error during indexing: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        app_state["indexing_in_progress"] = False
        app_state["last_error"] = str(e)
        # Don't raise - let the background task complete gracefully


async def query_rag(question: str, top_k: int = 5) -> dict:
    """
    Query the RAG system with a question.

    Args:
        question: User's question
        top_k: Number of top results to retrieve

    Returns:
        Dictionary with answer, sources, and confidence
    """
    try:
        # Step 1: Generate query embedding
        query_embedding = embedding_service.generate_embedding(question)

        # Step 2: Search vector store
        threshold = config.get("retrieval", {}).get("similarity_threshold", 0.7)
        results = vectorstore_service.search(query_embedding, top_k, threshold)

        if not results:
            return {
                "answer": "I couldn't find relevant information to answer your question in the indexed content.",
                "sources": [],
                "confidence": 0.0,
            }

        # Step 3: Generate answer using LLM
        answer_result = llm_service.generate_answer(question, results)

        return answer_result

    except Exception as e:
        logger.error(f"Error during query: {str(e)}")
        raise


def get_vectorstore_status() -> dict:
    """
    Get the status of the vector store.

    Returns:
        Dictionary with vector store status
    """
    return vectorstore_service.get_status()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

