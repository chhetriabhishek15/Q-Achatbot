"""FastAPI routes and endpoints."""

import logging
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, BackgroundTasks
from app.models.schemas import (
    CrawlRequest,
    CrawlResponse,
    QueryRequest,
    QueryResponse,
    StatusResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

# Global state (in production, use a proper state management solution)
app_state: Dict[str, Any] = {
    "indexing_in_progress": False,
    "last_crawl_result": None,
    "total_pages": 0,
    "total_chunks": 0,
}

router = APIRouter(prefix="/api", tags=["api"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns:
        Health status and API version
    """
    return HealthResponse(status="healthy", version="1.0.0")


@router.post("/crawl", response_model=CrawlResponse)
async def crawl_website(
    request: CrawlRequest,
    background_tasks: BackgroundTasks,
) -> CrawlResponse:
    """
    Crawl a website and index its content.

    Args:
        request: Crawl request with URL and parameters
        background_tasks: FastAPI background tasks

    Returns:
        Crawl response with status and statistics
    """
    if app_state["indexing_in_progress"]:
        raise HTTPException(
            status_code=409,
            detail="Indexing is already in progress. Please wait for it to complete.",
        )

    # Import here to avoid circular dependencies
    from app.main import index_website

    # Start indexing in background
    app_state["indexing_in_progress"] = True
    background_tasks.add_task(
        index_website,
        str(request.url),
        request.max_depth,
        request.max_pages,
    )

    return CrawlResponse(
        status="started",
        pages_crawled=0,
        chunks_created=0,
        message="Crawling and indexing started. Check /api/status for progress.",
    )


@router.post("/query", response_model=QueryResponse)
async def query_question(request: QueryRequest) -> QueryResponse:
    """
    Query the indexed content with a question.

    Args:
        request: Query request with question and top_k

    Returns:
        Query response with answer, sources, and confidence
    """
    if app_state["indexing_in_progress"]:
        raise HTTPException(
            status_code=409,
            detail="Indexing is in progress. Please wait for it to complete before querying.",
        )

    if app_state["total_chunks"] == 0:
        raise HTTPException(
            status_code=404,
            detail="No content indexed yet. Please crawl a website first using /api/crawl",
        )

    # Import here to avoid circular dependencies
    from app.main import query_rag

    try:
        result = await query_rag(request.question, request.top_k)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@router.get("/status", response_model=StatusResponse)
async def get_status() -> StatusResponse:
    """
    Get the status of the indexing system.

    Returns:
        Status response with indexing information
    """
    from app.main import get_vectorstore_status

    vectorstore_status = get_vectorstore_status()

    return StatusResponse(
        indexed=vectorstore_status.get("total_documents", 0) > 0,
        total_chunks=vectorstore_status.get("total_documents", 0),
        total_pages=app_state.get("total_pages", 0),
        last_updated=app_state.get("last_updated"),
    )

