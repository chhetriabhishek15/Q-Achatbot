"""Pydantic models for API requests and responses."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, HttpUrl


class CrawlRequest(BaseModel):
    """Request model for crawling endpoint."""

    url: HttpUrl = Field(..., description="URL of the website to crawl")
    max_depth: Optional[int] = Field(2, ge=0, le=5, description="Maximum crawl depth")
    max_pages: Optional[int] = Field(100, ge=1, le=1000, description="Maximum pages to crawl")


class CrawlResponse(BaseModel):
    """Response model for crawling endpoint."""

    status: str = Field(..., description="Status of the crawl operation")
    pages_crawled: int = Field(..., description="Number of pages crawled")
    chunks_created: int = Field(..., description="Number of chunks created")
    message: str = Field(..., description="Status message")


class QueryRequest(BaseModel):
    """Request model for query endpoint."""

    question: str = Field(..., min_length=1, description="User's question")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of top results to retrieve")


class SourceInfo(BaseModel):
    """Source information for query response."""

    url: str = Field(..., description="Source URL")
    chunk_text: str = Field(..., description="Excerpt from source chunk")
    similarity: float = Field(..., ge=0.0, le=1.0, description="Similarity score")


class QueryResponse(BaseModel):
    """Response model for query endpoint."""

    answer: str = Field(..., description="Generated answer")
    sources: List[SourceInfo] = Field(..., description="Source documents used")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")


class StatusResponse(BaseModel):
    """Response model for status endpoint."""

    indexed: bool = Field(..., description="Whether the database is indexed")
    total_chunks: int = Field(..., description="Total number of chunks")
    total_pages: int = Field(0, description="Total number of pages")
    last_updated: Optional[str] = Field(None, description="Last update timestamp")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(..., description="Health status")
    version: str = Field(..., description="API version")

