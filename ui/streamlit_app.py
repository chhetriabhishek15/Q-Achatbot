"""Streamlit UI for RAG Q&A Support Bot."""

import streamlit as st
import requests
import time
from typing import Dict, Any

# API base URL
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="RAG Q&A Support Bot",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 RAG Q&A Support Bot")
st.markdown("Crawl websites and ask questions based on the crawled content.")


def check_api_health() -> bool:
    """Check if the API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/api/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def get_status() -> Dict[str, Any]:
    """Get the status of the indexing system."""
    try:
        response = requests.get(f"{API_BASE_URL}/api/status", timeout=5)
        if response.status_code == 200:
            return response.json()
        return {}
    except Exception as e:
        st.error(f"Error getting status: {str(e)}")
        return {}


def crawl_website(url: str, max_depth: int = 2, max_pages: int = 100) -> Dict[str, Any]:
    """Start crawling a website."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/crawl",
            json={"url": url, "max_depth": max_depth, "max_pages": max_pages},
            timeout=10,
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.json().get("detail", "Unknown error")}
    except Exception as e:
        return {"error": str(e)}


def query_question(question: str, top_k: int = 5) -> Dict[str, Any]:
    """Query the RAG system."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/query",
            json={"question": question, "top_k": top_k},
            timeout=30,
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.json().get("detail", "Unknown error")}
    except Exception as e:
        return {"error": str(e)}


# Check API health
if not check_api_health():
    st.error(
        f"⚠️ API is not running. Please start the FastAPI server first:\n\n"
        f"```bash\nuvicorn app.main:app --reload\n```"
    )
    st.stop()

# Sidebar for status
with st.sidebar:
    st.header("📊 Status")
    status = get_status()

    if status:
        if status.get("indexed"):
            st.success("✅ Indexed")
            st.metric("Total Chunks", status.get("total_chunks", 0))
            st.metric("Total Pages", status.get("total_pages", 0))
            if status.get("last_updated"):
                st.caption(f"Last updated: {status.get('last_updated')}")
        else:
            st.warning("⚠️ Not indexed")
            st.info("Crawl a website to start indexing.")

# Main content
tab1, tab2 = st.tabs(["🔍 Crawl Website", "❓ Ask Question"])

# Tab 1: Crawl Website
with tab1:
    st.header("Crawl and Index a Website")

    col1, col2 = st.columns(2)

    with col1:
        url_input = st.text_input(
            "Website URL",
            placeholder="https://example.com",
            help="Enter the URL of the website you want to crawl",
        )

    with col2:
        max_depth = st.number_input(
            "Max Depth",
            min_value=0,
            max_value=5,
            value=2,
            help="Maximum depth to crawl (0 = only the main page)",
        )

    max_pages = st.number_input(
        "Max Pages",
        min_value=1,
        max_value=1000,
        value=100,
        help="Maximum number of pages to crawl",
    )

    if st.button("🚀 Start Crawling", type="primary", use_container_width=True):
        if not url_input:
            st.error("Please enter a URL")
        else:
            with st.spinner("Starting crawl..."):
                result = crawl_website(url_input, max_depth, max_pages)

            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.success("✅ Crawling started!")
                st.info(
                    "The crawling process is running in the background. "
                    "Check the status in the sidebar and wait for indexing to complete."
                )

                # Show progress
                progress_bar = st.progress(0)
                status_text = st.empty()

                # Poll status
                for i in range(100):
                    time.sleep(1)
                    current_status = get_status()
                    if current_status.get("indexed") and current_status.get("total_chunks", 0) > 0:
                        progress_bar.progress(100)
                        status_text.success("✅ Indexing completed!")
                        st.balloons()
                        break
                    else:
                        progress = min(i + 1, 90)  # Cap at 90% until done
                        progress_bar.progress(progress)
                        status_text.info(f"Indexing in progress... ({progress}%)")

# Tab 2: Ask Question
with tab2:
    st.header("Ask a Question")

    question = st.text_area(
        "Your Question",
        placeholder="What is the return policy?",
        help="Ask a question about the crawled website content",
        height=100,
    )

    top_k = st.slider(
        "Number of sources to retrieve",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of relevant chunks to retrieve for answering",
    )

    if st.button("🔍 Get Answer", type="primary", use_container_width=True):
        if not question:
            st.error("Please enter a question")
        else:
            with st.spinner("Searching and generating answer..."):
                result = query_question(question, top_k)

            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                # Display answer
                st.subheader("💡 Answer")
                st.write(result.get("answer", "No answer generated."))

                # Display confidence
                confidence = result.get("confidence", 0.0)
                st.metric("Confidence", f"{confidence:.2%}")

                # Display sources
                sources = result.get("sources", [])
                if sources:
                    st.subheader("📚 Sources")
                    for i, source in enumerate(sources, 1):
                        with st.expander(f"Source {i}: {source.get('url', 'Unknown')}"):
                            st.write(f"**Similarity:** {source.get('similarity', 0):.2%}")
                            st.write(f"**Excerpt:**")
                            st.code(source.get("chunk_text", ""), language="text")
                else:
                    st.info("No sources found.")

# Footer
st.markdown("---")
st.caption("Built with FastAPI, Streamlit, crawl4ai, docling, sentence-transformers, ChromaDB, and Gemini API")

