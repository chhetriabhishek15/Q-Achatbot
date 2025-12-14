# RAG Q&A Support Bot

A Q&A support bot that uses Retrieval Augmented Generation (RAG) to answer questions based on crawled website content. This project demonstrates the complete RAG workflow including web crawling, text cleaning, chunking, embedding generation, vector storage, and answer generation.

## Features

- 🌐 **Website Crawling**: Crawl websites using crawl4ai with configurable depth and page limits
- 🧹 **Text Cleaning**: Clean and normalize HTML content using docling
- 📝 **Text Chunking**: Split text into manageable chunks with overlap for better context
- 🔢 **Embeddings**: Generate embeddings using Hugging Face sentence-transformers
- 💾 **Vector Database**: Store and search embeddings using ChromaDB
- 🤖 **LLM Integration**: Generate answers using Google Gemini API
- 🚀 **FastAPI Backend**: RESTful API for crawling and querying
- 🎨 **Streamlit UI**: User-friendly interface for crawling and asking questions

## Technology Stack

- **Crawling**: [crawl4ai](https://github.com/unclecode/crawl4ai)
- **Text Cleaning**: [docling](https://github.com/docling-project/docling)
- **Embeddings**: [sentence-transformers](https://www.sbert.net/)
- **Vector Database**: [ChromaDB](https://www.trychroma.com/)
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **LLM**: Google Gemini API

## Project Structure

```
CrawldocRAG/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py          # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── crawler.py          # crawl4ai integration
│   │   ├── cleaner.py          # docling integration
│   │   ├── embeddings.py       # Sentence transformers
│   │   ├── vectorstore.py      # ChromaDB operations
│   │   └── llm.py              # Gemini API client
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py           # API endpoints
│   └── utils/
│       ├── __init__.py
│       ├── chunking.py         # Text chunking logic
│       └── config.py           # Configuration management
├── ui/
│   └── streamlit_app.py        # Streamlit UI
├── model_cache/                # Model storage directory
├── vector_db/                  # ChromaDB persistence
├── .env                        # Environment variables
├── .gitignore
├── requirements.txt
├── README.md
└── config.yaml                 # Application configuration
```

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   - Copy `.env.example` to `.env`
   - Add your Gemini API key:
     ```
     GEMINI_API_KEY=your_gemini_api_key_here
     ```

5. **Get a Gemini API key**:
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Add it to your `.env` file

## Configuration

Edit `config.yaml` to customize:

- **Crawling**: `max_depth`, `timeout`, `max_pages`
- **Chunking**: `chunk_size`, `chunk_overlap`
- **Retrieval**: `top_k`, `similarity_threshold`
- **LLM**: `model`, `temperature`, `max_tokens`

## Testing

Before running the full application, you can test each step of the pipeline individually:

### Individual Step Tests

```bash
# Activate virtual environment
.venv\Scripts\Activate.ps1  # Windows
# or
source venv/bin/activate     # Linux/Mac

# Test each step
python tests/test_step1_crawl.py      # Test crawling
python tests/test_step2_clean.py       # Test HTML to DoclingDocument
python tests/test_step3_chunk.py      # Test chunking
python tests/test_step4_embeddings.py # Test embeddings
python tests/test_step5_vectorstore.py # Test vector store
```

### Full Pipeline Test

```bash
python tests/test_full_pipeline.py
```

This will test the complete flow with the Wikipedia URL using 5 pages.

### Run All Tests

```bash
python tests/run_all_tests.py
```

See `tests/README.md` and `tests/DATA_FLOW.md` for more details.

## Usage

### Starting the FastAPI Server

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

### Starting the Streamlit UI

In a separate terminal:

```bash
streamlit run ui/streamlit_app.py
```

The UI will be available at `http://localhost:8501`

### Using the API

#### 1. Health Check

```bash
curl http://localhost:8000/api/health
```

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0"
}
```

#### 2. Crawl a Website

```bash
curl -X POST http://localhost:8000/api/crawl \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com",
    "max_depth": 2,
    "max_pages": 50
  }'
```

**Response:**
```json
{
  "status": "started",
  "pages_crawled": 0,
  "chunks_created": 0,
  "message": "Crawling and indexing started. Check /api/status for progress."
}
```

#### 3. Check Status

```bash
curl http://localhost:8000/api/status
```

**Response:**
```json
{
  "indexed": true,
  "total_chunks": 150,
  "total_pages": 10,
  "last_updated": "2024-12-15T10:30:00Z"
}
```

#### 4. Ask a Question

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the return policy?",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "answer": "The return policy allows returns within 30 days of purchase...",
  "sources": [
    {
      "url": "https://example.com/returns",
      "chunk_text": "...",
      "similarity": 0.92
    }
  ],
  "confidence": 0.85
}
```

### Using Postman

1. **Health Check**: `GET http://localhost:8000/api/health`

2. **Crawl Website**: 
   - Method: `POST`
   - URL: `http://localhost:8000/api/crawl`
   - Body (JSON):
     ```json
     {
       "url": "https://example.com",
       "max_depth": 2,
       "max_pages": 50
     }
     ```

3. **Check Status**: `GET http://localhost:8000/api/status`

4. **Query Question**:
   - Method: `POST`
   - URL: `http://localhost:8000/api/query`
   - Body (JSON):
     ```json
     {
       "question": "What is the return policy?",
       "top_k": 5
     }
     ```

## API Documentation

Once the FastAPI server is running, visit:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Workflow

1. **Crawl**: Use `/api/crawl` to crawl a website
2. **Wait**: Check `/api/status` until indexing is complete
3. **Query**: Use `/api/query` to ask questions about the crawled content

## Model Caching

The embedding model is automatically cached in the `./model_cache/` directory on first use. Subsequent runs will use the cached model, reducing startup time.

## Vector Database

ChromaDB stores embeddings persistently in the `./vector_db/` directory. The database persists between application restarts.

## Troubleshooting

### API Not Running
- Ensure the FastAPI server is started: `uvicorn app.main:app --reload`
- Check that port 8000 is not in use

### No Content Indexed
- Verify the crawl completed successfully using `/api/status`
- Check logs for crawling errors
- Ensure the website is accessible and allows crawling

### Low Quality Answers
- Increase `top_k` to retrieve more context
- Adjust `similarity_threshold` in `config.yaml`
- Try a different embedding model in `.env`

### Gemini API Errors
- Verify your API key is correct in `.env`
- Check your API quota and limits
- Ensure you have internet connectivity

## Development

### Code Standards

- Type hints throughout
- Docstrings for all functions/classes
- PEP 8 compliance
- Modular, testable code structure

### Adding New Features

1. Services are modular and can be extended independently
2. Add new endpoints in `app/api/routes.py`
3. Update schemas in `app/models/schemas.py` as needed

## License

This project is for educational purposes.

## Acknowledgments

- [crawl4ai](https://github.com/unclecode/crawl4ai) for web crawling
- [docling](https://github.com/docling-project/docling) for text cleaning
- [sentence-transformers](https://www.sbert.net/) for embeddings
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [Google Gemini](https://ai.google.dev/) for LLM capabilities

