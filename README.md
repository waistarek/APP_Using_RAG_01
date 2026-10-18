
# RAG PDF Question Answering

A Python-based Retrieval-Augmented Generation (RAG) application for asking questions about PDF documents.

The project combines **FastAPI, Inngest, Google Gemini, Qdrant, LlamaIndex, and Streamlit** to build an event-driven document processing and question-answering workflow.

Users can upload PDF files, convert their text into vector embeddings, and retrieve relevant document passages to provide context for AI-generated answers.

> **Project status:** Local development prototype. The repository contains the application implementation but does not include an automated test suite or a verified production deployment.

## Features

- **PDF ingestion:** Upload PDF documents through a Streamlit interface.
- **Text extraction and chunking:** Process PDFs using LlamaIndex's `PDFReader` and `SentenceSplitter`.
- **Vector embeddings:** Generate document and query embeddings with Google's `gemini-embedding-001` model.
- **Vector storage:** Store embeddings and source metadata in Qdrant.
- **Semantic retrieval:** Find relevant text chunks using cosine similarity.
- **AI-powered answers:** Use Gemini to generate answers from retrieved document context.
- **Source references:** Display the source document names associated with retrieved passages.
- **Event-driven processing:** Coordinate ingestion and querying through Inngest functions.
- **Configurable retrieval:** Select between 1 and 20 document chunks when submitting a question.

## Architecture

The application has two main workflows: document ingestion and question answering.

```mermaid
flowchart TD
    A["Streamlit: PDF Upload"] --> B["Inngest: rag/ingest_pdf"]
    B --> C["PDFReader and SentenceSplitter"]
    C --> D["Gemini Embeddings"]
    D --> E["Qdrant Vector Database"]

    F["Streamlit: User Question"] --> G["Inngest: rag/query_pdf_ai"]
    G --> H["Gemini Query Embedding"]
    H --> I["Qdrant Similarity Search"]
    E --> I
    I --> J["Relevant Document Chunks"]
    J --> K["Gemini Answer Generation"]
    K --> L["Answer and Source Documents"]
```

### 1. Document Ingestion

1. A PDF is uploaded through the Streamlit interface.
2. The file is saved locally in the `uploads/` directory.
3. An Inngest event named `rag/ingest_pdf` is dispatched.
4. LlamaIndex extracts text from the PDF.
5. `SentenceSplitter` divides the text into overlapping chunks.
6. Gemini generates embeddings for the chunks.
7. Qdrant stores the embeddings with their text and source metadata.

The ingestion function uses two Inngest steps:

- `load-and-chunk`
- `embed-and-upsert`

**Note:** The upload confirmation indicates that an ingestion event was dispatched, not necessarily that processing has finished.

### 2. Question Answering

1. A user enters a question and selects the number of chunks to retrieve.
2. The Streamlit application dispatches the `rag/query_pdf_ai` event.
3. Gemini generates an embedding for the question.
4. Qdrant performs semantic similarity search against stored document embeddings.
5. The retrieved text chunks are incorporated into a prompt.
6. Gemini generates an answer using the retrieved context.
7. The frontend displays the answer and associated source document names.

The query workflow returns:

- `answer`: Generated response
- `sources`: Source document identifiers
- `num_contexts`: Number of retrieved text chunks used

Source references are document-level identifiers rather than page-level citations.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| FastAPI | Backend application and Inngest integration |
| Inngest | Event-driven workflows |
| Streamlit | PDF upload and question-answering interface |
| Google Gemini | Text embeddings and answer generation |
| Qdrant | Vector storage and semantic similarity search |
| LlamaIndex | PDF reading and text chunking |
| Pydantic | Data validation and workflow result models |
| Docker | Local Qdrant environment |

### Models and Configuration

The current implementation uses:

| Component | Configuration |
|---|---|
| Embedding model | `gemini-embedding-001` |
| Embedding dimension | 3072 |
| Generation model | `gemini-2.5-flash` by default |
| Chunk size | 1000 |
| Chunk overlap | 200 |
| Vector distance | Cosine |
| Qdrant collection | `docs` |
| Default retrieval limit | 5 chunks |
| Maximum UI retrieval limit | 20 chunks |

The generation model can be changed using the `GEMINI_MODEL` environment variable.

## Project Structure

```text
APP_Using_RAG_01/
├── main.py
├── streamlit_app.py
├── data_loader.py
├── vector_database.py
├── custom_types.py
├── requirement.txt
├── .gitignore
└── README.md
```

**Main files**

- `main.py` — FastAPI application and Inngest functions for ingestion and querying.
- `streamlit_app.py` — Streamlit user interface and Inngest event polling.
- `data_loader.py` — PDF extraction, chunking, and Gemini embeddings.
- `vector_database.py` — Qdrant collection management, vector upserts, and similarity search.
- `custom_types.py` — Pydantic models used by the application workflows.
- `requirement.txt` — Python package requirements.

The `uploads/` directory is created during local usage and excluded from Git.

## Getting Started

### Prerequisites

The local setup requires:

- Python 3.11, as documented for the original development environment
- pip
- Docker
- Node.js and npm
- A Google Gemini API key
- Internet access for Gemini API requests

### 1. Clone the Repository

```bash
git clone https://github.com/waistarek/APP_Using_RAG_01.git
cd APP_Using_RAG_01
```

### 2. Create a Python Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirement.txt
```

The current Streamlit implementation also imports `requests`, which is not yet listed in `requirement.txt`. Install it separately for this repository version:

```bash
python -m pip install requests
```

### 3. Configure Environment Variables

Create a `.env` file in the repository root:

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-2.5-flash
INNGEST_API_BASE=http://127.0.0.1:8288/v1
```

Replace `YOUR_GEMINI_API_KEY` with your own API key.

The `.env` file is excluded from Git and must not be committed.

### 4. Start Qdrant

Start a local Qdrant instance using Docker:

```bash
docker run --rm -p 6333:6333 \
  -v rag-qdrant-data:/qdrant/storage \
  qdrant/qdrant
```

The application expects Qdrant at:

```text
http://localhost:6333
```

The `QdrantStorage` class automatically creates the `docs` collection if it does not already exist.

### 5. Start FastAPI

Open a new terminal, activate the Python environment, and run:

```bash
uvicorn main:application --reload
```

FastAPI runs locally at:

```text
http://127.0.0.1:8000
```

The Inngest integration is served at `/api/inngest`.

### 6. Start the Inngest Development Server

Open another terminal:

```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest
```

The local Inngest development server coordinates the ingestion and query functions.

### 7. Start Streamlit

In another terminal with the Python environment activated:

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

All three local application components — FastAPI, Inngest, and Streamlit — must be running, together with Qdrant.

## Usage

### Ingest a Document

1. Open the Streamlit interface.
2. Select a PDF document.
3. Upload the document.
4. Wait for the corresponding ingestion function to complete in the Inngest development environment.

The application stores document chunks and embeddings in Qdrant for subsequent searches.

### Ask Questions

1. Enter a question about the indexed documents.
2. Choose the retrieval limit (`top_k`).
3. Click **Ask**.
4. Wait for the Inngest query function to complete.
5. Review the generated answer and source document names.

The frontend polls the Inngest development API for query results, with a configured timeout of 120 seconds.

## Implementation Details

### Chunking

PDF text is split using:

```python
SentenceSplitter(chunk_size=1000, chunk_overlap=200)
```

Chunk overlap helps preserve context across adjacent text segments.

### Vector Storage

The Qdrant collection uses 3072-dimensional embeddings with cosine similarity.

Each stored point contains:

- A UUID-based point identifier
- An embedding vector
- The original text chunk
- A document source identifier

The ingestion workflow generates deterministic UUIDs from the source identifier and chunk index.

### Context-Based Generation

The query workflow retrieves relevant text chunks and includes them in the prompt sent to Gemini.

The implementation uses:

- Temperature: `0.2`
- Maximum output tokens: `1024`

The application does not fine-tune the model. It uses retrieved document content as context during generation.

## Current Limitations

This repository is a local development prototype rather than a production-ready document platform.

Known limitations include:

- No authentication or user-specific document isolation.
- A shared Qdrant collection for indexed documents.
- PDF processing relies on text extraction; dedicated OCR is not implemented.
- Source references identify documents rather than precise PDF pages.
- The interface does not wait for ingestion completion before showing its upload success message.
- Query results depend on the availability and successful execution of the local Inngest development server.
- Re-indexing does not explicitly remove obsolete chunks from earlier versions of a document.
- Automated tests and production deployment configuration are not included in this repository.
- Dependency versions are not pinned, so compatibility may require verification when setting up a new environment.

AI-generated answers should be checked against the original source documents.

## Project Scope

This project demonstrates the integration of document processing, vector embeddings, semantic retrieval, and large language models in a Python application.

Its main focus is the implementation of an event-driven RAG workflow using FastAPI, Inngest, Gemini, Qdrant, LlamaIndex, and Streamlit.

The application is intended as a technical learning and portfolio project.
