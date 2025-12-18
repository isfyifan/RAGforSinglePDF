# RAG for Single PDF Query

A simple Retrieval-Augmented Generation (RAG) system for semantic question answering over single PDF document. Built for professionals who need accurate, citation-based answers from technical documentation.


**Key Features:**
- PDF ingestion with intelligent chunking
- Semantic search using OpenAI embeddings + Qdrant vector database
- Citation-based answers powered by GPT-4o
- Evaluation framework using RAGAS metrics
- Streamlit UI for interactive queries

## Architecture

```
PDF Document → Chunking → Embedding (OpenAI) → Vector Store (Qdrant)
                                                       ↓
User Query → Embedding → Semantic Search → Context Retrieval → LLM Response
```

## Evaluation Results

Tested on LEED v4 BD+C (green building certification) documentation:

| Metric | RAG System | Baseline GPT-4o |
|--------|-----------|-----------------|
| Context Precision | 97% | - |
| Answer Correctness | 0.71 | 0.58 |

**+21.6% improvement** in answer correctness over baseline.

## Getting Started

### Prerequisites

- Python 3.11+
- OpenAI API key
- Qdrant (local Docker or cloud)

### Installation

```bash
git clone https://github.com/isfyifan/RAGforSinglePDF.git
cd RAGforSinglePDF

# Install dependencies
pip install .
# or with uv
uv sync
```

### Configuration

1. Copy the environment template:
```bash
cp .env.example .env
```

2. Add your API keys to `.env`:
```
OPENAI_API_KEY=your_key_here
```

3. Place your PDF in the `data/` directory.

4. Create a `chapters.json` file to define the document structure:
```json
{
  "chapters": [
    {"start": 8, "end": 8, "name": "INTEGRATIVE PROCESS (IP)"},
    {"start": 9, "end": 10, "name": "IP Credit: Integrative Process"},
    {"start": 11, "end": 14, "name": "LOCATION AND TRANSPORTATION (LT)"}
  ]
}
```
Each entry maps page ranges to chapter names, enabling chapter-aware chunking and retrieval.


### Usage

**1. Start Qdrant:**

Open Docker Desktop and start the Qdrant container, or run:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

**2. Start FastAPI backend:**
```bash
uvicorn main:app --reload --port 8080
```

**3. Start Streamlit UI (new terminal):**
```bash
streamlit run streamlit_test.py
```

## Project Structure

```
pdf-rag/
├── main.py              # Entry point, PDF ingestion
├── data_loader.py       # PDF parsing and chunking
├── vector_db.py         # Qdrant operations
├── evaluation.py        # RAGAS evaluation pipeline
├── streamlit_test.py    # Web UI
├── datasets/                # Place your PDF here
└── eval/                # Evaluation datasets and results
```

## Tech Stack

- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector DB:** Qdrant
- **LLM:** GPT-4o
- **Evaluation:** RAGAS
- **Frontend:** Streamlit
- **Backend:** FastAPI

## Acknowledgments

Architecture inspired by [ProductionGradeRAGPythonApp](https://github.com/techwithtim/ProductionGradeRAGPythonApp) with simplified ingestion pipeline.

## License

MIT