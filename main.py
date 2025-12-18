import logging
from fastapi import FastAPI
from dotenv import load_dotenv
import uuid
import os
import datetime
from pydantic import BaseModel
from openai import OpenAI
from contextlib import asynccontextmanager

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAQQueryResult, RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc


load_dotenv()

# app = FastAPI()
logger = logging.getLogger("uvicorn")
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PDF_PATH = os.getenv("PDF_PATH", "datasets/LEED v4.1 BDC 200110_clean.pdf")
SOURCE_ID = "main_document"

@asynccontextmanager
async def lifespan(app: FastAPI):
        logger.info(f"Loading and indexing PDF: {PDF_PATH}")

        # Loading PDF and chunking
        chunks = load_and_chunk_pdf(PDF_PATH)
        logger.info(f"Loaded {len(chunks)} chunks")

        # Embedding
        texts = [c["text"] for c in chunks]
        embeded_texts = embed_texts(texts)

        # Generate IDs and payloads
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{SOURCE_ID}:{i}")) for i in range(len(chunks))]
        payloads = []
        for c in chunks:
            payloads.append({
                 "text": c["text"],
                 "page": c["page"],
                 "chapter": c["chapter"]
            })

        # Save to Qdrant
        QdrantStorage().upsert(ids, embeded_texts, payloads)
        logger.info(f"Successfully indexed {len(chunks)} chunks")

        app.state.chunks = chunks
        app.state.payloads = payloads

        yield

app = FastAPI(lifespan=lifespan)

@app.get("/")
def home():
    return {"Data": "Tested"}


# Request/Response models
class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    chapters: list[str]
    pages: list[int]
    contexts: list[str]

@app.post("/test-query")
def test_query(query: QueryRequest):
    return "Test-query ready"


@app.post("/query", response_model=QueryResponse)
async def query_PDF(request: QueryRequest):
    # Embedding user input
    query_vec = embed_texts([request.question])[0]

    store = QdrantStorage()
    found = store.search(query_vec, request.top_k)
    contexts = found["contexts"]
    chapters = found["chapters"]
    pages = found["pages"]

    if not contexts:
        return "No relevant context found"
    
    # Prompts
    context_block = "\n\n".join(f"- {c}" for c in contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {request.question}\n"
        "Answer concisely using the context above."
    )

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        temperature=0.2,
        messages=[
            {"role": "system", "content": 
             "Answer questions concisely and comprehensively based only on the context provided. Do not use external knowledge.\
                Include all related details (requirement, numbers, points) from the contexts."},
            {"role": "user", "content": user_content}
        ]
    )

    answer = response.choices[0].message.content.strip()

    return QueryResponse(
            answer=answer,
            chapters=chapters,
            pages=pages,
            contexts=contexts[:100]
        )


