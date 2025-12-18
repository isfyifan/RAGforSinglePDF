from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import json

load_dotenv()

client = OpenAI()
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=100)


# Loading and Chunking PDF with LlamaIndex
def load_and_chunk_pdf(path: str, chapters_path: str="chapters.json"):
    docs = PDFReader().load_data(file=path)
    chunks: list[dict] = []

    # Load chapters
    with open(chapters_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
        chapter_map = [(c["start"], c["end"], c["name"]) for c in config["chapters"]]
        """ chapter_map = [(0, 10, "Introduction"), (11, 50, "SUSTAINABLE SITES"), ...] """

    def get_chapter(page):
        for start, end, name in chapter_map:
            if start <= page <= end:
                return name

    for page, doc in enumerate(docs):
        text = getattr(doc, "text", None)
        if text:
            page_chunks = splitter.split_text(text)
            chapter = get_chapter(page)
        
            for chunk in page_chunks:
                chunks.append({
                    "text": chunk,
                    "page": page,
                    "chapter": chapter
                })

    return chunks

# Embedding with OpenAI Embed_Model
def embed_texts(texts: list[str], batch_size: int=100) -> list[list[float]]:
    
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=batch
        )

        """ response.data: List[Embedding]
            item: Embedding object """
        for item in response.data:
            all_embeddings.append(item.embedding)

    return all_embeddings
        
