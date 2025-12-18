from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs_name", dim=1536):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection

        # create new collection if not exist
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
            )
        # calculate distance between vector points

    
    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(collection_name=self.collection, points=points)
    
    def search(self, query_vector, top_k: int=5):
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            with_payload=True,
            limit=top_k
        )

        contexts = []
        matches = []
        seen = set()

        """ r is ScoredPoint object (attributes: id/score/payload/vector) """
        for r in results:   
            payload: dict[str, object] = getattr(r, "payload", None) or {}

            text = payload.get("text", "")
            page0 = payload.get("page", None)
            page1 = (page0 + 1) if isinstance(page0, int) else None
            chapter = payload.get("chapter", "")

            if text:
                contexts.append(text)
                
                # Dedup
                if chapter not in seen:
                    seen.add(chapter)
                    matches.append({
                        "chapters": chapter,
                        "pages": page1
                    })

        chapters = [match["chapters"] for match in matches]
        pages = [match["pages"] for match in matches]

        return {"contexts": contexts, "chapters": chapters, "pages": pages}