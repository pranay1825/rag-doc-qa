from src.ingest import Chunk
from src.vectorstore import VectorStore


def test_search_returns_most_relevant_chunk():
    chunks = [
        Chunk(text="The refund policy allows returns within 30 days.", source="policy.txt", chunk_id=0),
        Chunk(text="Our office is located in downtown Seattle.", source="policy.txt", chunk_id=1),
        Chunk(text="Employees receive 15 days of paid vacation per year.", source="policy.txt", chunk_id=2),
    ]
    store = VectorStore()
    store.build(chunks)

    results = store.search("How many days do I have to return an item?", top_k=1)

    assert len(results) == 1
    assert "refund" in results[0].chunk.text.lower()
