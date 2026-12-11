from app.vector_store import VectorStore

def test_add_or_search_ranks_closest_first(tmp_path):
    store = VectorStore(
        dim=4,
        index_path=str(tmp_path / "index.faiss"),
        metadata_path=str(tmp_path / "metadata.json"),
    )

    vectors = [[1, 0, 0, 0], 
               [0, 1, 0, 0], 
               [0, 0, 1, 0]]
    chunks = [
        {"source_file": "a.txt", "chunk_index": 0, "text": "apple"},
        {"source_file": "a.txt", "chunk_index": 1, "text": "banana"},
        {"source_file": "b.txt", "chunk_index": 0, "text": "car"},
    ]
    store.add(vectors, chunks)

    results = store.search([0.9, 0.1, 0, 0], top_k=2)
    assert len(results) == 2
    assert results[0][0]["text"] == "apple"

def test_persistence_survives_reload(tmp_path):
    index_path = str(tmp_path / "index.faiss")
    metadata_path = str(tmp_path / "metadata.json")

    store = VectorStore(dim=4, index_path=index_path, metadata_path=metadata_path)
    store.add([[1, 0, 0, 0]], [{"source_file": "x.txt", "chunk_index": 0, "text": "hello"}])

    reloaded = VectorStore(dim=4, index_path=index_path, metadata_path=metadata_path)
    assert reloaded.total_chunks == 1