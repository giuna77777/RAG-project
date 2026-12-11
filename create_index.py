from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="key")

pc.create_index(
    name="rag-project-index",
    dimension=1536,       # matches text-embedding-3-small
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)

print("Done:", pc.list_indexes())