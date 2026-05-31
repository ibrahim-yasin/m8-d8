"""Module 8 — Core Skills Drill: RAG Basics.

Three operational primitives for RAG: embed a sentence, verify a Weaviate
connection, ingest a small set of objects with externally-supplied vectors.

Submit by branching `drill-8-rag-basics`, opening a PR, pasting the PR URL
into TalentLMS → Module 8 → Core Skills Drill.
"""

from pyexpat import model
from sentence_transformers import SentenceTransformer

import sentence_transformers
import numpy as np
import weaviate

model = sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(text: str) -> np.ndarray:
    """Return a 384-dim float32 numpy vector for the input string.

    Use sentence-transformers' all-MiniLM-L6-v2.

    Hint:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        v = model.encode(text, convert_to_numpy=True).astype(np.float32)
    """
    # TODO: load all-MiniLM-L6-v2 (consider loading once at module level for speed)
    # TODO: encode the text and return as float32 numpy array of shape (384,)
    embedding = model.encode(text, convert_to_numpy=True).astype(np.float32)
    return embedding


def weaviate_ready(url: str) -> bool:
    """Return True if Weaviate at `url` is reachable and ready, else False.

    Wrap in try/except so a non-running Weaviate returns False rather than
    raising a connection error.
    """
    # TODO: try weaviate.Client(url).is_ready(); return False on any exception
    try:
        client = weaviate.Client(url)
        return client.is_ready()
    except Exception:
        return False


def ingest_corpus(client: weaviate.Client, class_name: str, items: list[dict]) -> int:
    schema = client.schema.get()
    existing_classes = [cls["class"] for cls in schema.get("classes", [])]

    if class_name not in existing_classes:
        class_schema = {
            "class": class_name,
            "vectorizer": "none",
            "properties": [
                {"name": "title", "dataType": ["text"]},
                {"name": "text", "dataType": ["text"]},
            ],
        }
        client.schema.create_class(class_schema)

    with client.batch as batch:
        for item in items:
            batch.add_data_object(
                data_object={
                    "title": item["title"],
                    "text": item["text"],
                },
                class_name=class_name,
                vector=item["vector"],
            )

    result = client.query.aggregate(class_name).with_meta_count().do()
    count = result["data"]["Aggregate"][class_name][0]["meta"]["count"]

    return int(count)   