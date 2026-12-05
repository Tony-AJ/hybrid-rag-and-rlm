import logging
import os

# Disable ChromaDB telemetry completely
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("posthog").setLevel(logging.ERROR)

from typing import Any, Dict, List, Optional, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# The research corpora and every frozen result were built with this model.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class VectorDatabase:
    def __init__(self, persist_directory: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model
        self.embedding_function = HuggingFaceEmbeddings(model_name=embedding_model)
        client = chromadb.PersistentClient(path=self.persist_directory)
        self.db = Chroma(client=client, embedding_function=self.embedding_function)

    def add_document(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        """Add or update a document in the vector store."""
        self.db.add_texts(texts=[text], metadatas=[metadata], ids=[doc_id])

    def add_documents(self, ids: List[str], texts: List[str], metadatas: List[Dict[str, Any]]):
        """Add multiple documents in batch."""
        if not ids:
            return
        self.db.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def delete_document(self, doc_id: str):
        """Delete a document from the vector store."""
        try:
            self.db.delete(ids=[doc_id])
        except ValueError:
            pass

    def search(
        self, query: str, top_k: int = 5, filter: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[str, str, float, Dict[str, Any]]]:
        """
        Search for documents similar to the query.
        Returns: List of (id, text, score, metadata)
        """
        results = self.db.similarity_search_with_score(query, k=top_k, filter=filter)
        formatted_results = []
        for doc, score in results:
            # ChromaDB returns L2² distance. For unit-normalized vectors:
            # cosine_similarity = 1 - (L2² / 2)
            similarity = max(0.0, 1.0 - (score / 2.0))
            doc_id = doc.metadata.get("id")
            formatted_results.append((doc_id, doc.page_content, similarity, doc.metadata))

        return formatted_results

    def count(self) -> int:
        """Number of stored chunks."""
        return self.db._collection.count()

    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        """Update a document. In Chroma, adding with same ID overwrites."""
        self.add_document(doc_id, text, metadata)
