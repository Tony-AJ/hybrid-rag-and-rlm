"""Embeddings and the per-knowledge-base vector store (Stage 8 step 4).

- The embedding model is the one the research used (`EMBEDDING_MODEL`), loaded
  once per process and called in batches.
- Each knowledge base has its own Chroma collection, `kb_<id>`, whose metadata
  records the embedding model and dimension. A collection is never written with a
  different model (`EmbeddingMismatch`), and every vector's dimension is checked.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


class EmbeddingMismatch(RuntimeError):
    """A collection built with one model would receive vectors from another."""


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: List[str]) -> List[List[float]]: ...


class HuggingFaceEmbedder:
    """The research embedding model through langchain-huggingface (same vectors as `app.vector_db`)."""

    _cache: Dict[str, Any] = {}
    _lock = threading.Lock()
    _queries: "OrderedDict[tuple, List[float]]" = OrderedDict()
    _query_lock = threading.Lock()

    def __init__(self, model: str, dim: int, batch_size: int = 32):
        self.model, self.dim, self.batch_size = model, dim, batch_size

    def _impl(self):
        with self._lock:
            if self.model not in self._cache:
                from langchain_huggingface import HuggingFaceEmbeddings

                self._cache[self.model] = HuggingFaceEmbeddings(model_name=self.model)
            return self._cache[self.model]

    def embed(self, texts: List[str]) -> List[List[float]]:
        impl = self._impl()
        out: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(impl.embed_documents(texts[start : start + self.batch_size]))
        return out

    def embed_query(self, text: str) -> List[float]:
        """One query vector, from a small in-process LRU (a retry or a repeated loop search costs nothing)."""
        key = (self.model, text)
        with self._query_lock:
            if key in self._queries:
                self._queries.move_to_end(key)
                return list(self._queries[key])
        vector = self.embed([text])[0]
        with self._query_lock:
            self._queries[key] = vector
            while len(self._queries) > QUERY_CACHE_SIZE:
                self._queries.popitem(last=False)
        return vector


QUERY_CACHE_SIZE = 512


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class KBVectorStore:
    """Chroma collections, one per knowledge base, under one persistent directory."""

    def __init__(self, root: str):
        import chromadb

        Path(root).mkdir(parents=True, exist_ok=True)
        self.root = root
        self.client = chromadb.PersistentClient(path=root)
        self._lock = threading.Lock()
        self._handles: Dict[str, Any] = {}  # kb_id -> collection; listing every collection per search is slow

    @staticmethod
    def name(kb_id: str) -> str:
        return f"kb_{kb_id}"

    def collection(self, kb_id: str, embedder: Optional[Embedder] = None):
        """The KB's collection; with an embedder, created if missing and checked for the same model."""
        with self._lock:
            col = self._handles.get(kb_id)
            if col is None:
                names = {c.name if hasattr(c, "name") else c for c in self.client.list_collections()}
                if self.name(kb_id) not in names:
                    if embedder is None:
                        return None
                    col = self.client.create_collection(
                        self.name(kb_id),
                        metadata={
                            "embedding_model": embedder.model,
                            "embedding_dim": embedder.dim,
                            "hnsw:space": "l2",
                        },
                    )
                    self._handles[kb_id] = col
                    return col
                col = self.client.get_collection(self.name(kb_id))
                self._handles[kb_id] = col
        if embedder is not None:
            meta = col.metadata or {}
            if meta.get("embedding_model") != embedder.model or int(meta.get("embedding_dim", -1)) != embedder.dim:
                raise EmbeddingMismatch(
                    f"knowledge base {kb_id} was embedded with {meta.get('embedding_model')} "
                    f"({meta.get('embedding_dim')} dims); refusing to add {embedder.model} ({embedder.dim} dims)"
                )
        return col

    def add(
        self,
        kb_id: str,
        embedder: Embedder,
        ids: List[str],
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        reuse: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, float]:
        """Embed and store chunks. `reuse` maps text_key(text) to a vector already computed for the same
        text in this collection (same model, by construction), so unchanged chunks are not embedded again."""
        col = self.collection(kb_id, embedder)
        reuse = reuse or {}
        keys = [text_key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in reuse]
        started = time.perf_counter()
        fresh = embedder.embed([texts[i] for i in missing]) if missing else []
        seconds = time.perf_counter() - started
        computed = dict(zip(missing, fresh, strict=False))
        vectors = [computed[i] if i in computed else reuse[keys[i]] for i in range(len(texts))]
        bad = [i for i, v in zip(ids, vectors, strict=False) if len(v) != embedder.dim]
        if len(vectors) != len(ids) or bad:
            raise EmbeddingMismatch(f"{len(bad)} vectors do not have {embedder.dim} dimensions (e.g. {bad[:3]})")
        for start in range(0, len(ids), 256):
            end = start + 256
            col.upsert(
                ids=ids[start:end],
                embeddings=vectors[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )
        return {
            "chunks": len(ids),
            "embedded": len(missing),
            "reused": len(ids) - len(missing),
            "embed_seconds": round(seconds, 3),
            "chunks_per_second": round(len(missing) / seconds, 2) if seconds > 0 and missing else None,
        }

    def vectors_by_text(
        self, kb_id: str, ids: Optional[List[str]] = None, where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, List[float]]:
        """Stored vectors keyed by text_key(chunk text), for reuse by add()."""
        col = self.collection(kb_id)
        if col is None or (ids is not None and not ids):
            return {}
        got = col.get(ids=ids, where=where, include=["documents", "embeddings"])
        embeddings = got.get("embeddings")
        if embeddings is None:
            return {}
        return {
            text_key(text): [float(x) for x in vector]
            for text, vector in zip(got.get("documents") or [], embeddings, strict=False)
            if text is not None
        }

    def delete(self, kb_id: str, ids: List[str]) -> int:
        col = self.collection(kb_id)
        if col is None or not ids:
            return 0
        before = col.count()
        for start in range(0, len(ids), 256):
            col.delete(ids=ids[start : start + 256])
        return before - col.count()

    def drop(self, kb_id: str) -> int:
        """Delete the KB's collection; returns how many vectors it held."""
        col = self.collection(kb_id)
        if col is None:
            return 0
        held = col.count()
        with self._lock:
            self._handles.pop(kb_id, None)
            self.client.delete_collection(self.name(kb_id))
        return held

    def count(self, kb_id: str) -> int:
        col = self.collection(kb_id)
        return col.count() if col is not None else 0

    def get(self, kb_id: str, ids: List[str]) -> Dict[str, Any]:
        col = self.collection(kb_id)
        return col.get(ids=ids, include=["metadatas", "documents"]) if col is not None else {"ids": []}

    def query(self, kb_id: str, embedder: Embedder, text: str, k: int) -> List[Dict[str, Any]]:
        col = self.collection(kb_id, embedder)
        if col is None or col.count() == 0:
            return []
        return self.search(kb_id, embedder, embedder.embed([text])[0], k)

    def search(
        self, kb_id: str, embedder: Embedder, vector: List[float], k: int, where: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Nearest chunks to an already embedded query; `where` filters on chunk metadata.

        `distance` is Chroma's squared L2. A KB that has no collection yet returns [].
        """
        col = self.collection(kb_id)
        if col is None or col.count() == 0 or k <= 0:
            return []
        meta = col.metadata or {}
        if meta.get("embedding_model") != embedder.model or int(meta.get("embedding_dim", -1)) != embedder.dim:
            raise EmbeddingMismatch(
                f"knowledge base {kb_id} was embedded with {meta.get('embedding_model')}; "
                f"the query embedder is {embedder.model}"
            )
        if len(vector) != embedder.dim:
            raise EmbeddingMismatch(f"query vector has {len(vector)} dimensions, expected {embedder.dim}")
        res = col.query(
            query_embeddings=[vector],
            n_results=min(k, col.count()),
            where=where,
            include=["metadatas", "documents", "distances"],
        )
        return [
            {"id": i, "text": d, "metadata": m, "distance": dist}
            for i, d, m, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]
