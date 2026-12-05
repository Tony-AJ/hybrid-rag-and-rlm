import threading
from typing import Optional

from app.config import get_settings
from app.service import HybridRetrievalService

_service: Optional[HybridRetrievalService] = None
_lock = threading.Lock()


def get_service() -> HybridRetrievalService:
    # FastAPI runs sync dependencies in a threadpool; lru_cache does not stop
    # concurrent first calls from each building the model in parallel.
    global _service
    if _service is None:
        with _lock:
            if _service is None:
                _service = HybridRetrievalService(settings=get_settings())
    return _service


def peek_service() -> Optional[HybridRetrievalService]:
    """The service if it has been built, without building it (readiness checks)."""
    return _service


def reset_service() -> None:
    """Drop the built service (tests switch stores between modules)."""
    global _service
    with _lock:
        _service = None


# ================================ Ingestion (Stage 8) ================================

_ingestion = None
_worker = None


def _extractor_factory(settings):
    from app.ingestion import extraction

    if settings.graph_extractor == "rule":
        return extraction.RuleExtractor

    def llm():
        from dataclasses import replace

        from app.llm import providers

        # Extraction asks for JSON per chunk: twice the answer budget, temperature 0.
        provider = providers.from_settings(
            replace(settings, llm_temperature=0.0, llm_max_tokens=settings.llm_max_tokens * 2)
        )
        return extraction.LLMExtractor(provider)

    return llm


def get_ingestion():
    """The ingestion service (metadata DB, per-KB vectors, embedder, extractor), built once."""
    global _ingestion
    if _ingestion is None:
        with _lock:
            if _ingestion is None:
                from app.ingestion.embedding import HuggingFaceEmbedder, KBVectorStore
                from app.ingestion.service import IngestionService
                from app.storage.db import Database
                from app.storage.repos import Repos

                settings = get_settings()
                _ingestion = IngestionService(
                    repos=Repos(Database(settings.database_url)),
                    vectors=KBVectorStore(settings.kb_store_dir),
                    embedder=HuggingFaceEmbedder(settings.embedding_model, settings.embedding_dim),
                    extractor_factory=_extractor_factory(settings),
                    upload_dir=settings.upload_dir,
                    max_upload_bytes=settings.max_upload_mb * 1024 * 1024,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
    return _ingestion


def start_worker():
    global _worker
    from app.ingestion.worker import Worker

    if _worker is None:
        _worker = Worker(get_ingestion())
    _worker.start()
    return _worker


def stop_worker() -> None:
    global _worker
    if _worker is not None:
        _worker.stop()
        _worker = None


def worker_running() -> bool:
    return _worker is not None and _worker.running


def set_ingestion(service) -> None:
    """Tests inject a service built on temporary stores."""
    global _ingestion
    stop_worker()
    _ingestion = service


_llm = None


def get_llm():
    """The configured product LLM provider (with its fallback chain), built once."""
    global _llm
    if _llm is None:
        with _lock:
            if _llm is None:
                from app.llm import providers

                _llm = providers.from_settings(get_settings())
    return _llm


def set_llm(provider) -> None:
    """Tests inject a provider; None rebuilds from settings on next use."""
    global _llm
    _llm = provider


def require_debug_routes() -> None:
    """Developer-only endpoints (traces, LLM usage, retrieval debug): off in prod unless enabled."""
    from fastapi import HTTPException

    if not get_settings().enable_debug_routes:
        raise HTTPException(status_code=404, detail="Not Found")
