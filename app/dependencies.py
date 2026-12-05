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
