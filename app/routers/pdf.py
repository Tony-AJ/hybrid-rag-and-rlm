from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.dependencies import get_service
from app.models import HybridSearchResult
from app.service import HybridRetrievalService, UploadRejected

router = APIRouter(prefix="/pdf", tags=["pdf"])


@router.post("/search", response_model=HybridSearchResult)
def pdf_search(
    file: UploadFile = File(...), query: str = Form(...), service: HybridRetrievalService = Depends(get_service)
):
    try:
        result = service.process_pdf_and_search(file, query)
    except UploadRejected as exc:
        status = 413 if "MAX_UPLOAD_MB" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    if not result:
        raise HTTPException(status_code=404, detail="No results found in the PDF")
    return result
