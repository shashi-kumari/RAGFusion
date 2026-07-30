from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.config.settings import Settings, get_settings
from app.models.schemas import HealthResponse, IndexResponse, SearchRequest, SearchResponse, UploadResponse
from app.services.search_service import SearchService, build_search_service

router = APIRouter()


@lru_cache(maxsize=1)
def get_search_service() -> SearchService:
    settings = get_settings()
    return build_search_service(
        embedding_model_name=settings.embedding_model_name,
        reranker_model_name=settings.reranker_model_name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        bm25_weight=settings.bm25_weight,
        vector_weight=settings.vector_weight,
    )


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    target = settings.documents_dir / file.filename
    content = await file.read()
    target.write_bytes(content)
    return UploadResponse(filename=file.filename, saved_to=str(target))


@router.post("/documents/index", response_model=IndexResponse)
def index_documents(
    settings: Settings = Depends(get_settings),
    service: SearchService = Depends(get_search_service),
) -> IndexResponse:
    stats = service.index_documents(settings.documents_dir, settings.vector_store_dir)
    return IndexResponse(
        indexed_documents=stats["documents"],
        indexed_chunks=stats["chunks"],
        details=stats,
    )


@router.post("/search", response_model=SearchResponse)
def search_documents(
    request: SearchRequest,
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    try:
        return service.search(query=request.query, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Search failed") from exc


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name)
