import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from rag.retriever import get_retriever

router = APIRouter(prefix="/rag", tags=["Knowledge retrieval"])


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=3, ge=1, le=10)


@router.post("/search")
def rag_search(request: SearchRequest):
    if not request.question.strip():
        raise HTTPException(422, detail="A non-empty question is required")
    backend = os.getenv("OCCUHEALTH_RAG_BACKEND", "lexical")
    try:
        sources = get_retriever(backend).search(request.question, k=request.k)
    except Exception as exc:
        raise HTTPException(503, detail="Knowledge retriever unavailable.") from exc
    return {"backend": backend, "sources": sources}
