"""Add the RAG answer generation endpoint without replacing the search router."""
from fastapi import APIRouter, HTTPException
from rag.router import SearchRequest
from rag.generator import answer_question, GenerationUnavailable

router = APIRouter(prefix="/rag", tags=["Knowledge assistant"])


@router.post("/ask")
def rag_ask(request: SearchRequest):
    if not request.question.strip():
        raise HTTPException(422, detail="A non-empty question is required")
    try:
        return answer_question(request.question, k=request.k)
    except GenerationUnavailable as exc:
        raise HTTPException(503, detail="Local LLM unavailable. Check Ollama and the installed model.") from exc
    except Exception as exc:
        raise HTTPException(503, detail="RAG service unavailable. Check the retriever configuration.") from exc
