from datetime import date

from fastapi import APIRouter
from pydantic import BaseModel, Field, HttpUrl

from rag.ingestion import add_document

router = APIRouter(prefix="/rag/admin", tags=["Knowledge Management"])


class DocumentRequest(BaseModel):
    title: str = Field(min_length=1)
    topic: str
    publisher: str
    url: HttpUrl
    text: str = Field(min_length=1)
    reviewed_on: date
    jurisdiction: str = "Great Britain"


@router.post("/documents")
def create_document(request: DocumentRequest):
    document = request.model_dump(mode="json")
    return add_document(document)
