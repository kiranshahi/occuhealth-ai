import json
import os
from uuid import uuid4
from threading import Lock

from rag.retriever import CORPUS, get_retriever

write_lock = Lock()


def add_document(document: dict):
    document = {"id": str(uuid4()), **document}

    with write_lock:
        existing = (CORPUS.read_text(encoding="utf-8") if CORPUS.exists() else "")
        content = (existing.rstrip() + "\n" if existing.strip() else "")

        content += json.dumps(document,ensure_ascii=False) + "\n"

        temporary = CORPUS.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, CORPUS)

        # Invalidate cached retrievers
        get_retriever.cache_clear()

        backend = os.getenv("OCCUHEALTH_RAG_BACKEND", "lexical")

        # Refresh the active retrieval index
        try:
            get_retriever(backend)

            status = "indexed"
        except Exception:
            status = "saved_pending_index"

    return {"status": status, "id": document["id"], "backend": backend}