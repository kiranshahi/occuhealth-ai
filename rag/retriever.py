import argparse
import hashlib
import json
from pathlib import Path
from functools import lru_cache

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "knowledge_base.jsonl"


def load_documents():
    docs = [
        json.loads(line)
        for line in CORPUS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Duplicate document IDs")
    return docs


def document_text(doc):
    return f"{doc['title']}\nTopic: {doc['topic']}\n{doc['text']}"


class Retriever:
    def __init__(self, backend="lexical"):
        self.docs = load_documents()
        self.backend = backend
        if backend == "lexical":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.vectors = self.vectorizer.fit_transform(
                [document_text(d) for d in self.docs]
            )
        elif backend == "semantic":
            import chromadb

            self.client = chromadb.PersistentClient(path=str(HERE / "chroma_db"))
            # A distinct collection for each corpus version prevents stale records.
            version = hashlib.sha256(CORPUS.read_bytes()).hexdigest()[:12]
            self.collection = self.client.get_or_create_collection(
                name=f"occupational_health_{version}"
            )
            if self.collection.count() != len(self.docs):
                self.collection.upsert(
                    ids=[d["id"] for d in self.docs],
                    documents=[document_text(d) for d in self.docs],
                    metadatas=[
                        {k: v for k, v in d.items() if k != "text"} for d in self.docs
                    ],
                )
            self.by_id = {d["id"]: d for d in self.docs}
        else:
            raise ValueError("backend must be lexical or semantic")

    def search(self, query, k=3):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Question is required")
        k = min(max(int(k), 1), len(self.docs))
        if self.backend == "lexical":
            q = self.vectorizer.transform([query])
            scores = (self.vectors @ q.T).toarray().ravel()
            indexes = scores.argsort()[::-1][:k]
            return [
                dict(self.docs[i], similarity=round(float(scores[i]), 5))
                for i in indexes
                if scores[i] > 0
            ]
        result = self.collection.query(
            query_texts=[query], n_results=k, include=["distances"]
        )
        return [
            dict(self.by_id[doc_id], distance=float(distance))
            for doc_id, distance in zip(result["ids"][0], result["distances"][0])
        ]


@lru_cache(maxsize=2)
def get_retriever(backend="lexical"):
    return Retriever(backend=backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Search the occupational health knowledge base"
    )
    parser.add_argument("question")
    parser.add_argument("--backend", choices=["lexical", "semantic"], default="lexical")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    print(
        json.dumps(
            get_retriever(args.backend).search(args.question, args.k),
            ensure_ascii=False,
            indent=2,
        )
    )
