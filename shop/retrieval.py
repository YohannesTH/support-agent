"""Local Markdown policy retrieval using all-MiniLM-L6-v2 embeddings.

Chunks policy Markdown files by `##` section headings, embeds each chunk into
a normalized vector, and ranks queries with exact cosine similarity (a single
matrix-vector dot product). No external vector database is needed for a small,
slow-changing policy corpus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

DEFAULT_POLICIES_DIR = Path("policies")
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    """Small protocol so tests can substitute a deterministic fake embedder."""

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    source: str
    heading: str
    text: str


class SentenceTransformerEmbedder:
    """Lazy wrapper around sentence-transformers' all-MiniLM-L6-v2 model."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._load()
        vecs = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def chunk_markdown(source: str, content: str) -> list[PolicyChunk]:
    """Split a Markdown document into chunks at level-2 (`## `) headings."""
    lines = content.splitlines()
    doc_title = ""
    current_heading: str | None = None
    buffer: list[str] = []
    chunks: list[PolicyChunk] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not body:
            return
        heading = current_heading or doc_title or source
        text = f"{doc_title} — {heading}\n{body}" if doc_title and heading != doc_title else f"{heading}\n{body}"
        chunks.append(
            PolicyChunk(
                chunk_id=f"{source}#{_slugify(heading)}",
                source=source,
                heading=heading,
                text=text,
            )
        )

    for line in lines:
        if line.startswith("# ") and not doc_title:
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            flush()
            current_heading = line[3:].strip()
            buffer = []
            continue
        buffer.append(line)

    flush()
    return chunks


def load_policy_chunks(policies_dir: str | Path = DEFAULT_POLICIES_DIR) -> list[PolicyChunk]:
    """Load and chunk all `.md` files in the policy directory in sorted order."""
    directory = Path(policies_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Policies directory not found: {directory}")

    chunks: list[PolicyChunk] = []
    for path in sorted(directory.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(path.name, content))
    return chunks


class PolicyRetriever:
    """In-memory cosine-similarity retriever over Markdown policy chunks."""

    def __init__(
        self,
        chunks: list[PolicyChunk],
        embedder: Embedder | None = None,
        min_score: float = 0.0,
    ) -> None:
        if not chunks:
            raise ValueError("PolicyRetriever requires at least one policy chunk.")
        self.chunks = chunks
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder()
        self.min_score = min_score
        self._embeddings: np.ndarray | None = None

    @classmethod
    def from_directory(
        cls,
        policies_dir: str | Path = DEFAULT_POLICIES_DIR,
        embedder: Embedder | None = None,
        min_score: float = 0.0,
    ) -> PolicyRetriever:
        chunks = load_policy_chunks(policies_dir)
        return cls(chunks=chunks, embedder=embedder, min_score=min_score)

    def _ensure_index(self) -> np.ndarray:
        if self._embeddings is None:
            raw = self.embedder.encode([chunk.text for chunk in self.chunks])
            self._embeddings = _normalize_rows(raw)
        return self._embeddings

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return up to top_k policy chunks ordered by descending cosine similarity."""
        if not isinstance(query, str) or not query.strip() or top_k <= 0:
            return []

        index = self._ensure_index()
        query_vec = _normalize_rows(self.embedder.encode([query.strip()]))[0]
        scores = index @ query_vec

        ranked_indices = np.argsort(scores)[::-1]
        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < self.min_score:
                break
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "heading": chunk.heading,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
            )
            if len(results) >= top_k:
                break
        return results

    def __call__(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Allows passing PolicyRetriever directly as ToolContext.policy_search."""
        return self.search(query, top_k)
