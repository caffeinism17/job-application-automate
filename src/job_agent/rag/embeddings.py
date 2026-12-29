from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


def l2_normalize(vector: Sequence[float]) -> list[float]:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class EmbeddingProvider(Protocol):
    dimensions: int

    def embed_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbeddingProvider:
    """Google Gemini embedding client using google-genai SDK (gemini-embedding-001)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        batch_size: int = 50,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbeddingProvider.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _embed_batch(
        self,
        contents: list[str],
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        cfg_kwargs: dict[str, object] = {
            "task_type": task_type,
            "output_dimensionality": self.dimensions,
        }
        if title and len(contents) == 1:
            cfg_kwargs["title"] = title
        response = self.client.models.embed_content(
            model=self.model,
            contents=contents,
            config=types.EmbedContentConfig(**cfg_kwargs),
        )
        embeddings = response.embeddings or []
        return [l2_normalize(emb.values) for emb in embeddings]

    def embed_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batch_title = titles[i] if titles and len(batch) == 1 else None
            results.extend(
                self._embed_batch(
                    batch,
                    task_type="RETRIEVAL_DOCUMENT",
                    title=batch_title,
                )
            )
        return results

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        if not vectors:
            raise RuntimeError("Gemini embedding API returned an empty embedding list.")
        return vectors[0]
