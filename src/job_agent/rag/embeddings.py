from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt

from job_agent.gemini_retry import gemini_retry_wait, is_retryable_gemini_error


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
        min_interval_seconds: float = 1.1,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbeddingProvider.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.min_interval_seconds = min_interval_seconds
        self._last_call_at: float | None = None

    def _pace(self) -> None:
        if self.min_interval_seconds <= 0.0:
            return
        if self._last_call_at is not None:
            elapsed = time.monotonic() - self._last_call_at
            remaining = self.min_interval_seconds - elapsed
            if remaining > 0.0:
                time.sleep(remaining)
        self._last_call_at = time.monotonic()

    @retry(
        stop=stop_after_attempt(5),
        wait=gemini_retry_wait,
        retry=retry_if_exception(is_retryable_gemini_error),
        reraise=True,
    )
    def _embed_batch(
        self,
        contents: list[str],
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        self._pace()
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
