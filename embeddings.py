"""Gemini Embedding 2 adapter for LangChain indexing and portfolio queries."""
import logging
import math
import os
import random
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from google import genai
from google.genai import errors, types
from langchain_core.embeddings import Embeddings

log = logging.getLogger(__name__)


def make_gemini_client(api_key):
    # Only one layer owns retries. A long SDK retry is particularly costly in Flask.
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=25_000, retry_options=types.HttpRetryOptions(attempts=1)
    ))


def is_retryable_genai_error(exc):
    if not isinstance(exc, errors.APIError) or exc.code not in (408, 429, 500, 502, 503, 504):
        return False
    if exc.code == 429:
        for item in error_details(exc):
            for limit in item.get("violations", []):
                quota = str(limit.get("quotaId", "")).lower()
                if "perday" in quota or str(limit.get("quotaValue")) == "0":
                    return False
    return True


def error_details(exc):
    payload = getattr(exc, "details", {})
    error = payload.get("error", payload) if isinstance(payload, dict) else {}
    details = error.get("details", []) if isinstance(error, dict) else []
    return [item for item in details if isinstance(item, dict)]


def server_delay(exc):
    """Largest valid retry delay from Google's structured error and HTTP header."""
    delays = []
    for detail in error_details(exc):
        if detail.get("@type", "").endswith("/google.rpc.RetryInfo"):
            value = str(detail.get("retryDelay", ""))
            if value.endswith("s"):
                try:
                    delays.append(float(value[:-1]))
                except ValueError:
                    pass

    headers = getattr(getattr(exc, "response", None), "headers", {})
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw:
        try:
            delays.append(float(raw))
        except ValueError:
            try:
                until = parsedate_to_datetime(raw)
                delays.append((until - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
    return max((max(0.0, d) for d in delays if math.isfinite(d)), default=None)


class InputPacer:
    """Space indexing calls by the number of inputs in the preceding batch."""
    def __init__(self, inputs_per_minute):
        if inputs_per_minute <= 0:
            raise ValueError("EMBEDDING_INPUTS_PER_MINUTE must be positive")
        self.rate = inputs_per_minute
        self.next_start = 0.0
        self.lock = threading.Lock()

    def acquire(self, size):
        with self.lock:
            delay = self.next_start - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_start = time.monotonic() + 60 * size / self.rate


class GeminiGenAIEmbeddings(Embeddings):
    def __init__(self, api_key, model="gemini-embedding-2", output_dimensionality=768,
                 batch_size=8, *, client=None, inputs_per_minute=None):
        self.client = client if client is not None else make_gemini_client(api_key)
        self.model = model
        self.output_dimensionality = int(output_dimensionality)
        rate = int(os.getenv("EMBEDDING_INPUTS_PER_MINUTE", "80")
                   if inputs_per_minute is None else inputs_per_minute)
        self.batch_size = min(int(batch_size), rate, 100)
        if self.batch_size < 1 or self.output_dimensionality < 1:
            raise ValueError("Batch size, embedding rate and dimensions must be positive")
        self.pacer = InputPacer(rate)
        self.document_prefix = os.getenv("EMBEDDING_DOCUMENT_PREFIX", "title: none | text: ")
        self.query_prefix = os.getenv("EMBEDDING_QUERY_PREFIX", "task: question answering | query: ")

    def _embed_single_batch(self, texts):
        contents = [types.Content(parts=[types.Part.from_text(text=text)]) for text in texts]
        result = self.client.models.embed_content(
            model=self.model, contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=self.output_dimensionality),
        )
        rows = result.embeddings or []
        if len(rows) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, received {len(rows)}")
        vectors = [row.values for row in rows]
        if any(v is None or len(v) != self.output_dimensionality or
               not all(math.isfinite(x) for x in v) for v in vectors):
            raise ValueError("Gemini returned a malformed embedding")
        return vectors

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            chunk_texts = texts[start:start + self.batch_size]
            batch = [self.document_prefix + text for text in chunk_texts]
            for attempt in range(5):
                self.pacer.acquire(len(batch))
                try:
                    vectors.extend(self._embed_single_batch(batch))
                    break
                except errors.APIError as exc:
                    if not is_retryable_genai_error(exc) or attempt == 4:
                        raise
                    minimum = server_delay(exc)
                    if minimum is not None and minimum > 120:
                        raise  # Hand long cooldowns to the operator or job scheduler.
                    fallback = 60 if exc.code == 429 else 2 ** attempt
                    delay = (minimum if minimum is not None else fallback) + random.uniform(1.0, 1.5)
                    log.warning("Embedding input %d: Gemini %d; retrying in %.1fs",
                                start + 1, exc.code, delay)
                    time.sleep(delay)
        return vectors

    def embed_query(self, text):
        # Interactive calls surface a quota response immediately, with Retry-After.
        return self._embed_single_batch([self.query_prefix + text])[0]
