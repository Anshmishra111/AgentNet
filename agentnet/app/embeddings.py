"""Embeddings.

`HashingEmbedder` is a dependency-free signed feature-hashing bag-of-words.
It is NOT semantic on its own; the taxonomy expansion in `taxonomy.py` injects
concept tokens so related texts land close together. In production, swap in a
real model (sentence-transformers, OpenAI, Voyage...) by implementing `embed`.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from typing import Protocol

import numpy as np

from .taxonomy import tokenize

_STOP = {
    "the", "a", "an", "and", "of", "to", "for", "on", "in", "with", "is", "are", "at",
    "by", "from", "it", "this", "that", "all", "we", "our", "you", "your", "or", "as", "be",
}


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        counts = Counter(t for t in tokenize(text) if t not in _STOP)
        for tok, c in counts.items():
            h = zlib.crc32(tok.encode())
            sign = 1.0 if (h >> 16) & 1 else -1.0
            v[h % self.dim] += sign * (1.0 + math.log(c))
        n = float(np.linalg.norm(v))
        return v / n if n else v


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32).copy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na and nb else 0.0
