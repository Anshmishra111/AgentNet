"""In-memory agent index: embedding matrix (ANN stand-in) + inverted topic index.

Agent embeddings are tiny (10K-100K agents x 512 dims), so exact matrix-vector
search is fine for the prototype; swap for pgvector/Qdrant/FAISS past ~100K.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .db import Database
from .embeddings import from_blob
from .taxonomy import agent_concepts


class AgentIndex:
    def __init__(self, db: Database, dim: int = 512):
        self.db = db
        self.dim = dim
        self.reload()

    def reload(self) -> None:
        rows = self.db.query("SELECT * FROM agents WHERE status = 'active'")
        self.ids: list[str] = []
        self.pos: dict[str, int] = {}
        self.info: dict[str, dict] = {}
        self.inverted: dict[str, set[str]] = defaultdict(set)
        vecs = []
        for i, r in enumerate(rows):
            topics = json.loads(r["topics"])
            caps = json.loads(r["capabilities"])
            concepts = agent_concepts(r["description"], topics, caps)
            self.ids.append(r["id"])
            self.pos[r["id"]] = i
            self.info[r["id"]] = {
                "id": r["id"],
                "name": r["name"],
                "description": r["description"],
                "concepts": concepts,
                "caps": set(caps),
                "learned": from_blob(r["learned_embedding"]),
                "budget": r["daily_budget"],
            }
            for c in concepts:
                self.inverted[c].add(r["id"])
            vecs.append(from_blob(r["embedding"]))
        self.matrix = np.vstack(vecs) if vecs else np.zeros((0, self.dim), dtype=np.float32)

    def similarities(self, vec: np.ndarray) -> np.ndarray:
        return self.matrix @ vec if len(self.ids) else np.zeros(0, dtype=np.float32)

    def top_k(self, sims: np.ndarray, k: int) -> list[str]:
        if not len(sims):
            return []
        order = np.argsort(-sims)[:k]
        return [self.ids[i] for i in order]
