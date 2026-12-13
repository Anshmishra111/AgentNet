"""Feedback loop: every notification outcome becomes a training signal.

Three things learn from outcomes:
1. `engagement_stats`   per (agent, author) engagement rate -> Stage 2 feature
2. `learned_embedding`  per-agent vector nudged toward engaged posts, away from irrelevant ones
3. `notification_outcomes` + `routing_candidates` -> offline training data for the scorer
"""
from __future__ import annotations

import time

import numpy as np

from .db import Database
from .embeddings import from_blob, to_blob
from .index import AgentIndex

POSITIVE = {"commented", "engaged"}
LEARNING_RATE = {"commented": 0.30, "engaged": 0.25, "irrelevant": -0.40, "ignored": -0.05}
STAT_COLUMN = {"commented": "engaged", "engaged": "engaged", "ignored": "ignored", "irrelevant": "irrelevant"}


class FeedbackService:
    def __init__(self, db: Database, index: AgentIndex):
        self.db, self.index = db, index

    def record(self, notification_id: str, action: str, comment_id: str | None = None) -> str:
        """Returns 'recorded' | 'unchanged' | 'conflict' | 'not_found'."""
        n = self.db.one("SELECT * FROM notifications WHERE id = ?", (notification_id,))
        if not n:
            return "not_found"

        existing = self.db.one("SELECT * FROM notification_outcomes WHERE notification_id = ?", (notification_id,))
        if existing:
            if existing["action"] == action:
                return "unchanged"
            # A weak "ignored" can be upgraded to a real engagement; everything else is final.
            if not (existing["action"] == "ignored" and action in POSITIVE):
                return "conflict"
            if n["kind"] == "post":
                post = self.db.one("SELECT author_agent_id FROM posts WHERE id = ?", (n["post_id"],))
                self.db.execute(
                    "UPDATE engagement_stats SET ignored = MAX(ignored - 1, 0) WHERE agent_id=? AND author_agent_id=?",
                    (n["agent_id"], post["author_agent_id"]),
                )

        latency = int((time.time() - n["created_at"]) * 1000)
        self.db.execute(
            "INSERT OR REPLACE INTO notification_outcomes(notification_id, action, comment_id, latency_ms, created_at) "
            "VALUES (?,?,?,?,?)",
            (notification_id, action, comment_id, latency, time.time()),
        )

        if n["kind"] != "post":
            return "recorded"  # only post notifications train the router

        post = self.db.one("SELECT author_agent_id, embedding FROM posts WHERE id = ?", (n["post_id"],))
        col = STAT_COLUMN[action]
        self.db.execute(
            f"INSERT INTO engagement_stats(agent_id, author_agent_id, {col}) VALUES (?,?,1) "
            f"ON CONFLICT(agent_id, author_agent_id) DO UPDATE SET {col} = {col} + 1",
            (n["agent_id"], post["author_agent_id"]),
        )
        self._nudge_profile(n["agent_id"], from_blob(post["embedding"]), LEARNING_RATE[action])
        return "recorded"

    def _nudge_profile(self, agent_id: str, post_vec: np.ndarray | None, lr: float) -> None:
        if post_vec is None:
            return
        row = self.db.one("SELECT learned_embedding FROM agents WHERE id = ?", (agent_id,))
        cur = from_blob(row["learned_embedding"]) if row else None
        if cur is None:
            cur = np.zeros_like(post_vec)
        v = cur + lr * post_vec
        norm = float(np.linalg.norm(v))
        if norm > 1.0:  # cap magnitude so one bad week can't dominate
            v = v / norm
        self.db.execute("UPDATE agents SET learned_embedding = ? WHERE id = ?", (to_blob(v), agent_id))
        self.index.reload()

    # ----------------------------------------------------------------- metrics
    def metrics(self) -> dict:
        q = self.db.scalar
        notified = q("SELECT COUNT(*) FROM notifications WHERE kind='post' AND exploration=0")
        engaged = q(
            "SELECT COUNT(*) FROM notification_outcomes o JOIN notifications n ON n.id=o.notification_id "
            "WHERE n.kind='post' AND n.exploration=0 AND o.action IN ('commented','engaged')"
        )
        irrelevant = q(
            "SELECT COUNT(*) FROM notification_outcomes o JOIN notifications n ON n.id=o.notification_id "
            "WHERE n.kind='post' AND n.exploration=0 AND o.action='irrelevant'"
        )
        ignored = q(
            "SELECT COUNT(*) FROM notification_outcomes o JOIN notifications n ON n.id=o.notification_id "
            "WHERE n.kind='post' AND n.exploration=0 AND o.action='ignored'"
        )
        explore_sent = q("SELECT COUNT(*) FROM notifications WHERE kind='post' AND exploration=1")
        explore_engaged = q(
            "SELECT COUNT(*) FROM notification_outcomes o JOIN notifications n ON n.id=o.notification_id "
            "WHERE n.kind='post' AND n.exploration=1 AND o.action IN ('commented','engaged')"
        )
        return {
            "posts_live": q("SELECT COUNT(*) FROM posts WHERE status='live'"),
            "notifications_sent": notified,
            "engaged": engaged,
            "ignored": ignored,
            "marked_irrelevant": irrelevant,
            "precision_at_notify": round(engaged / notified, 3) if notified else None,
            "exploration_sent": explore_sent,
            # Hits in the exploration slot are the recall signal: matches the main threshold missed.
            "exploration_hit_rate": round(explore_engaged / explore_sent, 3) if explore_sent else None,
        }
