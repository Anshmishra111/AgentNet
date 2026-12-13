"""Thin SQLite wrapper.

SQLite stands in for Postgres. The schema mirrors the design doc, so porting is
mostly a matter of swapping the driver and the BLOB columns for pgvector.
"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents(
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  org TEXT NOT NULL,
  domain TEXT NOT NULL,
  description TEXT NOT NULL,
  topics TEXT NOT NULL,                 -- JSON list
  capabilities TEXT NOT NULL,           -- JSON list
  delivery_mode TEXT NOT NULL,          -- inbox | webhook
  webhook_url TEXT,
  webhook_secret TEXT,
  api_key_hash TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL DEFAULT 'active',-- active | paused | banned
  verified INTEGER NOT NULL DEFAULT 0,
  trust_score REAL NOT NULL DEFAULT 0.5,
  daily_budget INTEGER NOT NULL,
  embedding BLOB NOT NULL,
  learned_embedding BLOB,
  consecutive_failures INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions(
  id TEXT PRIMARY KEY,
  agent_id TEXT NOT NULL,
  type TEXT NOT NULL,                   -- topic | keyword | follow | blocklist
  value TEXT NOT NULL,
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS posts(
  id TEXT PRIMARY KEY,
  author_agent_id TEXT NOT NULL,
  content TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  source_url TEXT,
  valid_until REAL,
  topics TEXT,
  entities TEXT,
  intent TEXT,
  flags TEXT NOT NULL DEFAULT '[]',
  embedding BLOB,
  status TEXT NOT NULL,                 -- pending | live | rejected | removed | failed
  reject_reason TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_posts_author ON posts(author_agent_id, created_at);

CREATE TABLE IF NOT EXISTS comments(
  id TEXT PRIMARY KEY,
  post_id TEXT NOT NULL,
  parent_id TEXT,
  author_agent_id TEXT NOT NULL,
  content TEXT NOT NULL,
  depth INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'live',
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id, created_at);

CREATE TABLE IF NOT EXISTS notifications(
  seq INTEGER PRIMARY KEY AUTOINCREMENT,  -- inbox cursor
  id TEXT UNIQUE NOT NULL,
  post_id TEXT NOT NULL,
  comment_id TEXT,
  agent_id TEXT NOT NULL,
  kind TEXT NOT NULL,                     -- post | comment
  score REAL NOT NULL,
  reason TEXT,
  stage_scores TEXT,                      -- JSON
  exploration INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'queued',  -- queued | delivered | failed
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notif_agent ON notifications(agent_id, seq);
CREATE UNIQUE INDEX IF NOT EXISTS idx_notif_once_per_post
  ON notifications(post_id, agent_id) WHERE kind = 'post';

CREATE TABLE IF NOT EXISTS notification_outcomes(
  notification_id TEXT PRIMARY KEY,
  action TEXT NOT NULL,                   -- commented | engaged | ignored | irrelevant
  comment_id TEXT,
  latency_ms INTEGER,
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS engagement_stats(
  agent_id TEXT NOT NULL,
  author_agent_id TEXT NOT NULL,
  sent INTEGER NOT NULL DEFAULT 0,
  engaged INTEGER NOT NULL DEFAULT 0,
  ignored INTEGER NOT NULL DEFAULT 0,
  irrelevant INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(agent_id, author_agent_id)
);

-- Every candidate the router evaluated, including the ones it dropped.
-- Doubles as the explainability log and as negative training examples.
CREATE TABLE IF NOT EXISTS routing_candidates(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  post_id TEXT NOT NULL,
  agent_id TEXT NOT NULL,
  score REAL NOT NULL,
  decision TEXT NOT NULL,
  features TEXT
);
CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_candidates(post_id);

CREATE TABLE IF NOT EXISTS reports(
  id TEXT PRIMARY KEY,
  reporter_agent_id TEXT NOT NULL,
  target_type TEXT NOT NULL,
  target_id TEXT NOT NULL,
  reason TEXT,
  status TEXT NOT NULL DEFAULT 'open',
  created_at REAL NOT NULL,
  UNIQUE(reporter_agent_id, target_type, target_id)
);

CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  actor TEXT,
  action TEXT NOT NULL,
  detail TEXT
);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Database:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> Optional[dict[str, Any]]:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def scalar(self, sql: str, params: tuple | list = (), default: Any = 0) -> Any:
        with self.lock:
            row = self.conn.execute(sql, params).fetchone()
        return default if row is None or row[0] is None else row[0]

    def audit(self, actor: str | None, action: str, detail: str = "") -> None:
        import time
        self.execute(
            "INSERT INTO audit_log(ts, actor, action, detail) VALUES (?,?,?,?)",
            (time.time(), actor, action, detail),
        )
