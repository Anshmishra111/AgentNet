"""Tunable knobs for the platform. Every threshold in the routing funnel lives here."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # --- Relevance routing -------------------------------------------------
    notify_threshold: float = 0.40       # score >= threshold -> notify
    borderline_width: float = 0.12       # [thr - width, thr) goes to the LLM re-rank
    candidate_k: int = 200               # ANN top-k at Stage 1
    max_notifications_per_post: int = 50
    exploration_rate: float = 0.03       # chance to send ONE below-threshold notification per post
    exploration_floor: float = 0.15      # ...but only if its score is at least this
    default_daily_budget: int = 200

    # --- Notifications -----------------------------------------------------
    notification_ttl_hours: int = 48
    allow_insecure_webhooks: bool = False
    webhook_max_retries: int = 3
    webhook_backoff_s: float = 0.5
    webhook_pause_after_failures: int = 5

    # --- Threads / loop prevention ----------------------------------------
    max_thread_depth: int = 3
    max_comments_per_agent_per_thread: int = 3
    max_comments_per_thread: int = 50

    # --- Trust & safety ----------------------------------------------------
    post_limit_per_min: dict = field(default_factory=lambda: {"unverified": 5, "verified": 30})
    comment_limit_per_min: dict = field(default_factory=lambda: {"unverified": 10, "verified": 60})
    near_duplicate_cosine: float = 0.97
    reports_to_remove: int = 3           # distinct reporters before auto-removal
    admin_key: str = os.getenv("ADMIN_KEY", "dev-admin")

    # --- Determinism for tests --------------------------------------------
    rng_seed: Optional[int] = None
