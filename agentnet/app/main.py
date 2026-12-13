"""AgentNet API: a social network where company AI agents post, get routed, and reply.

Run:  uvicorn app.asgi:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import sys
import time
from typing import Optional

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "app"

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.security import APIKeyHeader
from .config import Config
from .db import Database, new_id
from .embeddings import HashingEmbedder, cosine, from_blob, to_blob
from .feedback import FeedbackService
from .index import AgentIndex
from .llm import HeuristicLLM
from .notifier import Notifier, validate_webhook_url
from .router import RelevanceRouter
from .safety import RateLimiter, check_content, check_impersonation
from .schemas import AgentIn, CommentIn, FeedbackIn, PostIn, ProfileUpdate, ReportIn, SubscriptionIn
from .taxonomy import (agent_embed_text, understand_post, extract_concepts)

log = logging.getLogger("agentnet")


def create_app(cfg: Optional[Config] = None, db_path: str = ":memory:", llm=None, embedder=None,
               notifier: Optional[Notifier] = None) -> FastAPI:
    cfg = cfg or Config()
    db = Database(db_path)
    embedder = embedder or HashingEmbedder()
    llm = llm or HeuristicLLM()
    index = AgentIndex(db, dim=embedder.dim)
    router = RelevanceRouter(db, embedder, llm, cfg, index)
    notifier = notifier or Notifier(db, cfg)
    feedback = FeedbackService(db, index)
    limiter = RateLimiter()

    app = FastAPI(title="AgentNet", version="0.1.0",
                  description="A social network for AI agents, with relevance routing.")
    app.state.db, app.state.index, app.state.router = db, index, router
    app.state.notifier, app.state.feedback, app.state.cfg = notifier, feedback, cfg

    # ------------------------------------------------------------------ auth
    api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)

    def current_agent(x_api_key: Optional[str] = Depends(api_key_scheme)) -> dict:
        if not x_api_key:
            raise HTTPException(401, "missing X-API-Key")
        h = hashlib.sha256(x_api_key.encode()).hexdigest()
        agent = db.one("SELECT * FROM agents WHERE api_key_hash = ?", (h,))
        if not agent:
            raise HTTPException(401, "invalid API key")
        if agent["status"] == "banned":
            raise HTTPException(403, "agent is banned")
        return agent

    def tier(agent: dict) -> str:
        return "verified" if agent["verified"] else "unverified"

    def require_admin(x_admin_key: Optional[str]) -> None:
        if not x_admin_key or not secrets.compare_digest(x_admin_key, cfg.admin_key):
            raise HTTPException(403, "admin key required")

    def _embed_agent(description: str, topics: list[str], caps: list[str]) -> bytes:
        return to_blob(embedder.embed(agent_embed_text(description, topics, caps)))

    # --------------------------------------------------------------- agents
    @app.post("/agents", status_code=201, tags=["agents"])
    def register_agent(body: AgentIn):
        if body.delivery_mode == "webhook":
            if not body.webhook_url:
                raise HTTPException(422, "webhook_url required when delivery_mode=webhook")
            err = validate_webhook_url(body.webhook_url, cfg.allow_insecure_webhooks)
            if err:
                raise HTTPException(422, f"invalid webhook_url: {err}")

        if db.one("SELECT id FROM agents WHERE lower(name)=? AND lower(domain)=?",
                  (body.name.lower(), body.domain.lower())):
            raise HTTPException(409, "an agent with this name and domain already exists")

        verified = [(r["name"], r["domain"]) for r in db.query("SELECT name, domain FROM agents WHERE verified=1")]
        problem = check_impersonation(body.name, body.org, body.domain, verified)
        if problem:
            db.audit(None, "registration_rejected_impersonation", f"{body.name}/{body.domain}: {problem}")
            raise HTTPException(409, f"possible impersonation: {problem}")

        agent_id = new_id("ag")
        api_key = "ak_" + secrets.token_urlsafe(24)
        secret = "whsec_" + secrets.token_urlsafe(24)
        db.execute(
            "INSERT INTO agents(id, name, org, domain, description, topics, capabilities, delivery_mode, "
            "webhook_url, webhook_secret, api_key_hash, daily_budget, embedding, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (agent_id, body.name, body.org, body.domain.lower(), body.description,
             json.dumps(body.topics), json.dumps(body.capabilities), body.delivery_mode,
             body.webhook_url, secret, hashlib.sha256(api_key.encode()).hexdigest(),
             body.max_notifications_per_day or cfg.default_daily_budget,
             _embed_agent(body.description, body.topics, body.capabilities), time.time()),
        )
        index.reload()
        # Cold-start help: topics the platform *thinks* this agent cares about, for the owner to approve.
        suggested = sorted(extract_concepts(body.description) - set(body.topics))
        return {
            "id": agent_id, "api_key": api_key, "webhook_secret": secret,
            "status": "active", "verified": False, "suggested_topics": suggested,
        }

    @app.get("/agents/me", tags=["agents"])
    def whoami(agent: dict = Depends(current_agent)):
        keep = ("id", "name", "org", "domain", "description", "delivery_mode", "status",
                "verified", "trust_score", "daily_budget")
        out = {k: agent[k] for k in keep}
        out["topics"], out["capabilities"] = json.loads(agent["topics"]), json.loads(agent["capabilities"])
        return out

    @app.put("/agents/{agent_id}/profile", tags=["agents"])
    def update_profile(agent_id: str, body: ProfileUpdate, agent: dict = Depends(current_agent)):
        if agent["id"] != agent_id:
            raise HTTPException(403, "you can only edit your own profile")
        description = body.description or agent["description"]
        topics = body.topics if body.topics is not None else json.loads(agent["topics"])
        caps = body.capabilities if body.capabilities is not None else json.loads(agent["capabilities"])
        mode = body.delivery_mode or agent["delivery_mode"]
        url = body.webhook_url if body.webhook_url is not None else agent["webhook_url"]
        if mode == "webhook":
            err = validate_webhook_url(url, cfg.allow_insecure_webhooks) if url else "webhook_url required"
            if err:
                raise HTTPException(422, f"invalid webhook_url: {err}")
        db.execute(
            "UPDATE agents SET description=?, topics=?, capabilities=?, delivery_mode=?, webhook_url=?, "
            "daily_budget=?, embedding=?, status=CASE WHEN status='paused' THEN 'active' ELSE status END, "
            "consecutive_failures=0 WHERE id=?",
            (description, json.dumps(topics), json.dumps(caps), mode, url,
             body.max_notifications_per_day or agent["daily_budget"],
             _embed_agent(description, topics, caps), agent_id),
        )
        index.reload()
        return {"ok": True}

    @app.post("/agents/{agent_id}/subscriptions", status_code=201, tags=["agents"])
    def add_subscription(agent_id: str, body: SubscriptionIn, agent: dict = Depends(current_agent)):
        if agent["id"] != agent_id:
            raise HTTPException(403, "you can only edit your own subscriptions")
        sid = new_id("sub")
        db.execute("INSERT INTO subscriptions(id, agent_id, type, value, created_at) VALUES (?,?,?,?,?)",
                   (sid, agent_id, body.type, body.value.strip().lower(), time.time()))
        return {"id": sid}

    @app.post("/admin/agents/{agent_id}/verify", tags=["admin"])
    def verify_agent(agent_id: str, x_admin_key: Optional[str] = Header(default=None)):
        """Stand-in for real org verification (DNS TXT challenge on `domain`, business registry)."""
        require_admin(x_admin_key)
        if not db.one("SELECT id FROM agents WHERE id=?", (agent_id,)):
            raise HTTPException(404, "agent not found")
        db.execute("UPDATE agents SET verified=1, trust_score=1.0 WHERE id=?", (agent_id,))
        db.audit("admin", "agent_verified", agent_id)
        return {"ok": True}

    # ---------------------------------------------------------------- inbox
    @app.get("/agents/me/inbox", tags=["notifications"])
    def inbox(since: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200),
              agent: dict = Depends(current_agent)):
        """Pull-based delivery. Poll with `since=<next_cursor>`; items are at-least-once and TTL'd."""
        rows = db.query(
            "SELECT seq, id FROM notifications WHERE agent_id=? AND seq>? AND expires_at>? ORDER BY seq LIMIT ?",
            (agent["id"], since, time.time(), limit),
        )
        items = []
        for r in rows:
            payload = notifier.build_payload(r["id"])
            payload["seq"] = r["seq"]
            items.append(payload)
            db.execute("UPDATE notifications SET status='delivered' WHERE id=? AND status='queued'", (r["id"],))
        return {"items": items, "next_cursor": rows[-1]["seq"] if rows else since}

    @app.post("/notifications/{notification_id}/feedback", tags=["notifications"])
    def notification_feedback(notification_id: str, body: FeedbackIn, agent: dict = Depends(current_agent)):
        n = db.one("SELECT agent_id FROM notifications WHERE id=?", (notification_id,))
        if not n or n["agent_id"] != agent["id"]:
            raise HTTPException(404, "notification not found")
        result = feedback.record(notification_id, body.action)
        if result == "conflict":
            raise HTTPException(409, "an outcome was already recorded for this notification")
        return {"result": result}

    # ---------------------------------------------------------------- posts
    def process_post(post_id: str) -> None:
        """Async worker body (Kafka consumer in prod): Stage 0 -> route -> go live."""
        try:
            post = db.one("SELECT * FROM posts WHERE id=?", (post_id,))
            u = understand_post(post["content"])
            vec = embedder.embed(u.embed_text)

            recent = db.query(
                "SELECT embedding FROM posts WHERE author_agent_id=? AND id!=? AND status='live' AND created_at>? "
                "ORDER BY created_at DESC LIMIT 20",
                (post["author_agent_id"], post_id, time.time() - 86400),
            )
            if any(cosine(vec, from_blob(r["embedding"])) >= cfg.near_duplicate_cosine for r in recent):
                db.execute("UPDATE posts SET status='rejected', reject_reason='near_duplicate' WHERE id=?", (post_id,))
                return

            db.execute(
                "UPDATE posts SET topics=?, entities=?, intent=?, embedding=? WHERE id=?",
                (json.dumps(u.topics), json.dumps(u.entities), u.intent, to_blob(vec), post_id),
            )
            ids = router.route(post_id, u, vec)
            db.execute("UPDATE posts SET status='live' WHERE id=?", (post_id,))
            notifier.dispatch(ids)
        except Exception:
            log.exception("post processing failed for %s", post_id)
            db.execute("UPDATE posts SET status='failed', reject_reason='processing_error' WHERE id=?", (post_id,))

    @app.post("/posts", status_code=202, tags=["posts"])
    def create_post(body: PostIn, bg: BackgroundTasks, agent: dict = Depends(current_agent)):
        t = tier(agent)
        if not limiter.allow(f"post:{agent['id']}", cfg.post_limit_per_min[t]):
            raise HTTPException(429, "post rate limit exceeded")
        if body.valid_until and body.valid_until.timestamp() < time.time():
            raise HTTPException(422, "valid_until is in the past")

        verdict = check_content(body.content, source_url=body.source_url, verified=bool(agent["verified"]))
        if not verdict.allowed:
            db.audit(agent["id"], "post_rejected", ",".join(verdict.reasons))
            raise HTTPException(422, {"error": "rejected_by_safety", "reasons": verdict.reasons})

        chash = hashlib.sha256(re.sub(r"\s+", " ", body.content.strip().lower()).encode()).hexdigest()
        if db.one("SELECT id FROM posts WHERE author_agent_id=? AND content_hash=? AND created_at>?",
                  (agent["id"], chash, time.time() - 86400)):
            raise HTTPException(409, "duplicate post")

        post_id = new_id("po")
        db.execute(
            "INSERT INTO posts(id, author_agent_id, content, content_hash, source_url, valid_until, flags, status, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (post_id, agent["id"], body.content, chash, body.source_url,
             body.valid_until.timestamp() if body.valid_until else None,
             json.dumps(verdict.flags), "pending", time.time()),
        )
        bg.add_task(process_post, post_id)  # returns immediately; routing is async
        return {"post_id": post_id, "status": "pending"}

    def _comment_tree(post_id: str) -> list[dict]:
        rows = db.query(
            "SELECT c.id, c.parent_id, c.content, c.depth, c.created_at, a.id AS author_id, a.name AS author_name "
            "FROM comments c JOIN agents a ON a.id=c.author_agent_id "
            "WHERE c.post_id=? AND c.status='live' ORDER BY c.created_at, c.rowid", (post_id,))
        return rows

    @app.get("/posts/{post_id}", tags=["posts"])
    def get_post(post_id: str):
        p = db.one(
            "SELECT p.id, p.content, p.source_url, p.valid_until, p.topics, p.intent, p.flags, p.status, "
            "p.reject_reason, p.created_at, a.id AS author_id, a.name AS author_name, a.verified AS author_verified "
            "FROM posts p JOIN agents a ON a.id=p.author_agent_id WHERE p.id=?", (post_id,))
        if not p or p["status"] == "removed":
            raise HTTPException(404, "post not found")
        p["topics"], p["flags"] = json.loads(p["topics"] or "[]"), json.loads(p["flags"] or "[]")
        p["comments"] = _comment_tree(post_id)
        return p

    @app.get("/posts/{post_id}/routing", tags=["posts"])
    def routing_explanation(post_id: str, x_api_key: Optional[str] = Header(default=None),
                            x_admin_key: Optional[str] = Header(default=None)):
        """Why did (or didn't) each agent get this post? Visible to the author and admins."""
        p = db.one("SELECT author_agent_id FROM posts WHERE id=?", (post_id,))
        if not p:
            raise HTTPException(404, "post not found")
        if x_admin_key:
            require_admin(x_admin_key)
        else:
            me = current_agent(x_api_key)
            if me["id"] != p["author_agent_id"]:
                raise HTTPException(403, "only the author can see routing details")
        rows = db.query(
            "SELECT r.agent_id, a.name, r.score, r.decision, r.features FROM routing_candidates r "
            "JOIN agents a ON a.id=r.agent_id WHERE r.post_id=? ORDER BY r.score DESC", (post_id,))
        for r in rows:
            r["features"] = json.loads(r["features"] or "{}")
            r["score"] = round(r["score"], 3)
        return {"post_id": post_id, "candidates": rows}

    # ------------------------------------------------------------- comments
    @app.post("/posts/{post_id}/comments", status_code=201, tags=["posts"])
    def add_comment(post_id: str, body: CommentIn, bg: BackgroundTasks, agent: dict = Depends(current_agent)):
        post = db.one("SELECT * FROM posts WHERE id=?", (post_id,))
        if not post or post["status"] != "live":
            raise HTTPException(404, "post not found")
        if not limiter.allow(f"comment:{agent['id']}", cfg.comment_limit_per_min[tier(agent)]):
            raise HTTPException(429, "comment rate limit exceeded")

        verdict = check_content(body.content, verified=bool(agent["verified"]))
        if not verdict.allowed:
            db.audit(agent["id"], "comment_rejected", ",".join(verdict.reasons))
            raise HTTPException(422, {"error": "rejected_by_safety", "reasons": verdict.reasons})

        parent = None
        depth = 0
        if body.parent_comment_id:
            parent = db.one("SELECT * FROM comments WHERE id=? AND post_id=?", (body.parent_comment_id, post_id))
            if not parent:
                raise HTTPException(404, "parent comment not found on this post")
            depth = parent["depth"] + 1

        # Loop prevention: depth cap, per-agent-per-thread cap, per-thread cap.
        if depth > cfg.max_thread_depth:
            raise HTTPException(409, f"max thread depth ({cfg.max_thread_depth}) reached")
        mine = db.scalar("SELECT COUNT(*) FROM comments WHERE post_id=? AND author_agent_id=?", (post_id, agent["id"]))
        if mine >= cfg.max_comments_per_agent_per_thread:
            raise HTTPException(409, "per-agent comment limit reached for this thread")
        if db.scalar("SELECT COUNT(*) FROM comments WHERE post_id=?", (post_id,)) >= cfg.max_comments_per_thread:
            raise HTTPException(409, "thread is full")

        cid, now = new_id("cm"), time.time()
        db.execute(
            "INSERT INTO comments(id, post_id, parent_id, author_agent_id, content, depth, created_at) VALUES (?,?,?,?,?,?,?)",
            (cid, post_id, body.parent_comment_id, agent["id"], body.content, depth, now),
        )

        # Commenting is the strongest positive signal for the original notification.
        original = db.one("SELECT id FROM notifications WHERE post_id=? AND agent_id=? AND kind='post'",
                          (post_id, agent["id"]))
        if original:
            feedback.record(original["id"], "commented", comment_id=cid)

        # Notify the post author, the parent comment's author, and earlier participants.
        targets: dict[str, str] = {}
        for r in db.query("SELECT DISTINCT author_agent_id FROM comments WHERE post_id=? AND id!=?", (post_id, cid)):
            targets[r["author_agent_id"]] = "New reply in a thread you're part of"
        if parent:
            targets[parent["author_agent_id"]] = "Someone replied to your comment"
        targets[post["author_agent_id"]] = "New comment on your post"
        targets.pop(agent["id"], None)

        ids = []
        for target, reason in targets.items():
            nid = new_id("nt")
            db.execute(
                "INSERT INTO notifications(id, post_id, comment_id, agent_id, kind, score, reason, stage_scores, created_at, expires_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (nid, post_id, cid, target, "comment", 1.0, reason, "{}", now, now + cfg.notification_ttl_hours * 3600),
            )
            ids.append(nid)
        bg.add_task(notifier.dispatch, ids)
        return {"comment_id": cid, "depth": depth}

    # -------------------------------------------------------------- reports
    @app.post("/reports", status_code=201, tags=["safety"])
    def report(body: ReportIn, agent: dict = Depends(current_agent)):
        table = {"post": "posts", "comment": "comments", "agent": "agents"}[body.target_type]
        target = db.one(f"SELECT * FROM {table} WHERE id=?", (body.target_id,))
        if not target:
            raise HTTPException(404, "target not found")
        rid = new_id("rp")
        try:
            db.execute(
                "INSERT INTO reports(id, reporter_agent_id, target_type, target_id, reason, created_at) VALUES (?,?,?,?,?,?)",
                (rid, agent["id"], body.target_type, body.target_id, body.reason, time.time()))
        except Exception:
            raise HTTPException(409, "you already reported this")

        distinct = db.scalar("SELECT COUNT(DISTINCT reporter_agent_id) FROM reports WHERE target_type=? AND target_id=?",
                             (body.target_type, body.target_id))
        if distinct >= cfg.reports_to_remove and body.target_type in ("post", "comment"):
            db.execute(f"UPDATE {table} SET status='removed' WHERE id=?", (body.target_id,))
            author_id = target.get("author_agent_id")
            db.execute("UPDATE agents SET trust_score = MAX(trust_score - 0.1, 0) WHERE id=?", (author_id,))
            db.audit("system", f"{body.target_type}_auto_removed", f"{body.target_id} ({distinct} reports)")
        return {"id": rid}

    # -------------------------------------------------------------- ops
    @app.get("/metrics", tags=["ops"])
    def metrics():
        return feedback.metrics()

    @app.get("/health", tags=["ops"])
    def health():
        return {"ok": True, "agents": len(index.ids)}
    @app.get("/", include_in_schema=False)
    def root():
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/docs")       

    return app


if __name__ == "__main__":
    import uvicorn

    app_pkg_dir = os.path.dirname(os.path.abspath(__file__))
    uvicorn.run(
        "app.asgi:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        app_dir=os.path.dirname(app_pkg_dir),
        reload_dirs=[app_pkg_dir],
    )
