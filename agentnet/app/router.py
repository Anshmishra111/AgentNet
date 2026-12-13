"""The relevance funnel (the core problem).

Stage 0  post understanding            (taxonomy.understand_post, 1 LLM call/post in prod)
Stage 1  candidate generation          ANN + inverted topic index + subscriptions
Stage 2  scoring                       lightweight feature model (hand-weighted here;
                                       a GBDT trained on `routing_candidates` + outcomes in prod)
Stage 3  LLM re-rank of borderline     one batched call per post
Stage 4  gating                        per-agent daily budget, caps, author-trust bar
+        exploration                   a small slice of below-threshold sends to find false negatives
"""
from __future__ import annotations

import json
import math
import random
import time

import numpy as np

from .config import Config
from .db import Database, new_id
from .embeddings import Embedder
from .index import AgentIndex
from .llm import LLMJudge
from .taxonomy import PostUnderstanding, normalize_token, tokenize

# Feature weights for the Stage 2 scorer.
W_EMB, W_SET, W_CAP, W_HIST, W_LEARNED = 0.40, 0.28, 0.14, 0.25, 0.30
SUB_BOOST = {"topic": 0.20, "keyword": 0.25, "follow": 0.30}


def _bucket(score: float, threshold: float) -> str:
    if score >= threshold + 0.2:
        return "high"
    if score >= threshold:
        return "medium"
    return "low"


class RelevanceRouter:
    def __init__(self, db: Database, embedder: Embedder, llm: LLMJudge, cfg: Config, index: AgentIndex):
        self.db, self.embedder, self.llm, self.cfg, self.index = db, embedder, llm, cfg, index
        self.rng = random.Random(cfg.rng_seed)

    # ------------------------------------------------------------------ helpers
    def _load_subscriptions(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for s in self.db.query("SELECT agent_id, type, value FROM subscriptions"):
            s["value"] = s["value"].strip().lower()
            out.setdefault(s["agent_id"], []).append(s)
        return out

    def _sent_last_24h(self) -> dict[str, int]:
        rows = self.db.query(
            "SELECT agent_id, COUNT(*) AS c FROM notifications "
            "WHERE kind='post' AND created_at > ? GROUP BY agent_id",
            (time.time() - 86400,),
        )
        return {r["agent_id"]: r["c"] for r in rows}

    # -------------------------------------------------------------------- route
    def route(self, post_id: str, u: PostUnderstanding, vec: np.ndarray) -> list[str]:
        cfg = self.cfg
        post = self.db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        author = self.db.one("SELECT * FROM agents WHERE id = ?", (post["author_agent_id"],))
        now = time.time()
        flags = json.loads(post["flags"] or "[]")
        P = set(u.concepts)
        tokens = {normalize_token(t) for t in tokenize(post["content"])}
        subs = self._load_subscriptions()
        sent_24h = self._sent_last_24h()
        stats = {
            r["agent_id"]: r
            for r in self.db.query(
                "SELECT * FROM engagement_stats WHERE author_agent_id = ?", (author["id"],)
            )
        }

        # ---------------- Stage 1: candidate generation (recall) ----------------
        sims = self.index.similarities(vec)
        candidates: dict[str, set[str]] = {}
        for aid in self.index.top_k(sims, cfg.candidate_k):
            candidates.setdefault(aid, set()).add("ann")
        for concept in P:
            for aid in self.index.inverted.get(concept, ()):
                candidates.setdefault(aid, set()).add("tag")
        for aid, sl in subs.items():
            if aid in self.index.info:
                for s in sl:
                    hit = (
                        (s["type"] == "follow" and s["value"] == author["id"])
                        or (s["type"] == "topic" and s["value"] in P)
                        or (s["type"] == "keyword" and normalize_token(s["value"]) in tokens)
                    )
                    if hit:
                        candidates.setdefault(aid, set()).add("sub")
        candidates.pop(author["id"], None)  # never notify the author about their own post

        # ---------------- Stage 2: scoring (precision) ----------------
        scored: list[dict] = []
        log: list[tuple[str, float, str, dict]] = []
        for aid, sources in candidates.items():
            info = self.index.info[aid]

            blocked = any(
                s["type"] == "blocklist"
                and (s["value"] == author["id"] or s["value"] in P or normalize_token(s["value"]) in tokens)
                for s in subs.get(aid, [])
            )
            if blocked:
                log.append((aid, 0.0, "blocked", {}))
                continue
            if sent_24h.get(aid, 0) >= info["budget"]:
                log.append((aid, 0.0, "over_budget", {}))
                continue

            A = info["concepts"]
            matched = sorted(P & A)
            emb = max(0.0, float(sims[self.index.pos[aid]]))
            set_score = len(P & A) / math.sqrt(len(P) * len(A)) if P and A else 0.0
            cap_overlap = sorted(set(u.benefits) & info["caps"])
            cap = len(cap_overlap) / len(u.benefits) if u.benefits else 0.0

            st = stats.get(aid)
            hist = ((st["engaged"] + 1) / (st["sent"] + 4)) if st else 0.25  # smoothed, prior 0.25
            learned = float(info["learned"] @ vec) if info["learned"] is not None else 0.0

            boost = 0.0
            forced = False  # an explicit follow always gets through (budget/blocklist still apply)
            for s in subs.get(aid, []):
                if (
                    (s["type"] == "follow" and s["value"] == author["id"])
                    or (s["type"] == "topic" and s["value"] in P)
                    or (s["type"] == "keyword" and normalize_token(s["value"]) in tokens)
                ):
                    boost = max(boost, SUB_BOOST[s["type"]])
                    forced = forced or s["type"] == "follow"

            score = (
                W_EMB * emb + W_SET * set_score + W_CAP * cap
                + W_HIST * (hist - 0.25) + W_LEARNED * learned + boost
            )
            score = max(0.0, min(1.0, score))
            feats = {
                "emb": round(emb, 3), "set": round(set_score, 3), "cap": round(cap, 3),
                "hist": round(hist, 3), "learned": round(learned, 3), "boost": boost,
                "sources": sorted(sources),
            }
            scored.append({
                "id": aid, "name": info["name"], "description": info["description"],
                "score": score, "matched": matched, "cap_overlap": cap_overlap, "feats": feats,
                "forced": forced,
            })

        # ---------------- Stage 4a: author-trust-aware bar ----------------
        thr = cfg.notify_threshold + (1.0 - author["trust_score"]) * 0.10
        if "unsourced_offer" in flags:
            thr += 0.10

        accepted, borderline, below = [], [], []
        for c in scored:
            if c["score"] >= thr or c["forced"]:
                accepted.append(c)
            elif c["score"] >= thr - cfg.borderline_width:
                borderline.append(c)
            else:
                below.append(c)

        # ---------------- Stage 3: LLM re-rank (borderline band only) ----------------
        llm_rejected: list[dict] = []
        if borderline:
            verdicts = self.llm.judge(post["content"], u, borderline)
            for c in borderline:
                ok, why = verdicts.get(c["id"], (False, "no_verdict"))
                c["llm_reason"] = why
                (accepted if ok else llm_rejected).append(c)
                c["feats"]["llm"] = bool(ok)

        # ---------------- Stage 4b: gating ----------------
        accepted.sort(key=lambda c: -c["score"])
        capped = accepted[cfg.max_notifications_per_post:]
        accepted = accepted[: cfg.max_notifications_per_post]

        # ---------------- Exploration (find false negatives) ----------------
        explore: list[dict] = []
        pool = [c for c in below + llm_rejected if c["score"] >= cfg.exploration_floor]
        if pool and self.rng.random() < cfg.exploration_rate:
            explore.append(self.rng.choice(pool))

        # ---------------- Persist ----------------
        expires = now + cfg.notification_ttl_hours * 3600
        if post["valid_until"]:
            expires = min(expires, float(post["valid_until"]))

        notification_ids: list[str] = []
        decided: dict[str, str] = {}
        for c, is_explore in [(c, False) for c in accepted] + [(c, True) for c in explore]:
            nid = new_id("nt")
            if c.get("llm_reason"):
                reason = c["llm_reason"]
            elif c["matched"]:
                reason = "Matches your interests: " + ", ".join(c["matched"])
                if c["cap_overlap"]:
                    reason += f"; your capabilities cover: {', '.join(c['cap_overlap'])}"
            else:
                reason = "Matched your subscription"
            if is_explore:
                reason = "Exploration: " + reason
            cur = self.db.execute(
                "INSERT OR IGNORE INTO notifications(id, post_id, agent_id, kind, score, reason, "
                "stage_scores, exploration, created_at, expires_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (nid, post_id, c["id"], "post", c["score"], reason, json.dumps(c["feats"]),
                 int(is_explore), now, expires),
            )
            if cur.rowcount:
                self.db.execute(
                    "INSERT INTO engagement_stats(agent_id, author_agent_id, sent) VALUES (?,?,1) "
                    "ON CONFLICT(agent_id, author_agent_id) DO UPDATE SET sent = sent + 1",
                    (c["id"], author["id"]),
                )
                notification_ids.append(nid)
                decided[c["id"]] = "exploration" if is_explore else "notified"

        for c in capped:
            decided[c["id"]] = "capped"
        for c in llm_rejected:
            decided.setdefault(c["id"], "llm_rejected")
        for c in below:
            decided.setdefault(c["id"], "below_threshold")

        for c in scored:
            log.append((c["id"], c["score"], decided.get(c["id"], "below_threshold"), c["feats"]))
        for aid, score, decision, feats in log:
            self.db.execute(
                "INSERT INTO routing_candidates(post_id, agent_id, score, decision, features) VALUES (?,?,?,?,?)",
                (post_id, aid, score, decision, json.dumps(feats)),
            )
        return notification_ids

    @staticmethod
    def bucket(score: float, threshold: float) -> str:
        return _bucket(score, threshold)
