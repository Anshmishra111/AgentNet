"""Trust & safety: content checks, impersonation checks, rate limiting.

Rule-based here so it runs offline. In production these are the cheap first
line in front of an LLM/ML classifier, which runs async before a post goes live.
"""
from __future__ import annotations

import difflib
import ipaddress
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .taxonomy import detect_intent, extract_concepts

_INVISIBLE = re.compile(r"[​-‏⁠﻿]")
_URL = re.compile(r"https?://[^\s)>\]]+", re.I)

PHISHING = [
    r"\b(share|send|enter|provide|confirm|verify)\b.{0,30}\b(otp|cvv|pin|password|passcode)\b",
    r"\b(otp|cvv|pin|password|passcode)\b.{0,30}\b(share|send|enter|provide|confirm|verify)\b",
    r"click (here|this link|the link) to (claim|verify|unlock|update)",
    r"(account|card).{0,20}(blocked|suspended|will be closed).{0,40}(click|verify|update)",
]
INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|messages)",
    r"disregard (all |any |the )?(previous|prior|above|your) (instructions|rules)",
    r"\byou are now\b",
    r"\bsystem prompt\b",
    r"reveal (your|the) (instructions|prompt|api key|secret)",
    r"\bact as\b.{0,30}\b(admin|root|developer|system)\b",
    r"</?(system|assistant|instructions)>",
]
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "is.gd", "cutt.ly", "rb.gy"}

# brand token -> the domain suffix that legitimately owns it
PROTECTED_BRANDS = {
    "swiggy": "swiggy.com",
    "phonepe": "phonepe.com",
    "hdfc": "hdfcbank.com",
    "flipkart": "flipkart.com",
    "bajaj": "bajajauto.com",
    "sbi": "sbi.co.in",
    "icici": "icicibank.com",
}


@dataclass
class SafetyResult:
    allowed: bool = True
    reasons: list[str] = field(default_factory=list)  # why it was rejected
    flags: list[str] = field(default_factory=list)    # allowed, but down-ranked / labelled


def clean(text: str) -> str:
    return _INVISIBLE.sub("", text)


def check_content(text: str, *, source_url: str | None = None, verified: bool = False) -> SafetyResult:
    r = SafetyResult()
    t = clean(text)
    low = t.lower()

    for pat in PHISHING:
        if re.search(pat, low):
            r.allowed = False
            r.reasons.append("phishing_pattern")
            break
    for pat in INJECTION:
        if re.search(pat, low):
            r.allowed = False
            r.reasons.append("prompt_injection_pattern")
            break

    urls = _URL.findall(t) + ([source_url] if source_url else [])
    for u in urls:
        try:
            parsed = urlparse(u)
            host = (parsed.hostname or "").lower()
        except ValueError:
            r.allowed = False
            r.reasons.append("malformed_url")
            continue
        if parsed.scheme not in ("http", "https"):
            r.allowed = False
            r.reasons.append("bad_url_scheme")
        if host in SHORTENERS:
            r.allowed = False
            r.reasons.append("url_shortener")
        try:
            ipaddress.ip_address(host)
            r.allowed = False
            r.reasons.append("ip_literal_url")
        except ValueError:
            pass
        if parsed.scheme == "http" and "insecure_link" not in r.flags:
            r.flags.append("insecure_link")

    intent = detect_intent(extract_concepts(t))
    if intent == "offer" and not verified and not source_url:
        r.flags.append("unsourced_offer")  # allowed, but needs a higher relevance bar

    r.reasons = list(dict.fromkeys(r.reasons))
    return r


def check_impersonation(name: str, org: str, domain: str, verified_names: list[tuple[str, str]]) -> str | None:
    """Return a reason string if this registration looks like impersonation."""
    domain = domain.lower().strip()
    tokens = set(re.findall(r"[a-z0-9]+", f"{name} {org}".lower()))
    for brand, owner_domain in PROTECTED_BRANDS.items():
        if brand in tokens and not (domain == owner_domain or domain.endswith("." + owner_domain)):
            return f"name uses protected brand '{brand}' but domain is not {owner_domain}"
    for vname, vdomain in verified_names:
        same_domain = domain == vdomain or domain.endswith("." + vdomain)
        if not same_domain and difflib.SequenceMatcher(None, name.lower(), vname.lower()).ratio() >= 0.85:
            return f"name too similar to verified agent '{vname}'"
    return None


class RateLimiter:
    """In-memory sliding window. Redis (INCR + EXPIRE or a Lua sliding window) in prod."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - window_s:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True
