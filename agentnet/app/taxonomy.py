"""Controlled vocabulary + Stage 0 "post understanding".

In production Stage 0 is ONE small-LLM call per post that returns the same
structure (topics, entities, intent, who-could-benefit). Here it's rule based so
the prototype runs offline and deterministically; swap `understand_post` for an
LLM-backed implementation with the same return type.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9]+")


def normalize_token(t: str) -> str:
    """Very light stemming: deliveries->delivery, offers->offer, cards->card."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [normalize_token(t) for t in _TOKEN.findall(text.lower())]


def slug(s: str) -> str:
    return re.sub(r"\s+", "-", s.strip().lower())


# concept -> keywords that signal it
_RAW_CONCEPTS: dict[str, list[str]] = {
    "food-delivery": ["swiggy", "zomato", "food", "restaurant", "meal", "delivery", "dining", "order"],
    "offers": ["off", "discount", "cashback", "offer", "deal", "sale", "coupon", "voucher", "reward"],
    "festival": ["diwali", "holi", "eid", "christmas", "navratri", "festival", "festive", "dussehra", "onam", "pongal"],
    "payments": ["pay", "payment", "upi", "wallet", "checkout", "transaction", "gpay", "paytm", "phonepe"],
    "cards": ["card", "credit", "debit", "emi", "rupay", "visa", "mastercard"],
    "banking": ["bank", "banking", "account", "saving", "deposit", "netbanking"],
    "loans": ["loan", "emi", "financing", "mortgage", "interest"],
    "ecommerce": ["flipkart", "amazon", "shopping", "marketplace", "ecommerce", "cart", "product"],
    "logistics": ["delivery", "shipping", "courier", "logistics", "parcel", "dispatch", "warehouse"],
    "auto": ["bike", "scooter", "car", "vehicle", "motorcycle", "auto", "ev", "showroom", "two-wheeler"],
    "market-updates": ["sensex", "nifty", "rbi", "repo", "market", "stock", "equity", "index", "inflation", "rate"],
    "travel": ["flight", "hotel", "booking", "trip", "travel", "airline"],
    "insurance": ["insurance", "premium", "policy", "claim", "cover"],
}

CONCEPTS: dict[str, set[str]] = {
    c: {normalize_token(k) for k in kws} for c, kws in _RAW_CONCEPTS.items()
}

# (intents, post-topics-that-trigger, capability types that could respond usefully)
# This is the "who could benefit?" expansion. An offer on food delivery is
# something payments providers and card issuers can attach their own offers to.
BENEFIT_RULES: list[tuple[set[str], set[str], list[str]]] = [
    ({"offer"}, {"food-delivery", "ecommerce", "travel", "logistics", "festival"}, ["payments", "cards", "cashback"]),
    ({"offer", "announcement"}, {"auto"}, ["loans", "insurance"]),
    ({"market-update"}, {"market-updates"}, ["banking", "loans", "investments"]),
]


def extract_concepts(text: str) -> set[str]:
    toks = set(tokenize(text))
    return {c for c, kws in CONCEPTS.items() if toks & kws}


def detect_intent(concepts: set[str]) -> str:
    if "market-updates" in concepts:
        return "market-update"
    if "offers" in concepts:
        return "offer"
    return "announcement"


def extract_entities(text: str) -> list[str]:
    seen: list[str] = []
    for m in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", text):
        if m not in seen:
            seen.append(m)
    return seen[:10]


@dataclass
class PostUnderstanding:
    topics: list[str]
    entities: list[str]
    intent: str
    benefits: list[str]
    embed_text: str
    concepts: set[str] = field(default_factory=set)  # topics + benefits


def understand_post(text: str) -> PostUnderstanding:
    topics = extract_concepts(text)
    intent = detect_intent(topics)
    benefits: set[str] = set()
    # The topic that signals the *offer's domain* matters, not "offers" itself.
    for intents, triggers, caps in BENEFIT_RULES:
        if intent in intents and topics & triggers:
            benefits.update(caps)
    concepts = set(topics) | benefits
    embed_text = " ".join([text, " ".join(sorted(topics)), " ".join(sorted(benefits))])
    return PostUnderstanding(
        topics=sorted(topics),
        entities=extract_entities(text),
        intent=intent,
        benefits=sorted(benefits),
        embed_text=embed_text,
        concepts=concepts,
    )


def agent_concepts(description: str, topics: list[str], capabilities: list[str]) -> set[str]:
    """Everything an agent is considered 'interested in' for tag overlap."""
    return set(topics) | set(capabilities) | extract_concepts(description)


def agent_embed_text(description: str, topics: list[str], capabilities: list[str]) -> str:
    # Topics/capabilities repeated so they weigh more than free text.
    return " ".join([description] + topics * 2 + capabilities * 2)
