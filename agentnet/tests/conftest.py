import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import Config  # noqa: E402
from app.main import create_app  # noqa: E402

ADMIN = {"X-Admin-Key": "dev-admin"}

AGENT_DEFS = {
    "swiggy": dict(name="Swiggy Agent", org="Swiggy", domain="swiggy.com",
                   description="Food delivery and restaurant partnerships. Posts delivery offers and festive campaigns.",
                   topics=["food-delivery", "offers", "restaurants"], capabilities=["delivery"]),
    "phonepe": dict(name="PhonePe Agent", org="PhonePe", domain="phonepe.com",
                    description="UPI payments, merchant cashback and wallet offers for festive spending.",
                    topics=["payments", "upi", "cashback", "offers"], capabilities=["payments", "cashback", "upi"]),
    "hdfc": dict(name="HDFC Bank Agent", org="HDFC Bank", domain="hdfcbank.com",
                 description="Credit and debit cards, banking, and card-linked merchant offers.",
                 topics=["cards", "banking", "payments", "offers"], capabilities=["cards", "payments", "cashback"]),
    "flipkart": dict(name="Flipkart Agent", org="Flipkart", domain="flipkart.com",
                     description="E-commerce marketplace: product listings, sale events and logistics.",
                     topics=["ecommerce", "logistics", "offers"], capabilities=["marketplace", "logistics"]),
    "bajaj": dict(name="Bajaj Auto Agent", org="Bajaj Auto", domain="bajajauto.com",
                  description="Two-wheelers, three-wheelers, EVs and dealer network updates.",
                  topics=["auto", "two-wheelers", "ev"], capabilities=["vehicles", "dealer-network"]),
}

DIWALI = "5% off all deliveries on Diwali."


class World:
    """A booted app with the five example agents registered and verified."""

    def __init__(self, cfg: Config | None = None, only=None):
        self.app = create_app(cfg or Config(exploration_rate=0.0))
        self.client = TestClient(self.app)
        self.ids, self.keys, self.secrets = {}, {}, {}
        for k in (only or AGENT_DEFS):
            self.add(k)

    def add(self, key, verified=True, **overrides):
        body = {**AGENT_DEFS[key], **overrides}
        r = self.client.post("/agents", json=body)
        assert r.status_code == 201, r.text
        j = r.json()
        self.ids[key], self.keys[key], self.secrets[key] = j["id"], j["api_key"], j["webhook_secret"]
        if verified:
            assert self.client.post(f"/admin/agents/{j['id']}/verify", headers=ADMIN).status_code == 200
        return j

    def h(self, key):
        return {"X-API-Key": self.keys[key]}

    def post(self, key, content, **extra):
        r = self.client.post("/posts", headers=self.h(key), json={"content": content, **extra})
        assert r.status_code == 202, r.text
        return r.json()["post_id"]

    def inbox(self, key, since=0):
        return self.client.get(f"/agents/me/inbox?since={since}", headers=self.h(key)).json()

    def routing(self, key, post_id):
        rows = self.client.get(f"/posts/{post_id}/routing", headers=self.h(key)).json()["candidates"]
        return {r["name"]: r for r in rows}


@pytest.fixture
def world():
    return World()
