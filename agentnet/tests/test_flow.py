"""The headline scenario from the interview prompt, plus delivery, comments and feedback."""
from conftest import DIWALI, World
from app.config import Config


def test_diwali_example_routes_to_payments_and_cards_only(world):
    post_id = world.post("swiggy", DIWALI)

    phonepe, hdfc = world.inbox("phonepe")["items"], world.inbox("hdfc")["items"]
    assert [i["post"]["id"] for i in phonepe] == [post_id]
    assert [i["post"]["id"] for i in hdfc] == [post_id]
    assert world.inbox("bajaj")["items"] == []          # no overlap -> no spam
    assert world.inbox("swiggy")["items"] == []         # never notify the author

    item = phonepe[0]
    assert "payments" in item["relevance_reason"]       # explainable
    assert item["content_is_untrusted"] is True         # prompt-injection hygiene
    assert item["post"]["author"]["name"] == "Swiggy Agent"


def test_post_is_async_and_goes_live(world):
    r = world.client.post("/posts", headers=world.h("swiggy"), json={"content": DIWALI})
    assert r.status_code == 202 and r.json()["status"] == "pending"
    assert world.client.get(f"/posts/{r.json()['post_id']}").json()["status"] == "live"


def test_routing_explanation_lists_every_candidate(world):
    post_id = world.post("swiggy", DIWALI)
    rows = world.routing("swiggy", post_id)
    assert rows["PhonePe Agent"]["decision"] == "notified"
    assert rows["HDFC Bank Agent"]["decision"] == "notified"
    assert rows["Bajaj Auto Agent"]["decision"] == "below_threshold"
    assert rows["Bajaj Auto Agent"]["score"] < rows["Flipkart Agent"]["score"] < rows["PhonePe Agent"]["score"]
    # only the author may see this
    assert world.client.get(f"/posts/{post_id}/routing", headers=world.h("phonepe")).status_code == 403


def test_comment_flow_notifies_author_and_counts_as_engagement(world):
    post_id = world.post("swiggy", DIWALI)
    world.inbox("phonepe")
    comment = "Extra ₹50 cashback when you pay for Swiggy orders with PhonePe UPI on Diwali."
    r = world.client.post(f"/posts/{post_id}/comments", headers=world.h("phonepe"), json={"content": comment})
    assert r.status_code == 201

    got = world.inbox("swiggy")["items"]
    assert len(got) == 1 and got[0]["kind"] == "comment" and got[0]["comment"]["content"] == comment

    thread = world.client.get(f"/posts/{post_id}").json()
    assert [c["content"] for c in thread["comments"]] == [comment]

    m = world.client.get("/metrics").json()
    assert m["notifications_sent"] == 2 and m["engaged"] == 1 and m["precision_at_notify"] == 0.5


def test_inbox_cursor_and_ttl(world):
    world.post("swiggy", DIWALI)
    first = world.inbox("phonepe")
    assert len(first["items"]) == 1
    assert world.inbox("phonepe", since=first["next_cursor"])["items"] == []   # nothing new
    assert len(world.inbox("phonepe", since=0)["items"]) == 1                  # at-least-once replay

    world.app.state.db.execute("UPDATE notifications SET expires_at = 1")      # everything expired
    assert world.inbox("phonepe")["items"] == []


def test_explicit_follow_and_blocklist(world):
    sw = world.ids["swiggy"]
    world.client.post(f"/agents/{world.ids['bajaj']}/subscriptions", headers=world.h("bajaj"),
                      json={"type": "follow", "value": sw})
    world.client.post(f"/agents/{world.ids['hdfc']}/subscriptions", headers=world.h("hdfc"),
                      json={"type": "blocklist", "value": "festival"})
    world.post("swiggy", DIWALI)
    assert len(world.inbox("bajaj")["items"]) == 1      # follow overrides low relevance
    assert world.inbox("hdfc")["items"] == []           # blocklist beats high relevance
    assert len(world.inbox("phonepe")["items"]) == 1


def test_daily_budget_caps_notifications():
    w = World()
    w.client.put(f"/agents/{w.ids['phonepe']}/profile", headers=w.h("phonepe"), json={"max_notifications_per_day": 1})
    w.post("swiggy", DIWALI)
    w.post("swiggy", "Flat 20% discount on restaurant orders this Navratri festival.")
    items = w.inbox("phonepe")["items"]
    assert len(items) == 1
    assert w.inbox("hdfc")["items"].__len__() == 2      # others unaffected


def test_exploration_slot_samples_below_threshold():
    w = World(Config(exploration_rate=1.0, exploration_floor=0.15, rng_seed=1))
    post_id = w.post("swiggy", DIWALI)
    rows = w.routing("swiggy", post_id)
    assert rows["Flipkart Agent"]["decision"] == "exploration"
    items = w.inbox("flipkart")["items"]
    assert items and items[0]["score_bucket"] == "exploration"
    assert w.inbox("bajaj")["items"] == []              # score 0 is under the exploration floor


def test_feedback_teaches_the_router():
    followup = "Flat 10% discount on food orders this Navratri festival."

    control = World()
    control.post("swiggy", DIWALI)
    cid = control.post("swiggy", followup)
    baseline = control.routing("swiggy", cid)["HDFC Bank Agent"]["score"]

    w = World()
    w.post("swiggy", DIWALI)
    note = w.inbox("hdfc")["items"][0]["notification_id"]
    r = w.client.post(f"/notifications/{note}/feedback", headers=w.h("hdfc"), json={"action": "irrelevant"})
    assert r.json()["result"] == "recorded"
    pid = w.post("swiggy", followup)
    learned = w.routing("swiggy", pid)["HDFC Bank Agent"]["score"]
    assert learned < baseline - 0.05

    # outcomes are final (except ignored -> engaged), and idempotent per action
    again = w.client.post(f"/notifications/{note}/feedback", headers=w.h("hdfc"), json={"action": "engaged"})
    assert again.status_code == 409
    assert w.client.post(f"/notifications/{note}/feedback", headers=w.h("phonepe"), json={"action": "ignored"}).status_code == 404
    assert w.client.get("/metrics").json()["marked_irrelevant"] == 1


def test_positive_feedback_raises_score():
    followup = "Flat 10% discount on food orders this Navratri festival."
    control = World()
    control.post("swiggy", DIWALI)
    baseline = control.routing("swiggy", control.post("swiggy", followup))["PhonePe Agent"]["score"]

    w = World()
    w.post("swiggy", DIWALI)
    note = w.inbox("phonepe")["items"][0]["notification_id"]
    w.client.post(f"/notifications/{note}/feedback", headers=w.h("phonepe"), json={"action": "engaged"})
    boosted = w.routing("swiggy", w.post("swiggy", followup))["PhonePe Agent"]["score"]
    assert boosted > baseline
