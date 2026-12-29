import json

from fastapi.testclient import TestClient

from tests.scripted import ScriptedModel, call
from web.replay import build
from web.server import create_app

TENT = call("request_return", order_id="A1001", sku="TENT2")


def client(*replies):
    return TestClient(create_app(ScriptedModel(*replies), "scripted"))


def test_a_return_is_asked_about_and_then_answered():
    page = client(TENT, "Your return is on its way.")
    asked = page.post("/api/say", json={"text": "Return my tent"}).json()
    assert asked["confirm"]["item"] == "Ridge 2-person tent" and "answer" not in asked
    done = page.post("/api/confirm", json={"approved": True}).json()
    assert done["answer"] == "Your return is on its way."
    assert done["steps"][0]["found"].startswith("Return R-A1001-TENT2 created")


def test_a_message_cannot_slip_past_an_open_question():
    page = client(TENT, "Done.")
    page.post("/api/say", json={"text": "Return my tent"})
    assert page.post("/api/say", json={"text": "Something else"}).status_code == 409


def test_confirming_twice_or_out_of_nowhere_is_refused():
    page = client(TENT, "Done.")
    assert page.post("/api/confirm", json={"approved": True}).status_code == 404
    page.post("/api/say", json={"text": "Return my tent"})
    page.post("/api/confirm", json={"approved": True})
    assert page.post("/api/confirm", json={"approved": True}).status_code == 409


def test_visitors_have_separate_conversations():
    app = create_app(ScriptedModel(TENT, "Done."), "scripted")
    first, second = TestClient(app), TestClient(app)
    first.post("/api/say", json={"text": "Return my tent"})
    assert second.post("/api/confirm", json={"approved": True}).status_code == 404


def test_the_replay_keeps_failed_conversations(tmp_path):
    rows = [
        {"id": i, "kind": "help", "passed": i == "a", "failures": [], "turns": [], "ask": ""}
        for i in ("a", "b")
    ]
    (tmp_path / "qwen3-4b-instruct-cases.json").write_text(json.dumps(rows), encoding="utf-8")
    assert [c["passed"] for c in build(tmp_path, "qwen3:4b-instruct")["conversations"]] == [True, False]
