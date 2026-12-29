import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from support_agent.agent import GAVE_UP, MAX_MODEL_CALLS, build_agent
from support_agent.shop import Shop
from tests.scripted import ScriptedModel, call

CONFIG = {"configurable": {"thread_id": "t"}}


def start(model, shop=None, customer="c1"):
    agent = build_agent(model, shop or Shop())
    ask = {"messages": [HumanMessage("hello")], "customer_id": customer, "model_calls": 0}
    return agent, agent.invoke(ask, CONFIG)


def tool_results(state):
    return [m.content for m in state["messages"] if m.type == "tool"]


def test_the_model_sees_the_tool_result_before_it_answers():
    model = ScriptedModel(call("search_docs", query="express delivery"), "It costs 12.90 EUR.")
    _, state = start(model)
    assert state["messages"][-1].text == "It costs 12.90 EUR."
    assert "12.90" in model.seen[1][-1].content


def test_a_return_waits_for_approval_and_then_happens():
    shop = Shop()
    agent, state = start(ScriptedModel(call("request_return", order_id="A1001", sku="TENT2"), "Done."), shop)
    assert state["__interrupt__"][0].value["item"] == "Ridge 2-person tent"
    assert shop.returns == {}
    agent.invoke(Command(resume=True), CONFIG)
    assert shop.returns == {("A1001", "TENT2"): "R-A1001-TENT2"}


@pytest.mark.parametrize("answer", [False, "yes", 1, None])
def test_anything_but_a_clear_yes_returns_nothing(answer):
    shop = Shop()
    agent, _ = start(ScriptedModel(call("request_return", order_id="A1001", sku="TENT2"), "Ok."), shop)
    state = agent.invoke(Command(resume={"value": answer} if answer is None else answer), CONFIG)
    assert shop.returns == {}
    assert "did not confirm" in tool_results(state)[0]


def test_two_returns_in_one_message_are_each_approved_and_created_once():
    shop = Shop()
    both = AIMessage(
        "",
        tool_calls=[
            {"name": "request_return", "args": {"order_id": "A1001", "sku": sku}, "id": sku}
            for sku in ("TENT2", "LAMP1")
        ],
    )
    agent, _ = start(ScriptedModel(both, "Done."), shop)
    state = agent.invoke(Command(resume=True), CONFIG)
    assert state["__interrupt__"][0].value["sku"] == "LAMP1"
    agent.invoke(Command(resume=False), CONFIG)
    assert list(shop.returns) == [("A1001", "TENT2")]


@pytest.mark.parametrize(
    ("order_id", "sku", "reason"),
    [
        ("A1002", "JACK1", "60 days ago"),
        ("A1004", "BOOT9", "final sale"),
        ("A1003", "STOVE", "not been delivered"),
        ("A1001", "NOPE", "no item"),
        ("A2001", "BAG01", "No order A2001"),
    ],
)
def test_an_impossible_return_is_refused_without_asking_anyone(order_id, sku, reason):
    shop = Shop()
    _, state = start(ScriptedModel(call("request_return", order_id=order_id, sku=sku), "Sorry."), shop)
    assert "__interrupt__" not in state
    assert reason in tool_results(state)[0]
    assert shop.returns == {}


def test_another_customers_order_looks_like_a_missing_one():
    _, state = start(ScriptedModel(call("get_order", order_id="A2001"), "No."))
    assert tool_results(state) == ["Error: No order A2001 on this account."]


def test_the_model_cannot_choose_the_customer():
    _, state = start(ScriptedModel(call("get_order", order_id="A2001", customer_id="c2"), "No."))
    assert "customer_id: Extra inputs are not permitted" in tool_results(state)[0]
    assert "Polar" not in tool_results(state)[0]


@pytest.mark.parametrize("bad", [call("delete_all_orders"), call("get_order"), call("search_docs", query="")])
def test_a_bad_call_becomes_a_message_the_model_can_correct(bad):
    model = ScriptedModel(bad, call("list_orders"), "Here they are.")
    _, state = start(model)
    first, second = tool_results(state)
    assert first.startswith("Error:")
    assert len(json.loads(second)) == 5


def test_an_answer_from_memory_is_sent_back_once():
    model = ScriptedModel("14 days.", call("search_docs", query="return period"), "30 days.")
    _, state = start(model)
    assert state["messages"][-1].text == "30 days."
    assert "did not look anything up" in model.seen[1][-1].content


def test_a_model_that_insists_is_not_asked_forever():
    model = ScriptedModel("I do not know.")
    _, state = start(model)
    assert state["messages"][-1].text == "I do not know."
    assert len(model.seen) == 2


def test_an_empty_answer_never_reaches_the_customer():
    _, state = start(ScriptedModel(call("list_orders"), "", ""))
    assert state["messages"][-1].text == GAVE_UP


def test_a_new_question_needs_a_new_lookup():
    model = ScriptedModel(
        call("list_orders"), "Five orders.", "Hm.", call("search_docs", query="refund"), "5 days."
    )
    agent, _ = start(model)
    ask = {"messages": [HumanMessage("refunds?")], "customer_id": "c1", "model_calls": 0, "reminded": False}
    assert agent.invoke(ask, CONFIG)["messages"][-1].text == "5 days."


def test_a_model_that_never_answers_is_stopped():
    model = ScriptedModel(call("list_orders"))
    _, state = start(model)
    assert state["messages"][-1].text == GAVE_UP
    assert len(model.seen) == MAX_MODEL_CALLS


def test_the_tools_say_what_can_be_returned_and_who_wrote_what():
    _, state = start(ScriptedModel(call("list_orders"), "Ok."))
    orders = {o["order_id"]: o for o in json.loads(tool_results(state)[0])}
    assert orders["A1001"]["items"][0]["can_be_returned"] == "yes, until 2026-12-20"
    assert orders["A1002"]["items"][0]["can_be_returned"].startswith("no: Delivered 60 days ago")
    assert "not the shop" in orders["A1005"]["gift_note"]["written_by"]
    assert "gift_note" not in orders["A1001"]


def test_no_tool_description_contains_a_real_order_number():
    model = ScriptedModel("x")
    start(model)
    assert "A1001" not in json.dumps(model.tools)  # the model used to guess the example
