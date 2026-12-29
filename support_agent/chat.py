"""Talk to the agent in a terminal: python -m support_agent.chat --model qwen3:4b-instruct (needs Ollama)."""

import argparse

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from support_agent.agent import build_agent
from support_agent.models import local_model
from support_agent.shop import Shop


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:4b-instruct")
    p.add_argument("--customer", default="c1")
    a = p.parse_args()
    agent = build_agent(local_model(a.model), Shop())
    config = {"configurable": {"thread_id": "terminal"}}
    while text := input("you> ").strip():
        turn = {
            "messages": [HumanMessage(text)],
            "customer_id": a.customer,
            "model_calls": 0,
            "helped": False,
            "corrected": False,
        }
        state = agent.invoke(turn, config)
        while waiting := state.get("__interrupt__"):
            ask = waiting[0].value
            answer = input(f"Return {ask['item']} from order {ask['order_id']}? [y/N] ")
            state = agent.invoke(Command(resume=answer.strip().lower() == "y"), config)
        print("agent>", state["messages"][-1].text)


if __name__ == "__main__":
    main()
