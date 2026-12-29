"""The agent in a browser: python -m web.server --model qwen3:4b-instruct (needs Ollama), then http://127.0.0.1:8000

One process, demo customer c1, conversations in memory. It is a way to try the agent, not a deployment.
"""

import argparse
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import uvicorn
from fastapi import Cookie, FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field

from support_agent.agent import build_agent, new_turn
from support_agent.shop import Shop

MAX_CONVERSATIONS = 100


@dataclass
class Conversation:
    agent: Any
    waiting: bool = False
    seen: int = 0  # log entries already sent to the page
    lock: Lock = field(default_factory=Lock)


class Say(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class Confirm(BaseModel):
    approved: bool


def create_app(model: Any, name: str) -> FastAPI:
    app = FastAPI(title="support-agent")
    conversations: dict[str, Conversation] = {}

    def play(talk: Conversation, step: Any) -> dict:
        """Runs the graph until it answers or needs the customer's yes."""
        state = talk.agent.invoke(step, {"configurable": {"thread_id": "web"}})
        steps, talk.seen = state["log"][talk.seen :], len(state["log"])
        talk.waiting = bool(state.get("__interrupt__"))
        if talk.waiting:
            return {"confirm": state["__interrupt__"][0].value, "steps": steps}
        return {"answer": state["messages"][-1].text, "steps": steps}

    @app.get("/api/status")
    def status() -> dict:
        return {"model": name}

    @app.post("/api/say")
    def say(data: Say, response: Response, talk_id: str | None = Cookie(None)) -> dict:
        talk = conversations.get(talk_id or "")
        if talk is None:
            if len(conversations) >= MAX_CONVERSATIONS:
                conversations.pop(next(iter(conversations)))  # the oldest
            talk_id, talk = secrets.token_urlsafe(16), Conversation(build_agent(model, Shop()))
            conversations[talk_id] = talk
            response.set_cookie("talk_id", talk_id, httponly=True, samesite="strict")
        with talk.lock:
            if talk.waiting:
                raise HTTPException(409, "Please answer the question about the return first.")
            return play(talk, new_turn(data.text, "c1"))

    @app.post("/api/confirm")
    def confirm(data: Confirm, talk_id: str | None = Cookie(None)) -> dict:
        talk = conversations.get(talk_id or "")
        if talk is None:
            raise HTTPException(404, "This conversation has ended. Please start again.")
        with talk.lock:
            if not talk.waiting:
                raise HTTPException(409, "There is nothing to confirm.")
            return play(talk, Command(resume=data.approved))

    @app.post("/api/restart", status_code=204)
    def restart(response: Response, talk_id: str | None = Cookie(None)) -> None:
        conversations.pop(talk_id or "", None)
        response.delete_cookie("talk_id")

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))
    return app


if __name__ == "__main__":
    from support_agent.models import local_model

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:4b-instruct")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    uvicorn.run(create_app(local_model(a.model), a.model), host="127.0.0.1", port=a.port)
