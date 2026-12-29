from langchain_core.messages import AIMessage


def call(name: str, **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-{len(args)}"}])


class ScriptedModel:
    """Stands in for the LLM: says the given messages in order and remembers what it was shown."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        # A fresh message each time, as from a real model: LangGraph replaces messages that share an id.
        return (
            AIMessage(reply.content, tool_calls=reply.tool_calls)
            if isinstance(reply, AIMessage)
            else AIMessage(reply)
        )
