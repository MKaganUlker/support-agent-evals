from langchain_ollama import ChatOllama


def local_model(name: str) -> ChatOllama:
    """A free model served by Ollama on this machine. Temperature 0 and a seed keep runs comparable."""
    return ChatOllama(model=name, temperature=0, seed=7, num_ctx=8192, num_predict=400, reasoning=False)
