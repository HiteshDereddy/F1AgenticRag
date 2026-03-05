import os
import ollama

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b-instruct-q6_K")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

_client = ollama.Client(host=OLLAMA_HOST)


def embed_text(text: str) -> list[float]:
    res = _client.embeddings(model=EMBED_MODEL, prompt=text)
    return res["embedding"]


def generate(prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
    res = _client.generate(
        model=CHAT_MODEL,
        prompt=prompt,
        system=system,
        stream=False,
        options={"temperature": temperature},
    )
    return (res.get("response") or "").strip()
