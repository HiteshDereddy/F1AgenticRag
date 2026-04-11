import os
import socket
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from urllib.parse import urlsplit, urlunsplit

import ollama

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b-instruct")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "140"))
OLLAMA_NUM_PREDICT_COMPLEX = int(os.getenv("OLLAMA_NUM_PREDICT_COMPLEX", "260"))


def _prefer_ipv4_host(url: str) -> str:
    parts = urlsplit(url)
    hostname = parts.hostname
    if not hostname:
        return url
    try:
        infos = socket.getaddrinfo(hostname, parts.port or 80, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM)
    except OSError:
        return url
    ipv4 = next((info[4][0] for info in infos if info[0] == socket.AF_INET), None)
    if not ipv4:
        return url
    if ":" in ipv4 and not ipv4.startswith("["):
        netloc_host = f"[{ipv4}]"
    else:
        netloc_host = ipv4
    if parts.port:
        netloc_host = f"{netloc_host}:{parts.port}"
    return urlunsplit((parts.scheme, netloc_host, parts.path, parts.query, parts.fragment))


RESOLVED_OLLAMA_HOST = _prefer_ipv4_host(OLLAMA_HOST)
_client = ollama.Client(host=RESOLVED_OLLAMA_HOST)
_executor = ThreadPoolExecutor(max_workers=4)


def embed_text(text: str) -> list[float]:
    res = _client.embeddings(model=EMBED_MODEL, prompt=text)
    return res["embedding"]


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    res = _client.embed(model=EMBED_MODEL, input=texts)
    embeddings = res.get("embeddings") or []
    return [list(item) for item in embeddings]


def generate(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    num_predict: int | None = None,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    res = _client.chat(
        model=CHAT_MODEL,
        messages=messages,
        stream=False,
        options={"temperature": temperature, "num_predict": num_predict or OLLAMA_NUM_PREDICT},
    )
    message = res.get("message") or {}
    content = (message.get("content") or "").strip()
    return content


def generate_stream(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    num_predict: int | None = None,
):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    stream = _client.chat(
        model=CHAT_MODEL,
        messages=messages,
        stream=True,
        options={"temperature": temperature, "num_predict": num_predict or OLLAMA_NUM_PREDICT},
    )
    for chunk in stream:
        message = chunk.get("message") or {}
        content = message.get("content") or ""
        if content:
            yield content


def generate_with_timeout(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    num_predict: int | None = None,
    timeout_sec: float = 3.0,
) -> str | None:
    future = _executor.submit(generate, prompt, system, temperature, num_predict)
    try:
        return future.result(timeout=timeout_sec)
    except FutureTimeout:
        return None
