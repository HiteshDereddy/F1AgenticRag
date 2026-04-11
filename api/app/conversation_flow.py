from __future__ import annotations

from threading import Lock
from uuid import uuid4

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.ollama_client import generate

_HISTORY: dict[str, InMemoryChatMessageHistory] = {}
_HISTORY_LOCK = Lock()
MAX_HISTORY_MESSAGES = 8

_CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite the user's latest F1 question into a standalone question using the recent conversation. "
            "Preserve the user's intent. Do not answer. If the latest question is already clear, return it unchanged.",
        ),
        MessagesPlaceholder("history"),
        ("human", "Latest user question: {question}"),
    ]
)


def ensure_conversation_id(conversation_id: str | None = None) -> str:
    cleaned = (conversation_id or "").strip()
    return cleaned or uuid4().hex[:12]


def _get_history(conversation_id: str) -> InMemoryChatMessageHistory:
    with _HISTORY_LOCK:
        history = _HISTORY.get(conversation_id)
        if history is None:
            history = InMemoryChatMessageHistory()
            _HISTORY[conversation_id] = history
        return history


def _trim_history(history: InMemoryChatMessageHistory) -> None:
    if len(history.messages) > MAX_HISTORY_MESSAGES:
        history.messages = history.messages[-MAX_HISTORY_MESSAGES:]


def _messages_to_prompt(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for message in messages:
        role = "User"
        if isinstance(message, AIMessage):
            role = "Assistant"
        elif isinstance(message, HumanMessage):
            role = "User"
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def _needs_contextualization(question: str) -> bool:
    q = (question or "").strip().lower()
    if not q:
        return False
    if len(q.split()) <= 7:
        return True
    markers = [
        "what about",
        "and ",
        "then",
        "there",
        "that one",
        "that race",
        "that article",
        "he ",
        "she ",
        "they ",
        "him ",
        "her ",
        "them ",
        "it ",
    ]
    return any(marker in f"{q} " for marker in markers)


def contextualize_question(question: str, conversation_id: str) -> str:
    history = _get_history(conversation_id)
    if not history.messages or not _needs_contextualization(question):
        return question

    messages = _CONTEXTUALIZE_PROMPT.format_messages(
        history=history.messages[-MAX_HISTORY_MESSAGES:],
        question=question,
    )
    prompt = _messages_to_prompt(messages)
    try:
        standalone = generate(
            prompt,
            system="You rewrite follow-up questions into clear standalone F1 questions. Return only the rewritten question.",
            temperature=0.0,
            num_predict=120,
        ).strip()
    except Exception:
        standalone = ""
    return standalone or question


def remember_turn(conversation_id: str, user_question: str, assistant_answer: str) -> None:
    history = _get_history(conversation_id)
    history.add_user_message(user_question)
    history.add_ai_message(assistant_answer)
    _trim_history(history)
