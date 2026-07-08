"""Conversation memory: a bounded sliding-window buffer per session."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass
class ConversationMemory:
    """Sliding-window memory. Kept simple and dependency-light for testability."""

    window: int = 10
    _messages: deque[BaseMessage] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self._messages = deque(maxlen=self.window * 2)  # human + ai per turn

    def add_user_message(self, content: str) -> None:
        self._messages.append(HumanMessage(content=content))

    def add_ai_message(self, content: str) -> None:
        self._messages.append(AIMessage(content=content))

    def as_messages(self) -> list[BaseMessage]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)


class SessionMemoryStore:
    """In-memory registry of ConversationMemory instances keyed by session id."""

    def __init__(self, window: int = 10) -> None:
        self._window = window
        self._sessions: dict[str, ConversationMemory] = {}

    def get(self, session_id: str) -> ConversationMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationMemory(window=self._window)
        return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
