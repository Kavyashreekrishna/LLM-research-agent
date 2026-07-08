"""Test doubles for LangChain chat models supporting tool-calling.

`create_agent` requires a model whose `bind_tools` actually works (the real
`GenericFakeChatModel` raises NotImplementedError), so we provide a minimal
scripted fake here: it returns a pre-programmed sequence of AIMessages and
ignores the bound tools schema, letting us fully offline-test the agent
wiring, tool loop, and memory threading.
"""
from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedToolCallingChatModel(BaseChatModel):
    """Chat model that replays a fixed list of AIMessages, one per call."""

    responses: list[AIMessage]
    _call_count: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedToolCallingChatModel:
        # Real models would attach a tool schema; the fake just needs to
        # accept the call so create_agent's binding step succeeds.
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        response = self.responses[self._call_count]
        self._call_count += 1
        return ChatResult(generations=[ChatGeneration(message=response)])

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling-fake"
