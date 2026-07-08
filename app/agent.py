"""Research assistant agent: wires together the LLM, tools, and memory.

Built on LangChain 1.x's `create_agent`, which compiles a LangGraph
tool-calling loop under the hood. We keep our own lightweight
`ConversationMemory` rather than a checkpointer so the agent stays easy to
unit test and easy to plug into either a CLI or a stateless HTTP API.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from app.config import Settings
from app.memory import ConversationMemory

SYSTEM_PROMPT = """You are a careful research assistant. You have access to tools \
that let you search an ingested PDF knowledge base, run arithmetic, and \
(optionally) search the web. Always prefer the PDF knowledge base for \
questions about the user's uploaded documents. Cite sources (document name \
and page) when you use retrieved passages. If you don't know something and \
no tool can help, say so plainly instead of guessing."""


@dataclass
class AgentResponse:
    output: str
    tool_calls: list[str]


def build_llm(settings: Settings) -> BaseChatModel:
    """Construct the Claude chat model used by the agent."""
    return ChatAnthropic(
        model=settings.claude_model,
        api_key=settings.anthropic_api_key,
        temperature=0,
    )


def build_agent_executor(llm: BaseChatModel, tools: list[BaseTool], settings: Settings):
    """Compile the tool-calling agent graph. Pure function for easy testing."""
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )


class ResearchAgent:
    """Thin facade over the compiled agent graph that threads memory through."""

    def __init__(self, executor, memory: ConversationMemory):
        self._executor = executor
        self._memory = memory

    def ask(self, question: str) -> AgentResponse:
        messages = [*self._memory.as_messages(), ("human", question)]
        result = self._executor.invoke({"messages": messages})
        result_messages = result["messages"]
        final_message = result_messages[-1]
        output = final_message.content if isinstance(final_message, AIMessage) else str(final_message.content)

        tool_calls = [
            call["name"]
            for msg in result_messages
            if isinstance(msg, AIMessage)
            for call in (msg.tool_calls or [])
        ]

        self._memory.add_user_message(question)
        self._memory.add_ai_message(output)
        return AgentResponse(output=output, tool_calls=tool_calls)
