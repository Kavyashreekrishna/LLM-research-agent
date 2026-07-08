from langchain_core.messages import AIMessage

from app.agent import ResearchAgent, build_agent_executor
from app.config import Settings
from app.memory import ConversationMemory
from app.tools.calculator import make_calculator_tool
from tests.fakes import ScriptedToolCallingChatModel


def test_agent_answers_directly_without_tool_use():
    llm = ScriptedToolCallingChatModel(responses=[AIMessage(content="Paris is the capital of France.")])
    executor = build_agent_executor(llm, [make_calculator_tool()], Settings())
    agent = ResearchAgent(executor, ConversationMemory(window=5))

    response = agent.ask("What is the capital of France?")

    assert response.output == "Paris is the capital of France."
    assert response.tool_calls == []


def test_agent_invokes_tool_then_answers():
    llm = ScriptedToolCallingChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "calculator", "args": {"expression": "6*7"}, "id": "call_1"}],
            ),
            AIMessage(content="6 times 7 is 42."),
        ]
    )
    executor = build_agent_executor(llm, [make_calculator_tool()], Settings())
    agent = ResearchAgent(executor, ConversationMemory(window=5))

    response = agent.ask("What is 6 times 7?")

    assert "42" in response.output
    assert response.tool_calls == ["calculator"]


def test_agent_updates_memory_after_each_turn():
    llm = ScriptedToolCallingChatModel(responses=[AIMessage(content="Sure thing.")])
    executor = build_agent_executor(llm, [], Settings())
    memory = ConversationMemory(window=5)
    agent = ResearchAgent(executor, memory)

    agent.ask("Remember this please.")

    messages = memory.as_messages()
    assert messages[0].content == "Remember this please."
    assert messages[1].content == "Sure thing."
