from app.tools.calculator import calculate, make_calculator_tool


def test_calculate_basic_arithmetic():
    assert calculate("2 + 2") == "4"


def test_calculate_operator_precedence():
    assert calculate("(4 + 6) * 2") == "20"


def test_calculate_rejects_unsafe_expression():
    result = calculate("__import__('os').system('echo hi')")
    assert result.startswith("Error evaluating expression")


def test_calculator_tool_is_invocable():
    tool = make_calculator_tool()
    assert tool.name == "calculator"
    assert tool.invoke({"expression": "10 / 4"}) == "2.5"
