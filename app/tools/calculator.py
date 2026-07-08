"""A safe arithmetic calculator tool for the agent."""
from __future__ import annotations

import ast
import operator

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


class CalculatorInput(BaseModel):
    expression: str = Field(description="A pure arithmetic expression, e.g. '(42 * 3.5) / 7'.")


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculate(expression: str) -> str:
    """Evaluate a restricted arithmetic expression safely (no eval())."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
        return str(result)
    except Exception as exc:  # noqa: BLE001 - surfaced back to the agent as tool output
        return f"Error evaluating expression: {exc}"


def make_calculator_tool() -> StructuredTool:
    return StructuredTool.from_function(
        func=calculate,
        name="calculator",
        description="Evaluate arithmetic expressions, e.g. sums, percentages, unit conversions.",
        args_schema=CalculatorInput,
    )
