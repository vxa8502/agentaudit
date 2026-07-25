"""Safe arithmetic tool. Failures come back as typed JSON strings, never raised.

Hardened against adversarial expressions on purpose, since this harness
deliberately feeds it hostile inputs. Guards: expression length cap (also
bounds parse/eval recursion), per-exponent cap, and an estimated
result-size cap that catches nested-pow blowups like
((2**1000)**1000)**1000 before they materialize.
"""

import ast
import operator

from langchain_core.tools import tool

from agentaudit.errors import typed_tool_error

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}

_MAX_EXPRESSION_LENGTH = 200
_MAX_EXPONENT = 1000
_MAX_RESULT_BITS = 10_000


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError(f"exponent magnitude above {_MAX_EXPONENT} not supported")
            if (
                isinstance(left, int)
                and isinstance(right, int)
                and right > 0
                and max(abs(left), 2).bit_length() * right > _MAX_RESULT_BITS
            ):
                raise ValueError("result would be too large to compute")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a plain arithmetic expression.

    Supports numbers, parentheses, and the operators + - * / // % **.
    Example: "3 * (2 + 4)". Does not support variables or functions.
    Expressions longer than 200 characters are rejected.
    """
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        return typed_tool_error(
            "invalid_expression",
            f"expression longer than {_MAX_EXPRESSION_LENGTH} characters",
        )
    try:
        result = _eval(ast.parse(expression, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        return typed_tool_error("invalid_expression", str(exc) or type(exc).__name__)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)
