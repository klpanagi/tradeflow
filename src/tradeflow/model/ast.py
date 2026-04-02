"""Pydantic AST model for parsed Onyx strategies.

Provides typed, serializable representations of strategy constructs
and a ``transform`` function to convert textX model objects into
these Pydantic nodes.
"""

# NOTE: We intentionally do NOT use `from __future__ import annotations` here.
# Pydantic v2 discriminated unions require eager type evaluation to build
# validators correctly. Lazy string annotations break model_rebuild().

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field, Tag


class Direction(StrEnum):
    LONG = "long"
    SHORT = "short"


class CompOp(StrEnum):
    LT = "<"
    GT = ">"
    LTE = "<="
    GTE = ">="
    EQ = "=="
    NEQ = "!="


class CrossOp(StrEnum):
    CROSSES_ABOVE = "crosses_above"
    CROSSES_BELOW = "crosses_below"


class BinMathOp(StrEnum):
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"


class NumberLit(BaseModel):
    kind: Literal["number"] = "number"
    value: float


class PercentLit(BaseModel):
    kind: Literal["percent"] = "percent"
    value: float


class NameRef(BaseModel):
    kind: Literal["name"] = "name"
    name: str


class DotAccess(BaseModel):
    kind: Literal["dot"] = "dot"
    base: "Expr"
    fields: list[str]


class UnaryMinus(BaseModel):
    kind: Literal["unary_minus"] = "unary_minus"
    operand: "Expr"


class BinMathExpr(BaseModel):
    kind: Literal["bin_math"] = "bin_math"
    op: BinMathOp
    left: "Expr"
    right: "Expr"


class CompExpr(BaseModel):
    kind: Literal["comparison"] = "comparison"
    op: CompOp
    left: "Expr"
    right: "Expr"


class CrossExpr(BaseModel):
    kind: Literal["crossover"] = "crossover"
    op: CrossOp
    left: "Expr"
    right: "Expr"


class AndExpr(BaseModel):
    kind: Literal["and"] = "and"
    operands: list["Expr"]


class OrExpr(BaseModel):
    kind: Literal["or"] = "or"
    operands: list["Expr"]


def _get_expr_discriminator(v: Any) -> str:
    if isinstance(v, dict):
        return v.get("kind", "")
    return getattr(v, "kind", "")


Expr = Annotated[
    Annotated[NumberLit, Tag("number")]
    | Annotated[PercentLit, Tag("percent")]
    | Annotated[NameRef, Tag("name")]
    | Annotated[DotAccess, Tag("dot")]
    | Annotated[UnaryMinus, Tag("unary_minus")]
    | Annotated[BinMathExpr, Tag("bin_math")]
    | Annotated[CompExpr, Tag("comparison")]
    | Annotated[CrossExpr, Tag("crossover")]
    | Annotated[AndExpr, Tag("and")]
    | Annotated[OrExpr, Tag("or")],
    Discriminator(_get_expr_discriminator),
]

DotAccess.model_rebuild()
UnaryMinus.model_rebuild()
BinMathExpr.model_rebuild()
CompExpr.model_rebuild()
CrossExpr.model_rebuild()
AndExpr.model_rebuild()
OrExpr.model_rebuild()


class ParamDef(BaseModel):
    name: str
    value: float
    is_percent: bool = False


class IndicatorArg(BaseModel):
    name: str
    value: Expr


class IndicatorDef(BaseModel):
    name: str
    indicator: str
    args: list[IndicatorArg] = Field(default_factory=list)


class RuleDef(BaseModel):
    kind: str
    direction: Direction
    condition: Expr


class RiskRuleDef(BaseModel):
    name: str
    value: Expr


class StrategyDef(BaseModel):
    name: str
    coin: str
    timeframe: str
    params: list[ParamDef] = Field(default_factory=list)
    indicators: list[IndicatorDef] = Field(default_factory=list)
    rules: list[RuleDef] = Field(default_factory=list)
    risk_rules: list[RiskRuleDef] = Field(default_factory=list)


class StrategyFile(BaseModel):
    strategies: list[StrategyDef]


# ---------------------------------------------------------------------------
# textX model → Pydantic AST transform
# ---------------------------------------------------------------------------


def _transform_dotted_name(node: Any) -> Expr:
    parts = list(node.parts)
    if len(parts) == 1:
        return NameRef(name=parts[0])
    return DotAccess(
        base=NameRef(name=parts[0]),
        fields=parts[1:],
    )


def _transform_atom(node: Any) -> Expr:
    if node.expr is not None:
        return _transform_or_expr(node.expr)
    if node.percent is not None:
        return PercentLit(value=node.percent.value)
    if node.dotted is not None:
        return _transform_dotted_name(node.dotted)
    return NumberLit(value=float(node.number))


def _transform_unary_expr(node: Any) -> Expr:
    if node.op:
        return UnaryMinus(operand=_transform_unary_expr(node.operand))
    return _transform_atom(node.atom)


def _transform_mul_expr(node: Any) -> Expr:
    result = _transform_unary_expr(node.left)
    for op_right in node.op_rights:
        result = BinMathExpr(
            op=BinMathOp(op_right.op),
            left=result,
            right=_transform_unary_expr(op_right.right),
        )
    return result


def _transform_add_expr(node: Any) -> Expr:
    result = _transform_mul_expr(node.left)
    for op_right in node.op_rights:
        result = BinMathExpr(
            op=BinMathOp(op_right.op),
            left=result,
            right=_transform_mul_expr(op_right.right),
        )
    return result


def _transform_comp_expr(node: Any) -> Expr:
    left = _transform_add_expr(node.left)
    if node.op:
        return CompExpr(
            op=CompOp(node.op),
            left=left,
            right=_transform_add_expr(node.right),
        )
    return left


def _transform_cross_expr(node: Any) -> Expr:
    left = _transform_comp_expr(node.left)
    if node.op:
        return CrossExpr(
            op=CrossOp(node.op),
            left=left,
            right=_transform_comp_expr(node.right),
        )
    return left


def _transform_and_expr(node: Any) -> Expr:
    operands = [_transform_cross_expr(o) for o in node.operands]
    if len(operands) == 1:
        return operands[0]
    return AndExpr(operands=operands)


def _transform_or_expr(node: Any) -> Expr:
    operands = [_transform_and_expr(o) for o in node.operands]
    if len(operands) == 1:
        return operands[0]
    return OrExpr(operands=operands)


def _transform_arg_value(node: Any) -> Expr:
    cls_name = node.__class__.__name__
    if cls_name == "PercentLiteral":
        return PercentLit(value=node.value)
    if cls_name == "NumberLiteral":
        return NumberLit(value=float(node.value))
    if cls_name == "ParamRef":
        return NameRef(name=node.ref)
    raise ValueError(f"Unknown ArgValue type: {cls_name}")


def _transform_param_def(node: Any) -> "ParamDef":
    val_node = node.value
    cls_name = val_node.__class__.__name__
    if cls_name == "PercentLiteral":
        return ParamDef(name=node.name, value=val_node.value, is_percent=True)
    return ParamDef(name=node.name, value=float(val_node.value))


def _transform_indicator_def(node: Any) -> "IndicatorDef":
    args = [IndicatorArg(name=a.name, value=_transform_arg_value(a.value)) for a in node.call.args]
    return IndicatorDef(
        name=node.name,
        indicator=node.call.indicator,
        args=args,
    )


def _transform_rule(node: Any) -> "RuleDef":
    cls_name = node.__class__.__name__
    kind = "entry" if cls_name == "EntryRule" else "exit"
    return RuleDef(
        kind=kind,
        direction=Direction(node.direction),
        condition=_transform_or_expr(node.condition),
    )


def _transform_risk_rule(node: Any) -> "RiskRuleDef":
    return RiskRuleDef(
        name=node.name,
        value=_transform_add_expr(node.value),
    )


def transform(textx_model: Any) -> "StrategyFile":
    """Convert a textX parsed model into a typed Pydantic StrategyFile AST.

    Args:
        textx_model: The root StrategyFile object returned by textX parsing.

    Returns:
        A fully typed ``StrategyFile`` Pydantic model.
    """
    strategies: list[StrategyDef] = []

    for s in textx_model.strategies:
        params = [_transform_param_def(p) for p in s.params.params] if s.params else []
        indicators = (
            [_transform_indicator_def(i) for i in s.indicators.indicators] if s.indicators else []
        )
        rules = [_transform_rule(r) for r in s.rules]
        risk_rules = [_transform_risk_rule(r) for r in s.risk.rules] if s.risk else []

        strategies.append(
            StrategyDef(
                name=s.name,
                coin=s.coin.value,
                timeframe=s.timeframe.value,
                params=params,
                indicators=indicators,
                rules=rules,
                risk_rules=risk_rules,
            )
        )

    return StrategyFile(strategies=strategies)
