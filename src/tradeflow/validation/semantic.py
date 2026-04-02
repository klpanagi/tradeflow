"""Semantic validation for parsed Onyx strategy ASTs.

Validates a Pydantic ``StrategyFile`` / ``StrategyDef`` for semantic
correctness: name resolution, indicator types, parameter ranges,
cross-expression operand constraints, and structural completeness.

All validation errors are collected (not fail-fast) and returned as a list.
An empty list means the strategy is semantically valid.
"""

from __future__ import annotations

from tradeflow.errors import (
    InvalidParameterError,
    UndefinedReferenceError,
    ValidationError,
)
from tradeflow.indicators.registry import (
    IndicatorRegistry,
    get_default_registry,
)
from tradeflow.model.ast import (
    AndExpr,
    BinMathExpr,
    CompExpr,
    CrossExpr,
    DotAccess,
    Expr,
    IndicatorArg,
    IndicatorDef,
    NameRef,
    NumberLit,
    OrExpr,
    ParamDef,
    PercentLit,
    RiskRuleDef,
    RuleDef,
    StrategyDef,
    StrategyFile,
    UnaryMinus,
)

# Built-in price fields available in every strategy without explicit definition.
PRICE_FIELDS: frozenset[str] = frozenset({"open", "high", "low", "close", "volume"})


# ---------------------------------------------------------------------------
# Expression tree walkers
# ---------------------------------------------------------------------------


def _is_simple_operand(expr: Expr) -> bool:
    """Return True if *expr* is a simple name or dot-access (no arithmetic)."""
    if isinstance(expr, (NameRef, DotAccess)):
        return True
    return False


def _validate_expr(
    expr: Expr,
    *,
    defined_names: frozenset[str],
    indicator_names: frozenset[str],
    registry: IndicatorRegistry,
    indicator_types: dict[str, str],
    errors: list[ValidationError],
    context: str,
) -> None:
    """Recursively validate an expression tree, appending errors as found."""

    if isinstance(expr, (NumberLit, PercentLit)):
        # Literals are always valid.
        return

    if isinstance(expr, NameRef):
        if expr.name not in defined_names:
            errors.append(
                UndefinedReferenceError(name=expr.name, context=context),
            )
        return

    if isinstance(expr, DotAccess):
        # The base must itself be valid.
        _validate_expr(
            expr.base,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        # Dot-access is only meaningful on indicators.
        if isinstance(expr.base, NameRef):
            base_name = expr.base.name
            if base_name in indicator_names:
                ind_type = indicator_types.get(base_name)
                if ind_type is not None:
                    spec = registry.get(ind_type)
                    if spec is not None:
                        valid_props = spec.property_names
                        for field in expr.fields:
                            if valid_props and field not in valid_props:
                                errors.append(
                                    ValidationError(
                                        f"Indicator '{base_name}' (type {ind_type}) "
                                        f"has no property '{field}'. "
                                        f"Valid: {sorted(valid_props)}",
                                        node=base_name,
                                    ),
                                )
                            elif not valid_props:
                                # Indicator has no sub-properties at all.
                                errors.append(
                                    ValidationError(
                                        f"Indicator '{base_name}' (type {ind_type}) "
                                        f"has no sub-properties; "
                                        f"cannot access '.{field}'",
                                        node=base_name,
                                    ),
                                )
            elif base_name not in defined_names:
                # Already reported as undefined in the NameRef branch above.
                pass
            elif base_name in PRICE_FIELDS:
                # Price fields don't have sub-properties.
                for field in expr.fields:
                    errors.append(
                        ValidationError(
                            f"Price field '{base_name}' has no sub-property '{field}'",
                            node=base_name,
                        ),
                    )
        return

    if isinstance(expr, UnaryMinus):
        _validate_expr(
            expr.operand,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        return

    if isinstance(expr, BinMathExpr):
        _validate_expr(
            expr.left,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        _validate_expr(
            expr.right,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        return

    if isinstance(expr, CompExpr):
        _validate_expr(
            expr.left,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        _validate_expr(
            expr.right,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        return

    if isinstance(expr, CrossExpr):
        # Validate operands exist.
        _validate_expr(
            expr.left,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        _validate_expr(
            expr.right,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )
        # crosses_above / crosses_below operands must be simple.
        if not _is_simple_operand(expr.left):
            errors.append(
                ValidationError(
                    f"Left operand of '{expr.op.value}' must be a simple "
                    f"name or dot-access, not a complex expression",
                    node=context,
                ),
            )
        if not _is_simple_operand(expr.right):
            errors.append(
                ValidationError(
                    f"Right operand of '{expr.op.value}' must be a simple "
                    f"name or dot-access, not a complex expression",
                    node=context,
                ),
            )
        return

    if isinstance(expr, AndExpr):
        for operand in expr.operands:
            _validate_expr(
                operand,
                defined_names=defined_names,
                indicator_names=indicator_names,
                registry=registry,
                indicator_types=indicator_types,
                errors=errors,
                context=context,
            )
        return

    if isinstance(expr, OrExpr):
        for operand in expr.operands:
            _validate_expr(
                operand,
                defined_names=defined_names,
                indicator_names=indicator_names,
                registry=registry,
                indicator_types=indicator_types,
                errors=errors,
                context=context,
            )
        return


# ---------------------------------------------------------------------------
# Indicator validation helpers
# ---------------------------------------------------------------------------


def _validate_indicator_def(
    ind: IndicatorDef,
    *,
    param_names: frozenset[str],
    registry: IndicatorRegistry,
    errors: list[ValidationError],
) -> None:
    """Validate a single indicator definition against the registry."""

    spec = registry.get(ind.indicator)
    if spec is None:
        errors.append(
            ValidationError(
                f"Unknown indicator type '{ind.indicator}'",
                node=ind.name,
            ),
        )
        return

    # Build a dict of literal args for validate_params.
    # Args that reference params (NameRef) cannot be range-checked at
    # definition time — they depend on runtime values.
    literal_args: dict[str, float] = {}
    for arg in ind.args:
        if isinstance(arg.value, NumberLit):
            literal_args[arg.name] = arg.value.value
        elif isinstance(arg.value, PercentLit):
            literal_args[arg.name] = arg.value.value
        elif isinstance(arg.value, NameRef):
            # Verify the referenced param actually exists.
            if arg.value.name not in param_names:
                errors.append(
                    UndefinedReferenceError(
                        name=arg.value.name,
                        context=f"indicator '{ind.name}' argument '{arg.name}'",
                    ),
                )
        # Other expression types in indicator args are unusual but we
        # skip range validation for them.

    # Check unknown param names and value ranges via the spec.
    param_errors = spec.validate_params(literal_args)
    for msg in param_errors:
        errors.append(
            ValidationError(msg, node=ind.name),
        )


# ---------------------------------------------------------------------------
# Strategy-level validation
# ---------------------------------------------------------------------------


def validate_strategy(
    strategy: StrategyDef,
    registry: IndicatorRegistry,
) -> list[ValidationError]:
    """Validate a single ``StrategyDef`` for semantic correctness.

    Checks performed:
    - Duplicate param names
    - Duplicate indicator names
    - Indicator type existence in registry
    - Indicator parameter validation (names and ranges for literals)
    - Name resolution in all expressions (rules + risk rules)
    - Dot-access property validation against indicator specs
    - At least one entry rule
    - crosses_above / crosses_below operand simplicity

    Args:
        strategy: The parsed strategy AST node.
        registry: Indicator registry to validate types and params against.

    Returns:
        A list of ``ValidationError`` instances. Empty means valid.
    """
    errors: list[ValidationError] = []

    # -- Duplicate param names -----------------------------------------------
    param_names_list = [p.name for p in strategy.params]
    seen_params: set[str] = set()
    for name in param_names_list:
        if name in seen_params:
            errors.append(
                ValidationError(f"Duplicate parameter name: '{name}'", node=name),
            )
        seen_params.add(name)
    param_names = frozenset(param_names_list)

    # -- Duplicate indicator names -------------------------------------------
    ind_names_list = [i.name for i in strategy.indicators]
    seen_inds: set[str] = set()
    for name in ind_names_list:
        if name in seen_inds:
            errors.append(
                ValidationError(f"Duplicate indicator name: '{name}'", node=name),
            )
        seen_inds.add(name)
    indicator_names = frozenset(ind_names_list)

    # Map indicator alias → indicator type (e.g. "fast_ema" → "EMA").
    indicator_types: dict[str, str] = {i.name: i.indicator for i in strategy.indicators}

    # -- Indicator definitions -----------------------------------------------
    for ind in strategy.indicators:
        _validate_indicator_def(
            ind,
            param_names=param_names,
            registry=registry,
            errors=errors,
        )

    # -- At least one entry rule ---------------------------------------------
    entry_rules = [r for r in strategy.rules if r.kind == "entry"]
    if not entry_rules:
        errors.append(
            ValidationError(
                "Strategy must have at least one entry rule",
                node=strategy.name,
            ),
        )

    # -- Build the set of all names valid in expressions ---------------------
    # Params + indicator aliases + built-in price fields.
    defined_names = param_names | indicator_names | PRICE_FIELDS

    # -- Validate rule expressions -------------------------------------------
    for rule in strategy.rules:
        context = f"{rule.kind} {rule.direction.value} rule"
        _validate_expr(
            rule.condition,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )

    # -- Validate risk rule expressions --------------------------------------
    for risk_rule in strategy.risk_rules:
        context = f"risk rule '{risk_rule.name}'"
        _validate_expr(
            risk_rule.value,
            defined_names=defined_names,
            indicator_names=indicator_names,
            registry=registry,
            indicator_types=indicator_types,
            errors=errors,
            context=context,
        )

    return errors


def validate_file(
    strategy_file: StrategyFile,
    registry: IndicatorRegistry | None = None,
) -> list[ValidationError]:
    """Validate all strategies in a ``StrategyFile``.

    Convenience wrapper that iterates over every strategy and collects
    all validation errors.

    Args:
        strategy_file: The parsed strategy file AST.
        registry: Indicator registry. Uses the default builtin registry
            when ``None``.

    Returns:
        A list of ``ValidationError`` instances. Empty means all valid.
    """
    if registry is None:
        registry = get_default_registry()

    errors: list[ValidationError] = []
    for strategy in strategy_file.strategies:
        errors.extend(validate_strategy(strategy, registry))
    return errors
