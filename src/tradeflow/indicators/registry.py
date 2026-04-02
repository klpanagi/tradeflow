"""Indicator registry: catalog of built-in indicators with parameter schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParamSpec:
    """Specification for an indicator parameter."""

    name: str
    type: type
    default: Any
    min_value: float | None = None
    max_value: float | None = None
    description: str = ""


@dataclass(frozen=True)
class PropertySpec:
    """Specification for an indicator output property (e.g., bb.upper)."""

    name: str
    description: str = ""


@dataclass(frozen=True)
class IndicatorSpec:
    """Full specification for a built-in indicator."""

    name: str
    description: str
    params: list[ParamSpec] = field(default_factory=list)
    properties: list[PropertySpec] = field(default_factory=list)
    has_direction: bool = True

    @property
    def param_names(self) -> set[str]:
        return {p.name for p in self.params}

    @property
    def property_names(self) -> set[str]:
        return {p.name for p in self.properties}

    def get_param(self, name: str) -> ParamSpec | None:
        for p in self.params:
            if p.name == name:
                return p
        return None

    def validate_params(self, provided: dict[str, Any]) -> list[str]:
        """Validate provided params against the spec. Returns list of error messages."""
        errors: list[str] = []

        for key in provided:
            if key not in self.param_names:
                errors.append(
                    f"Unknown parameter '{key}' for {self.name}. Valid: {sorted(self.param_names)}"
                )

        for spec in self.params:
            if spec.name not in provided:
                continue
            val = provided[spec.name]
            if not isinstance(val, (int, float)):
                continue
            if spec.min_value is not None and val < spec.min_value:
                errors.append(
                    f"Parameter '{spec.name}' for {self.name} must be >= {spec.min_value}, "
                    f"got {val}"
                )
            if spec.max_value is not None and val > spec.max_value:
                errors.append(
                    f"Parameter '{spec.name}' for {self.name} must be <= {spec.max_value}, "
                    f"got {val}"
                )

        return errors


class IndicatorRegistry:
    """Registry of all known indicator types."""

    def __init__(self) -> None:
        self._indicators: dict[str, IndicatorSpec] = {}

    def register(self, spec: IndicatorSpec) -> None:
        self._indicators[spec.name] = spec

    def get(self, name: str) -> IndicatorSpec | None:
        return self._indicators.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._indicators.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._indicators


_DEFAULT_REGISTRY: IndicatorRegistry | None = None


def get_default_registry() -> IndicatorRegistry:
    """Get the singleton default indicator registry with all builtins registered."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        from tradeflow.indicators.builtins import create_builtin_registry

        _DEFAULT_REGISTRY = create_builtin_registry()
    return _DEFAULT_REGISTRY
