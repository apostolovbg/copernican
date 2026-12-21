"""Resolve explicit time features without assuming a fixed machine budget."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

import numpy

# The pinned SymPy dependency supplies mpmath; runtime locks pin its version.
from mpmath.ctx_iv import MPIntervalContext
from mpmath.ctx_mp import MPContext

_DECLARED_TIME_FEATURE_VERSION = "declared-time-features-v1"


class _UnsupportedFeature(ValueError):
    """The interval evaluator cannot bound this expression."""


class _UnresolvableFeature(ValueError):
    """A supported feature cannot be represented on the float eta axis."""


class _Jet:
    """A value and its first two interval derivatives with respect to eta."""

    def __init__(self, interval, value, first=0, second=0):
        """Keep the interval context and the value's time derivatives."""

        self.interval = interval
        self.value = interval.mpf(value)
        self.first = interval.mpf(first)
        self.second = interval.mpf(second)

    def _coerce(self, other):
        """Promote a scalar into this jet's interval context."""

        return other if isinstance(other, _Jet) else _Jet(self.interval, other)

    def __add__(self, other):
        """Add values and corresponding derivatives."""

        other = self._coerce(other)
        return _Jet(
            self.interval,
            self.value + other.value,
            self.first + other.first,
            self.second + other.second,
        )

    __radd__ = __add__

    def __neg__(self):
        """Negate the value and both derivatives."""

        return _Jet(self.interval, -self.value, -self.first, -self.second)

    def __sub__(self, other):
        """Subtract the other value and its derivatives."""

        return self + -self._coerce(other)

    def __rsub__(self, other):
        """Subtract this jet from a scalar or another jet."""

        return self._coerce(other) + -self

    def __mul__(self, other):
        """Apply the product rule to both interval derivatives."""

        other = self._coerce(other)
        return _Jet(
            self.interval,
            self.value * other.value,
            self.first * other.value + self.value * other.first,
            self.second * other.value
            + 2 * self.first * other.first
            + self.value * other.second,
        )

    __rmul__ = __mul__

    def _inverse(self):
        """Differentiate the reciprocal over its valid interval."""

        value = self.value
        return _Jet(
            self.interval,
            1 / value,
            -self.first / value**2,
            2 * self.first**2 / value**3 - self.second / value**2,
        )

    def __truediv__(self, other):
        """Divide by the other value using its reciprocal."""

        return self * self._coerce(other)._inverse()

    def __rtruediv__(self, other):
        """Divide another value by this jet."""

        return self._coerce(other) * self._inverse()

    def integer_power(self, exponent):
        """Differentiate an integer power with interval arithmetic."""

        if exponent == 0:
            return _Jet(self.interval, 1)
        if exponent == 1:
            return self
        value = self.value
        return _Jet(
            self.interval,
            value**exponent,
            exponent * value ** (exponent - 1) * self.first,
            exponent * (exponent - 1) * value ** (exponent - 2) * self.first**2
            + exponent * value ** (exponent - 1) * self.second,
        )

    def exp(self):
        """Differentiate the interval exponential."""

        result = self.interval.exp(self.value)
        return _Jet(
            self.interval,
            result,
            result * self.first,
            result * (self.first**2 + self.second),
        )

    def sin(self):
        """Differentiate the interval sine."""

        sine = self.interval.sin(self.value)
        cosine = self.interval.cos(self.value)
        return _Jet(
            self.interval,
            sine,
            cosine * self.first,
            -sine * self.first**2 + cosine * self.second,
        )

    def cos(self):
        """Differentiate the interval cosine."""

        sine = self.interval.sin(self.value)
        cosine = self.interval.cos(self.value)
        return _Jet(
            self.interval,
            cosine,
            -sine * self.first,
            -cosine * self.first**2 - sine * self.second,
        )

    def sqrt(self):
        """Differentiate the square root on its supported domain."""

        root = self.interval.sqrt(self.value)
        return _Jet(
            self.interval,
            root,
            self.first / (2 * root),
            self.second / (2 * root) - self.first**2 / (4 * root**3),
        )


def _integer_literal(node):
    """Read an integer exponent without evaluating arbitrary Python."""

    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _integer_literal(node.operand)
        return None if value is None else -value
    return None


def _interval_magnitude(value, number):
    """Return an arbitrary-exponent upper bound for interval magnitude."""

    return max(
        abs(number.make_mpf(value._mpi_[0])),
        abs(number.make_mpf(value._mpi_[1])),
    )


def _evaluate(node, interval, left, right, parameters):
    """Enclose the supported expression and its two time derivatives."""

    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return _Jet(interval, node.value)
    if isinstance(node, ast.Name):
        if node.id == "eta":
            return _Jet(interval, [left, right], 1)
        if node.id == "pi":
            return _Jet(interval, math.pi)
        if node.id == "e":
            return _Jet(interval, math.e)
        if node.id in parameters:
            return _Jet(interval, parameters[node.id])
        raise _UnsupportedFeature("Time-feature symbol is not constant")
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        value = _evaluate(node.operand, interval, left, right, parameters)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        first = _evaluate(node.left, interval, left, right, parameters)
        if isinstance(node.op, ast.Pow):
            exponent = _integer_literal(node.right)
            if exponent is None:
                raise _UnsupportedFeature("Noninteger time-feature power")
            return first.integer_power(exponent)
        second = _evaluate(node.right, interval, left, right, parameters)
        if isinstance(node.op, ast.Add):
            return first + second
        if isinstance(node.op, ast.Sub):
            return first - second
        if isinstance(node.op, ast.Mult):
            return first * second
        if isinstance(node.op, ast.Div):
            return first / second
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"exp", "sin", "cos", "sqrt"}
        and len(node.args) == 1
        and not node.keywords
    ):
        value = _evaluate(node.args[0], interval, left, right, parameters)
        return getattr(value, node.func.id)()
    raise _UnsupportedFeature("Unsupported time-feature expression")


def _names(node):
    """Return variable names, excluding permitted function names."""

    functions = {
        child.func.id
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
    }
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and child.id not in functions
    }


class _SubstituteAliases(ast.NodeTransformer):
    """Inline proven time-only derived values into their dependants."""

    def __init__(self, aliases):
        """Retain the already resolved, time-only aliases."""

        self.aliases = aliases

    def visit_Name(self, node):
        """Replace a proven alias without evaluating Python code."""

        return self.aliases.get(node.id, node)


@dataclass(frozen=True)
class DeclaredTimeFeatures:
    """Time-only candidates; other graph dependencies remain unverified."""

    expressions: tuple[str, ...]
    unsupported: tuple[str, ...]

    @property
    def depends_on_k(self):
        """Report whether independent Fourier modes need distinct meshes."""

        return any(
            "k" in _names(ast.parse(item, mode="eval"))
            for item in self.expressions
        )


def shadowed_time_parameters(
    contract, parameters, grids, background, rates, states
):
    """Find inputs overwritten by physical or declared background owners."""

    shadowed = (
        set(grids)
        | (set(background) - set(parameters))
        | (set(rates) - set(parameters))
        | set(states)
        | {
            "seed",
            "a_initial",
            "eta_initial",
            "tight_coupling_drag",
            "tight_coupling_ratio",
            "sound_horizon",
            "neutrino_temperature_eV",
            "Omega_nu_massive0",
            "Omega_nu_massive_nr0",
            "Omega_de0",
            "Omega_m0",
            "qrsf_background_normalization",
            "qrsf_density_normalization",
        }
    )
    background_runtime = contract.get("background_runtime")
    shadowed.update(
        str(entry[1])
        for entry in getattr(background_runtime, "derived_plan", ())
    )
    if any(
        "eta" in (contract.get(section) or {})
        for section in ("param_map", "model_parameters")
    ) or any(
        str(entry[1]) == "eta"
        for entry in getattr(background_runtime, "derived_plan", ())
    ):
        shadowed.add("__time_coordinate_shadowed__")
    shadowed.update(
        name
        for name in parameters
        if name.startswith(("momentum_grid_", "massive_neutrino_"))
    )
    return shadowed


def compile_declared_time_features(
    plan,
    parameters,
    *,
    shadowed=(),
    include_equations=True,
    include_sources=True,
    extra_roots=(),
):
    """Collect explicit eta subexpressions with only immutable inputs.

    This is not a bound for features hidden in state or background values.
    Those values may shadow parameters and must never be treated as constants.
    """

    output_names = {
        str(step.output_name)
        for step in (
            *plan.value_steps,
            *plan.derivative_steps,
            *plan.source_steps,
        )
    }
    allowed = (set(parameters) - set(shadowed) - output_names) | {
        "k",
        "pi",
        "e",
    }
    if "__time_coordinate_shadowed__" not in shadowed:
        allowed.add("eta")
    aliases = {}
    expressions = set()
    unsupported = set()

    def visit(compiled, output_name=None):
        """Collect supported subexpressions from one declared operation."""

        if compiled is None:
            return
        tree = ast.parse(str(compiled.expression), mode="eval")
        tree = _SubstituteAliases(aliases).visit(tree)
        pure = _names(tree) <= allowed
        if output_name is not None and pure:
            aliases[str(output_name)] = tree.body
        for node in ast.walk(tree):
            names = _names(node)
            if "eta" not in names:
                continue
            if not isinstance(node, (ast.BinOp, ast.Call)):
                continue
            if not names <= allowed:
                if (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, ast.Div)
                    and "eta" in _names(node.right)
                    and _names(node.right) <= allowed
                ):
                    # The time-only reciprocal can vary rapidly even when
                    # the numerator is a perturbation state.
                    node = ast.BinOp(
                        left=ast.Constant(value=1),
                        op=ast.Div(),
                        right=node.right,
                    )
                elif isinstance(node, ast.Call) or (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, (ast.Pow, ast.Div))
                ):
                    unsupported.add(ast.unparse(node))
                    continue
                else:
                    continue
            # Test syntax with benign inputs; domain errors are checked again
            # on the actual physical interval by the planner below.
            source = ast.unparse(node)
            try:
                _evaluate(
                    node,
                    MPIntervalContext(),
                    1.0,
                    1.0,
                    {
                        name: 1.0
                        for name in allowed
                        if name not in {"eta", "pi", "e"}
                    },
                )
            except _UnsupportedFeature:
                unsupported.add(source)
            except (ArithmeticError, ValueError, OverflowError):
                expressions.add(source)
            else:
                expressions.add(source)

    roots = list(extra_roots)
    if include_equations:
        roots.extend(step.compiled_rhs for step in plan.equation_slot_plans)
    if include_sources:
        roots.extend(step.compiled_expression for step in plan.source_steps)
    values = {str(step.output_name): step for step in plan.value_steps}
    pending = [
        str(name)
        for root in roots
        if root is not None
        for name in getattr(root, "dependencies", ())
    ]
    needed = set()
    while pending:
        name = pending.pop()
        if name in needed or name not in values:
            continue
        needed.add(name)
        pending.extend(str(name) for name in values[name].dependencies)
    for step in plan.value_steps:
        if str(step.output_name) in needed:
            visit(step.compiled_expression, step.output_name)
    for root in roots:
        visit(root)
    return DeclaredTimeFeatures(
        tuple(sorted(expressions)), tuple(sorted(unsupported))
    )


def resolve_declared_time_features(
    features, start, end, parameters, tolerance
):
    """Return local eta boundaries for supported explicit time features.

    The interval second-derivative interpolation bound identifies localized
    carriers even when every pre-existing sample misses them. It bounds the
    selected expressions, not the complete state trajectory or source error.
    """

    start, end, tolerance = float(start), float(end), float(tolerance)
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError("Time-feature interval must be finite and increasing")
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError("Time-feature tolerance must be positive and finite")
    interval = MPIntervalContext()
    interval.dps = 30
    number = MPContext()
    number.dps = 40

    boundaries = {start, end}
    unresolved = set(features.unsupported)
    for expression in features.expressions:
        node = ast.parse(expression, mode="eval").body
        try:
            scale = _interval_magnitude(
                _evaluate(node, interval, start, end, parameters).value, number
            )
            if not number.isfinite(scale):
                raise _UnsupportedFeature("Unbounded time-feature amplitude")
            if scale == 0:
                continue
            stack = [(start, end)]
            found = {start, end}
            while stack:
                left, right = stack.pop()
                jet = _evaluate(node, interval, left, right, parameters)
                curvature = _interval_magnitude(jet.second, number)
                width = number.mpf(right) - number.mpf(left)
                if (
                    number.isfinite(curvature)
                    and curvature * width**2 / 8 <= tolerance * scale
                ):
                    continue
                midpoint = left + (right - left) * 0.5
                if not left < midpoint < right:
                    raise _UnresolvableFeature(
                        "Time feature cannot be resolved in floating-point eta"
                    )
                found.add(midpoint)
                stack.extend(((left, midpoint), (midpoint, right)))
            boundaries.update(found)
        except _UnresolvableFeature:
            raise
        except (ValueError, ArithmeticError, OverflowError):
            unresolved.add(expression)
    return numpy.asarray(sorted(boundaries), dtype=float), tuple(
        sorted(unresolved)
    )


def refine_declared_time_grid(
    features, grid, parameters, tolerance, feature_boundaries
):
    """Add only nodes needed by the actual grid's local feature bounds.

    A grid interval lying inside one planned feature interval is already
    bounded. Only intervals crossing planned boundaries need a fresh check.
    """

    grid = numpy.asarray(grid, dtype=float)
    boundaries = numpy.asarray(feature_boundaries, dtype=float)
    if boundaries.size == 0:
        return grid, features.unsupported
    interval = MPIntervalContext()
    interval.dps = 30
    number = MPContext()
    number.dps = 40

    unresolved = set(features.unsupported)
    expressions = []
    for expression in features.expressions:
        node = ast.parse(expression, mode="eval").body
        try:
            scale = _interval_magnitude(
                _evaluate(
                    node, interval, float(grid[0]), float(grid[-1]), parameters
                ).value,
                number,
            )
            if not number.isfinite(scale):
                raise _UnsupportedFeature("Unbounded time-feature amplitude")
            if scale:
                expressions.append((expression, node, scale))
        except (ValueError, ArithmeticError, OverflowError):
            unresolved.add(expression)
    inside = boundaries[(boundaries > grid[0]) & (boundaries < grid[-1])]
    crossing = numpy.unique(numpy.searchsorted(grid, inside, side="right") - 1)
    additions = set()
    for index in crossing:
        stack = [(float(grid[index]), float(grid[index + 1]))]
        while stack:
            left, right = stack.pop()
            width = number.mpf(right) - number.mpf(left)
            refine = False
            for expression, node, scale in expressions:
                try:
                    curvature = _interval_magnitude(
                        _evaluate(
                            node, interval, left, right, parameters
                        ).second,
                        number,
                    )
                    if (
                        not number.isfinite(curvature)
                        or curvature * width**2 / 8 > tolerance * scale
                    ):
                        refine = True
                except (ValueError, ArithmeticError, OverflowError):
                    unresolved.add(expression)
            if not refine:
                continue
            midpoint = left + (right - left) * 0.5
            if not left < midpoint < right:
                raise _UnresolvableFeature(
                    "Time feature cannot be resolved in floating-point eta"
                )
            additions.add(midpoint)
            stack.extend(((left, midpoint), (midpoint, right)))
    return numpy.union1d(grid, tuple(additions)), tuple(sorted(unresolved))
