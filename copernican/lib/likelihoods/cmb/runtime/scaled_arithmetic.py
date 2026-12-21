"""Represent declared values without flushing small intermediate results.

Each value has a binary64 mantissa and an integer power of two.  Keeping the
exponent separate permits a subnormal state to participate in a subsequent
declared operation before a final result is converted back to binary64.
"""

from __future__ import annotations

import ast
import copy
import keyword
import math
from collections.abc import Iterator, Mapping
from functools import lru_cache
from typing import Any

import mpmath
import numpy

from ....model_adapter import (
    _ALLOWED_CONSTANTS,
    _ALLOWED_MATH_FUNCS,
    _parse_safe_expression,
    _validate_safe_expression,
)

# Leave disabled until the complete normalized source and reuse path passes
# the declared acceptance checks. A version identifies the active algorithm.
_NORMALIZED_BDF_VERSION: str | None = None
_NORMALIZED_BDF_SCALE_SCHEMA = "retained-exponent-scales-v3"

_EXPONENT_OBJECT_THRESHOLD = 1 << 60
_HISTORY_FINITE_BLOCK_CELLS = 1_000_000
_FUNCTIONS = {
    "absolute": "fabs",
    "arccos": "acos",
    "arcsin": "asin",
    "arctan": "atan",
    "arctan2": "atan2",
    "ceil": "ceil",
    "cos": "cos",
    "cosh": "cosh",
    "exp": "exp",
    "floor": "floor",
    "log": "log",
    "log10": "log10",
    "power": "power",
    "sin": "sin",
    "sinh": "sinh",
    "sqrt": "sqrt",
    "tan": "tan",
    "tanh": "tanh",
}


def _integer_exponents(values: Any) -> numpy.ndarray:
    """Use arbitrary-size integers only when a float exponent needs them."""

    array = numpy.asarray(values)
    if array.dtype.kind == "O":
        return array
    if array.size and numpy.any(
        (array > _EXPONENT_OBJECT_THRESHOLD)
        | (array < -_EXPONENT_OBJECT_THRESHOLD)
    ):
        return array.astype(object)
    return array.astype(numpy.int64, copy=False)


def _safe_scalar_exponent(value: Any) -> Any:
    """Promote an extreme scalar before NumPy combines it with an array."""

    if isinstance(value, (int, numpy.integer)) and (
        abs(int(value)) > _EXPONENT_OBJECT_THRESHOLD
    ):
        return numpy.asarray(int(value), dtype=object)
    return value


def _normalize(mantissa: Any, exponent: Any) -> tuple[Any, Any]:
    """Normalize the mantissa and retain ordinary binary64 overflow."""

    if (isinstance(mantissa, (int, float)) and isinstance(exponent, int)) or (
        numpy.ndim(mantissa) == 0 and numpy.ndim(exponent) == 0
    ):
        value, power = float(mantissa), int(exponent)
        if value == 0.0 or not math.isfinite(value):
            return value, 0
        value, offset = math.frexp(value)
        power += offset
        if power > 1024:
            return math.copysign(math.inf, value), 0
        return value, power
    values = numpy.asarray(mantissa, dtype=float)
    powers = _integer_exponents(exponent)
    values, offsets = numpy.frexp(values)
    active = numpy.isfinite(values) & (values != 0.0)
    powers = numpy.where(active, powers + offsets, 0)
    overflowing = active & (powers > 1024)
    values = numpy.where(
        overflowing, numpy.copysign(numpy.inf, values), values
    )
    return values, numpy.where(overflowing, 0, powers)


def _ldexp(values: Any, powers: Any) -> numpy.ndarray:
    """Convert bounded exponents without overflowing an integer dtype."""

    bounded = numpy.asarray(numpy.clip(powers, -1075, 1024), dtype=numpy.int64)
    with numpy.errstate(all="ignore"):
        return numpy.ldexp(values, bounded)


class ScaledArray:
    """Float64-precision values with a separately retained lower exponent."""

    __array_priority__ = 1000

    def __init__(self, mantissa: Any, exponent: Any = 0):
        """Normalize one scalar or broadcastable array of values."""

        if isinstance(mantissa, ScaledArray):
            if isinstance(mantissa.exponent, int) and isinstance(
                exponent, int
            ):
                exponent = mantissa.exponent + exponent
            else:
                exponent = numpy.add(
                    _safe_scalar_exponent(mantissa.exponent),
                    _integer_exponents(exponent),
                )
            mantissa = mantissa.mantissa
        self.mantissa, self.exponent = _normalize(mantissa, exponent)

    @classmethod
    def from_value(cls, value: Any) -> ScaledArray:
        """Wrap an ordinary numerical value or retain an existing value."""

        return value if isinstance(value, cls) else cls(value)

    def __getitem__(self, index: Any) -> ScaledArray:
        """Select an array element or slice without flushing its exponent."""

        return ScaledArray(self.mantissa[index], self.exponent[index])

    def as_float(self) -> Any:
        """Convert to binary64 at an explicitly chosen output boundary."""

        if numpy.ndim(self.mantissa) == 0:
            if self.exponent < -1075:
                return math.copysign(0.0, self.mantissa)
            try:
                return math.ldexp(float(self.mantissa), int(self.exponent))
            except OverflowError:
                return math.copysign(math.inf, self.mantissa)
        return _ldexp(self.mantissa, self.exponent)

    def __neg__(self) -> ScaledArray:
        """Negate without changing the retained exponent."""

        return ScaledArray(-self.mantissa, self.exponent)

    def __pos__(self) -> ScaledArray:
        """Preserve the identity of a unary positive value."""

        return self

    def __abs__(self) -> ScaledArray:
        """Apply absolute value without flushing a small operand."""

        return ScaledArray(numpy.abs(self.mantissa), self.exponent)

    def __add__(self, other: Any) -> ScaledArray:
        """Add aligned binary64 mantissas in the original operand order."""

        right = ScaledArray.from_value(other)
        if isinstance(self.mantissa, float) and isinstance(
            right.mantissa, float
        ):
            left_value, right_value = self.mantissa, right.mantissa
            if not math.isfinite(left_value) or not math.isfinite(right_value):
                return ScaledArray(left_value + right_value)
            if left_value == right_value == 0.0:
                return ScaledArray(left_value + right_value)
            if left_value == 0.0:
                return right
            if right_value == 0.0:
                return self
            common = max(self.exponent, right.exponent)
            left_value = math.ldexp(
                left_value, max(self.exponent - common, -1075)
            )
            right_value = math.ldexp(
                right_value, max(right.exponent - common, -1075)
            )
            return ScaledArray(left_value + right_value, common)
        left, right_value, left_exp, right_exp = numpy.broadcast_arrays(
            self.mantissa,
            right.mantissa,
            _safe_scalar_exponent(self.exponent),
            _safe_scalar_exponent(right.exponent),
        )
        special = ~numpy.isfinite(left) | ~numpy.isfinite(right_value)
        both_zero = (left == 0.0) & (right_value == 0.0)
        common = numpy.maximum(
            numpy.where(left == 0.0, right_exp, left_exp),
            numpy.where(right_value == 0.0, left_exp, right_exp),
        )
        with numpy.errstate(all="ignore"):
            value = _ldexp(left, left_exp - common) + _ldexp(
                right_value, right_exp - common
            )
            value = numpy.where(special | both_zero, left + right_value, value)
        return ScaledArray(value, numpy.where(special | both_zero, 0, common))

    def __radd__(self, other: Any) -> ScaledArray:
        """Add a normal left operand to this extended value."""

        return ScaledArray.from_value(other) + self

    def __sub__(self, other: Any) -> ScaledArray:
        """Subtract without first converting either operand to binary64."""

        return self + (-ScaledArray.from_value(other))

    def __rsub__(self, other: Any) -> ScaledArray:
        """Subtract this value from a normal left operand."""

        return ScaledArray.from_value(other) - self

    def __mul__(self, other: Any) -> ScaledArray:
        """Multiply mantissas before normalizing the combined exponent."""

        right = ScaledArray.from_value(other)
        if isinstance(self.mantissa, float) and isinstance(
            right.mantissa, float
        ):
            return ScaledArray(
                self.mantissa * right.mantissa,
                self.exponent + right.exponent,
            )
        with numpy.errstate(all="ignore"):
            return ScaledArray(
                numpy.multiply(self.mantissa, right.mantissa),
                numpy.add(
                    _safe_scalar_exponent(self.exponent),
                    _safe_scalar_exponent(right.exponent),
                ),
            )

    def __rmul__(self, other: Any) -> ScaledArray:
        """Multiply a normal left operand by this extended value."""

        return self * other

    def __truediv__(self, other: Any) -> ScaledArray:
        """Divide mantissas while retaining their exponent difference."""

        right = ScaledArray.from_value(other)
        if (
            isinstance(self.mantissa, float)
            and isinstance(right.mantissa, float)
            and right.mantissa != 0.0
        ):
            return ScaledArray(
                self.mantissa / right.mantissa,
                self.exponent - right.exponent,
            )
        with numpy.errstate(all="ignore"):
            return ScaledArray(
                numpy.divide(self.mantissa, right.mantissa),
                numpy.subtract(
                    _safe_scalar_exponent(self.exponent),
                    _safe_scalar_exponent(right.exponent),
                ),
            )

    def __rtruediv__(self, other: Any) -> ScaledArray:
        """Divide a normal left operand by this extended value."""

        return ScaledArray.from_value(other) / self

    def __pow__(self, other: Any) -> ScaledArray:
        """Evaluate a declared power without flushing its operands."""

        return _apply_function(
            numpy.power, self, ScaledArray.from_value(other)
        )

    def __rpow__(self, other: Any) -> ScaledArray:
        """Raise a normal left operand to this extended power."""

        return _apply_function(
            numpy.power, ScaledArray.from_value(other), self
        )

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ):
        """Dispatch the restricted declared arithmetic and math functions."""

        if method != "__call__" or kwargs:
            return NotImplemented
        values = tuple(ScaledArray.from_value(value) for value in inputs)
        operations = {
            numpy.add: lambda left, right: left + right,
            numpy.subtract: lambda left, right: left - right,
            numpy.multiply: lambda left, right: left * right,
            numpy.divide: lambda left, right: left / right,
            numpy.negative: lambda value: -value,
            numpy.positive: lambda value: +value,
            numpy.absolute: abs,
        }
        if ufunc in operations:
            return operations[ufunc](*values)
        if ufunc.__name__ in _FUNCTIONS:
            return _apply_function(ufunc, *values)
        return NotImplemented


def encode_scale_exponents(exponents: Any) -> numpy.ndarray:
    """Encode arbitrary integer scale exponents as exact numeric bytes."""

    values = numpy.asarray(exponents)
    if (
        values.ndim != 1
        or not values.size
        or any(
            not isinstance(value, (int, numpy.integer))
            or isinstance(value, (bool, numpy.bool_))
            for value in values
        )
    ):
        raise ValueError("Normalized scale exponents must be a vector")
    encoded = bytearray((1,))
    for raw in values:
        value = int(raw)
        encoded.append(int(value < 0))
        magnitude = abs(value)
        length = (magnitude.bit_length() + 7) // 8
        remaining = length
        while remaining >= 128:
            encoded.append((remaining & 127) | 128)
            remaining >>= 7
        encoded.append(remaining)
        encoded.extend(magnitude.to_bytes(length, "big"))
    return numpy.frombuffer(bytes(encoded), dtype=numpy.uint8).astype(float)


def decode_scale_exponents(values: Any, count: int) -> numpy.ndarray:
    """Read exactly encoded scale exponents without pickle or truncation."""

    encoded = numpy.asarray(values)
    if (
        encoded.ndim != 1
        or not encoded.size
        or encoded.dtype.kind not in "biuf"
        or not numpy.all(numpy.isfinite(encoded))
        or numpy.any(encoded < 0)
        or numpy.any(encoded > 255)
        or numpy.any(encoded != numpy.floor(encoded))
    ):
        raise ValueError("Normalized scale exponents are invalid")
    encoded_bytes = bytes(encoded.astype(numpy.uint8))
    if encoded_bytes[0] != 1:
        raise ValueError("Normalized scale exponents are invalid")
    position = 1
    decoded = []
    for _ in range(count):
        if position >= len(encoded_bytes):
            raise ValueError("Normalized scale exponents are invalid")
        sign = encoded_bytes[position]
        position += 1
        if sign > 1:
            raise ValueError("Normalized scale exponents are invalid")
        length = 0
        shift = 0
        while True:
            if position >= len(encoded_bytes):
                raise ValueError("Normalized scale exponents are invalid")
            byte = encoded_bytes[position]
            position += 1
            length |= (byte & 127) << shift
            if length > len(encoded_bytes):
                raise ValueError("Normalized scale exponents are invalid")
            if not byte & 128:
                if shift and byte == 0:
                    raise ValueError("Normalized scale exponents are invalid")
                break
            shift += 7
            if shift > len(encoded_bytes).bit_length() + 7:
                raise ValueError("Normalized scale exponents are invalid")
        if length > len(encoded_bytes) - position or (
            length and encoded_bytes[position] == 0
        ):
            raise ValueError("Normalized scale exponents are invalid")
        magnitude = int.from_bytes(
            encoded_bytes[position : position + length], "big"
        )
        position += length
        if sign and magnitude == 0:
            raise ValueError("Normalized scale exponents are invalid")
        decoded.append(-magnitude if sign else magnitude)
    if position != len(encoded_bytes):
        raise ValueError("Normalized scale exponents are invalid")
    dtype = (
        object
        if any(abs(value) > _EXPONENT_OBJECT_THRESHOLD for value in decoded)
        else numpy.int64
    )
    return numpy.asarray(decoded, dtype=dtype)


class NormalizedHistories(Mapping[str, ScaledArray]):
    """Keep one normalized history per state with its positive scale."""

    def __init__(self, histories: Mapping[str, Any], scales: Any):
        """Validate columns and their scale order without copying them."""

        self.normalized = {
            str(name): numpy.asarray(values, dtype=float)
            for name, values in histories.items()
        }
        self.scales = ScaledArray.from_value(scales)
        if (
            not self.normalized
            or len(self.normalized) != len(histories)
            or numpy.shape(self.scales.mantissa) != (len(self.normalized),)
            or not numpy.all(numpy.isfinite(self.scales.mantissa))
            or numpy.any(self.scales.mantissa <= 0.0)
            or any(
                values.ndim != 1
                or not values.size
                or not all(
                    numpy.all(
                        numpy.isfinite(
                            values[start : start + _HISTORY_FINITE_BLOCK_CELLS]
                        )
                    )
                    for start in range(
                        0, values.size, _HISTORY_FINITE_BLOCK_CELLS
                    )
                )
                for values in self.normalized.values()
            )
            or len({values.shape for values in self.normalized.values()}) != 1
        ):
            raise ValueError("Normalized histories and scales must be finite")
        self._indices = {
            name: index for index, name in enumerate(self.normalized)
        }

    def __getitem__(self, name: str) -> ScaledArray:
        """Return a state without rounding its scaled samples to float64."""

        index = self._indices[name]
        return ScaledArray(self.normalized[name]) * self.scales[index]

    def with_scaled_history(
        self, name: str, values: ScaledArray
    ) -> NormalizedHistories:
        """Replace one column without discarding its retained exponent."""

        index = self._indices[name]
        values = ScaledArray.from_value(values)
        if values.mantissa.shape != self.normalized[name].shape:
            raise ValueError("Replacement history has an incompatible shape")
        if not numpy.all(numpy.isfinite(values.mantissa)):
            raise ValueError("Replacement history must be finite")
        nonzero = values.mantissa != 0.0
        exponent = (
            int(numpy.max(values.exponent[nonzero]))
            if numpy.any(nonzero)
            else 0
        )
        scale = ScaledArray(0.5, min(1023, exponent) + 1)
        normalized = physical_array(values / scale)
        reconstructed = ScaledArray(normalized) * scale
        if (
            not numpy.all(numpy.isfinite(normalized))
            or not numpy.array_equal(reconstructed.mantissa, values.mantissa)
            or not numpy.array_equal(reconstructed.exponent, values.exponent)
            or not numpy.array_equal(
                numpy.signbit(reconstructed.mantissa),
                numpy.signbit(values.mantissa),
            )
        ):
            raise ValueError("Replacement history exceeds normalized range")
        result = object.__new__(type(self))
        result.normalized = dict(self.normalized)
        result.normalized[name] = normalized
        mantissas = numpy.asarray(self.scales.mantissa).copy()
        exponents = numpy.asarray(self.scales.exponent).copy()
        if numpy.asarray(scale.exponent).dtype.kind == "O":
            exponents = exponents.astype(object)
        mantissas[index] = scale.mantissa
        exponents[index] = scale.exponent
        result.scales = ScaledArray(mantissas, exponents)
        result._indices = dict(self._indices)
        return result

    def __iter__(self) -> Iterator[str]:
        """Yield state names in their normalized scale order."""

        return iter(self.normalized)

    def __contains__(self, name: object) -> bool:
        """Check a state name without materializing its scaled column."""

        return name in self.normalized

    def __len__(self) -> int:
        """Return the number of retained state columns."""

        return len(self.normalized)


class ScaledContext(dict):
    """Convert background symbols when a declared expression reads them."""

    def __init__(self, base: Mapping[str, Any], *, cache_base: bool = True):
        """Keep base values separate, optionally releasing converted inputs."""

        super().__init__()
        self.base = base
        self.cache_base = bool(cache_base)

    def __contains__(self, name: object) -> bool:
        """Report both computed and available base symbols."""

        return dict.__contains__(self, name) or name in self.base

    def __getitem__(self, name: str) -> ScaledArray:
        """Return a retained-exponent value for one requested symbol."""

        if dict.__contains__(self, name):
            value = ScaledArray.from_value(dict.__getitem__(self, name))
            dict.__setitem__(self, name, value)
            return value
        value = ScaledArray.from_value(self.base[name])
        if self.cache_base:
            dict.__setitem__(self, name, value)
        return value

    def get(self, name: str, default: Any = None) -> Any:
        """Return a scaled base value when present, otherwise the default."""

        return self[name] if name in self else default


def physical_array(value: Any) -> numpy.ndarray:
    """Convert one completed scaled quantity to a binary64 output array."""

    if isinstance(value, ScaledArray):
        value = value.as_float()
    return numpy.asarray(value, dtype=float)


def _apply_function(function: Any, *arguments: ScaledArray) -> ScaledArray:
    """Evaluate declared math with 53-bit precision and retained exponents."""

    context = mpmath.mp.clone()
    context.prec = 53
    operation = getattr(context, _FUNCTIONS[function.__name__])
    operands = numpy.broadcast_arrays(
        *(
            numpy.asarray(item)
            for value in arguments
            for item in (value.mantissa, value.exponent)
        )
    )
    shape = operands[0].shape
    mantissas = numpy.empty(shape, dtype=float)
    exponents = numpy.empty(shape, dtype=object)
    maximum = context.mpf(float(numpy.finfo(float).max))
    for index in numpy.ndindex(shape):
        values = [
            context.ldexp(
                context.mpf(float(operands[2 * i][index])),
                int(operands[2 * i + 1][index]),
            )
            for i in range(len(arguments))
        ]
        native_values = [
            float(_ldexp(operands[2 * i][index], operands[2 * i + 1][index]))
            for i in range(len(arguments))
        ]
        with numpy.errstate(all="ignore"):
            native = float(function(*native_values))
        result = None
        handled = False
        if function is numpy.power:
            base, power = values
            negative_base = base < 0 or (
                base == 0 and numpy.signbit(operands[0][index])
            )
            if power == 0:
                result, handled = context.mpf(1), True
            elif not context.isfinite(power):
                handled = True
            elif base == 0 or context.isinf(base):
                odd = bool(
                    negative_base
                    and context.isint(power)
                    and context.fmod(abs(power), 2) == 1
                )
                zero = (base == 0 and power > 0) or (
                    context.isinf(base) and power < 0
                )
                native = math.copysign(
                    0.0 if zero else math.inf, -1 if odd else 1
                )
                handled = True
        if function is numpy.arctan2:
            left, right = values
            if any(context.isnan(value) for value in values):
                native, handled = math.nan, True
            elif all(context.isinf(value) for value in values):
                handled = True
            elif left == 0:
                negative = bool(numpy.signbit(operands[0][index]))
                right_negative = right < 0 or (
                    right == 0 and numpy.signbit(operands[2][index])
                )
                native = math.copysign(
                    math.pi if right_negative else 0.0, -1 if negative else 1
                )
                handled = True
        if not handled:
            try:
                result = operation(*values)
            except (ValueError, OverflowError, ZeroDivisionError):
                result = None
        if result is None:
            mantissas[index], exponents[index] = native, 0
        elif isinstance(result, context.mpc):
            mantissas[index], exponents[index] = math.nan, 0
        elif not context.isfinite(result):
            mantissas[index], exponents[index] = float(result), 0
        elif abs(result) > maximum:
            mantissas[index], exponents[index] = (
                math.copysign(math.inf, float(result)),
                0,
            )
        elif result == 0:
            mantissas[index], exponents[index] = math.copysign(0.0, native), 0
        else:
            mantissa, exponent = context.frexp(result)
            mantissas[index], exponents[index] = float(mantissa), int(exponent)
    if not any(
        abs(int(value)) > _EXPONENT_OBJECT_THRESHOLD
        for value in exponents.flat
    ):
        exponents = exponents.astype(numpy.int64)
    return ScaledArray(mantissas, exponents)


class _ScaledContextRewriter(ast.NodeTransformer):
    """Bind declared names and literals without an intermediate float path."""

    def __init__(self):
        """Start the immutable literal table for one context program."""

        self.constants = []

    def visit_Name(self, node):
        """Read runtime values from the supplied lazy context."""

        if node.id in _ALLOWED_CONSTANTS or node.id in _ALLOWED_MATH_FUNCS:
            return node
        return ast.copy_location(
            ast.Subscript(
                value=ast.Name(id="context", ctx=ast.Load()),
                slice=ast.Constant(node.id),
                ctx=ast.Load(),
            ),
            node,
        )

    def visit_Constant(self, node):
        """Retain literal precision before evaluating any arithmetic."""

        index = len(self.constants)
        self.constants.append(ScaledArray.from_value(float(node.value)))
        return ast.copy_location(
            ast.Subscript(
                value=ast.Name(id="constants", ctx=ast.Load()),
                slice=ast.Constant(index),
                ctx=ast.Load(),
            ),
            node,
        )


@lru_cache(maxsize=256)
def compile_scaled_context(value_specs, overwrite_outputs=()):
    """Compile an already ordered declared context with scaled literals."""

    rewriter = _ScaledContextRewriter()
    statements = []
    overwrite = set(overwrite_outputs)
    for name, expression in value_specs:
        if not str(name).isidentifier() or keyword.iskeyword(str(name)):
            raise ValueError(f"Declared scaled value name is invalid: {name}")
        parsed = copy.deepcopy(_parse_safe_expression(str(expression)))
        names = {
            node.id for node in ast.walk(parsed) if isinstance(node, ast.Name)
        }
        _validate_safe_expression(str(expression), names)
        rewritten = rewriter.visit(parsed)
        active = ast.Compare(
            left=ast.Constant(name),
            ops=[ast.NotIn()],
            comparators=[ast.Name(id="suppressed", ctx=ast.Load())],
        )
        if name not in overwrite:
            active = ast.BoolOp(
                op=ast.And(),
                values=[
                    active,
                    ast.Compare(
                        left=ast.Constant(name),
                        ops=[ast.NotIn()],
                        comparators=[ast.Name(id="context", ctx=ast.Load())],
                    ),
                ],
            )
        statements.append(
            ast.If(
                test=active,
                body=[
                    ast.Assign(
                        targets=[
                            ast.Subscript(
                                value=ast.Name(id="context", ctx=ast.Load()),
                                slice=ast.Constant(name),
                                ctx=ast.Store(),
                            )
                        ],
                        value=rewritten.body,
                    )
                ],
                orelse=[],
            )
        )
    executor = ast.FunctionDef(
        name="evaluate",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="context"), ast.arg(arg="suppressed")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=statements or [ast.Pass()],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[executor], type_ignores=[])
    )
    namespace = {
        "__builtins__": {},
        "constants": tuple(rewriter.constants),
        **_ALLOWED_MATH_FUNCS,
        **{
            name: ScaledArray.from_value(value)
            for name, value in _ALLOWED_CONSTANTS.items()
        },
    }
    # security-scanner: allow validated declared expression compilation.
    code = compile(module, "<scaled-cmb-context>", "exec")
    exec(code, namespace)  # nosec B102
    return namespace["evaluate"]


@lru_cache(maxsize=4096)
def compile_scaled_expression(expression):
    """Compile one validated expression without raw literal arithmetic."""

    parsed = copy.deepcopy(_parse_safe_expression(str(expression)))
    names = {
        node.id for node in ast.walk(parsed) if isinstance(node, ast.Name)
    }
    _validate_safe_expression(str(expression), names)
    rewriter = _ScaledContextRewriter()
    rewritten = rewriter.visit(parsed)
    executor = ast.FunctionDef(
        name="evaluate",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="context")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=rewritten.body)],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[executor], type_ignores=[])
    )
    namespace = {
        "__builtins__": {},
        "constants": tuple(rewriter.constants),
        **_ALLOWED_MATH_FUNCS,
        **{
            name: ScaledArray.from_value(value)
            for name, value in _ALLOWED_CONSTANTS.items()
        },
    }
    # security-scanner: allow validated declared expression compilation.
    code = compile(module, "<scaled-cmb-expression>", "exec")
    exec(code, namespace)  # nosec B102
    return namespace["evaluate"]


def _assign_scaled_rows(derivative, target, value, shape):
    """Preserve unusually large exponents when writing grouped rows."""

    if (
        numpy.asarray(value.exponent).dtype.kind == "O"
        and derivative.exponent.dtype.kind != "O"
    ):
        derivative.exponent = derivative.exponent.astype(object)
    derivative.mantissa[target] = numpy.broadcast_to(value.mantissa, shape)
    derivative.exponent[target] = numpy.broadcast_to(value.exponent, shape)


def evaluate_scaled_equations(program, context, states, coordinate_rates):
    """Evaluate every grouped declared equation in normalized arithmetic."""

    if numpy.ndim(states.mantissa) != 2:
        raise ValueError("Scaled equation states must have two dimensions")
    count, columns = states.mantissa.shape
    derivative = ScaledArray(numpy.zeros((count, columns)))

    for target, source, coordinate in program.promotions:
        value = states[source] * coordinate_rates[coordinate]
        _assign_scaled_rows(derivative, target, value, (columns,))
    for group in program.groups:
        operands = []
        for kind, values in group.operands:
            if kind == "literal":
                operand = ScaledArray.from_value(values)
            elif kind == "state":
                operand = states[values]
            elif kind == "shared":
                operand = ScaledArray.from_value(context[values])
            elif kind == "mixed":
                indices, replacements = values
                selected = states[indices]
                operand = ScaledArray(
                    numpy.array(selected.mantissa, copy=True),
                    numpy.array(selected.exponent, copy=True),
                )
                for name, rows in replacements:
                    item = ScaledArray.from_value(context[name])
                    shape = (len(rows), columns)
                    if (
                        numpy.asarray(item.exponent).dtype.kind == "O"
                        and operand.exponent.dtype.kind != "O"
                    ):
                        operand.exponent = operand.exponent.astype(object)
                    operand.mantissa[rows] = numpy.broadcast_to(
                        item.mantissa, shape
                    )
                    operand.exponent[rows] = numpy.broadcast_to(
                        item.exponent, shape
                    )
            elif kind == "context":
                names, indices = values
                items = [
                    ScaledArray.from_value(context[name]) for name in names
                ]
                operand = ScaledArray(
                    numpy.stack(
                        [
                            numpy.broadcast_to(item.mantissa, (columns,))
                            for item in items
                        ]
                    )[indices],
                    numpy.stack(
                        [
                            numpy.broadcast_to(item.exponent, (columns,))
                            for item in items
                        ]
                    )[indices],
                )
            else:
                raise ValueError(
                    f"Unsupported scaled equation operand: {kind}"
                )
            operands.append(operand)
        result = ScaledArray.from_value(group.evaluate(operands))
        result = result * coordinate_rates[group.wrt]
        shape = (len(group.targets), columns)
        _assign_scaled_rows(derivative, group.targets, result, shape)
    return derivative


def scaled_gradient(values: ScaledArray, grid: Any) -> ScaledArray:
    """Use the declared three-point derivative without flushing moments."""

    coordinates = numpy.asarray(grid, dtype=float)
    mantissa = numpy.asarray(values.mantissa)
    if (
        mantissa.ndim != 1
        or coordinates.ndim != 1
        or mantissa.size != coordinates.size
        or mantissa.size < 2
        or not numpy.all(numpy.isfinite(mantissa))
        or not numpy.all(numpy.isfinite(coordinates))
        or numpy.any(numpy.diff(coordinates) <= 0.0)
    ):
        raise ValueError("Scaled derivative grid must be finite and ordered")
    steps = numpy.diff(coordinates)
    if mantissa.size == 2:
        slope = (values[1] - values[0]) / ScaledArray(steps[0])
        return ScaledArray(
            numpy.asarray([slope.mantissa, slope.mantissa]),
            numpy.asarray([slope.exponent, slope.exponent]),
        )
    left = ScaledArray(steps[0])
    right = ScaledArray(steps[1])
    span = left + right
    first = (
        -(2.0 * left + right) * values[0] / (left * span)
        + span * values[1] / (left * right)
        - left * values[2] / (right * span)
    )
    left = ScaledArray(steps[:-1])
    right = ScaledArray(steps[1:])
    span = left + right
    middle = (
        -right * values[:-2] / (left * span)
        + (right - left) * values[1:-1] / (left * right)
        + left * values[2:] / (right * span)
    )
    left = ScaledArray(steps[-2])
    right = ScaledArray(steps[-1])
    span = left + right
    last = (
        right * values[-3] / (left * span)
        - span * values[-2] / (left * right)
        + (left + 2.0 * right) * values[-1] / (right * span)
    )
    mantissas = numpy.concatenate(
        (
            numpy.atleast_1d(first.mantissa),
            middle.mantissa,
            numpy.atleast_1d(last.mantissa),
        )
    )
    exponents = numpy.concatenate(
        (
            numpy.atleast_1d(first.exponent),
            middle.exponent,
            numpy.atleast_1d(last.exponent),
        )
    )
    return ScaledArray(mantissas, exponents)
