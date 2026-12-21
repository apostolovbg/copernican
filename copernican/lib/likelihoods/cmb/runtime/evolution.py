r"""Declared perturbation compilation and graph-evolution helpers."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import keyword
import math
import os
import sys
from collections import ChainMap, OrderedDict
from collections.abc import MutableMapping
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import expm

from ....model_adapter import (
    FrozenMapping,
    _evaluate_safe_expression,
    _freeze_for_cache,
)
from ....perturbation_contract import (
    _ALLOWED_CONSTANTS,
    _ALLOWED_MATH_FUNCS,
    _evaluate_compiled_expression_noerr,
    _parse_safe_expression,
    compile_perturbation_contract,
    engine_numerical_plan_context,
    evaluate_compiled_expression,
)
from ....phase_space import phase_space_temperature, sample_distribution
from ..errors import ConstraintViolationError, NonFiniteEvolutionError
from . import cache, history_store
from .background import (
    _LEGACY_DECLARED_EVOLUTION_COORDINATES,
    _coerce_numeric_scalar,
    _CustomCMBNumerics,
    _CustomCMBPhysicalParameters,
    _physical_runtime_scalars,
    _resolve_declared_accuracy_controls,
)
from .history_store import (
    _enable_native_history_mirror,
    _write_native_history_rows,
    allocate_native_history,
    transfer_native_history_row,
    with_native_history_storage,
)
from .scaled_arithmetic import (
    NormalizedHistories,
    ScaledArray,
    ScaledContext,
    compile_scaled_expression,
    physical_array,
    scaled_gradient,
)

_NEUTRINO_TEMPERATURE_EV_PER_K = (4.0 / 11.0) ** (
    1.0 / 3.0
) * 8.617_333_262_145e-5
_NEUTRINO_DENSITY_EV_H2 = 93.14
_HISTORY_INTERPOLATION_CELL_BUDGET = 2_000_000
_FORCED_COLLISION_MIDPOINT_VERSION = "forced-collision-midpoint-v1"
_COLLISION_INDEX_CACHE_ENTRY_BYTES = 16 * 1024
_COMPILED_CONTEXT_GLOBALS = {
    "__builtins__": {},
    **_ALLOWED_CONSTANTS,
    **_ALLOWED_MATH_FUNCS,
}


class _ContextNameRewriter(ast.NodeTransformer):
    """Rewrite declared symbols to direct context lookups."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Keep approved globals and map runtime names to context."""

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


class _ContextAliasRewriter(ast.NodeTransformer):
    """Rewrite declared symbols to preloaded private local names."""

    def __init__(self, aliases: Mapping[str, str]) -> None:
        """Record the local alias assigned to each declared input."""

        self._aliases = dict(aliases)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Keep approved globals and replace context names with locals."""

        if node.id in _ALLOWED_CONSTANTS or node.id in _ALLOWED_MATH_FUNCS:
            return node
        return ast.copy_location(
            ast.Name(id=self._aliases[node.id], ctx=node.ctx),
            node,
        )


def _private_local_aliases(
    names: set[str],
    *,
    prefix: str,
) -> dict[str, str]:
    """Return collision-free local aliases for declared runtime names."""

    occupied = {
        *names,
        "context",
        "state_vector",
        "derivative",
        "coordinate_rates",
        "row_index",
    }
    aliases: dict[str, str] = {}
    alias_index = 0
    for name in sorted(names):
        alias = f"{prefix}{alias_index}"
        while alias in occupied:
            alias_index += 1
            alias = f"{prefix}{alias_index}"
        aliases[name] = alias
        occupied.add(alias)
        alias_index += 1
    return aliases


def _compile_declared_perturbation_contract(
    contract: Mapping[str, Any],
):
    """Return the request-shaped compiled perturbation contract."""

    precompiled = contract.get("perturbation_data")
    declared = contract.get("perturbations")
    engine_numerics = contract.get("_engine_numerical_plan")
    engine_accuracy = contract.get("_engine_accuracy_controls")
    if (
        precompiled is not None
        and isinstance(declared, Mapping)
        and isinstance(engine_numerics, Mapping)
        and isinstance(engine_accuracy, Mapping)
        and "numerics" not in declared
    ):
        diagnostics = contract.get("compile_diagnostics")
        parameter_names = tuple(
            str(name)
            for name in getattr(
                diagnostics,
                "parameter_names",
                getattr(precompiled, "model_parameters_used", ()),
            )
        )
        background_reference_names = tuple(
            str(name)
            for name in getattr(
                diagnostics,
                "background_reference_names",
                getattr(precompiled, "background_references_used", ()),
            )
        )
        materialization_numerics = dict(engine_numerics)
        materialization_numerics.update(
            contract.get("_numerical_overrides", {})
        )
        declared_numerics = getattr(precompiled, "numerics", {}) or {}
        if isinstance(declared_numerics, Mapping):
            materialization_numerics["ell_max"] = max(
                int(materialization_numerics.get("ell_max", 0)),
                int(declared_numerics.get("ell_max", 0)),
            )
        with engine_numerical_plan_context(
            materialization_numerics,
            engine_accuracy,
        ):
            return compile_perturbation_contract(
                _mutable_declared_value(declared),
                model_name=str(
                    contract.get(
                        "model_name",
                        getattr(precompiled, "model_name", "declared"),
                    )
                ),
                parameter_names=parameter_names,
                latex_names=(),
                background_reference_names=background_reference_names,
            )
    if precompiled is not None:
        return precompiled
    raise ValueError(
        "Declared CMB execution requires precompiled perturbation_data. "
        "Prepare the runtime through model_coder before likelihood "
        "evaluation."
    )


def _mutable_declared_value(value: Any) -> Any:
    """Copy frozen declaration mappings into compiler-owned containers."""

    if isinstance(value, Mapping):
        return {
            key: _mutable_declared_value(item) for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [_mutable_declared_value(item) for item in value]
    if isinstance(value, list):
        return [_mutable_declared_value(item) for item in value]
    return copy.deepcopy(value)


@dataclass(frozen=True, slots=True)
class _DeclaredStateSlot:
    """Describe one state-vector slot for the declared graph solver."""

    variable: str
    wrt: str
    order: int
    index: int


@dataclass(frozen=True, slots=True)
class _DeclaredGraphRuntimeSpec:
    """Prepared runtime metadata for the declared graph solver."""

    evolution_variable: str
    state_slots: tuple[_DeclaredStateSlot, ...]
    state_index_by_key: FrozenMapping
    equation_by_variable: FrozenMapping
    equation_orders: FrozenMapping
    equation_wrt_by_variable: FrozenMapping


@dataclass(frozen=True, slots=True)
class _DeclaredDerivativeStep:
    """Prepared derivative-symbol resolution metadata."""

    output_name: str
    variable: str
    wrt: str
    order: int
    slot_name: str


@dataclass(frozen=True, slots=True)
class _DeclaredValueStep:
    """Prepared expression or algebraic relation evaluation step."""

    output_name: str
    compiled_expression: Any
    dependencies: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _DeclaredEquationSlotPlan:
    """Prepared derivative update rule for one state-vector slot."""

    state_index: int
    wrt: str
    promote_from_index: int | None
    compiled_rhs: Any | None
    equation_name: str | None


@dataclass(frozen=True, slots=True)
class _DeclaredGraphExecutionPlan:
    """Immutable compiled execution plan for the declared graph solver."""

    runtime_spec: _DeclaredGraphRuntimeSpec
    derivative_steps: tuple[_DeclaredDerivativeStep, ...]
    value_steps: tuple[_DeclaredValueStep, ...]
    source_steps: tuple[_DeclaredValueStep, ...]
    start_condition_entries: tuple[Any, ...]
    end_condition_entries: tuple[Any, ...]
    equation_slot_plans: tuple[_DeclaredEquationSlotPlan, ...]
    relation_target_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _DeclaredRuntimeAssets:
    """Process-local structural graph assets for one compiled model."""

    runtime_signature: str
    perturbation_data: Any
    execution_plan: _DeclaredGraphExecutionPlan
    owner_pid: int


@dataclass(frozen=True, slots=True)
class BatchedEvolutionStats:
    """Account for one shared explicit evolution over several modes."""

    mode_count: int
    interval_count: int
    rk_stage_count: int
    substep_count: int
    maximum_substeps: int
    split_interval_count: int = 0
    split_group_count: int = 0


def describe_declared_execution_schedule(
    perturbation_data: Any,
    execution_plan: Any | None = None,
) -> dict[str, Any]:
    """Describe the compiled hierarchy, collision, and initial-data schedule.

    This is structural evidence only.  It is derived from the compiled
    declaration and execution plan, so it remains independent of model names
    and request-local numerical overrides.  The projection runtime records it
    beside measured work and cache evidence.
    """

    if execution_plan is None:
        execution_plan = _compile_declared_graph_execution_plan(
            perturbation_data
        )
    families = getattr(perturbation_data, "hierarchy_families", {}) or {}
    family_rows = []
    for name, entry in sorted(families.items(), key=lambda item: str(item[0])):
        family_rows.append(
            {
                "name": str(name),
                "sector": str(getattr(entry, "sector", "") or ""),
                "species": tuple(
                    sorted(
                        str(value) for value in getattr(entry, "species", ())
                    )
                ),
                "closure": str(getattr(entry, "closure", "") or ""),
                "multipole_symbol": str(
                    getattr(entry, "multipole_symbol", "") or ""
                ),
                "momentum_grid": str(
                    getattr(entry, "momentum_grid", "") or ""
                ),
                "physical_role": str(
                    getattr(entry, "physical_role", "generic")
                ),
            }
        )
    collision_rows = []
    collisions = getattr(perturbation_data, "collision_operators", {}) or {}
    for name, entry in sorted(
        collisions.items(), key=lambda item: str(item[0])
    ):
        linear_form = getattr(entry, "exact_form", None) or getattr(
            entry, "linear_block", None
        )
        matrix = getattr(linear_form, "matrix", ()) if linear_form else ()
        targets = getattr(linear_form, "targets", ()) if linear_form else ()
        collision_rows.append(
            {
                "name": str(name),
                "sector": str(getattr(entry, "sector", "") or ""),
                "species": tuple(
                    sorted(
                        str(value) for value in getattr(entry, "species", ())
                    )
                ),
                "integration_strategy": str(
                    getattr(entry, "integration_strategy", "explicit")
                ),
                "activation_strategy": str(
                    getattr(entry, "activation_strategy", "always")
                ),
                "counterpart": str(getattr(entry, "counterpart", "") or ""),
                "rate_dependencies": tuple(
                    sorted(
                        str(value)
                        for value in getattr(entry, "rate_dependencies", ())
                    )
                ),
                "target_count": int(len(targets)),
                "matrix_shape": (
                    int(len(matrix)),
                    int(len(matrix[0])) if matrix else 0,
                ),
                "exact": bool(getattr(entry, "exact_form", None) is not None),
                "linear": bool(
                    getattr(entry, "linear_block", None) is not None
                ),
            }
        )
    initial_entries = tuple(
        sorted(
            (
                getattr(perturbation_data, "initial_conditions", {}) or {}
            ).values(),
            key=lambda entry: str(getattr(entry, "name", "")),
        )
    )
    boundary_entries = tuple(
        sorted(
            (
                getattr(perturbation_data, "boundary_conditions", {}) or {}
            ).values(),
            key=lambda entry: str(getattr(entry, "name", "")),
        )
    )
    initial_rows = tuple(
        {
            "name": str(getattr(entry, "name", "")),
            "anchor": "start",
            "target": str(
                getattr(getattr(entry, "target", None), "variable", "")
            ),
            "dependencies": tuple(
                sorted(
                    str(value) for value in getattr(entry, "dependencies", ())
                )
            ),
        }
        for entry in (*initial_entries,)
    ) + tuple(
        {
            "name": str(getattr(entry, "name", "")),
            "anchor": str(getattr(entry, "anchor", "start")),
            "target": str(
                getattr(getattr(entry, "target", None), "variable", "")
            ),
            "dependencies": tuple(
                sorted(
                    str(value) for value in getattr(entry, "dependencies", ())
                )
            ),
        }
        for entry in boundary_entries
    )
    state_slots = tuple(
        {
            "variable": str(slot.variable),
            "wrt": str(slot.wrt),
            "order": int(slot.order),
        }
        for slot in execution_plan.runtime_spec.state_slots
    )
    mode_partitions: dict[str, list[str]] = {
        "scalar": [],
        "vector": [],
        "tensor": [],
        "q_resolved": [],
    }
    for row in family_rows:
        sector = row["sector"]
        if sector == "tensor":
            partition = "tensor"
        elif sector == "vector":
            partition = "vector"
        else:
            partition = "scalar"
        mode_partitions[partition].append(row["name"])
        if row["momentum_grid"]:
            mode_partitions["q_resolved"].append(row["name"])
    mode_partitions = {
        key: sorted(values)
        for key, values in mode_partitions.items()
        if values
    }
    payload = {
        "evolution_variable": str(
            execution_plan.runtime_spec.evolution_variable
        ),
        "state_slots": state_slots,
        "families": tuple(family_rows),
        "collisions": tuple(collision_rows),
        "initial_conditions": initial_rows,
        "mode_partitions": mode_partitions,
    }
    signature = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=list).encode("utf-8")
    ).hexdigest()[:24]
    return {
        "signature": signature,
        "evolution_variable": payload["evolution_variable"],
        "state_slot_count": int(len(state_slots)),
        "equation_count": int(
            len(getattr(perturbation_data, "equations", {}) or {})
        ),
        "hierarchy_families": tuple(family_rows),
        "collision_schedules": tuple(collision_rows),
        "initial_condition_schedule": initial_rows,
        "mode_partitions": mode_partitions,
        "cache_identity": "compiled_graph_and_declared_physics",
    }


def _sample_history_splines(
    grid: numpy.ndarray,
    samples: numpy.ndarray,
    target: numpy.ndarray,
    amplitudes: numpy.ndarray,
    *,
    core: slice = slice(None),
    first_endpoint: bool = True,
    last_endpoint: bool = True,
    output: numpy.ndarray | None = None,
) -> numpy.ndarray:
    """Evaluate the same shape-preserving spline on a native-grid window."""

    scaled = samples / amplitudes
    intervals = numpy.diff(grid)
    slopes = numpy.diff(scaled, axis=0) / intervals[:, numpy.newaxis]
    derivatives = numpy.zeros_like(scaled)
    if grid.size == 2:
        derivatives[:] = slopes[0]
    else:
        left, right = slopes[:-1], slopes[1:]
        same_sign = (
            (numpy.sign(left) == numpy.sign(right))
            & (left != 0)
            & (right != 0)
        )
        smaller = numpy.copysign(numpy.minimum(abs(left), abs(right)), left)
        left_ratio = numpy.divide(
            smaller, left, out=numpy.zeros_like(left), where=same_sign
        )
        right_ratio = numpy.divide(
            smaller, right, out=numpy.zeros_like(right), where=same_sign
        )
        weight_left = (2 * intervals[1:] + intervals[:-1])[:, numpy.newaxis]
        weight_right = (intervals[1:] + 2 * intervals[:-1])[:, numpy.newaxis]
        denominator = weight_left * left_ratio + weight_right * right_ratio
        derivatives[1:-1] = numpy.divide(
            (weight_left + weight_right) * smaller,
            denominator,
            out=numpy.zeros_like(left),
            where=same_sign,
        )
        for enabled, endpoint, first, second, width, next_width in (
            (
                first_endpoint,
                0,
                slopes[0],
                slopes[1],
                intervals[0],
                intervals[1],
            ),
            (
                last_endpoint,
                -1,
                slopes[-1],
                slopes[-2],
                intervals[-1],
                intervals[-2],
            ),
        ):
            if not enabled:
                continue
            edge = ((2 * width + next_width) * first - width * second) / (
                width + next_width
            )
            edge = numpy.where(
                numpy.sign(edge) != numpy.sign(first), 0.0, edge
            )
            edge = numpy.where(
                (numpy.sign(first) != numpy.sign(second))
                & (abs(edge) > 3 * abs(first)),
                3 * first,
                edge,
            )
            derivatives[endpoint] = edge
    spline = CubicHermiteSpline(
        grid[core],
        scaled[core],
        derivatives[core],
        axis=0,
        extrapolate=False,
    )
    if output is None:
        return spline(target) * amplitudes
    width = max(1, _HISTORY_INTERPOLATION_CELL_BUDGET // len(amplitudes))
    for start in range(0, target.size, width):
        stop = min(start + width, target.size)
        output[start:stop] = spline(target[start:stop]) * amplitudes
    return output


def _select_native_history_rows(
    rows: numpy.ndarray,
    start: int,
    stop: int,
    columns: slice | tuple[int, ...],
) -> numpy.ndarray:
    """Select exact states while reading contiguous native-time rows."""

    block = rows[start:stop]
    if isinstance(columns, slice):
        return block[:, columns]
    return numpy.take(block, columns, axis=1)


def _interpolate_native_history_rows(
    grid: numpy.ndarray,
    target: numpy.ndarray,
    names: tuple[str, ...],
    rows: numpy.ndarray,
    columns: tuple[int, ...],
    *,
    output: numpy.ndarray | None = None,
) -> dict[str, numpy.ndarray]:
    """Stream interleaved native states with one-node spline overlaps."""

    first_column = columns[0]
    contiguous = columns == tuple(
        range(first_column, first_column + len(columns))
    )

    selection = (
        slice(first_column, first_column + len(columns))
        if contiguous
        else columns
    )

    # One neighbor on either side supplies the identical interior slope at
    # each window edge. The output keeps each sampled state contiguous.
    step = _HISTORY_INTERPOLATION_CELL_BUDGET // len(names) - 3
    amplitudes = numpy.zeros(len(names), dtype=float)
    for start in range(0, grid.size, step):
        samples = _select_native_history_rows(
            rows, start, min(start + step, grid.size), selection
        )
        if not numpy.all(numpy.isfinite(samples)):
            raise ValueError(
                "Native histories must be finite matching vectors"
            )
        amplitudes = numpy.maximum(
            amplitudes, numpy.max(numpy.abs(samples), axis=0)
        )
    amplitudes = numpy.where(amplitudes > 0, amplitudes, 1.0)
    locations = numpy.clip(
        numpy.searchsorted(grid, target, side="right") - 1, 0, grid.size - 2
    )
    result = (
        numpy.empty((target.size, len(names)), dtype=float, order="F")
        if output is None
        else output.T
    )
    target_block = max(1, _HISTORY_INTERPOLATION_CELL_BUDGET // len(names))
    for start in range(0, grid.size - 1, step):
        stop = min(start + step, grid.size - 1)
        selected = numpy.flatnonzero((locations >= start) & (locations < stop))
        left = max(0, start - 1)
        right = min(grid.size, stop + 2)
        for offset in range(0, max(1, selected.size), target_block):
            target_indices = selected[offset : offset + target_block]
            result[target_indices] = _sample_history_splines(
                grid[left:right],
                _select_native_history_rows(rows, left, right, selection),
                target[target_indices],
                amplitudes,
                core=slice(start - left, stop - left + 1),
                first_endpoint=left == 0,
                last_endpoint=right == grid.size,
            )
    return {name: result[:, index] for index, name in enumerate(names)}


@with_native_history_storage
def _interpolate_declared_histories(
    eta: numpy.ndarray,
    histories: Mapping[str, numpy.ndarray],
    target_eta: numpy.ndarray,
    *,
    native_rows: numpy.ndarray | None = None,
    native_columns: tuple[int, ...] | None = None,
    _output: numpy.ndarray | None = None,
) -> Mapping[str, Any]:
    """Sample a C1, shape-preserving interpolant of actual native states.

    Differentiating linearly resampled metric histories produces artificial
    ISW corners. Monotone cubic Hermite slopes preserve every native state
    and avoid reciprocal-slope overflow for tiny kinetic moments.
    """

    if isinstance(histories, NormalizedHistories):
        storage = allocate_native_history(
            (1, len(histories), numpy.asarray(target_eta).size)
        )
        normalized = _interpolate_declared_histories(
            eta,
            histories.normalized,
            target_eta,
            native_rows=native_rows,
            native_columns=native_columns,
            _output=storage[0],
        )
        result = NormalizedHistories(normalized, histories.scales)
        if (
            isinstance(storage, numpy.memmap)
            and transfer_native_history_row(storage, allow_durable=True)
            is None
        ):
            raise ValueError("Unable to transfer source history ownership")
        return result
    grid = numpy.asarray(eta, dtype=float)
    target = numpy.asarray(target_eta, dtype=float)
    names = tuple(histories)
    if (
        grid.ndim != 1
        or grid.size < 2
        or target.ndim != 1
        or not names
        or not numpy.all(numpy.isfinite(grid))
        or not numpy.all(numpy.isfinite(target))
        or numpy.any(numpy.diff(grid) <= 0)
        or (
            target.size and (target.min() < grid[0] or target.max() > grid[-1])
        )
    ):
        raise ValueError(
            "History interpolation requires ordered supported coordinates"
        )
    if (
        _output is None
        and len(names) * target.size
        > history_store.NATIVE_HISTORY_MEMORY_CELLS
    ):
        storage = allocate_native_history((1, len(names), target.size))
        result = _interpolate_declared_histories(
            grid,
            histories,
            target,
            native_rows=native_rows,
            native_columns=native_columns,
            _output=storage[0],
        )
        if transfer_native_history_row(storage, allow_durable=True) is None:
            raise ValueError("Unable to transfer source history ownership")
        return result
    if _output is not None and (
        not isinstance(_output, numpy.ndarray)
        or _output.shape != (len(names), target.size)
        or _output.dtype != numpy.dtype(float)
        or not _output.flags.writeable
    ):
        raise ValueError("History interpolation output shape is invalid")
    if native_rows is not None or native_columns is not None:
        if native_rows is None or native_columns is None:
            raise ValueError("Native history rows require matching columns")
        rows = numpy.asarray(native_rows)
        columns = tuple(native_columns)
        if (
            rows.ndim != 2
            or rows.shape[0] != grid.size
            or rows.dtype != numpy.dtype(float)
            or len(columns) != len(names)
            or any(
                isinstance(index, (bool, numpy.bool_))
                or not isinstance(index, (int, numpy.integer))
                or not 0 <= index < rows.shape[1]
                for index in columns
            )
        ):
            raise ValueError("Native history rows require matching columns")
        for name, index in zip(names, columns):
            values = numpy.asarray(histories[name], dtype=float)
            expected = rows[:, index]
            if (
                values.shape != expected.shape
                or values.strides != expected.strides
                or values.ctypes.data != expected.ctypes.data
            ):
                raise ValueError("Native history columns do not match rows")
        if (
            target.size
            and rows.flags.c_contiguous
            and grid.size * len(names) > _HISTORY_INTERPOLATION_CELL_BUDGET
            and len(names) * 4 <= _HISTORY_INTERPOLATION_CELL_BUDGET
        ):
            return _interpolate_native_history_rows(
                grid, target, names, rows, columns, output=_output
            )
    if _output is not None and grid.size > max(
        4, _HISTORY_INTERPOLATION_CELL_BUDGET
    ):
        result = {}
        for index, name in enumerate(names):
            values = numpy.asarray(histories[name], dtype=float)
            if values.shape != grid.shape:
                raise ValueError(
                    "Native histories must be finite matching vectors"
                )
            result.update(
                _interpolate_native_history_rows(
                    grid,
                    target,
                    (name,),
                    values[:, numpy.newaxis],
                    (0,),
                    output=_output[index : index + 1],
                )
            )
        return result
    # General input mappings retain the bounded state-column path.
    block_size = max(1, _HISTORY_INTERPOLATION_CELL_BUDGET // grid.size)
    if _output is not None and target.size:
        block_size = max(
            1,
            min(block_size, _HISTORY_INTERPOLATION_CELL_BUDGET // target.size),
        )
    result = {}
    for start in range(0, len(names), block_size):
        selected_names = names[start : start + block_size]
        samples = numpy.stack(
            [
                numpy.asarray(histories[name], dtype=float)
                for name in selected_names
            ],
            axis=1,
        )
        if samples.shape != (grid.size, len(selected_names)) or not numpy.all(
            numpy.isfinite(samples)
        ):
            raise ValueError(
                "Native histories must be finite matching vectors"
            )
        amplitudes = numpy.max(numpy.abs(samples), axis=0)
        amplitudes = numpy.where(amplitudes > 0, amplitudes, 1.0)
        interpolated = _sample_history_splines(
            grid,
            samples,
            target,
            amplitudes,
            output=(
                None
                if _output is None
                else _output[start : start + len(selected_names)].T
            ),
        )
        result.update(
            {
                name: interpolated[:, index]
                for index, name in enumerate(selected_names)
            }
        )
    return result


@with_native_history_storage
def _select_normalized_histories(
    histories: NormalizedHistories, indices: numpy.ndarray
) -> NormalizedHistories:
    """Select source-grid nodes without retaining an in-memory state matrix."""

    indices = numpy.asarray(indices, dtype=int)
    if indices.ndim != 1:
        raise ValueError("Source history indices must be one-dimensional")
    names = tuple(histories.normalized)
    storage = allocate_native_history((1, len(names), indices.size))
    width = max(1, _HISTORY_INTERPOLATION_CELL_BUDGET)
    for row, name in enumerate(names):
        for start in range(0, indices.size, width):
            stop = min(start + width, indices.size)
            storage[0, row, start:stop] = histories.normalized[name][
                indices[start:stop]
            ]
    result = NormalizedHistories(
        {name: storage[0, row] for row, name in enumerate(names)},
        histories.scales,
    )
    if (
        isinstance(storage, numpy.memmap)
        and transfer_native_history_row(storage, allow_durable=True) is None
    ):
        raise ValueError("Unable to transfer source history ownership")
    return result


@with_native_history_storage
def _copy_declared_source_histories(
    histories: Mapping[str, Any], indices: numpy.ndarray | None = None
) -> dict[str, numpy.ndarray]:
    """Keep independent raw source rows without large in-memory copies."""

    arrays = {
        name: numpy.asarray(values, dtype=float)
        for name, values in histories.items()
    }
    if not arrays:
        return {}
    selection = None if indices is None else numpy.asarray(indices, dtype=int)
    first = next(iter(arrays.values()))
    same_vectors = first.ndim == 1 and all(
        values.ndim == 1 and values.shape == first.shape
        for values in arrays.values()
    )
    target_size = first.size if selection is None else selection.size
    if (
        not same_vectors
        or (selection is not None and selection.ndim != 1)
        or len(arrays) * target_size
        <= history_store.NATIVE_HISTORY_MEMORY_CELLS
    ):
        return {
            name: values.copy() if selection is None else values[selection]
            for name, values in arrays.items()
        }
    storage = allocate_native_history((1, len(arrays), target_size))
    width = max(1, _HISTORY_INTERPOLATION_CELL_BUDGET)
    for row, values in enumerate(arrays.values()):
        for start in range(0, target_size, width):
            stop = min(start + width, target_size)
            storage[0, row, start:stop] = (
                values[start:stop]
                if selection is None
                else values[selection[start:stop]]
            )
    result = {name: storage[0, row] for row, name in enumerate(arrays)}
    if transfer_native_history_row(storage, allow_durable=True) is None:
        raise ValueError("Unable to transfer source history ownership")
    return result


def _split_collision_phase_scale(
    k_values: Any,
    expansion_rates: Any,
    collision_rates: Any,
    tight_coupling_active: Any,
) -> numpy.ndarray:
    """Resolve forcing accuracy after leaving the fast collision manifold.

    Exact damping in a Strang split is stable for a large optical step, but
    its driven equilibrium has relative error of order (rate*dt)**2. The
    inactive manifold therefore requires collision phase as well as Fourier
    and expansion phase. Active declared fast projection remains separate.
    """

    dynamic = numpy.maximum(
        abs(numpy.asarray(k_values)), abs(numpy.asarray(expansion_rates))
    )
    result = numpy.where(
        tight_coupling_active,
        dynamic,
        numpy.maximum(dynamic, abs(numpy.asarray(collision_rates))),
    )
    if not numpy.all(numpy.isfinite(result)):
        raise ValueError("Split collision phase scales must be finite")
    return result


def _exponential_phi(argument: numpy.ndarray, order: int) -> numpy.ndarray:
    """Evaluate an exponential-integrator phi function without cancellation."""
    if order not in (1, 2, 3):
        raise ValueError("Exponential phi order must be 1, 2 or 3")
    argument = numpy.asarray(argument, dtype=float)
    result = numpy.empty_like(argument)
    small = numpy.abs(argument) < 0.05
    if numpy.any(small):
        values = argument[small]
        term = numpy.full(values.shape, 1.0 / math.factorial(order))
        total = term.copy()
        for index in range(1, 12):
            term = term * values / (order + index)
            total += term
        result[small] = total
    if numpy.any(~small):
        values = argument[~small]
        result_values = numpy.expm1(values) / values
        for current_order in range(2, order + 1):
            result_values = (
                result_values - 1.0 / math.factorial(current_order - 1)
            ) / values
        result[~small] = result_values
    return result


def _matrix_exponential_phi_one(
    argument: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the exponential and first phi function for a small block."""

    matrix = numpy.asarray(argument, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Collision exponential requires a square matrix")
    if not numpy.all(numpy.isfinite(matrix)):
        raise ValueError("Collision exponential requires finite values")
    size = matrix.shape[0]
    if size == 0:
        return matrix.copy(), matrix.copy()
    if (
        size == 4
        and not numpy.any(matrix[:2, 2:])
        and not numpy.any(matrix[2:, :2])
    ):
        left_exp, left_phi = _matrix_exponential_phi_one(matrix[:2, :2])
        right_exp, right_phi = _matrix_exponential_phi_one(matrix[2:, 2:])
        exponential = numpy.zeros_like(matrix)
        phi = numpy.zeros_like(matrix)
        exponential[:2, :2], exponential[2:, 2:] = left_exp, right_exp
        phi[:2, :2], phi[2:, 2:] = left_phi, right_phi
        return exponential, phi

    def scalar_phi(value):
        """Evaluate the removable scalar singularity without subtraction."""

        return 1.0 if value == 0.0 else math.expm1(value) / value

    if size == 1:
        value = float(matrix[0, 0])
        return numpy.asarray([[math.exp(value)]]), numpy.asarray(
            [[scalar_phi(value)]]
        )
    if size == 2 and numpy.max(numpy.abs(matrix), initial=0.0) < 1e150:
        left, upper = (float(value) for value in matrix[0])
        lower, right = (float(value) for value in matrix[1])
        discriminant = (left - right) ** 2 + 4.0 * upper * lower
        if discriminant > 0:
            gap = math.sqrt(discriminant)
            trace = left + right
            first = 0.5 * (trace + math.copysign(gap, trace))
            second = (
                (left * right - upper * lower) / first
                if first
                else 0.5 * (trace - gap)
            )
            separation = first - second
            if abs(separation) > 1e-8 * max(
                1.0, float(numpy.max(numpy.abs(matrix)))
            ):
                identity = numpy.eye(2)
                projector = (matrix - second * identity) / separation
                if numpy.max(numpy.abs(projector)) <= 1e4:
                    first_exp, second_exp = math.exp(first), math.exp(second)
                    first_phi, second_phi = (
                        scalar_phi(first),
                        scalar_phi(second),
                    )
                    return (
                        second_exp * identity
                        + (first_exp - second_exp) * projector,
                        second_phi * identity
                        + (first_phi - second_phi) * projector,
                    )
    augmented = numpy.zeros((2 * size, 2 * size), dtype=float)
    augmented[:size, :size] = matrix
    augmented[:size, size:] = numpy.eye(size)
    result = expm(augmented)
    if not numpy.all(numpy.isfinite(result)):
        raise FloatingPointError("Collision matrix exponential is non-finite")
    return result[:size, :size], result[:size, size:]


@lru_cache(maxsize=128)
def _collision_midpoint_indices_valid(state_size, target_bytes, damping_bytes):
    """Validate immutable index values for one collision-state layout."""

    targets = numpy.frombuffer(target_bytes, dtype=int)
    damping = numpy.frombuffer(damping_bytes, dtype=int)
    return not (
        numpy.intersect1d(targets, damping).size
        or numpy.unique(targets).size != targets.size
        or numpy.unique(damping).size != damping.size
        or numpy.any(targets < 0)
        or numpy.any(damping < 0)
        or numpy.any(targets >= state_size)
        or numpy.any(damping >= state_size)
    )


def _forced_collision_midpoint_step(
    initial: numpy.ndarray,
    *,
    dt: float,
    left: float,
    right: float,
    target_indices: numpy.ndarray,
    damping_indices: numpy.ndarray,
    rhs: Callable[..., numpy.ndarray],
    operator: Callable[..., tuple[numpy.ndarray, numpy.ndarray]],
) -> numpy.ndarray:
    """Advance a forced collision block on the existing substep schedule."""

    state = numpy.asarray(initial, dtype=float)
    targets = numpy.asarray(target_indices, dtype=int)
    damping = numpy.asarray(damping_indices, dtype=int)
    if state.ndim != 1 or targets.ndim != 1 or damping.ndim != 1:
        raise ValueError(
            "Collision midpoint requires one state and index rows"
        )
    if not numpy.isfinite(dt) or dt <= 0 or not 0 <= left < right <= 1:
        raise ValueError("Collision midpoint indices or interval are invalid")
    validate_indices = _collision_midpoint_indices_valid
    if targets.nbytes + damping.nbytes > _COLLISION_INDEX_CACHE_ENTRY_BYTES:
        # Do not let unusually large declarations expand the shared cache.
        validate_indices = _collision_midpoint_indices_valid.__wrapped__
    valid_indices = validate_indices(
        state.size, targets.tobytes(), damping.tobytes()
    )
    if not valid_indices:
        raise ValueError("Collision midpoint indices or interval are invalid")
    midpoint = 0.5 * (left + right)

    def coefficients(blend):
        """Resolve the actual time-dependent declared collision operator."""

        block, diagonal = operator(float(blend))
        block = numpy.asarray(block, dtype=float)
        diagonal = numpy.asarray(diagonal, dtype=float)
        if block.shape != (targets.size, targets.size) or diagonal.shape != (
            damping.size,
        ):
            raise ValueError("Collision midpoint operator shape differs")
        if not numpy.all(numpy.isfinite(block)) or not numpy.all(
            numpy.isfinite(diagonal)
        ):
            raise ValueError("Collision midpoint operator must be finite")
        return block, diagonal

    middle_block, middle_diagonal = coefficients(midpoint)
    left_block, left_diagonal = coefficients(left)
    full_exp, full_phi = _matrix_exponential_phi_one(dt * middle_block)
    half_exp, half_phi = _matrix_exponential_phi_one(0.5 * dt * middle_block)
    argument = dt * middle_diagonal
    full_damping = numpy.exp(argument)
    half_damping = numpy.exp(0.5 * argument)
    full_damping_phi = _exponential_phi(argument, 1)
    half_damping_phi = _exponential_phi(0.5 * argument, 1)

    def apply(values, block, diagonal):
        """Apply one block function without changing uncoupled states."""

        result = values.copy()
        result[targets] = block @ values[targets]
        result[damping] *= diagonal
        return result

    first = numpy.asarray(rhs(left, state), dtype=float).copy()
    if first.shape != state.shape:
        raise ValueError("Collision midpoint RHS shape differs")
    first[targets] += (left_block - middle_block) @ state[targets]
    first[damping] += (left_diagonal - middle_diagonal) * state[damping]
    middle = apply(state, half_exp, half_damping) + 0.5 * dt * apply(
        first, half_phi, half_damping_phi
    )
    second = numpy.asarray(rhs(midpoint, middle), dtype=float)
    if second.shape != state.shape:
        raise ValueError("Collision midpoint RHS shape differs")
    result = apply(state, full_exp, full_damping) + dt * apply(
        second, full_phi, full_damping_phi
    )
    if not numpy.all(numpy.isfinite(result)):
        raise FloatingPointError(
            "Collision midpoint produced non-finite state"
        )
    return result


def _integrate_batched_rk4(
    initial_states: numpy.ndarray,
    eta_grid: numpy.ndarray,
    *,
    required_substeps: numpy.ndarray,
    active_intervals: numpy.ndarray,
    rhs: Callable[..., numpy.ndarray],
    pre_step: Callable[..., numpy.ndarray] | None = None,
    post_step: Callable[..., numpy.ndarray] | None = None,
    record_step: Callable[..., numpy.ndarray] | None = None,
    progress: Callable[..., None] | None = None,
    relaxation_slot: int | None = None,
    relaxation_rate: Callable[..., numpy.ndarray] | None = None,
    split_interval_ratio: float | None = None,
    checkpoint: Any | None = None,
    collision_midpoint: Callable[..., Any] | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray, BatchedEvolutionStats]:
    """Integrate mode rows on a shared grid with a common RK4 schedule.

    Each interval uses a common power-of-two schedule. When the optional
    local ratio is exceeded, partition that interval by requested schedule
    and rejoin at its end. Callbacks continue to see the full mode batch.
    """

    states = numpy.asarray(initial_states, dtype=float).copy()
    if states.ndim != 2:
        raise ValueError("Batched evolution states must be a two-dimensional")
    if (relaxation_slot is None) != (relaxation_rate is None):
        raise ValueError(
            "A relaxation slot and rate must be supplied together"
        )
    if split_interval_ratio is not None and (
        not numpy.isfinite(split_interval_ratio) or split_interval_ratio < 1
    ):
        raise ValueError(
            "Split interval ratio must be finite and at least one"
        )
    if (
        relaxation_slot is not None
        and not 0 <= relaxation_slot < states.shape[1]
    ):
        raise ValueError("Relaxation slot is outside the declared state")
    eta_values = numpy.asarray(eta_grid, dtype=float)
    if eta_values.ndim != 1 or eta_values.size < 1:
        raise ValueError("Batched evolution requires a one-dimensional grid")
    mode_count = int(states.shape[0])
    if collision_midpoint is not None and (
        mode_count != 1 or relaxation_slot is not None
    ):
        raise ValueError("Collision midpoint requires one unrelaxed mode")
    interval_count = max(int(eta_values.size) - 1, 0)
    required = numpy.asarray(required_substeps, dtype=int)
    if required.ndim == 0:
        required = numpy.full(
            (mode_count, interval_count),
            max(int(required), 1),
            dtype=int,
        )
    elif required.ndim == 1:
        if required.size != interval_count:
            raise ValueError("Batched substep schedule has the wrong length")
        required = numpy.broadcast_to(
            required[numpy.newaxis, :],
            (mode_count, interval_count),
        )
    elif required.shape != (mode_count, interval_count):
        raise ValueError("Batched substep schedule has the wrong shape")
    active = numpy.asarray(active_intervals, dtype=bool)
    if active.shape != (mode_count, interval_count):
        raise ValueError("Batched active-interval mask has the wrong shape")
    if not numpy.all(numpy.isfinite(states)):
        raise ValueError(
            "Batched evolution received non-finite initial states"
        )
    histories = allocate_native_history(
        (mode_count, eta_values.size, states.shape[1]),
    )
    _enable_native_history_mirror(histories)
    rk_stage_count = 0
    total_substep_count = 0
    maximum_substeps = 0
    split_interval_count = 0
    split_group_count = 0
    rounded = None
    split_intervals = numpy.zeros(interval_count, dtype=bool)
    if split_interval_ratio is not None and mode_count > 1:
        rounded = numpy.asarray(
            [
                [1 << (max(int(value), 1) - 1).bit_length() for value in row]
                for row in required
            ],
            dtype=int,
        )
        split_intervals = numpy.max(rounded, axis=0) > (
            split_interval_ratio * numpy.min(rounded, axis=0)
        )
    interval_substeps = tuple(
        1 << (max(int(numpy.max(required[:, index])), 1) - 1).bit_length()
        for index in range(interval_count)
    )
    scheduled_work = sum(interval_substeps) * mode_count
    if rounded is not None:
        scheduled_work -= sum(
            interval_substeps[index] * mode_count
            - mode_count * int(numpy.sum(numpy.unique(rounded[:, index])))
            for index in numpy.flatnonzero(split_intervals)
        )
    completed_work = 0
    start_interval = 0
    restored = None if checkpoint is None else checkpoint.restore(histories)
    if restored is None:
        if record_step is not None and interval_count:
            states = record_step(
                states,
                step_index=0,
                blend=0.0,
                active=active[:, 0],
            )
        _write_native_history_rows(histories, 0, states[:, numpy.newaxis, :])
    else:
        start_interval, saved_stats = restored
        states = numpy.array(histories[:, start_interval, :], copy=True)
        rk_stage_count = saved_stats["rk_stage_count"]
        total_substep_count = saved_stats["total_substep_count"]
        maximum_substeps = saved_stats["maximum_substeps"]
        split_interval_count = saved_stats["split_interval_count"]
        split_group_count = saved_stats["split_group_count"]
        completed_work = saved_stats["completed_work"]

    def retain_interval(completed_interval):
        """Save only a fully rejoined interval and its accumulated work."""

        if checkpoint is not None:
            checkpoint.record(
                histories,
                completed_interval,
                {
                    "rk_stage_count": rk_stage_count,
                    "total_substep_count": total_substep_count,
                    "maximum_substeps": maximum_substeps,
                    "split_interval_count": split_interval_count,
                    "split_group_count": split_group_count,
                    "completed_work": completed_work,
                },
            )

    if progress is not None:
        progress(
            completed_work,
            scheduled_work,
            interval=start_interval,
            intervals=interval_count,
        )
    for step_index in range(start_interval, interval_count):
        if split_intervals[step_index]:
            split_interval_count += 1
            counts = rounded[:, step_index]
            for count in numpy.unique(counts):
                selected = counts == count
                outer_step = step_index
                starting_work = completed_work

                def selected_rhs(values, *, step_index, blend, active):
                    """Evaluate the selected modes without advancing others."""

                    result = numpy.array(
                        rhs(
                            values,
                            step_index=outer_step,
                            blend=blend,
                            active=active,
                        ),
                        copy=True,
                    )
                    result[~selected] = 0.0
                    return result

                def selected_step(callback):
                    """Preserve the unselected states across a split step."""

                    if callback is None:
                        return None

                    def apply(values, *, step_index, blend, dt, active):
                        """Run a collision step and restore other modes."""

                        unselected = values[~selected].copy()
                        result = numpy.array(
                            callback(
                                values,
                                step_index=outer_step,
                                blend=blend,
                                dt=dt,
                                active=active,
                            ),
                            copy=True,
                        )
                        result[~selected] = unselected
                        return result

                    return apply

                def selected_rate(values, *, step_index, blend, active):
                    """Leave inactive relaxation states unchanged."""

                    rates = numpy.broadcast_to(
                        numpy.asarray(
                            relaxation_rate(
                                values,
                                step_index=outer_step,
                                blend=blend,
                                active=active,
                            ),
                            dtype=float,
                        ),
                        (mode_count,),
                    )
                    return numpy.where(selected, rates, 0.0)

                def split_progress(done, total, *, interval, intervals):
                    """Count full-width evaluations in the original scope."""

                    if progress is not None:
                        progress(
                            starting_work + done,
                            scheduled_work,
                            interval=outer_step + 1,
                            intervals=interval_count,
                        )

                _, split_states, split_stats = _integrate_batched_rk4(
                    states,
                    eta_values[step_index : step_index + 2],
                    required_substeps=int(count),
                    active_intervals=(active[:, step_index] & selected)[
                        :, numpy.newaxis
                    ],
                    rhs=selected_rhs,
                    pre_step=selected_step(pre_step),
                    post_step=selected_step(post_step),
                    progress=split_progress if progress is not None else None,
                    relaxation_slot=relaxation_slot,
                    relaxation_rate=(
                        selected_rate if relaxation_rate is not None else None
                    ),
                )
                states[selected] = split_states[selected]
                rk_stage_count += split_stats.rk_stage_count
                total_substep_count += split_stats.substep_count
                completed_work += int(count) * mode_count
                maximum_substeps = max(maximum_substeps, int(count))
                split_group_count += 1
            if record_step is not None:
                record_active = (
                    active[:, step_index + 1]
                    if step_index + 1 < interval_count
                    else active[:, step_index]
                )
                states = record_step(
                    states,
                    step_index=step_index + 1,
                    blend=0.0,
                    active=record_active,
                )
            _write_native_history_rows(
                histories, step_index + 1, states[:, numpy.newaxis, :]
            )
            retain_interval(step_index + 1)
            continue
        dt = float(eta_values[step_index + 1] - eta_values[step_index])
        substep_count = interval_substeps[step_index]
        maximum_substeps = max(maximum_substeps, substep_count)
        total_substep_count += substep_count
        interval_active = active[:, step_index]
        sub_dt = dt / float(substep_count)
        for substep_index in range(substep_count):
            blend_start = substep_index / float(substep_count)
            blend_mid = (substep_index + 0.5) / float(substep_count)
            blend_end = (substep_index + 1.0) / float(substep_count)
            if collision_midpoint is not None:
                candidate, attempted_stages = collision_midpoint(
                    states,
                    step_index=step_index,
                    left=blend_start,
                    right=blend_end,
                    dt=sub_dt,
                    active=interval_active,
                )
                rk_stage_count += int(attempted_stages)
                if candidate is not None:
                    candidate = numpy.asarray(candidate, dtype=float)
                    if candidate.shape != states.shape or not numpy.all(
                        numpy.isfinite(candidate)
                    ):
                        raise ValueError("Collision midpoint state is invalid")
                    states = candidate
                    completed_work += mode_count
                    if progress is not None and (
                        (substep_index + 1) % 64 == 0
                        or substep_index + 1 == substep_count
                    ):
                        progress(
                            completed_work,
                            scheduled_work,
                            interval=step_index + 1,
                            intervals=interval_count,
                        )
                    continue
            if pre_step is not None:
                states = pre_step(
                    states,
                    step_index=step_index,
                    blend=blend_start,
                    dt=0.5 * sub_dt,
                    active=interval_active,
                )
            rhs_a = rhs(
                states,
                step_index=step_index,
                blend=blend_start,
                active=interval_active,
            )
            if relaxation_slot is not None:
                # Exponential RK4 integrates the declared linear damping
                # exactly at the midpoint rate. The remaining time-dependent
                # part stays in the four evaluated graph stages.
                rate = numpy.broadcast_to(
                    numpy.asarray(
                        relaxation_rate(
                            states,
                            step_index=step_index,
                            blend=blend_mid,
                            active=interval_active,
                        ),
                        dtype=float,
                    ),
                    (mode_count,),
                )
                if not numpy.all(numpy.isfinite(rate)) or numpy.any(rate < 0):
                    raise ValueError(
                        "Relaxation rate must be finite and nonnegative"
                    )
                argument = -sub_dt * rate
                full_decay = numpy.exp(argument)
                half_decay = numpy.exp(0.5 * argument)
                half_weight = (
                    0.5 * sub_dt * _exponential_phi(0.5 * argument, 1)
                )
                phi_one = _exponential_phi(argument, 1)
                phi_two = _exponential_phi(argument, 2)
                phi_three = _exponential_phi(argument, 3)
                first_weight = sub_dt * (phi_one - 3 * phi_two + 4 * phi_three)
                middle_weight = sub_dt * (phi_two - 2 * phi_three)
                last_weight = sub_dt * (-phi_two + 4 * phi_three)
                rhs_a[:, relaxation_slot] += rate * states[:, relaxation_slot]
                stage_b = states + 0.5 * sub_dt * rhs_a
                stage_b[:, relaxation_slot] = (
                    half_decay * states[:, relaxation_slot]
                    + half_weight * rhs_a[:, relaxation_slot]
                )
            else:
                stage_b = states + 0.5 * sub_dt * rhs_a
            rhs_b = rhs(
                stage_b,
                step_index=step_index,
                blend=blend_mid,
                active=interval_active,
            )
            if relaxation_slot is not None:
                rhs_b[:, relaxation_slot] += rate * stage_b[:, relaxation_slot]
                stage_c = states + 0.5 * sub_dt * rhs_b
                stage_c[:, relaxation_slot] = (
                    half_decay * states[:, relaxation_slot]
                    + half_weight * rhs_b[:, relaxation_slot]
                )
            else:
                stage_c = states + 0.5 * sub_dt * rhs_b
            rhs_c = rhs(
                stage_c,
                step_index=step_index,
                blend=blend_mid,
                active=interval_active,
            )
            if relaxation_slot is not None:
                rhs_c[:, relaxation_slot] += rate * stage_c[:, relaxation_slot]
                stage_d = states + sub_dt * rhs_c
                stage_d[:, relaxation_slot] = half_decay * stage_b[
                    :, relaxation_slot
                ] + half_weight * (
                    2.0 * rhs_c[:, relaxation_slot] - rhs_a[:, relaxation_slot]
                )
            else:
                stage_d = states + sub_dt * rhs_c
            rhs_d = rhs(
                stage_d,
                step_index=step_index,
                blend=blend_end,
                active=interval_active,
            )
            if relaxation_slot is not None:
                rhs_d[:, relaxation_slot] += rate * stage_d[:, relaxation_slot]
                relaxed = (
                    full_decay * states[:, relaxation_slot]
                    + first_weight * rhs_a[:, relaxation_slot]
                    + 2.0
                    * middle_weight
                    * (rhs_b[:, relaxation_slot] + rhs_c[:, relaxation_slot])
                    + last_weight * rhs_d[:, relaxation_slot]
                )
            rk_stage_count += 4
            states = states + (sub_dt / 6.0) * (
                rhs_a + 2.0 * rhs_b + 2.0 * rhs_c + rhs_d
            )
            if relaxation_slot is not None:
                states[:, relaxation_slot] = relaxed
            if post_step is not None:
                states = post_step(
                    states,
                    step_index=step_index,
                    blend=blend_end,
                    dt=0.5 * sub_dt,
                    active=interval_active,
                )
            if not numpy.all(numpy.isfinite(states)):
                bad_rows = numpy.flatnonzero(
                    ~numpy.all(numpy.isfinite(states), axis=1)
                )
                bad_row = int(bad_rows[0]) if bad_rows.size else -1
                raise ValueError(
                    "Batched CMB evolution produced non-finite state values "
                    f"at mode_index={bad_row}, step_index={step_index}"
                )
            completed_work += mode_count
            if progress is not None and (
                (substep_index + 1) % 64 == 0
                or substep_index + 1 == substep_count
            ):
                progress(
                    completed_work,
                    scheduled_work,
                    interval=step_index + 1,
                    intervals=interval_count,
                )
        if record_step is not None:
            if step_index + 1 < interval_count:
                record_active = active[:, step_index + 1]
            else:
                record_active = interval_active
            states = record_step(
                states,
                step_index=step_index + 1,
                blend=0.0,
                active=record_active,
            )
        _write_native_history_rows(
            histories, step_index + 1, states[:, numpy.newaxis, :]
        )
        retain_interval(step_index + 1)
    return (
        histories,
        states,
        BatchedEvolutionStats(
            mode_count=mode_count,
            interval_count=interval_count,
            rk_stage_count=rk_stage_count,
            substep_count=total_substep_count,
            maximum_substeps=maximum_substeps,
            split_interval_count=split_interval_count,
            split_group_count=split_group_count,
        ),
    )


@lru_cache(maxsize=256)
def _compile_ordered_context_program(
    value_specs: tuple[tuple[str, str], ...],
    overwrite_outputs: tuple[str, ...] = (),
) -> Any:
    """Compile one direct-assignment program for a prepared value order."""

    statements: list[ast.stmt] = []
    for output_name, expression in value_specs:
        if not output_name.isidentifier() or keyword.iskeyword(output_name):
            raise ValueError(
                "Declared value names must be identifiers for the declared "
                f"compiled context path: {output_name}"
            )
        expression_node = copy.deepcopy(_parse_safe_expression(expression))
        expression_node = _ContextNameRewriter().visit(expression_node)
        expression_node = ast.fix_missing_locations(expression_node)
        if output_name in overwrite_outputs:
            condition = ast.Compare(
                left=ast.Constant(output_name),
                ops=[ast.NotIn()],
                comparators=[
                    ast.Name(
                        id="suppressed_outputs",
                        ctx=ast.Load(),
                    )
                ],
            )
        else:
            condition = ast.BoolOp(
                op=ast.And(),
                values=[
                    ast.Compare(
                        left=ast.Constant(output_name),
                        ops=[ast.NotIn()],
                        comparators=[
                            ast.Name(
                                id="context",
                                ctx=ast.Load(),
                            )
                        ],
                    ),
                    ast.Compare(
                        left=ast.Constant(output_name),
                        ops=[ast.NotIn()],
                        comparators=[
                            ast.Name(
                                id="suppressed_outputs",
                                ctx=ast.Load(),
                            )
                        ],
                    ),
                ],
            )
        statements.append(
            ast.If(
                test=condition,
                body=[
                    ast.Assign(
                        targets=[
                            ast.Subscript(
                                value=ast.Name(
                                    id="context",
                                    ctx=ast.Load(),
                                ),
                                slice=ast.Constant(output_name),
                                ctx=ast.Store(),
                            )
                        ],
                        value=expression_node.body,
                    )
                ],
                orelse=[],
            )
        )
    executor = ast.FunctionDef(
        name="_execute_declared_context",
        args=ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(arg="context"),
                ast.arg(arg="suppressed_outputs"),
            ],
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
    namespace = dict(_COMPILED_CONTEXT_GLOBALS)
    # security-scanner: allow generated code execution
    exec(  # nosec B102 - expressions passed AST validation.
        compile(module, "<declared-cmb-context>", "exec"),
        namespace,
    )
    return namespace["_execute_declared_context"]


@lru_cache(maxsize=256)
def _compile_expression_tuple_program(
    expressions: tuple[str, ...],
) -> Any:
    """Compile several validated expressions into one context executor."""

    values: list[ast.expr] = []
    for expression in expressions:
        expression_node = copy.deepcopy(_parse_safe_expression(expression))
        expression_node = _ContextNameRewriter().visit(expression_node)
        values.append(ast.fix_missing_locations(expression_node).body)
    executor = ast.FunctionDef(
        name="_execute_declared_expression_tuple",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="context")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=ast.Tuple(elts=values, ctx=ast.Load()))],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[executor], type_ignores=[])
    )
    namespace = dict(_COMPILED_CONTEXT_GLOBALS)
    # security-scanner: allow generated code execution
    exec(  # nosec B102 - expressions passed AST validation.
        compile(module, "<declared-cmb-expression-tuple>", "exec"),
        namespace,
    )
    return namespace["_execute_declared_expression_tuple"]


@lru_cache(maxsize=128)
def _compile_equation_program(
    slot_specs: tuple[tuple[int, str, str | None, int | None], ...],
) -> Any:
    """Compile direct scalar assignments for one declared state layout."""

    parsed_expressions: list[ast.Expression | None] = []
    context_names: set[str] = set()
    for _, _, expression, _ in slot_specs:
        if expression is None:
            parsed_expressions.append(None)
            continue
        expression_node = copy.deepcopy(_parse_safe_expression(expression))
        parsed_expressions.append(expression_node)
        context_names.update(
            node.id
            for node in ast.walk(expression_node)
            if isinstance(node, ast.Name)
            and node.id not in _ALLOWED_CONSTANTS
            and node.id not in _ALLOWED_MATH_FUNCS
        )
    context_aliases = _private_local_aliases(
        context_names,
        prefix="_context_value_",
    )
    rate_aliases = _private_local_aliases(
        {str(wrt_name) for _, wrt_name, _, _ in slot_specs},
        prefix="_coordinate_rate_",
    )
    statements: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Name(id=alias, ctx=ast.Store())],
            value=ast.Subscript(
                value=ast.Name(id="context", ctx=ast.Load()),
                slice=ast.Constant(name),
                ctx=ast.Load(),
            ),
        )
        for name, alias in context_aliases.items()
    ]
    statements.extend(
        ast.Assign(
            targets=[ast.Name(id=alias, ctx=ast.Store())],
            value=ast.Subscript(
                value=ast.Name(id="coordinate_rates", ctx=ast.Load()),
                slice=ast.Constant(name),
                ctx=ast.Load(),
            ),
        )
        for name, alias in rate_aliases.items()
    )
    for (
        state_index,
        wrt_name,
        expression,
        promote_from_index,
    ), expression_node in zip(slot_specs, parsed_expressions, strict=True):
        if expression is None:
            if promote_from_index is None:
                raise ValueError(
                    "Declared state slot lacks an equation or promotion "
                    f"source: {state_index}"
                )
            value_node: ast.expr = ast.Subscript(
                value=ast.Name(id="state_vector", ctx=ast.Load()),
                slice=ast.Constant(int(promote_from_index)),
                ctx=ast.Load(),
            )
        else:
            if expression_node is None:  # pragma: no cover - internal guard.
                raise ValueError("Declared equation expression is missing")
            expression_node = _ContextAliasRewriter(context_aliases).visit(
                expression_node
            )
            expression_node = ast.fix_missing_locations(expression_node)
            value_node = expression_node.body
        value_node = ast.BinOp(
            left=value_node,
            op=ast.Mult(),
            right=ast.Name(
                id=rate_aliases[str(wrt_name)],
                ctx=ast.Load(),
            ),
        )
        statements.append(
            ast.Assign(
                targets=[
                    ast.Subscript(
                        value=ast.Name(id="derivative", ctx=ast.Load()),
                        slice=ast.Constant(int(state_index)),
                        ctx=ast.Store(),
                    )
                ],
                value=value_node,
            )
        )
    executor = ast.FunctionDef(
        name="_execute_equations",
        args=ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(arg="context"),
                ast.arg(arg="state_vector"),
                ast.arg(arg="derivative"),
                ast.arg(arg="coordinate_rates"),
            ],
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
    namespace = dict(_COMPILED_CONTEXT_GLOBALS)
    # security-scanner: allow generated code execution
    exec(  # nosec B102 - expressions passed AST validation.
        compile(module, "<declared-cmb-equations>", "exec"),
        namespace,
    )
    return namespace["_execute_equations"]


class _BatchedRowContextAliasRewriter(ast.NodeTransformer):
    """Bind vector-valued declaration inputs to one batch-row scalar."""

    def __init__(
        self,
        aliases: Mapping[str, str],
        vector_names: frozenset[str],
    ) -> None:
        """Record the preloaded aliases and their vector-valued names."""

        self._aliases = dict(aliases)
        self._vector_names = frozenset(vector_names)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Select one row for vector inputs and retain scalar inputs."""

        if node.id in _ALLOWED_CONSTANTS or node.id in _ALLOWED_MATH_FUNCS:
            return node
        alias = ast.Name(id=self._aliases[node.id], ctx=node.ctx)
        if node.id not in self._vector_names:
            return ast.copy_location(alias, node)
        return ast.copy_location(
            ast.Subscript(
                value=alias,
                slice=ast.Name(id="row_index", ctx=ast.Load()),
                ctx=node.ctx,
            ),
            node,
        )


@lru_cache(maxsize=128)
def _compile_batched_row_equation_program(
    slot_specs: tuple[tuple[int, str, str | None, int | None], ...],
    vector_context_names: tuple[str, ...],
) -> Any:
    """Compile a scalar-row executor for small compatible mode batches."""

    parsed_expressions: list[ast.Expression | None] = []
    context_names: set[str] = set()
    for _, _, expression, _ in slot_specs:
        if expression is None:
            parsed_expressions.append(None)
            continue
        expression_node = copy.deepcopy(_parse_safe_expression(expression))
        parsed_expressions.append(expression_node)
        context_names.update(
            node.id
            for node in ast.walk(expression_node)
            if isinstance(node, ast.Name)
            and node.id not in _ALLOWED_CONSTANTS
            and node.id not in _ALLOWED_MATH_FUNCS
        )
    vector_names = frozenset(vector_context_names)
    if not vector_names <= context_names:
        raise ValueError(
            "Batched row equation inputs must be declared equation names"
        )
    context_aliases = _private_local_aliases(
        context_names,
        prefix="_context_value_",
    )
    rate_aliases = _private_local_aliases(
        {str(wrt_name) for _, wrt_name, _, _ in slot_specs},
        prefix="_coordinate_rate_",
    )
    statements: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Name(id=alias, ctx=ast.Store())],
            value=ast.Subscript(
                value=ast.Name(id="context", ctx=ast.Load()),
                slice=ast.Constant(name),
                ctx=ast.Load(),
            ),
        )
        for name, alias in context_aliases.items()
    ]
    statements.extend(
        ast.Assign(
            targets=[ast.Name(id=alias, ctx=ast.Store())],
            value=ast.Subscript(
                value=ast.Name(id="coordinate_rates", ctx=ast.Load()),
                slice=ast.Constant(name),
                ctx=ast.Load(),
            ),
        )
        for name, alias in rate_aliases.items()
    )
    row_rewriter = _BatchedRowContextAliasRewriter(
        context_aliases,
        vector_names,
    )
    row_statements: list[ast.stmt] = []
    for (
        state_index,
        wrt_name,
        expression,
        promote_from_index,
    ), expression_node in zip(slot_specs, parsed_expressions, strict=True):
        if expression is None:
            if promote_from_index is None:
                raise ValueError(
                    "Declared state slot lacks an equation or promotion "
                    f"source: {state_index}"
                )
            value_node: ast.expr = ast.Subscript(
                value=ast.Subscript(
                    value=ast.Name(id="state_vector", ctx=ast.Load()),
                    slice=ast.Constant(int(promote_from_index)),
                    ctx=ast.Load(),
                ),
                slice=ast.Name(id="row_index", ctx=ast.Load()),
                ctx=ast.Load(),
            )
        else:
            if expression_node is None:  # pragma: no cover - internal guard.
                raise ValueError("Declared equation expression is missing")
            expression_node = row_rewriter.visit(expression_node)
            expression_node = ast.fix_missing_locations(expression_node)
            value_node = expression_node.body
        row_statements.append(
            ast.Assign(
                targets=[
                    ast.Subscript(
                        value=ast.Name(id="derivative", ctx=ast.Load()),
                        slice=ast.Tuple(
                            elts=[
                                ast.Constant(int(state_index)),
                                ast.Name(
                                    id="row_index",
                                    ctx=ast.Load(),
                                ),
                            ],
                            ctx=ast.Load(),
                        ),
                        ctx=ast.Store(),
                    )
                ],
                value=ast.BinOp(
                    left=value_node,
                    op=ast.Mult(),
                    right=ast.Name(
                        id=rate_aliases[str(wrt_name)],
                        ctx=ast.Load(),
                    ),
                ),
            )
        )
    statements.append(
        ast.For(
            target=ast.Name(id="row_index", ctx=ast.Store()),
            iter=ast.Call(
                func=ast.Name(id="range", ctx=ast.Load()),
                args=[
                    ast.Subscript(
                        value=ast.Attribute(
                            value=ast.Name(
                                id="state_vector",
                                ctx=ast.Load(),
                            ),
                            attr="shape",
                            ctx=ast.Load(),
                        ),
                        slice=ast.Constant(1),
                        ctx=ast.Load(),
                    )
                ],
                keywords=[],
            ),
            body=row_statements,
            orelse=[],
        )
    )
    executor = ast.FunctionDef(
        name="_execute_batched_row_equations",
        args=ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(arg="context"),
                ast.arg(arg="state_vector"),
                ast.arg(arg="derivative"),
                ast.arg(arg="coordinate_rates"),
            ],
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
    namespace = {**_COMPILED_CONTEXT_GLOBALS, "range": range}
    # security-scanner: allow generated code execution
    exec(  # nosec B102 - expressions passed AST validation.
        compile(module, "<declared-cmb-batched-row-equations>", "exec"),
        namespace,
    )
    return namespace["_execute_batched_row_equations"]


@dataclass(frozen=True, slots=True)
class _DeclaredMomentumGridTopology:
    """Parameter-independent nodes and weights for one momentum grid."""

    name: str
    points: numpy.ndarray
    weights: numpy.ndarray
    quadrature_order: int
    family_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _DeclaredMomentumGridRuntime:
    """Prepared quadrature metadata for one declared momentum grid."""

    name: str
    points: numpy.ndarray
    weights: numpy.ndarray
    quadrature_order: int
    mass_eV: float
    family_names: tuple[str, ...]
    phase_space: Mapping[str, Any] | None = None
    temperature_eV: float | None = None
    relativistic_density: float | None = None
    occupation: tuple[float, ...] | None = None
    log_derivative: tuple[float, ...] | None = None


def _thermal_fermi_dirac_distribution(
    q_points: numpy.ndarray,
) -> numpy.ndarray:
    """Return the thermal Fermi-Dirac occupation for one q grid."""

    points = numpy.asarray(q_points, dtype=float)
    if points.ndim != 1 or points.size == 0:
        raise ValueError("Massive-neutrino q nodes must be a non-empty vector")
    if not numpy.all(numpy.isfinite(points)) or numpy.any(points <= 0.0):
        raise ValueError(
            "Massive-neutrino q nodes must be finite and strictly positive"
        )
    exp_neg_q = numpy.exp(-points)
    return numpy.asarray(exp_neg_q / (1.0 + exp_neg_q), dtype=float)


def _normalize_declared_momentum_weights(
    raw_weights: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return normalized weights and their summed physical moments."""

    raw = numpy.asarray(raw_weights, dtype=float)
    if raw.ndim == 0 or not numpy.all(numpy.isfinite(raw)):
        raise ValueError("Massive-neutrino quadrature weights must be finite")
    if numpy.any(raw < 0.0):
        raise ValueError(
            "Massive-neutrino quadrature weights must be non-negative"
        )
    totals = numpy.sum(raw, axis=-1, keepdims=True)
    if numpy.any(totals <= 0.0):
        raise ValueError(
            "Massive-neutrino quadrature moments must be positive"
        )
    normalized = numpy.asarray(raw / totals, dtype=float)
    return normalized, numpy.asarray(
        numpy.squeeze(totals, axis=-1),
        dtype=float,
    )


def _log_grid_quadrature_weights(
    count: int,
    log_min: float,
    log_max: float,
) -> numpy.ndarray:
    """Return positive trapezoidal weights on a log-momentum grid.

    The q nodes are endpoint-inclusive and logarithmically spaced.  Keeping
    the physical trapezoid rule here is important: the same positive weights
    drive both the declared Fermi--Dirac moments and the q-resolved
    perturbation hierarchy, so changing the rule changes the model rather
    than merely improving an integration estimate.
    """

    point_count = int(count)
    if point_count < 2:
        raise ValueError("Momentum quadrature requires at least two nodes")
    spacing = (float(log_max) - float(log_min)) / float(point_count - 1)
    weights = numpy.full(point_count, spacing, dtype=float)
    weights[[0, -1]] *= 0.5
    if not numpy.all(numpy.isfinite(weights)) or numpy.any(weights <= 0.0):
        raise ValueError(
            "Momentum quadrature produced invalid positive weights"
        )
    return numpy.asarray(weights, dtype=float)


def _validate_declared_momentum_grid_definition(
    grid_name: str,
    grid_def: Mapping[str, Any],
) -> tuple[int, float, float, int]:
    """Validate one logarithmic q-grid definition before materialization."""

    count_value = _coerce_numeric_scalar(
        grid_def.get("count", 8),
        name=f"momentum grid '{grid_name}' count",
    )
    count = int(count_value)
    if count != count_value or count < 2:
        raise ValueError(
            f"momentum grid '{grid_name}' count must be an integer >= 2"
        )
    q_min = _coerce_numeric_scalar(
        grid_def.get("q_min", 0.05),
        name=f"momentum grid '{grid_name}' q_min",
    )
    q_max = _coerce_numeric_scalar(
        grid_def.get("q_max", 15.0),
        name=f"momentum grid '{grid_name}' q_max",
    )
    if not numpy.isfinite(q_min) or not numpy.isfinite(q_max):
        raise ValueError(
            f"momentum grid '{grid_name}' q bounds must be finite"
        )
    if q_min <= 0.0 or q_max <= q_min:
        raise ValueError(
            f"momentum grid '{grid_name}' requires 0 < q_min < q_max"
        )
    quadrature_order_value = _coerce_numeric_scalar(
        grid_def.get("quadrature_order", 2),
        name=f"momentum grid '{grid_name}' quadrature_order",
    )
    quadrature_order = int(quadrature_order_value)
    if quadrature_order != quadrature_order_value or quadrature_order != 2:
        raise ValueError(
            f"momentum grid '{grid_name}' quadrature_order must be 2"
        )
    return count, q_min, q_max, quadrature_order


def _prepare_declared_graph_runtime_spec(
    perturbation_data: Any,
) -> _DeclaredGraphRuntimeSpec:
    """Return state-vector metadata for the declared graph contract."""

    equation_by_variable: dict[str, Any] = {}
    equation_orders: dict[str, int] = {}
    equation_wrt_by_variable: dict[str, str] = {}
    for equation_name, equation_entry in perturbation_data.equations.items():
        variable_name = str(equation_entry.lhs.variable)
        if variable_name in equation_by_variable:
            previous_name = equation_by_variable[variable_name].name
            raise ValueError(
                "Declared CMB graph defines more than one differential "
                f"equation for variable '{variable_name}' via "
                f"'{previous_name}' and '{equation_name}'"
            )
        equation_by_variable[variable_name] = equation_entry
        equation_orders[variable_name] = int(equation_entry.lhs.order)
        equation_wrt_by_variable[variable_name] = str(equation_entry.lhs.wrt)

    state_slots: list[_DeclaredStateSlot] = []
    state_index_by_key: dict[tuple[str, str, int], int] = {}
    for variable_name in sorted(equation_by_variable):
        order = equation_orders[variable_name]
        variable_wrt = equation_wrt_by_variable[variable_name]
        for derivative_order in range(order):
            index = len(state_slots)
            slot = _DeclaredStateSlot(
                variable=variable_name,
                wrt=variable_wrt,
                order=derivative_order,
                index=index,
            )
            state_slots.append(slot)
            state_index_by_key[
                (variable_name, variable_wrt, derivative_order)
            ] = index

    return _DeclaredGraphRuntimeSpec(
        evolution_variable="eta",
        state_slots=tuple(state_slots),
        state_index_by_key=FrozenMapping(state_index_by_key),
        equation_by_variable=FrozenMapping(equation_by_variable),
        equation_orders=FrozenMapping(equation_orders),
        equation_wrt_by_variable=FrozenMapping(equation_wrt_by_variable),
    )


def _declared_graph_execution_plan_cache_token(
    perturbation_data: Any,
) -> Any:
    """Return one structural cache token for a declared execution plan."""

    equation_entries = getattr(perturbation_data, "equations", {}) or {}
    derived_entries = getattr(perturbation_data, "derived", {}) or {}
    constraint_entries = getattr(perturbation_data, "constraints", {}) or {}
    closure_entries = getattr(perturbation_data, "closures", {}) or {}
    interaction_entries = getattr(perturbation_data, "interactions", {}) or {}
    source_entries = getattr(perturbation_data, "sources", {}) or {}
    initial_condition_entries = (
        getattr(perturbation_data, "initial_conditions", {}) or {}
    )
    boundary_condition_entries = (
        getattr(perturbation_data, "boundary_conditions", {}) or {}
    )
    collision_entries = (
        getattr(perturbation_data, "collision_operators", {}) or {}
    )
    dependency_graph = getattr(
        perturbation_data,
        "dependency_graph_summary",
        None,
    )
    structural_view = {
        "closures": {
            name: (
                getattr(entry, "target", None),
                getattr(entry, "expression", None),
            )
            for name, entry in closure_entries.items()
        },
        "collisions": {
            name: (
                getattr(entry, "expression", None),
                getattr(entry, "counterpart", None),
                getattr(entry, "integration_strategy", None),
                getattr(entry, "rate_expression", None),
            )
            for name, entry in collision_entries.items()
        },
        "constraints": {
            name: (
                getattr(entry, "target", None),
                getattr(entry, "expression", None),
            )
            for name, entry in constraint_entries.items()
        },
        "derived": {
            name: (
                getattr(entry, "expression", None),
                getattr(entry, "variable", None),
                getattr(entry, "wrt", None),
                getattr(entry, "order", None),
            )
            for name, entry in derived_entries.items()
        },
        "equations": {
            name: (
                getattr(entry.lhs, "variable", None),
                getattr(entry.lhs, "wrt", None),
                getattr(entry.lhs, "order", None),
                getattr(entry, "rhs", None),
            )
            for name, entry in equation_entries.items()
        },
        "evaluation_order": (
            ()
            if dependency_graph is None
            else tuple(dependency_graph.evaluation_order)
        ),
        "gauge": getattr(perturbation_data, "gauge", ""),
        "initial_conditions": {
            name: (
                getattr(entry.target, "variable", None),
                getattr(entry.target, "wrt", None),
                getattr(entry.target, "order", None),
                getattr(entry, "expression", None),
                getattr(entry, "anchor", None),
            )
            for name, entry in initial_condition_entries.items()
        },
        "interactions": {
            name: (
                getattr(entry, "expression", None),
                getattr(entry, "counterpart", None),
            )
            for name, entry in interaction_entries.items()
        },
        "boundary_conditions": {
            name: (
                getattr(entry.target, "variable", None),
                getattr(entry.target, "wrt", None),
                getattr(entry.target, "order", None),
                getattr(entry, "expression", None),
                getattr(entry, "anchor", None),
            )
            for name, entry in boundary_condition_entries.items()
        },
        "sources": {
            name: (
                getattr(entry, "expression", None),
                getattr(entry, "role", None),
            )
            for name, entry in source_entries.items()
        },
    }
    return _freeze_for_cache(structural_view)


def _compile_declared_graph_execution_plan(
    perturbation_data: Any,
) -> _DeclaredGraphExecutionPlan:
    """Return the compiled execution plan for one declared graph."""

    cache_token = _declared_graph_execution_plan_cache_token(perturbation_data)
    cached = cache.get_declared_graph_execution_plan(cache_token)
    if cached is not None:
        return cached

    runtime_spec = _prepare_declared_graph_runtime_spec(perturbation_data)
    derivative_steps = tuple(
        _DeclaredDerivativeStep(
            output_name=entry.name,
            variable=str(entry.variable or ""),
            wrt=str(entry.wrt or ""),
            order=int(entry.order or 1),
            slot_name=(
                f"__d{int(entry.order or 1)}_"
                f"{entry.variable}_"
                f"{entry.wrt}"
            ),
        )
        for entry in perturbation_data.derived.values()
        if entry.expression is None
    )
    relation_entries = {
        entry.target: entry for entry in perturbation_data.constraints.values()
    }
    relation_entries.update(
        {entry.target: entry for entry in perturbation_data.closures.values()}
    )
    interaction_entries = getattr(perturbation_data, "interactions", {})
    collision_operator_entries = getattr(
        perturbation_data,
        "collision_operators",
        {},
    )
    value_steps: list[_DeclaredValueStep] = []
    for (
        node_name
    ) in perturbation_data.dependency_graph_summary.evaluation_order:
        derived_entry = perturbation_data.derived.get(node_name)
        if derived_entry is not None and derived_entry.expression is not None:
            value_steps.append(
                _DeclaredValueStep(
                    output_name=node_name,
                    compiled_expression=derived_entry.compiled_expression,
                    dependencies=tuple(derived_entry.dependencies),
                )
            )
            continue
        interaction_entry = interaction_entries.get(node_name)
        if (
            interaction_entry is not None
            and interaction_entry.compiled_expression is not None
        ):
            value_steps.append(
                _DeclaredValueStep(
                    output_name=node_name,
                    compiled_expression=(
                        interaction_entry.compiled_expression
                    ),
                    dependencies=tuple(interaction_entry.dependencies),
                )
            )
            continue
        collision_entry = collision_operator_entries.get(node_name)
        if (
            collision_entry is not None
            and collision_entry.compiled_expression is not None
        ):
            value_steps.append(
                _DeclaredValueStep(
                    output_name=node_name,
                    compiled_expression=collision_entry.compiled_expression,
                    dependencies=tuple(collision_entry.dependencies),
                )
            )
            continue
        relation_entry = relation_entries.get(node_name)
        if relation_entry is None:
            continue
        value_steps.append(
            _DeclaredValueStep(
                output_name=node_name,
                compiled_expression=relation_entry.compiled_expression,
                dependencies=tuple(relation_entry.dependencies),
            )
        )
    source_steps = tuple(
        _DeclaredValueStep(
            output_name=entry.name,
            compiled_expression=entry.compiled_expression,
            dependencies=tuple(entry.dependencies),
        )
        for entry in perturbation_data.sources.values()
    )
    start_condition_entries = tuple(
        sorted(
            tuple(perturbation_data.initial_conditions.values())
            + tuple(
                entry
                for entry in perturbation_data.boundary_conditions.values()
                if str(getattr(entry, "anchor", "start")) == "start"
            ),
            key=lambda entry: (
                str(entry.target.variable),
                str(entry.target.wrt),
                int(entry.target.order),
                str(entry.name),
            ),
        )
    )
    end_condition_entries = tuple(
        sorted(
            (
                entry
                for entry in perturbation_data.boundary_conditions.values()
                if str(getattr(entry, "anchor", "start")) == "end"
            ),
            key=lambda entry: (
                str(entry.target.variable),
                str(entry.target.wrt),
                int(entry.target.order),
                str(entry.name),
            ),
        )
    )
    equation_slot_plans: list[_DeclaredEquationSlotPlan] = []
    for slot in runtime_spec.state_slots:
        promote_from_index = None
        compiled_rhs = None
        equation_name = None
        if slot.order + 1 < runtime_spec.equation_orders[slot.variable]:
            promote_from_index = runtime_spec.state_index_by_key[
                (
                    slot.variable,
                    slot.wrt,
                    slot.order + 1,
                )
            ]
        else:
            equation_entry = runtime_spec.equation_by_variable[slot.variable]
            compiled_rhs = equation_entry.compiled_rhs
            equation_name = equation_entry.name
        equation_slot_plans.append(
            _DeclaredEquationSlotPlan(
                state_index=int(slot.index),
                wrt=str(slot.wrt),
                promote_from_index=promote_from_index,
                compiled_rhs=compiled_rhs,
                equation_name=equation_name,
            )
        )
    compiled_plan = _DeclaredGraphExecutionPlan(
        runtime_spec=runtime_spec,
        derivative_steps=derivative_steps,
        value_steps=tuple(value_steps),
        source_steps=source_steps,
        start_condition_entries=start_condition_entries,
        end_condition_entries=end_condition_entries,
        equation_slot_plans=tuple(equation_slot_plans),
        relation_target_names=tuple(
            sorted(str(name) for name in relation_entries)
        ),
    )
    cache.set_declared_graph_execution_plan(cache_token, compiled_plan)
    return compiled_plan


def prepare_runtime_assets(
    runtime_signature: str,
    perturbation_data: Any,
) -> _DeclaredRuntimeAssets:
    """Prepare one model's structural graph assets once in this process."""

    signature = str(runtime_signature or "").strip()
    if not signature:
        signature = repr(
            _declared_graph_execution_plan_cache_token(perturbation_data)
        )
    owner_pid = os.getpid()
    cache_key = (
        owner_pid,
        signature,
        _declared_graph_execution_plan_cache_token(perturbation_data),
    )
    cached = cache.get_runtime_assets(cache_key)
    if cached is not None:
        return cached
    assets = _DeclaredRuntimeAssets(
        runtime_signature=signature,
        perturbation_data=perturbation_data,
        execution_plan=_compile_declared_graph_execution_plan(
            perturbation_data
        ),
        owner_pid=owner_pid,
    )
    cache.set_runtime_assets(cache_key, assets)
    return assets


def _resolve_declared_momentum_grid_runtimes(
    perturbation_data: Any,
    *,
    model_parameters: Mapping[str, float],
    physical_params: _CustomCMBPhysicalParameters,
) -> tuple[_DeclaredMomentumGridRuntime, ...]:
    """Return cached quadrature metadata for declared momentum grids."""

    numerics_mapping = getattr(perturbation_data, "numerics", {})
    momentum_grid_defs = numerics_mapping.get("momentum_grids", {})
    if momentum_grid_defs in (None, {}):
        momentum_grid_defs = {}
    if not isinstance(momentum_grid_defs, Mapping):
        raise ValueError(
            "cmb.perturbations.numerics.momentum_grids must be a mapping "
            "when declared momentum-grid families are used."
        )
    accuracy_controls = _resolve_declared_accuracy_controls(
        {"perturbation_data": perturbation_data}
    )
    minimum_momentum_counts = accuracy_controls.get(
        "minimum_momentum_grid_count"
    )
    if not isinstance(minimum_momentum_counts, Mapping):
        minimum_momentum_counts = {}

    family_groups: dict[str, list[str]] = {}
    for (
        family_name,
        family_entry,
    ) in perturbation_data.hierarchy_families.items():
        if (
            not getattr(family_entry, "phase_space", {})
            and getattr(family_entry, "physical_role", "generic")
            != "massive_neutrino"
        ):
            continue
        grid_name = str(family_entry.momentum_grid or "").strip()
        if not grid_name:
            continue
        family_groups.setdefault(grid_name, []).append(str(family_name))
    if not family_groups:
        return ()

    topology_key = tuple(
        sorted(
            (
                str(name),
                repr(momentum_grid_defs.get(name, {})),
                tuple(sorted(family_names)),
                repr(minimum_momentum_counts.get(name)),
            )
            for name, family_names in family_groups.items()
        )
    )
    topologies = cache.get_declared_momentum_topology(topology_key)
    if topologies is None:
        prepared_topologies: list[_DeclaredMomentumGridTopology] = []
        for grid_name, family_names in sorted(family_groups.items()):
            grid_def = momentum_grid_defs.get(grid_name, {})
            if grid_def in (None, {}):
                grid_def = {}
            if not isinstance(grid_def, Mapping):
                raise ValueError(
                    "cmb.perturbations.numerics.momentum_grids."
                    f"{grid_name} must be a mapping"
                )
            count, q_min, q_max, quadrature_order = (
                _validate_declared_momentum_grid_definition(
                    grid_name,
                    grid_def,
                )
            )
            minimum_count = minimum_momentum_counts.get(grid_name)
            if minimum_count is not None:
                required_count = int(
                    _coerce_numeric_scalar(
                        minimum_count,
                        name=(
                            "cmb.perturbations.accuracy_controls."
                            f"minimum_momentum_grid_count.{grid_name}"
                        ),
                    )
                )
                if required_count < 1:
                    raise ValueError(
                        "Declared accuracy_controls require positive "
                        f"momentum grid counts for '{grid_name}'"
                    )
                if count < required_count:
                    raise ValueError(
                        "Declared accuracy_controls require "
                        "cmb.perturbations.numerics.momentum_grids."
                        f"{grid_name}.count >= {required_count}"
                    )
            points = numpy.geomspace(q_min, q_max, count, dtype=float)
            if not numpy.all(numpy.isfinite(points)) or not numpy.all(
                numpy.diff(points) > 0.0
            ):
                raise ValueError(
                    f"momentum grid '{grid_name}' produced invalid q nodes"
                )
            log_points = numpy.log(points)
            weights = _log_grid_quadrature_weights(
                int(points.size),
                float(log_points[0]),
                float(log_points[-1]),
            )
            if not numpy.all(numpy.isfinite(weights)) or numpy.any(
                weights <= 0.0
            ):
                raise ValueError(
                    f"momentum grid '{grid_name}' produced invalid q weights"
                )
            points.flags.writeable = False
            weights.flags.writeable = False
            prepared_topologies.append(
                _DeclaredMomentumGridTopology(
                    name=str(grid_name),
                    points=points,
                    weights=weights,
                    quadrature_order=quadrature_order,
                    family_names=tuple(
                        sorted(str(name) for name in family_names)
                    ),
                )
            )
        topologies = tuple(prepared_topologies)
        cache.set_declared_momentum_topology(
            topology_key,
            topologies,
        )

    relevant_parameter_names = {
        "num_massive_neutrinos",
        "sum_mnu",
        "mnu",
        "omnuh2",
    }
    for grid_name in family_groups:
        grid_def = momentum_grid_defs.get(grid_name, {})
        if isinstance(grid_def, Mapping):
            parameter_name = grid_def.get("mass_parameter")
            if isinstance(parameter_name, str):
                relevant_parameter_names.add(parameter_name)
    for family in perturbation_data.hierarchy_families.values():
        law = getattr(family, "phase_space", {}) or {}
        for field in (
            "mass_parameter",
            "multiplicity_parameter",
            "density_parameter",
        ):
            if field in law:
                relevant_parameter_names.add(str(law[field]))
        for field in (
            "temperature_ratio",
            "occupation",
            "log_derivative",
            "relativistic_density",
        ):
            if field in law:
                relevant_parameter_names.update(
                    node.id
                    for node in ast.walk(
                        _parse_safe_expression(str(law[field]))
                    )
                    if isinstance(node, ast.Name)
                )
    cache_key = (
        topology_key,
        tuple(
            (
                name,
                getattr(family, "physical_role", "generic"),
                _freeze_for_cache(getattr(family, "phase_space", {}) or {}),
            )
            for name, family in sorted(
                perturbation_data.hierarchy_families.items()
            )
        ),
        tuple(
            sorted(
                (
                    str(name),
                    float(model_parameters[name]),
                )
                for name in relevant_parameter_names
                if name in model_parameters
            )
        ),
        float(physical_params.hubble_ratio),
        float(physical_params.Omega_nu0 or 0.0),
        float(physical_params.Tcmb_K),
    )
    cached = cache.get_declared_momentum_grid(cache_key)
    if cached is not None:
        return cached

    def _grid_mass_eV(grid_name: str, grid_def: Mapping[str, Any]) -> float:
        """Resolve one representative massive-neutrino mass in eV."""

        explicit = grid_def.get("mass_eV")
        if explicit is not None:
            return max(float(explicit), 0.0)
        parameter_name = grid_def.get("mass_parameter")
        if (
            isinstance(parameter_name, str)
            and parameter_name in model_parameters
        ):
            total_mass = max(float(model_parameters[parameter_name]), 0.0)
            if parameter_name in {"sum_mnu", "mnu"}:
                count = max(
                    int(
                        round(
                            float(
                                model_parameters.get(
                                    "num_massive_neutrinos", 1.0
                                )
                            )
                        )
                    ),
                    1,
                )
                return total_mass / float(count)
            return total_mass
        for candidate in ("sum_mnu", "mnu"):
            if candidate in model_parameters:
                total_mass = max(float(model_parameters[candidate]), 0.0)
                count = max(
                    int(
                        round(
                            float(
                                model_parameters.get(
                                    "num_massive_neutrinos", 1.0
                                )
                            )
                        )
                    ),
                    1,
                )
                return total_mass / float(count)
        if "omnuh2" in model_parameters:
            total_mass = max(float(model_parameters["omnuh2"]), 0.0) * 93.14
            count = max(
                int(
                    round(
                        float(
                            model_parameters.get("num_massive_neutrinos", 1.0)
                        )
                    )
                ),
                1,
            )
            return total_mass / float(count)
        omega_nu0 = physical_params.Omega_nu0
        if omega_nu0 is None:
            return 0.0
        total_mass = (
            max(float(omega_nu0), 0.0)
            * (float(physical_params.hubble_ratio) ** 2)
            * 93.14
        )
        count = max(
            int(
                round(
                    float(model_parameters.get("num_massive_neutrinos", 1.0))
                )
            ),
            1,
        )
        return total_mass / float(count)

    runtimes: list[_DeclaredMomentumGridRuntime] = []
    for topology in topologies:
        grid_def = momentum_grid_defs.get(topology.name, {}) or {}
        family_laws = [
            dict(
                getattr(
                    perturbation_data.hierarchy_families[name],
                    "phase_space",
                    {},
                )
                or {}
            )
            for name in topology.family_names
        ]
        if any(law != family_laws[0] for law in family_laws):
            raise ValueError(
                "A shared momentum grid requires one physical law"
            )
        law = family_laws[0]
        roles = {
            getattr(
                perturbation_data.hierarchy_families[name],
                "physical_role",
                "generic",
            )
            for name in topology.family_names
        }
        if (
            law
            and (
                "massive_neutrino" not in roles
                or law.get("distribution") != "fermi_dirac"
            )
            and not (
                law.get("density_parameter") or "relativistic_density" in law
            )
        ):
            raise ValueError(
                "A nonstandard kinetic species must declare a density "
                "normalization parameter"
            )
        occupation, log_derivative = sample_distribution(
            topology.points,
            law or {"distribution": "fermi_dirac"},
            model_parameters,
        )
        mass = _grid_mass_eV(topology.name, grid_def)
        temperature = None
        relativistic_density = None
        if law:
            parameter = str(law["mass_parameter"])
            if parameter not in model_parameters:
                raise ValueError(
                    f"Missing declared mass parameter: {parameter}"
                )
            mass = float(model_parameters[parameter])
            multiplicity = str(law.get("multiplicity_parameter", ""))
            if multiplicity:
                count = float(model_parameters[multiplicity])
                if not numpy.isfinite(count) or count <= 0:
                    raise ValueError("Mass multiplicity must be positive")
                mass /= count
            if not numpy.isfinite(mass) or mass < 0:
                raise ValueError(
                    "Declared mass must be finite and nonnegative"
                )
            temperature = phase_space_temperature(
                law, model_parameters, physical_params.Tcmb_K
            )
            if "relativistic_density" in law:
                relativistic_density = float(
                    _evaluate_safe_expression(
                        str(law["relativistic_density"]), model_parameters
                    )
                )
                if not numpy.isfinite(relativistic_density) or (
                    relativistic_density < 0
                ):
                    raise ValueError(
                        "Kinetic density must be finite and nonnegative"
                    )
        runtimes.append(
            _DeclaredMomentumGridRuntime(
                name=topology.name,
                points=topology.points,
                weights=topology.weights,
                quadrature_order=topology.quadrature_order,
                mass_eV=mass,
                family_names=topology.family_names,
                phase_space=law or None,
                temperature_eV=temperature,
                relativistic_density=relativistic_density,
                occupation=tuple(float(value) for value in occupation),
                log_derivative=tuple(float(value) for value in log_derivative),
            )
        )
    runtime_tuple = tuple(runtimes)
    cache.set_declared_momentum_grid(cache_key, runtime_tuple)
    return runtime_tuple


@lru_cache(maxsize=128)
def _prepare_declared_momentum_static_terms(
    points_key: tuple[float, ...],
    weights_key: tuple[float, ...],
    mass_ratio_today: float,
    occupation_key: tuple[float, ...] | None = None,
) -> tuple[Any, ...]:
    """Cache q-grid algebra that is independent of the scale factor."""

    points = numpy.asarray(points_key, dtype=float)
    weights = numpy.asarray(weights_key, dtype=float)
    thermal_distribution = (
        _thermal_fermi_dirac_distribution(points)
        if occupation_key is None
        else numpy.asarray(occupation_key)
    )
    quadrature_weights = numpy.asarray(
        weights * thermal_distribution,
        dtype=float,
    )
    points_squared = numpy.square(points)
    density_weight_base = quadrature_weights * numpy.power(points, 3.0)
    pressure_weight_base = quadrature_weights * numpy.power(points, 5.0)
    momentum_weight_raw = quadrature_weights * numpy.power(points, 4.0)
    base_momentum_weights, base_momentum_moment = (
        _normalize_declared_momentum_weights(momentum_weight_raw)
    )
    epsilon_today = numpy.sqrt(
        points_squared + float(mass_ratio_today) * float(mass_ratio_today)
    )
    density_moment_today = numpy.sum(density_weight_base * epsilon_today)
    if not numpy.isfinite(density_moment_today) or density_moment_today <= 0.0:
        raise ValueError(
            "Massive-neutrino density quadrature must produce a positive "
            "finite moment"
        )
    return (
        quadrature_weights,
        density_weight_base,
        pressure_weight_base,
        base_momentum_weights,
        float(base_momentum_moment),
        epsilon_today,
        max(float(density_moment_today), 1.0e-300),
    )


def _declared_momentum_grid_context(
    perturbation_data: Any,
    *,
    model_parameters: Mapping[str, float],
    physical_params: _CustomCMBPhysicalParameters,
    scale_factor: float | numpy.ndarray,
    background_only: bool = False,
) -> dict[str, Any]:
    """Return q moments required by background or perturbation contexts.

    Background closure requests only the exact density and present-day
    normalization moments. ``background_only`` skips per-bin hierarchy
    weights and pressure, momentum, and shear projections in that path.
    """

    runtimes = _resolve_declared_momentum_grid_runtimes(
        perturbation_data,
        model_parameters=model_parameters,
        physical_params=physical_params,
    )
    if not runtimes:
        return {}

    a_values = numpy.asarray(scale_factor, dtype=float)
    context: dict[str, Any] = {}

    def _context_value(value: Any) -> Any:
        """Return ``value`` as a scalar or float array for the context."""

        array_value = numpy.asarray(value, dtype=float)
        if array_value.ndim == 0:
            return float(array_value)
        return array_value

    standard_neff = float(model_parameters.get("standard_neutrino_neff", 3.0))
    if not numpy.isfinite(standard_neff) or standard_neff <= 0.0:
        raise ValueError(
            "Thermal neutrino heating must be finite and positive"
        )
    temperature_ratio = (standard_neff / 3.0) ** 0.25
    neutrino_temperature_eV = (
        float(physical_params.Tcmb_K)
        * _NEUTRINO_TEMPERATURE_EV_PER_K
        * temperature_ratio
    )
    neutrino_temperature_eV = max(neutrino_temperature_eV, 1.0e-12)
    context["neutrino_temperature_eV"] = neutrino_temperature_eV

    def _declared_total_mass_eV(
        runtime: _DeclaredMomentumGridRuntime,
    ) -> float:
        """Return the total thermal mass represented by one q family."""

        for parameter_name in ("sum_mnu", "mnu"):
            if parameter_name in model_parameters:
                return max(float(model_parameters[parameter_name]), 0.0)
        count = max(
            int(
                round(float(model_parameters.get("num_massive_neutrinos", 1)))
            ),
            1,
        )
        return max(float(runtime.mass_eV) * count, 0.0)

    def _massive_neutrino_omega0(
        runtime: _DeclaredMomentumGridRuntime,
        total_mass_eV: float,
        density_moment_today: float,
    ) -> float:
        """Return present total energy from the declared rest-mass density.

        The q-integrated moment supplies the smooth relativistic-to-matter
        evolution, while the declared total mass fixes the present massive
        density whenever a non-zero mass is declared. The mass-sum or
        omnuh2 convention fixes rest energy, not rest plus kinetic energy.
        Normalizing the full integral to rest energy suppresses the early
        radiation density and perturbs the regular Einstein mode.
        """

        neutrino_count = max(
            float(model_parameters.get("num_massive_neutrinos", 1)),
            1.0e-30,
        )
        effective_neff = max(
            float(physical_params.Neff or neutrino_count),
            1.0e-30,
        )
        available_neff = neutrino_count * standard_neff / 3.0
        effective_massive_species = min(effective_neff, available_neff)
        if effective_massive_species <= 0.0:
            return 0.0
        if total_mass_eV > 0.0:
            rest_moment = (
                float(runtime.mass_eV)
                / neutrino_temperature_eV
                * float(
                    numpy.sum(
                        runtime.weights
                        * numpy.asarray(runtime.occupation)
                        * numpy.power(runtime.points, 3.0)
                    )
                )
            )
            if rest_moment <= 0.0:
                raise ValueError("Positive mass requires a massive q energy")
            kinetic_factor = float(density_moment_today) / rest_moment
            if "omnuh2" in model_parameters:
                return (
                    float(model_parameters["omnuh2"])
                    / max(float(physical_params.hubble_ratio) ** 2, 1.0e-30)
                    * effective_massive_species
                    / available_neff
                    * kinetic_factor
                )
            return (
                effective_massive_species
                / neutrino_count
                * total_mass_eV
                / (
                    _NEUTRINO_DENSITY_EV_H2
                    * max(float(physical_params.hubble_ratio) ** 2, 1.0e-30)
                )
                * kinetic_factor
            )
        massless_density_moment = float(
            numpy.sum(
                _prepare_declared_momentum_static_terms(
                    tuple(float(value) for value in runtime.points),
                    tuple(float(value) for value in runtime.weights),
                    0.0,
                )[1]
                * runtime.points
            )
        )
        if not numpy.isfinite(massless_density_moment) or (
            massless_density_moment <= 0.0
        ):
            raise ValueError(
                "Massive-neutrino massless density moment is invalid"
            )
        energy_ratio = float(density_moment_today) / massless_density_moment
        if not numpy.isfinite(energy_ratio) or energy_ratio <= 0.0:
            raise ValueError("Massive-neutrino q energy ratio is invalid")
        return (
            max(float(physical_params.Omega_nu0 or 0.0), 0.0)
            * (effective_massive_species / effective_neff)
            * energy_ratio
        )

    for runtime in runtimes:
        temperature = runtime.temperature_eV or neutrino_temperature_eV
        occupation = runtime.occupation
        log_derivative = runtime.log_derivative
        if occupation is None or log_derivative is None:
            occupation, log_derivative = sample_distribution(
                runtime.points,
                runtime.phase_space or {"distribution": "fermi_dirac"},
                model_parameters,
            )
        mass_ratio_today = float(runtime.mass_eV) / temperature
        (
            quadrature_weights,
            density_weight_base,
            pressure_weight_base,
            base_momentum_weights,
            background_momentum_moment,
            epsilon_today,
            density_moment_today,
        ) = _prepare_declared_momentum_static_terms(
            tuple(float(value) for value in runtime.points),
            tuple(float(value) for value in runtime.weights),
            mass_ratio_today,
            tuple(occupation),
        )
        massless_density_moment = float(
            numpy.sum(density_weight_base * runtime.points)
        )
        if not numpy.isfinite(massless_density_moment) or (
            massless_density_moment <= 0.0
        ):
            raise ValueError(
                "Massive-neutrino massless density moment is invalid"
            )
        mass_term = mass_ratio_today * a_values
        epsilon = numpy.sqrt(
            numpy.square(runtime.points) + numpy.square(mass_term[..., None])
        )
        density_weight_raw = density_weight_base * epsilon
        density_weights, background_density_moment = (
            _normalize_declared_momentum_weights(density_weight_raw)
        )
        total_mass_eV = _declared_total_mass_eV(runtime)
        density_parameter = (runtime.phase_space or {}).get(
            "density_parameter"
        )
        if density_parameter:
            massive_omega0 = float(model_parameters[str(density_parameter)])
        elif runtime.relativistic_density is not None:
            massive_omega0 = (
                runtime.relativistic_density
                * density_moment_today
                / massless_density_moment
            )
        else:
            massive_omega0 = _massive_neutrino_omega0(
                runtime, total_mass_eV, density_moment_today
            )
        if not numpy.isfinite(massive_omega0) or massive_omega0 < 0.0:
            raise ValueError("Kinetic density must be finite and nonnegative")
        scale_factor_array = numpy.maximum(a_values, 1.0e-30)
        density_fraction = (
            massive_omega0
            * numpy.power(scale_factor_array, -4.0)
            * background_density_moment
            / density_moment_today
        )
        massive = any(
            getattr(
                perturbation_data.hierarchy_families[family_name],
                "physical_role",
                "",
            )
            == "massive_neutrino"
            for family_name in runtime.family_names
        )
        if background_only:
            if massive:
                available_neff = (
                    float(model_parameters.get("num_massive_neutrinos", 1.0))
                    * standard_neff
                    / 3.0
                )
                context["massive_neutrino_effective_neff"] = min(
                    float(physical_params.Neff), available_neff
                )
                context["massive_neutrino_density_today"] = (
                    context.get("massive_neutrino_density_today", 0.0)
                    + massive_omega0
                )
                context["massive_neutrino_rest_density_today"] = (
                    context.get("massive_neutrino_rest_density_today", 0.0)
                    + massive_omega0
                    * mass_ratio_today
                    * float(numpy.sum(density_weight_base))
                    / density_moment_today
                )
                context["massive_neutrino_density_fraction"] = _context_value(
                    density_fraction
                )
            continue
        q_velocity_ratio = runtime.points / epsilon
        q_pressure_ratio = numpy.square(q_velocity_ratio) / 3.0
        q_mass_fraction = mass_term[..., None] / epsilon
        q_streaming_speed = numpy.asarray(q_velocity_ratio, dtype=float)
        pressure_weight_raw = pressure_weight_base / (3.0 * epsilon)
        shear_weight_raw = pressure_weight_base / epsilon
        pressure_weights, background_pressure_moment = (
            _normalize_declared_momentum_weights(pressure_weight_raw)
        )
        shear_weights, background_shear_moment = (
            _normalize_declared_momentum_weights(shear_weight_raw)
        )
        # The evolved dipole is v(q,a) * Psi_1.  Its metric moment therefore
        # uses q^4 f_0 / v, which remains finite as a bin becomes
        # non-relativistic while avoiding a singular dipole equation.
        momentum_weight_raw = (
            quadrature_weights
            * numpy.power(runtime.points, 4.0)
            / numpy.maximum(q_velocity_ratio, 1.0e-30)
        )
        momentum_weights, background_momentum_moment = (
            _normalize_declared_momentum_weights(momentum_weight_raw)
        )
        pressure_fraction = (
            massive_omega0
            * numpy.power(scale_factor_array, -4.0)
            * background_pressure_moment
            / density_moment_today
        )
        momentum_fraction = (
            massive_omega0
            * numpy.power(scale_factor_array, -4.0)
            * background_momentum_moment
            / density_moment_today
        )
        shear_fraction = (
            massive_omega0
            * numpy.power(scale_factor_array, -4.0)
            * background_shear_moment
            / density_moment_today
        )
        velocity_ratio = numpy.sum(
            base_momentum_weights * q_velocity_ratio,
            axis=-1,
        )
        pressure_ratio = numpy.divide(
            background_pressure_moment,
            numpy.maximum(background_density_moment, 1.0e-300),
        )
        mass_fraction = numpy.sum(
            density_weights * q_mass_fraction,
            axis=-1,
        )
        prefix = f"momentum_grid_{runtime.name}"
        context[f"{prefix}_points"] = numpy.asarray(
            runtime.points, dtype=float
        )
        context[f"{prefix}_weights"] = numpy.asarray(
            runtime.weights,
            dtype=float,
        )
        context[f"{prefix}_quadrature_order"] = int(runtime.quadrature_order)
        context[f"{prefix}_distribution_weights"] = quadrature_weights
        context[f"{prefix}_mass_eV"] = float(runtime.mass_eV)
        context[f"{prefix}_background_density_moment"] = _context_value(
            background_density_moment
        )
        context[f"{prefix}_massless_density_moment"] = massless_density_moment
        context[f"{prefix}_background_pressure_moment"] = _context_value(
            background_pressure_moment
        )
        context[f"{prefix}_background_momentum_moment"] = _context_value(
            background_momentum_moment
        )
        context[f"{prefix}_background_shear_moment"] = _context_value(
            background_shear_moment
        )
        for name, value in (
            ("velocity_ratio", velocity_ratio),
            ("streaming_speed", velocity_ratio),
            ("pressure_ratio", pressure_ratio),
            ("mass_fraction", mass_fraction),
            ("density_fraction", density_fraction),
            ("pressure_fraction", pressure_fraction),
            ("momentum_fraction", momentum_fraction),
            ("shear_fraction", shear_fraction),
            (
                "density_energy_ratio",
                float(density_moment_today) / massless_density_moment,
            ),
        ):
            normalized = numpy.asarray(value, dtype=float)
            if normalized.ndim == 0:
                context[f"{prefix}_{name}"] = float(normalized)
            else:
                context[f"{prefix}_{name}"] = normalized
        for index, point in enumerate(runtime.points):
            context[f"{prefix}_q{index}_distribution_log_derivative"] = float(
                log_derivative[index]
            )
            context[f"{prefix}_q{index}_point"] = float(point)
            context[f"{prefix}_q{index}_weight"] = float(
                runtime.weights[index]
            )
            context[f"{prefix}_q{index}_distribution_weight"] = float(
                quadrature_weights[index]
            )
            q_velocity_value = numpy.asarray(
                q_velocity_ratio[..., index],
                dtype=float,
            )
            q_pressure_value = numpy.asarray(
                q_pressure_ratio[..., index],
                dtype=float,
            )
            q_mass_value = numpy.asarray(
                q_mass_fraction[..., index],
                dtype=float,
            )
            q_streaming_value = numpy.asarray(
                q_streaming_speed[..., index],
                dtype=float,
            )
            q_density_weight = numpy.asarray(
                density_weights[..., index],
                dtype=float,
            )
            q_pressure_weight = numpy.asarray(
                pressure_weights[..., index],
                dtype=float,
            )
            q_momentum_weight = numpy.asarray(
                momentum_weights[..., index],
                dtype=float,
            )
            q_shear_weight = numpy.asarray(
                shear_weights[..., index],
                dtype=float,
            )
            context[f"{prefix}_q{index}_velocity_ratio"] = (
                float(q_velocity_value)
                if q_velocity_value.ndim == 0
                else q_velocity_value
            )
            context[f"{prefix}_q{index}_streaming_speed"] = (
                float(q_streaming_value)
                if q_streaming_value.ndim == 0
                else q_streaming_value
            )
            context[f"{prefix}_q{index}_pressure_ratio"] = (
                float(q_pressure_value)
                if q_pressure_value.ndim == 0
                else q_pressure_value
            )
            context[f"{prefix}_q{index}_mass_fraction"] = (
                float(q_mass_value) if q_mass_value.ndim == 0 else q_mass_value
            )
            context[f"{prefix}_q{index}_density_weight"] = (
                float(q_density_weight)
                if q_density_weight.ndim == 0
                else q_density_weight
            )
            context[f"{prefix}_q{index}_momentum_weight"] = (
                float(q_momentum_weight)
                if q_momentum_weight.ndim == 0
                else q_momentum_weight
            )
            context[f"{prefix}_q{index}_pressure_weight"] = (
                float(q_pressure_weight)
                if q_pressure_weight.ndim == 0
                else q_pressure_weight
            )
            context[f"{prefix}_q{index}_shear_weight"] = (
                float(q_shear_weight)
                if q_shear_weight.ndim == 0
                else q_shear_weight
            )
        if massive:
            available_neff = (
                float(model_parameters.get("num_massive_neutrinos", 1.0))
                * standard_neff
                / 3.0
            )
            context["massive_neutrino_effective_neff"] = min(
                float(physical_params.Neff), available_neff
            )
            context["massive_neutrino_density_today"] = (
                context.get("massive_neutrino_density_today", 0.0)
                + massive_omega0
            )
            context["massive_neutrino_rest_density_today"] = (
                context.get("massive_neutrino_rest_density_today", 0.0)
                + massive_omega0
                * mass_ratio_today
                * float(numpy.sum(density_weight_base))
                / density_moment_today
            )
            for name in (
                "mass_eV",
                "massless_density_moment",
                "background_density_moment",
                "background_pressure_moment",
                "background_momentum_moment",
                "background_shear_moment",
                "velocity_ratio",
                "streaming_speed",
                "pressure_ratio",
                "mass_fraction",
                "density_fraction",
                "pressure_fraction",
                "momentum_fraction",
                "shear_fraction",
                "density_energy_ratio",
            ):
                context[f"massive_neutrino_{name}"] = context[
                    f"{prefix}_{name}"
                ]
            for index in range(runtime.points.size):
                for name in (
                    "point",
                    "weight",
                    "distribution_weight",
                    "velocity_ratio",
                    "streaming_speed",
                    "pressure_ratio",
                    "mass_fraction",
                    "density_weight",
                    "momentum_weight",
                    "pressure_weight",
                    "shear_weight",
                ):
                    context[f"massive_neutrino_q{index}_{name}"] = context[
                        f"{prefix}_q{index}_{name}"
                    ]
    return context


def _declared_runtime_seed(
    *,
    k_value: float,
    physical_params: _CustomCMBPhysicalParameters,
    model_parameters: Mapping[str, float],
) -> float:
    """Return the declared-graph initial-condition normalization."""

    del k_value
    del physical_params
    for parameter_name in ("seed", "primordial_seed", "transfer_seed"):
        if parameter_name not in model_parameters:
            continue
        return _coerce_numeric_scalar(
            model_parameters[parameter_name],
            name=parameter_name,
        )
    # Keep transfer functions unit-normalized unless the contract declares
    # an explicit seed for its initial conditions.
    return 1.0


def _build_declared_base_context(
    *,
    perturbation_data: Any,
    model_parameters: Mapping[str, float],
    physical_params: _CustomCMBPhysicalParameters,
    numerics: _CustomCMBNumerics,
    k_value: float,
    eta_value: float,
    background_scalars: Mapping[str, float],
    momentum_grid_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return scalar runtime values shared by equations and conditions.

    A caller evolving several Fourier modes may provide the cached
    scale-factor-only momentum context instead of rebuilding it for every
    equation stage.
    """

    tight_coupling_drag = _compute_tight_coupling_drag(
        collision_rate=float(background_scalars["collision_rate"]),
        k_value=float(k_value),
        tight_coupling_ratio=float(numerics.tight_coupling_ratio),
    )
    context: dict[str, Any] = dict(model_parameters)
    context.update(background_scalars)
    context["k"] = float(k_value)
    context["seed"] = _declared_runtime_seed(
        k_value=float(k_value),
        physical_params=physical_params,
        model_parameters=model_parameters,
    )
    context["a_initial"] = float(background_scalars["a"])
    context["eta_initial"] = float(eta_value)
    for name, value in _physical_runtime_scalars(physical_params).items():
        context.setdefault(name, float(value))
    context["sound_horizon"] = float(background_scalars["sound_horizon"])
    context["sound_speed_sq"] = float(background_scalars["sound_speed_sq"])
    context["collision_rate"] = float(background_scalars["collision_rate"])
    context["free_streaming"] = float(background_scalars["free_streaming"])
    context["tight_coupling_drag"] = float(tight_coupling_drag)
    context["tight_coupling_ratio"] = float(numerics.tight_coupling_ratio)
    if momentum_grid_context is None:
        momentum_grid_context = _declared_momentum_grid_context(
            perturbation_data,
            model_parameters=model_parameters,
            physical_params=physical_params,
            scale_factor=float(background_scalars["a"]),
        )
    context.update(momentum_grid_context)
    return context


def _compute_tight_coupling_drag(
    *,
    collision_rate: float | numpy.ndarray,
    k_value: float,
    tight_coupling_ratio: float,
) -> float | numpy.ndarray:
    """Return the diagnostic tight-coupling rate for declared contexts."""

    tight_coupling_cap = _tight_coupling_entry_rate(
        k_value=float(k_value),
        tight_coupling_ratio=float(tight_coupling_ratio),
    )
    collision_rate_array = numpy.asarray(collision_rate, dtype=float)
    drag = collision_rate_array / (
        1.0 + collision_rate_array / tight_coupling_cap
    )
    if drag.ndim == 0:
        return float(drag)
    return drag


def _nonuniform_gradient(
    values: numpy.ndarray,
    grid: numpy.ndarray,
) -> numpy.ndarray:
    """Return a three-point derivative on a strictly increasing grid."""

    samples = numpy.asarray(values, dtype=float)
    coordinates = numpy.asarray(grid, dtype=float)
    if samples.ndim != 1 or coordinates.ndim != 1:
        raise ValueError("Nonuniform derivatives require one-dimensional data")
    if samples.size != coordinates.size or samples.size < 2:
        raise ValueError("Nonuniform derivative data must have two samples")
    steps = numpy.diff(coordinates)
    if (
        not numpy.all(numpy.isfinite(samples))
        or not numpy.all(numpy.isfinite(coordinates))
        or numpy.any(steps <= 0.0)
    ):
        raise ValueError(
            "Nonuniform derivative grid must be finite and ordered"
        )
    if samples.size == 2:
        slope = (samples[1] - samples[0]) / steps[0]
        return numpy.asarray((slope, slope), dtype=float)

    derivative = numpy.empty_like(samples, dtype=float)
    left_step = float(steps[0])
    right_step = float(steps[1])
    left_span = left_step + right_step
    derivative[0] = (
        -(2.0 * left_step + right_step) * samples[0] / (left_step * left_span)
        + left_span * samples[1] / (left_step * right_step)
        - left_step * samples[2] / (right_step * left_span)
    )
    left_steps = steps[:-1]
    right_steps = steps[1:]
    spans = left_steps + right_steps
    derivative[1:-1] = (
        -right_steps * samples[:-2] / (left_steps * spans)
        + (right_steps - left_steps)
        * samples[1:-1]
        / (left_steps * right_steps)
        + left_steps * samples[2:] / (right_steps * spans)
    )
    left_step = float(steps[-2])
    right_step = float(steps[-1])
    right_span = left_step + right_step
    derivative[-1] = (
        right_step * samples[-3] / (left_step * right_span)
        - right_span * samples[-2] / (left_step * right_step)
        + (left_step + 2.0 * right_step)
        * samples[-1]
        / (right_step * right_span)
    )
    return derivative


def _tight_coupling_entry_rate(
    *,
    k_value: float,
    tight_coupling_ratio: float,
) -> float:
    """Return the collision rate that activates tight coupling."""

    return max(
        float(k_value) * float(tight_coupling_ratio),
        1.0e-12,
    )


def _tight_coupling_exit_rate(
    *,
    k_value: float,
    tight_coupling_ratio: float,
    exit_ratio: float = 0.1,
) -> float:
    """Return the collision rate below which tight coupling is disabled."""

    if not 0.0 < float(exit_ratio) < 1.0:
        raise ValueError("tight-coupling exit ratio must be in (0, 1)")
    return float(exit_ratio) * _tight_coupling_entry_rate(
        k_value=k_value,
        tight_coupling_ratio=tight_coupling_ratio,
    )


def _tight_coupling_is_active(
    *,
    active: bool,
    collision_rate: float,
    k_value: float,
    expansion_rate: float,
    tight_coupling_ratio: float,
    exit_ratio: float = 0.1,
) -> bool:
    """Require fast collisions relative to streaming and expansion.

    Small k alone cannot justify instantaneous collision equilibrium:
    expansion and evolving opacity remain dynamical on superhorizon modes.
    Both frequencies use the same conformal inverse-Mpc time convention.
    """

    if not numpy.isfinite(collision_rate) or collision_rate <= 0.0:
        return False
    if not numpy.isfinite(k_value) or not numpy.isfinite(expansion_rate):
        raise ValueError("Tight-coupling dynamical scales must be finite")
    dynamical_rate = max(abs(float(k_value)), abs(float(expansion_rate)))
    if active:
        return collision_rate > _tight_coupling_exit_rate(
            k_value=dynamical_rate,
            tight_coupling_ratio=tight_coupling_ratio,
            exit_ratio=exit_ratio,
        )
    return collision_rate >= _tight_coupling_entry_rate(
        k_value=dynamical_rate,
        tight_coupling_ratio=tight_coupling_ratio,
    )


class _BoundedRawGraphContext(MutableMapping):
    """Resolve raw graph rows on demand within a retained byte budget."""

    def __init__(self, base, execution_plan, eta_grid, *, cache_bytes):
        """Bind read-only graph inputs and a budget for computed rows."""

        self.base = base
        self.execution_plan = execution_plan
        self.eta_grid = eta_grid
        self.cache_limit = int(cache_bytes)
        if self.cache_limit < 0:
            raise ValueError("Raw graph cache budget must be nonnegative")
        self.cached_bytes = 0
        self._bindings = {}
        self._recipes = {}
        self._cache = OrderedDict()

    def __contains__(self, name):
        """Recognize evicted values without recomputing them."""

        return (
            name in self._bindings
            or name in self._cache
            or name in self.base
            or name in self._recipes
        )

    def __iter__(self):
        """Expose the same symbol inventory as an eager graph context."""

        return iter(
            dict.fromkeys((*self.base, *self._bindings, *self._recipes))
        )

    def __len__(self):
        """Count distinct input and declared symbols."""

        return sum(1 for _ in self)

    def __setitem__(self, name, value):
        """Keep explicit bindings independent of the computed row cache."""

        self._discard_cached(name)
        self._recipes.pop(name, None)
        self._bindings[name] = value

    def __delitem__(self, name):
        """Remove a local binding or recipe; input mappings stay untouched."""

        if name not in self._bindings and name not in self._recipes:
            raise KeyError(name)
        self._bindings.pop(name, None)
        self._recipes.pop(name, None)
        self._discard_cached(name)

    def _discard_cached(self, name):
        """Release one cached row and its accounted size."""

        entry = self._cache.pop(name, None)
        if entry is not None:
            self.cached_bytes -= entry[1]

    def bind_graph_step(self, step, value, *, derivative):
        """Save a declaration and retain its result when space permits."""

        name = step.output_name
        self._recipes[name] = (step, derivative)
        self._discard_cached(name)
        array = numpy.asarray(value)
        size = int(array.nbytes)
        if array.dtype.hasobject:
            size += sum(sys.getsizeof(item) for item in array.flat)
        while self._cache and self.cached_bytes + size > self.cache_limit:
            self._discard_cached(next(iter(self._cache)))
        if size <= self.cache_limit:
            self._cache[name] = (value, size)
            self.cached_bytes += size

    def __getitem__(self, name):
        """Recreate evicted graph rows without recursive Python calls."""

        if name in self._bindings:
            return self._bindings[name]
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name][0]
        if name in self.base:
            return self.base[name]
        if name not in self._recipes:
            raise KeyError(name)

        stack = [(name, 0, {})]
        active = {name}
        while stack:
            current, position, inputs = stack[-1]
            step, derivative = self._recipes[current]
            if derivative:
                dependencies = [step.variable]
                if self.eta_grid is None:
                    dependencies.append(step.slot_name)
                else:
                    coordinate = str(
                        step.wrt
                        or self.execution_plan.runtime_spec.evolution_variable
                    )
                    if (
                        coordinate
                        not in _LEGACY_DECLARED_EVOLUTION_COORDINATES
                    ):
                        dependencies.append(coordinate)
            else:
                dependencies = list(step.dependencies)
            dependencies = tuple(dict.fromkeys(dependencies))
            if position < len(dependencies):
                dependency = dependencies[position]
                if dependency in self._bindings:
                    inputs[dependency] = self._bindings[dependency]
                elif dependency in self._cache:
                    self._cache.move_to_end(dependency)
                    inputs[dependency] = self._cache[dependency][0]
                elif dependency in self.base:
                    inputs[dependency] = self.base[dependency]
                elif dependency in active:
                    raise ValueError(
                        "Declared raw graph contains a dependency cycle: "
                        + str(dependency)
                    )
                elif dependency in self._recipes:
                    active.add(dependency)
                    stack.append((dependency, 0, {}))
                    continue
                else:
                    raise KeyError(dependency)
                stack[-1] = (current, position + 1, inputs)
                continue

            one_step = SimpleNamespace(
                runtime_spec=self.execution_plan.runtime_spec,
                derivative_steps=(step,) if derivative else (),
                value_steps=() if derivative else (step,),
            )
            local = _resolve_declared_graph_context(
                dict(inputs),
                None,
                eta_grid=self.eta_grid,
                execution_plan=one_step,
            )
            value = local[current]
            self.bind_graph_step(step, value, derivative=derivative)
            stack.pop()
            active.remove(current)
            if not stack:
                return value
            parent, parent_position, parent_inputs = stack[-1]
            parent_inputs[current] = value
            stack[-1] = (parent, parent_position + 1, parent_inputs)
        raise KeyError(name)


class _BoundedScaledGraphContext(ScaledContext):
    """Recompute evicted declared values within a bounded retained cache."""

    def __init__(self, base, execution_plan, eta_grid, *, cache_bytes):
        """Bind immutable graph inputs and a byte budget for computed rows."""

        super().__init__(base, cache_base=False)
        self.execution_plan = execution_plan
        self.eta_grid = eta_grid
        self.cache_limit = int(cache_bytes)
        if self.cache_limit < 0:
            raise ValueError("Scaled graph cache budget must be nonnegative")
        self.cached_bytes = 0
        self._recipes = {}
        self._cached_sizes = OrderedDict()
        self._resolving = set()

    def __contains__(self, name):
        """Recognize previously computed values after their eviction."""

        if name in self._resolving:
            return False
        return super().__contains__(name) or name in self._recipes

    def __getitem__(self, name):
        """Recreate evicted values with an explicit dependency stack."""

        if name in self._resolving:
            raise KeyError(name)
        if dict.__contains__(self, name):
            if name in self._cached_sizes:
                self._cached_sizes.move_to_end(name)
            return super().__getitem__(name)
        if name in self.base:
            return super().__getitem__(name)
        if name not in self._recipes:
            raise KeyError(name)

        stack = [(name, 0, {})]
        active = {name}
        while stack:
            current, position, inputs = stack[-1]
            step, derivative = self._recipes[current]
            if derivative:
                dependencies = [step.variable]
                if self.eta_grid is None:
                    dependencies.append(step.slot_name)
                else:
                    coordinate = str(
                        step.wrt
                        or self.execution_plan.runtime_spec.evolution_variable
                    )
                    if (
                        coordinate
                        not in _LEGACY_DECLARED_EVOLUTION_COORDINATES
                    ):
                        dependencies.append(coordinate)
            else:
                dependencies = list(step.dependencies)
            dependencies = tuple(dict.fromkeys(dependencies))
            if position < len(dependencies):
                dependency = dependencies[position]
                if dict.__contains__(self, dependency):
                    if dependency in self._cached_sizes:
                        self._cached_sizes.move_to_end(dependency)
                    inputs[dependency] = ScaledArray.from_value(
                        dict.__getitem__(self, dependency)
                    )
                elif dependency in self.base:
                    inputs[dependency] = ScaledArray.from_value(
                        self.base[dependency]
                    )
                elif dependency in active:
                    raise ValueError(
                        "Declared scaled graph contains a dependency cycle: "
                        + str(dependency)
                    )
                elif dependency in self._recipes:
                    active.add(dependency)
                    stack.append((dependency, 0, {}))
                    continue
                else:
                    raise KeyError(dependency)
                stack[-1] = (current, position + 1, inputs)
                continue

            one_step = SimpleNamespace(
                runtime_spec=self.execution_plan.runtime_spec,
                derivative_steps=(step,) if derivative else (),
                value_steps=() if derivative else (step,),
            )
            self._resolving.add(current)
            try:
                local = _resolve_scaled_graph_context(
                    ScaledContext(ChainMap(inputs, self), cache_base=False),
                    one_step,
                    eta_grid=self.eta_grid,
                    retained_names={current},
                )
                value = local[current]
            finally:
                self._resolving.remove(current)
            self.bind_graph_step(step, value, derivative=derivative)
            stack.pop()
            active.remove(current)
            if not stack:
                return value
            parent, parent_position, parent_inputs = stack[-1]
            parent_inputs[current] = value
            stack[-1] = (parent, parent_position + 1, parent_inputs)
        raise KeyError(name)

    def pop(self, name, default=None):
        """Release a cached value while preserving its recomputation recipe."""

        value = dict.pop(self, name, default)
        self.cached_bytes -= self._cached_sizes.pop(name, 0)
        return value

    def bind_graph_step(self, step, value, *, derivative):
        """Record one resolved step and cache its value when space permits."""

        name = step.output_name
        value = ScaledArray.from_value(value)
        self._recipes[name] = (step, derivative)
        self.pop(name, None)
        mantissa = numpy.asarray(value.mantissa)
        exponent = numpy.asarray(value.exponent)
        size = int(mantissa.nbytes + exponent.nbytes)
        if exponent.dtype.hasobject:
            size += sum(sys.getsizeof(item) for item in exponent.flat)
        while (
            self._cached_sizes and self.cached_bytes + size > self.cache_limit
        ):
            self.pop(next(iter(self._cached_sizes)))
        if size <= self.cache_limit:
            dict.__setitem__(self, name, value)
            self._cached_sizes[name] = size
            self.cached_bytes += size


class _NativeScaledContext(Mapping[str, numpy.ndarray]):
    """Expose native float outputs lazily from a retained-exponent graph."""

    def __init__(self, context, names, shape):
        """Keep the physical grid and declared output inventory."""

        self.context = context
        self.names = tuple(dict.fromkeys(names))
        self.name_set = frozenset(self.names)
        self.shape = tuple(shape)

    def __contains__(self, name):
        """Check native shape without hiding graph dependency failures."""

        if name not in self.name_set or name not in self.context:
            return False
        values = self.context[name]
        if isinstance(values, ScaledArray):
            values = values.mantissa
        return numpy.shape(values) == self.shape

    def __getitem__(self, name):
        """Return a requested native history only at its output boundary."""

        if name not in self.name_set or name not in self.context:
            raise KeyError(name)
        values = physical_array(self.context[name])
        if values.shape != self.shape:
            raise KeyError(name)
        return numpy.array(values, copy=True)

    def __iter__(self):
        """Yield only symbols that resolve to histories on the native grid."""

        for name in self.names:
            if name in self.context:
                values = self.context[name]
                if isinstance(values, ScaledArray):
                    values = values.mantissa
                if numpy.shape(values) == self.shape:
                    yield name

    def __len__(self):
        """Count native-grid histories without retaining their arrays."""

        return sum(1 for _ in self)


def _resolve_scaled_graph_context(
    context: ScaledContext,
    execution_plan: _DeclaredGraphExecutionPlan,
    *,
    eta_grid: numpy.ndarray | None,
    allow_partial: bool = False,
    required_names: set[str] | None = None,
    retained_names: set[str] | None = None,
) -> ScaledContext:
    """Resolve every requested expression, releasing unneeded results."""

    needed = None if required_names is None else set(required_names)
    if needed is not None:
        changed = True
        while changed:
            previous = len(needed)
            for step in execution_plan.value_steps:
                if (
                    step.output_name in needed
                    and step.output_name not in context
                ):
                    needed.update(step.dependencies)
            for step in execution_plan.derivative_steps:
                if (
                    step.output_name in needed
                    and step.output_name not in context
                ):
                    needed.add(step.variable)
                    coordinate = str(
                        step.wrt
                        or execution_plan.runtime_spec.evolution_variable
                    )
                    if (
                        coordinate
                        not in _LEGACY_DECLARED_EVOLUTION_COORDINATES
                    ):
                        needed.add(coordinate)
            changed = len(needed) != previous
    pending_derivatives = [
        step
        for step in execution_plan.derivative_steps
        if needed is None or step.output_name in needed
    ]
    pending_values = [
        step
        for step in execution_plan.value_steps
        if needed is None or step.output_name in needed
    ]
    remaining_uses: dict[str, int] = {}
    generated: set[str] = set()
    completed: set[str] = set()

    def derivative_dependencies(step):
        """Include every symbol required by a derivative step."""

        dependencies = {step.variable}
        if eta_grid is None:
            dependencies.add(step.slot_name)
        else:
            coordinate = str(
                step.wrt or execution_plan.runtime_spec.evolution_variable
            )
            if coordinate not in _LEGACY_DECLARED_EVOLUTION_COORDINATES:
                dependencies.add(coordinate)
        return dependencies

    if retained_names is not None:
        for step in pending_derivatives:
            for name in derivative_dependencies(step):
                remaining_uses[name] = remaining_uses.get(name, 0) + 1
        for step in pending_values:
            for name in set(step.dependencies):
                remaining_uses[name] = remaining_uses.get(name, 0) + 1

    def complete_step(output_name, dependencies, produced):
        """Release graph-owned values after their final declared consumer."""

        if retained_names is None:
            return
        if produced:
            generated.add(output_name)
            completed.add(output_name)
        for name in set(dependencies):
            remaining_uses[name] -= 1
            if (
                remaining_uses[name] == 0
                and name in generated
                and name not in retained_names
            ):
                context.pop(name, None)
                generated.remove(name)
        if (
            output_name in generated
            and remaining_uses.get(output_name, 0) == 0
            and output_name not in retained_names
        ):
            context.pop(output_name, None)
            generated.remove(output_name)

    while pending_derivatives or pending_values:
        progress = False
        remaining_derivatives = []
        for step in pending_derivatives:
            dependencies = derivative_dependencies(step)
            if step.output_name in context or step.output_name in completed:
                complete_step(step.output_name, dependencies, False)
                continue
            if step.variable not in context:
                remaining_derivatives.append(step)
                continue
            if eta_grid is None:
                if step.slot_name not in context:
                    remaining_derivatives.append(step)
                    continue
                value = context[step.slot_name]
                if isinstance(context, _BoundedScaledGraphContext):
                    context.bind_graph_step(step, value, derivative=True)
                else:
                    context[step.output_name] = value
                complete_step(step.output_name, dependencies, True)
                progress = True
                continue
            coordinate = str(
                step.wrt or execution_plan.runtime_spec.evolution_variable
            )
            if (
                coordinate not in _LEGACY_DECLARED_EVOLUTION_COORDINATES
                and coordinate not in context
            ):
                remaining_derivatives.append(step)
                continue
            value = ScaledArray.from_value(context[step.variable])
            coordinate_rate = None
            if coordinate not in _LEGACY_DECLARED_EVOLUTION_COORDINATES:
                coordinate_history = numpy.asarray(
                    context[coordinate].as_float(), dtype=float
                )
                if coordinate_history.ndim == 0:
                    coordinate_history = numpy.full_like(
                        eta_grid, float(coordinate_history), dtype=float
                    )
                if coordinate_history.shape != eta_grid.shape:
                    raise ValueError(
                        "Declared coordinate history must match the eta grid"
                    )
                coordinate_rate = _nonuniform_gradient(
                    coordinate_history, eta_grid
                )
                if not numpy.all(numpy.isfinite(coordinate_rate)) or numpy.any(
                    numpy.abs(coordinate_rate) <= 1.0e-12
                ):
                    raise ValueError("Declared coordinate history is singular")
            for _ in range(int(step.order)):
                value = scaled_gradient(value, eta_grid)
                if coordinate_rate is not None:
                    value = value / ScaledArray(coordinate_rate)
            if isinstance(context, _BoundedScaledGraphContext):
                context.bind_graph_step(step, value, derivative=True)
            else:
                context[step.output_name] = value
            complete_step(step.output_name, dependencies, True)
            progress = True
        remaining_values = []
        for step in pending_values:
            if step.output_name in context or step.output_name in completed:
                complete_step(step.output_name, step.dependencies, False)
                continue
            if any(name not in context for name in step.dependencies):
                remaining_values.append(step)
                continue
            value = compile_scaled_expression(
                str(step.compiled_expression.expression)
            )(context)
            if isinstance(context, _BoundedScaledGraphContext):
                context.bind_graph_step(step, value, derivative=False)
            else:
                context[step.output_name] = value
            complete_step(step.output_name, step.dependencies, True)
            progress = True
        if not progress:
            if allow_partial:
                return context
            missing = sorted(
                [step.output_name for step in remaining_derivatives]
                + [step.output_name for step in remaining_values]
            )
            raise ValueError(
                "Declared scaled context could not resolve: "
                + ", ".join(missing)
            )
        pending_derivatives = remaining_derivatives
        pending_values = remaining_values
    return context


def _resolve_declared_graph_context(
    context: MutableMapping[str, Any],
    perturbation_data: Any,
    *,
    allow_partial: bool = False,
    eta_grid: numpy.ndarray | None,
    execution_plan: _DeclaredGraphExecutionPlan | None,
    suppressed_outputs: Mapping[str, Any] | None = None,
    required_names: set[str] | None = None,
) -> MutableMapping[str, Any]:
    """Resolve derivative symbols, derived expressions, and relations."""

    if execution_plan is None:
        execution_plan = _compile_declared_graph_execution_plan(
            perturbation_data
        )
    runtime_spec = execution_plan.runtime_spec

    if required_names is not None and eta_grid is None:
        unresolved = False
        for step in execution_plan.derivative_steps:
            if step.output_name not in required_names:
                continue
            if step.output_name in context:
                continue
            slot_index = runtime_spec.state_index_by_key.get(
                (step.variable, step.wrt, int(step.order))
            )
            if slot_index is None or step.slot_name not in context:
                unresolved = True
                continue
            value = context[step.slot_name]
            if isinstance(context, _BoundedRawGraphContext):
                context.bind_graph_step(step, value, derivative=True)
            else:
                context[step.output_name] = value
        with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for step in execution_plan.value_steps:
                if step.output_name not in required_names:
                    continue
                if (
                    suppressed_outputs is not None
                    and step.output_name in suppressed_outputs
                ):
                    context[step.output_name] = suppressed_outputs[
                        step.output_name
                    ]
                    continue
                if step.output_name in context:
                    continue
                if any(
                    dependency not in context
                    for dependency in step.dependencies
                ):
                    unresolved = True
                    break
                value = _evaluate_compiled_expression_noerr(
                    step.compiled_expression, context
                )
                if isinstance(context, _BoundedRawGraphContext):
                    context.bind_graph_step(step, value, derivative=False)
                else:
                    context[step.output_name] = value
        if not unresolved:
            return context

    pending_derivatives = list(execution_plan.derivative_steps)
    pending_values = list(execution_plan.value_steps)
    while pending_derivatives or pending_values:
        progress = False
        next_derivatives: list[_DeclaredDerivativeStep] = []
        for step in pending_derivatives:
            if (
                required_names is not None
                and step.output_name not in required_names
            ):
                continue
            target_name = step.variable
            if step.output_name in context:
                continue
            if target_name not in context:
                next_derivatives.append(step)
                continue
            target_value = context[target_name]
            derivative_order = int(step.order)
            if eta_grid is None:
                slot_index = runtime_spec.state_index_by_key.get(
                    (target_name, step.wrt, derivative_order)
                )
                if slot_index is None or step.slot_name not in context:
                    next_derivatives.append(step)
                    continue
                value = context[step.slot_name]
                if isinstance(context, _BoundedRawGraphContext):
                    context.bind_graph_step(step, value, derivative=True)
                else:
                    context[step.output_name] = value
                progress = True
                continue
            coordinate_name = str(step.wrt or runtime_spec.evolution_variable)
            derivative_value = numpy.asarray(target_value, dtype=float)
            if coordinate_name in _LEGACY_DECLARED_EVOLUTION_COORDINATES:
                coordinate_history = numpy.asarray(eta_grid, dtype=float)
            else:
                if coordinate_name not in context:
                    next_derivatives.append(step)
                    continue
                coordinate_history = numpy.asarray(
                    context[coordinate_name],
                    dtype=float,
                )
                if coordinate_history.ndim == 0:
                    coordinate_history = numpy.full_like(
                        eta_grid,
                        float(coordinate_history),
                        dtype=float,
                    )
                if coordinate_history.shape != eta_grid.shape:
                    raise ValueError(
                        "Declared coordinate history must match the eta "
                        f"grid for derivative symbol '{step.output_name}'."
                    )
            for _ in range(derivative_order):
                derivative_eta = _nonuniform_gradient(
                    derivative_value,
                    eta_grid,
                )
                if coordinate_name in _LEGACY_DECLARED_EVOLUTION_COORDINATES:
                    derivative_value = derivative_eta
                    continue
                coordinate_rate = _nonuniform_gradient(
                    coordinate_history,
                    eta_grid,
                )
                if not numpy.all(numpy.isfinite(coordinate_rate)):
                    raise ValueError(
                        "Declared coordinate history produced non-finite "
                        f"rates for derivative symbol '{step.output_name}'."
                    )
                if numpy.any(numpy.abs(coordinate_rate) <= 1.0e-12):
                    raise ValueError(
                        "Declared coordinate history is singular for "
                        f"derivative symbol '{step.output_name}'."
                    )
                derivative_value = derivative_eta / coordinate_rate
            if isinstance(context, _BoundedRawGraphContext):
                context.bind_graph_step(
                    step, derivative_value, derivative=True
                )
            else:
                context[step.output_name] = derivative_value
            progress = True

        next_values: list[_DeclaredValueStep] = []
        with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for step in pending_values:
                if (
                    required_names is not None
                    and step.output_name not in required_names
                ):
                    continue
                if (
                    suppressed_outputs is not None
                    and step.output_name in suppressed_outputs
                ):
                    context[step.output_name] = suppressed_outputs[
                        step.output_name
                    ]
                    progress = True
                    continue
                if step.output_name in context:
                    continue
                missing = [
                    dependency
                    for dependency in step.dependencies
                    if dependency not in context
                ]
                if missing:
                    next_values.append(step)
                    continue
                value = _evaluate_compiled_expression_noerr(
                    step.compiled_expression, context
                )
                if isinstance(context, _BoundedRawGraphContext):
                    context.bind_graph_step(step, value, derivative=False)
                else:
                    context[step.output_name] = value
                progress = True

        if progress:
            pending_derivatives = next_derivatives
            pending_values = next_values
            continue
        if allow_partial:
            return context
        pending_names = sorted(
            [step.output_name for step in next_derivatives]
            + [step.output_name for step in next_values]
        )
        pending_str = ", ".join(pending_names)
        raise ValueError(
            "Declared CMB graph references unresolved symbol(s): "
            f"{pending_str}"
        )
    return context


def _resolve_declared_graph_context_ordered(
    context: dict[str, Any],
    perturbation_data: Any,
    *,
    allow_partial: bool,
    eta_grid: numpy.ndarray | None,
    execution_plan: _DeclaredGraphExecutionPlan,
    derivative_steps: tuple[_DeclaredDerivativeStep, ...] = (),
    value_steps: tuple[_DeclaredValueStep, ...] = (),
    suppressed_outputs: Mapping[str, Any] | None = None,
    use_compiled_program: bool = False,
    compiled_value_program: Any | None = None,
) -> dict[str, Any]:
    """Resolve a prepared dependency order without pending-round scans."""

    runtime_spec = execution_plan.runtime_spec
    unresolved = False
    for step in derivative_steps:
        if step.output_name in context:
            continue
        slot_index = runtime_spec.state_index_by_key.get(
            (step.variable, step.wrt, int(step.order))
        )
        if eta_grid is None:
            if slot_index is None or step.slot_name not in context:
                unresolved = True
                continue
            context[step.output_name] = context[step.slot_name]
            continue

        if step.variable not in context:
            unresolved = True
            continue
        coordinate_name = str(step.wrt or runtime_spec.evolution_variable)
        derivative_value = numpy.asarray(context[step.variable], dtype=float)
        if coordinate_name in _LEGACY_DECLARED_EVOLUTION_COORDINATES:
            coordinate_history = numpy.asarray(eta_grid, dtype=float)
        else:
            if coordinate_name not in context:
                unresolved = True
                continue
            coordinate_history = numpy.asarray(
                context[coordinate_name],
                dtype=float,
            )
            if coordinate_history.ndim == 0:
                coordinate_history = numpy.full_like(
                    eta_grid,
                    float(coordinate_history),
                    dtype=float,
                )
            if coordinate_history.shape != eta_grid.shape:
                raise ValueError(
                    "Declared coordinate history must match the eta grid "
                    f"for derivative symbol '{step.output_name}'."
                )
        for _ in range(int(step.order)):
            derivative_eta = _nonuniform_gradient(
                derivative_value,
                eta_grid,
            )
            if coordinate_name in _LEGACY_DECLARED_EVOLUTION_COORDINATES:
                derivative_value = derivative_eta
                continue
            coordinate_rate = _nonuniform_gradient(
                coordinate_history,
                eta_grid,
            )
            if not numpy.all(numpy.isfinite(coordinate_rate)):
                raise ValueError(
                    "Declared coordinate history produced non-finite rates "
                    f"for derivative symbol '{step.output_name}'."
                )
            if numpy.any(numpy.abs(coordinate_rate) <= 1.0e-12):
                raise ValueError(
                    "Declared coordinate history is singular for derivative "
                    f"symbol '{step.output_name}'."
                )
            derivative_value = derivative_eta / coordinate_rate
        context[step.output_name] = derivative_value

    if use_compiled_program and value_steps:
        suppressed = dict(suppressed_outputs or {})
        context.update(suppressed)
        if compiled_value_program is None:
            value_specs = tuple(
                (
                    str(step.output_name),
                    str(step.compiled_expression.expression),
                )
                for step in value_steps
            )
            compiled_value_program = _compile_ordered_context_program(
                value_specs,
                tuple(
                    output_name
                    for output_name in execution_plan.relation_target_names
                    if output_name
                    in {step.output_name for step in value_steps}
                ),
            )
        try:
            compiled_value_program(context, suppressed)
        except (NameError, ValueError):
            return _resolve_declared_graph_context(
                context,
                perturbation_data,
                allow_partial=allow_partial,
                eta_grid=eta_grid,
                execution_plan=execution_plan,
                suppressed_outputs=suppressed_outputs,
            )
        return context

    with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for step in value_steps:
            if (
                suppressed_outputs is not None
                and step.output_name in suppressed_outputs
            ):
                context[step.output_name] = suppressed_outputs[
                    step.output_name
                ]
                continue
            if (
                step.output_name in context
                and step.output_name
                not in execution_plan.relation_target_names
            ):
                continue
            if any(
                dependency not in context for dependency in step.dependencies
            ):
                unresolved = True
                continue
            context[step.output_name] = _evaluate_compiled_expression_noerr(
                step.compiled_expression,
                context,
            )

    if not unresolved:
        return context
    return _resolve_declared_graph_context(
        context,
        perturbation_data,
        allow_partial=allow_partial,
        eta_grid=eta_grid,
        execution_plan=execution_plan,
        suppressed_outputs=suppressed_outputs,
    )


def _evaluate_declared_initial_state(
    *,
    perturbation_data: Any,
    execution_plan: _DeclaredGraphExecutionPlan,
    base_context: Mapping[str, Any],
    fixed_state_values: Mapping[tuple[str, str, int], float] | None = None,
) -> tuple[numpy.ndarray, tuple[tuple[str, str, int], ...]]:
    """Return the initial state vector for one Fourier mode.

    ``fixed_state_values`` supplies an algebraic initial-surface solution for
    selected state slots.  The remaining declared conditions are still
    evaluated in dependency order, so conditions coupled to a solved metric
    value observe the same state that enters evolution.
    """

    runtime_spec = execution_plan.runtime_spec
    state_vector = numpy.zeros(len(runtime_spec.state_slots), dtype=float)
    assigned_targets: list[tuple[str, str, int]] = []
    context = dict(base_context)
    condition_entries = execution_plan.start_condition_entries
    declared_target_keys = {
        (
            str(entry.target.variable),
            str(entry.target.wrt),
            int(entry.target.order),
        )
        for entry in condition_entries
    }
    fixed_values = {
        (str(variable), str(wrt), int(order)): float(value)
        for (variable, wrt, order), value in (fixed_state_values or {}).items()
    }
    unknown_fixed_targets = sorted(set(fixed_values) - declared_target_keys)
    if unknown_fixed_targets:
        raise ValueError(
            "Declared initial-state constraint solve targeted an undeclared "
            f"slot: {unknown_fixed_targets[0]}"
        )
    if not numpy.all(numpy.isfinite(tuple(fixed_values.values()))):
        raise ValueError(
            "Declared initial-state constraint solve produced non-finite "
            "fixed values"
        )
    pending = list(condition_entries)
    while pending:
        context = _resolve_declared_graph_context(
            context,
            perturbation_data,
            allow_partial=True,
            eta_grid=None,
            execution_plan=execution_plan,
        )
        progress = False
        next_round: list[Any] = []
        for entry in pending:
            target_key = (
                str(entry.target.variable),
                str(entry.target.wrt),
                int(entry.target.order),
            )
            if target_key in fixed_values:
                value = fixed_values[target_key]
            else:
                missing = [
                    dependency
                    for dependency in entry.dependencies
                    if dependency not in context
                ]
                if missing:
                    next_round.append(entry)
                    continue
                value = _coerce_numeric_scalar(
                    evaluate_compiled_expression(
                        entry.compiled_expression,
                        context,
                    ),
                    name=f"condition '{entry.name}'",
                )
            state_index = runtime_spec.state_index_by_key[target_key]
            state_vector[state_index] = value
            assigned_targets.append(target_key)
            if int(entry.target.order) == 0:
                context[str(entry.target.variable)] = value
            else:
                context[
                    "__d"
                    f"{int(entry.target.order)}_"
                    f"{entry.target.variable}_"
                    f"{entry.target.wrt}"
                ] = value
            progress = True
        if not progress and next_round:
            pending_names = ", ".join(entry.name for entry in next_round)
            raise ValueError(
                "Declared CMB start conditions could not be resolved: "
                f"{pending_names}"
            )
        pending = next_round
    _resolve_declared_graph_context(
        context,
        perturbation_data,
        allow_partial=True,
        eta_grid=None,
        execution_plan=execution_plan,
    )
    return state_vector, tuple(assigned_targets)


_GENERATED_SCALAR_INITIAL_CONSTRAINT_TOLERANCE = 1.0e-2
_SCALAR_EINSTEIN_RESIDUAL_NAMES = (
    "einstein_energy_residual",
    "einstein_momentum_residual",
    "einstein_shear_residual",
)


def _scalar_einstein_constraint_metrics(
    context: Mapping[str, Any],
    residual_name: str,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Return dimensionally matched terms and normalized residual metrics.

    Each constraint is normalized by the sum of the magnitudes of every term
    in its declared equation.  This retains the units of the residual while
    avoiding an arbitrary dimensionless floor in a physical comparison.
    """

    if residual_name not in _SCALAR_EINSTEIN_RESIDUAL_NAMES:
        raise ValueError(
            "Unknown scalar Einstein residual: " f"{residual_name}"
        )
    if residual_name not in context:
        raise ValueError(
            "Scalar Einstein residual is missing from its context: "
            f"{residual_name}"
        )

    stable_shear_closure = False
    try:
        if isinstance(context, ScaledContext):
            acoustic_k_sq = context["acoustic_k_sq"]
            gravity = context["einstein_gravity_strength"]
            if residual_name == "einstein_energy_residual":
                scaled_terms = {
                    "metric_laplacian": acoustic_k_sq * context["Phi"],
                    "metric_expansion": (
                        3.0
                        * context["Hconf"]
                        * context["metric_momentum_constraint"]
                    ),
                    "density_source": (
                        1.5 * gravity * context["total_density_source"]
                    ),
                }
            elif residual_name == "einstein_momentum_residual":
                scaled_terms = {
                    "metric_momentum": (
                        acoustic_k_sq * context["metric_momentum_constraint"]
                    ),
                    "momentum_source": (
                        -1.5 * gravity * context["total_momentum_source"]
                    ),
                }
            else:
                stable_shear_closure = {
                    "metric_constraint_scale",
                    "metric_shear_correction",
                }.issubset(context)
                metric_shear = (
                    context["metric_constraint_scale"]
                    * context["metric_shear_correction"]
                    if stable_shear_closure
                    else acoustic_k_sq * (context["Phi"] - context["Psi"])
                )
                scaled_terms = {
                    "metric_shear": metric_shear,
                    "shear_source": (
                        -3.0 * gravity * context["total_shear_source"]
                    ),
                }
            term_values = {
                name: physical_array(value)
                for name, value in scaled_terms.items()
            }
        else:
            acoustic_k_sq = numpy.asarray(
                context["acoustic_k_sq"], dtype=float
            )
            gravity = numpy.asarray(
                context["einstein_gravity_strength"],
                dtype=float,
            )
            if residual_name == "einstein_energy_residual":
                term_values = {
                    "metric_laplacian": acoustic_k_sq
                    * numpy.asarray(context["Phi"], dtype=float),
                    "metric_expansion": 3.0
                    * numpy.asarray(context["Hconf"], dtype=float)
                    * numpy.asarray(
                        context["metric_momentum_constraint"],
                        dtype=float,
                    ),
                    "density_source": 1.5
                    * gravity
                    * numpy.asarray(
                        context["total_density_source"], dtype=float
                    ),
                }
            elif residual_name == "einstein_momentum_residual":
                term_values = {
                    "metric_momentum": acoustic_k_sq
                    * numpy.asarray(
                        context["metric_momentum_constraint"],
                        dtype=float,
                    ),
                    "momentum_source": -1.5
                    * gravity
                    * numpy.asarray(
                        context["total_momentum_source"],
                        dtype=float,
                    ),
                }
            else:
                stable_shear_closure = {
                    "metric_constraint_scale",
                    "metric_shear_correction",
                }.issubset(context)
                if stable_shear_closure:
                    metric_shear = numpy.asarray(
                        context["metric_constraint_scale"],
                        dtype=float,
                    ) * numpy.asarray(
                        context["metric_shear_correction"],
                        dtype=float,
                    )
                else:
                    metric_shear = acoustic_k_sq * (
                        numpy.asarray(context["Phi"], dtype=float)
                        - numpy.asarray(context["Psi"], dtype=float)
                    )
                term_values = {
                    "metric_shear": metric_shear,
                    "shear_source": -3.0
                    * gravity
                    * numpy.asarray(
                        context["total_shear_source"], dtype=float
                    ),
                }
    except KeyError as error:
        # A hand-authored diagnostic can still be validated with its declared
        # residual alone.  Generated scalar contracts have a complete source
        # closure and must fail loudly if any term disappears; using the
        # residual itself as its normalization would make the audit
        # tautological.
        if strict:
            missing_name = str(error.args[0]) if error.args else "unknown"
            raise ConstraintViolationError(
                "Generated scalar Einstein constraint omitted its declared "
                f"term '{missing_name}' for {residual_name}",
                context={
                    "residual": residual_name,
                    "missing_term": missing_name,
                },
            ) from error
        residual_values = physical_array(context[residual_name])
        scale = numpy.maximum(
            numpy.abs(residual_values),
            numpy.finfo(float).tiny,
        )
        return {
            "residual_values": residual_values,
            "normalized_values": numpy.abs(residual_values) / scale,
            "normalization_scale": scale,
            "term_values": {"declared_residual": residual_values},
            "normalization_source": "residual_magnitude_fallback",
        }

    residual_values = physical_array(context[residual_name])
    arrays = numpy.broadcast_arrays(residual_values, *term_values.values())
    residual_values = arrays[0]
    term_values = {
        name: arrays[index + 1] for index, name in enumerate(term_values)
    }
    if residual_name == "einstein_shear_residual" and stable_shear_closure:
        residual_values = sum(term_values.values())
    normalization_scale = numpy.maximum(
        sum(numpy.abs(values) for values in term_values.values()),
        numpy.finfo(float).tiny,
    )
    return {
        "residual_values": residual_values,
        "normalized_values": numpy.abs(residual_values) / normalization_scale,
        "normalization_scale": normalization_scale,
        "term_values": term_values,
        "normalization_source": "sum_abs_declared_einstein_terms",
    }


def _solve_generated_scalar_initial_einstein_surface(
    *,
    perturbation_data: Any,
    context: Mapping[str, Any],
    k_value: float,
) -> dict[str, Any]:
    """Solve the coupled scalar Einstein surface for one initial context.

    The three algebraic unknowns are the observable curvature potential,
    metric momentum combination, and lapse potential.  Generated closures
    represent the latter two in the state graph; the caller binds the solved
    curvature value back to its gauge-specific state slot and re-evaluates
    the coupled start conditions.
    """

    manifest_summary = getattr(perturbation_data, "manifest_summary", {}) or {}
    if not manifest_summary.get("generated_scalar_hierarchy"):
        return {}
    required_names = (
        "acoustic_k_sq",
        "Hconf",
        "einstein_gravity_strength",
        "total_density_source",
        "total_momentum_source",
        "total_shear_source",
    )
    missing_names = tuple(
        name for name in required_names if name not in context
    )
    if missing_names:
        raise ConstraintViolationError(
            "Generated scalar initial data cannot form the coupled Einstein "
            "constraint system",
            context={
                "gauge": str(getattr(perturbation_data, "gauge", "")),
                "k": float(k_value),
                "missing_terms": missing_names,
            },
        )
    acoustic_k_sq = float(context["acoustic_k_sq"])
    if not numpy.isfinite(acoustic_k_sq) or acoustic_k_sq <= 0.0:
        raise ConstraintViolationError(
            "Generated scalar initial data require a positive finite k^2 "
            "constraint scale",
            context={
                "gauge": str(getattr(perturbation_data, "gauge", "")),
                "k": float(k_value),
                "acoustic_k_sq": acoustic_k_sq,
            },
        )
    hconf = float(context["Hconf"])
    gravity = float(context["einstein_gravity_strength"])
    density = float(context["total_density_source"])
    momentum = float(context["total_momentum_source"])
    shear = float(context["total_shear_source"])
    coefficients = numpy.asarray(
        (
            (acoustic_k_sq, 3.0 * hconf, 0.0),
            (0.0, acoustic_k_sq, 0.0),
            (acoustic_k_sq, 0.0, -acoustic_k_sq),
        ),
        dtype=float,
    )
    source_terms = numpy.asarray(
        (
            -1.5 * gravity * density,
            1.5 * gravity * momentum,
            3.0 * gravity * shear,
        ),
        dtype=float,
    )
    if not numpy.all(numpy.isfinite(coefficients)) or not numpy.all(
        numpy.isfinite(source_terms)
    ):
        raise NonFiniteEvolutionError(
            "Generated scalar initial Einstein system contains non-finite "
            f"terms at k={k_value}",
            context={
                "gauge": str(getattr(perturbation_data, "gauge", "")),
                "k": float(k_value),
            },
        )
    try:
        solution = numpy.linalg.solve(coefficients, source_terms)
    except numpy.linalg.LinAlgError as error:
        raise ConstraintViolationError(
            "Generated scalar initial Einstein system is singular",
            context={
                "gauge": str(getattr(perturbation_data, "gauge", "")),
                "k": float(k_value),
            },
        ) from error
    if not numpy.all(numpy.isfinite(solution)):
        raise NonFiniteEvolutionError(
            "Generated scalar initial Einstein system produced non-finite "
            f"metric values at k={k_value}",
            context={
                "gauge": str(getattr(perturbation_data, "gauge", "")),
                "k": float(k_value),
            },
        )
    return {
        "Phi": float(solution[0]),
        "metric_momentum_constraint": float(solution[1]),
        "Psi": float(solution[2]),
        "coefficient_matrix": coefficients,
        "source_terms": source_terms,
    }


def _validate_generated_scalar_initial_constraints(
    *,
    perturbation_data: Any,
    context: Mapping[str, Any],
    k_value: float,
) -> dict[str, dict[str, Any]]:
    """Validate and record generated scalar Einstein initial conditions."""

    manifest_summary = getattr(perturbation_data, "manifest_summary", {}) or {}
    if not manifest_summary.get("generated_scalar_hierarchy"):
        return {}

    tolerance = _GENERATED_SCALAR_INITIAL_CONSTRAINT_TOLERANCE
    diagnostics: dict[str, dict[str, Any]] = {}
    for residual_name in _SCALAR_EINSTEIN_RESIDUAL_NAMES:
        if residual_name not in context:
            continue
        metrics = _scalar_einstein_constraint_metrics(
            context,
            residual_name,
            strict=bool(
                (
                    getattr(
                        perturbation_data,
                        "manifest_summary",
                        {},
                    )
                    or {}
                )
                .get("generated_scalar_source_closure", {})
                .get("status")
                == "validated"
            ),
        )
        residual_values = numpy.asarray(
            metrics["residual_values"],
            dtype=float,
        )
        normalized_values = numpy.asarray(
            metrics["normalized_values"],
            dtype=float,
        )
        normalization_scale = numpy.asarray(
            metrics["normalization_scale"],
            dtype=float,
        )
        if residual_values.ndim != 0:
            raise ValueError(
                "Generated scalar initial Einstein diagnostics must be "
                f"scalar values: {residual_name} at k={k_value}"
            )
        normalized_residual = float(normalized_values)
        term_values = {
            name: float(numpy.asarray(value, dtype=float))
            for name, value in metrics["term_values"].items()
        }
        diagnostic = {
            "absolute_residual": abs(float(residual_values)),
            "normalized_residual": normalized_residual,
            "normalization_scale": float(normalization_scale),
            "normalization_terms": term_values,
            "normalization_source": str(metrics["normalization_source"]),
            "tolerance": float(tolerance),
            "tolerance_provenance": "generated_initial_fixed_normalized",
        }
        if not numpy.isfinite(normalized_residual):
            raise NonFiniteEvolutionError(
                "Generated scalar initial data produced non-finite Einstein "
                f"diagnostics for {residual_name} at k={k_value}",
                context={
                    "gauge": str(getattr(perturbation_data, "gauge", "")),
                    "k": float(k_value),
                    "residual": residual_name,
                    **diagnostic,
                },
            )
        if normalized_residual > tolerance:
            raise ConstraintViolationError(
                "Generated scalar initial data violate the Einstein "
                f"constraints for {residual_name} at k={k_value} "
                f"({normalized_residual} > {tolerance})",
                context={
                    "gauge": str(getattr(perturbation_data, "gauge", "")),
                    "k": float(k_value),
                    "residual": residual_name,
                    **diagnostic,
                },
            )
        diagnostics[residual_name] = diagnostic

    for operator_name, operator_entry in (
        getattr(perturbation_data, "collision_operators", {}) or {}
    ).items():
        exact_form = getattr(operator_entry, "exact_form", None)
        if exact_form is None or not bool(exact_form.fast_manifold):
            continue
        compiled_expression = getattr(
            operator_entry,
            "compiled_expression",
            None,
        )
        if compiled_expression is None:
            continue
        collision_value = float(
            _evaluate_compiled_expression_noerr(
                compiled_expression,
                context,
            )
        )
        if not numpy.isfinite(collision_value):
            raise ValueError(
                "Generated scalar initial collision constraint produced "
                f"non-finite values for {operator_name} at k={k_value}"
            )
        collision_rate = abs(float(context.get("collision_rate", 0.0)))
        if collision_rate <= 1.0e-12:
            continue
        collision_tolerance = 1.0e-8 * max(1.0, collision_rate)
        if abs(collision_value) > collision_tolerance:
            raise ValueError(
                "Generated scalar initial collision constraint exceeded "
                f"tolerance for {operator_name} at k={k_value} "
                f"({abs(collision_value)} > {collision_tolerance})"
            )
    return diagnostics


def _validate_generated_vector_initial_constraints(
    *,
    perturbation_data: Any,
    context: Mapping[str, Any],
    k_value: float,
) -> None:
    """Raise when generated vector initial data violate their constraint.

    The vector momentum constraint is numerically cancellation-dominated at
    early times because the regular photon and neutrino heat fluxes nearly
    cancel. The robust diagnostic is therefore the residual on the underlying
    momentum-source surface rather than the ratio between two nearly cancelled
    sigma amplitudes.
    """

    manifest_summary = getattr(perturbation_data, "manifest_summary", {}) or {}
    if not manifest_summary.get("generated_vector_hierarchy"):
        return
    residual_name = "vector_einstein_momentum_residual"
    required_names = {
        "a",
        "acoustic_k_sq",
        "einstein_gravity_strength",
        "q_gamma_vector",
        "q_nu_vector",
        "sigma_vector",
        "v_b_vector",
        "vector_neutrino_density",
        "vector_total_momentum_source",
        "Omega_b0",
        "Omega_gamma0",
    }
    if residual_name not in context or not required_names.issubset(context):
        return

    scale_factor = max(abs(float(context["a"])), 1.0e-30)
    radiation_scale_factor = scale_factor * scale_factor
    source_scale = (
        abs(float(context["Omega_b0"]) * float(context["v_b_vector"]))
        / scale_factor
        + abs(
            float(context["Omega_gamma0"]) * float(context["q_gamma_vector"])
        )
        / radiation_scale_factor
        + abs(
            float(context["vector_neutrino_density"])
            * float(context["q_nu_vector"])
        )
        / radiation_scale_factor
    )
    if "Omega_c0" in context and "v_c_vector" in context:
        source_scale += (
            abs(float(context["Omega_c0"]) * float(context["v_c_vector"]))
            / scale_factor
        )

    gravity_strength = max(
        abs(float(context["einstein_gravity_strength"])),
        1.0e-30,
    )
    constrained_momentum_source = (
        float(context["acoustic_k_sq"]) * float(context["sigma_vector"])
    ) / (6.0 * gravity_strength)
    residual_source = abs(
        float(context["vector_total_momentum_source"])
        - constrained_momentum_source
    )
    normalized_residual = residual_source / max(source_scale, 1.0)
    if not numpy.isfinite(normalized_residual):
        raise ValueError(
            "Generated vector initial data produced non-finite Einstein "
            f"diagnostics for {residual_name} at k={k_value}"
        )
    tolerance = 2.0e-2
    if normalized_residual > tolerance:
        raise ValueError(
            "Generated vector initial data violate the Einstein "
            f"constraint for {residual_name} at k={k_value} "
            f"({normalized_residual} > {tolerance})"
        )


def _validate_generated_tensor_initial_constraints(
    *,
    perturbation_data: Any,
    context: Mapping[str, Any],
    k_value: float,
) -> None:
    """Raise when generated tensor data violate their regular series."""

    manifest_summary = getattr(perturbation_data, "manifest_summary", {}) or {}
    if not manifest_summary.get("generated_tensor_hierarchy"):
        return

    denominator = float(context["tensor_initial_series_denominator"])
    metric_series = (
        5.0
        * float(context["acoustic_k_sq"])
        * float(context["eta"])
        * float(context["h_tensor"])
        / denominator
    )
    neutrino_series = (
        4.0
        * float(context["acoustic_k_sq"])
        * float(context["eta"])
        * float(context["eta"])
        * float(context["h_tensor"])
        / (3.0 * denominator)
    )
    collision_series = (32.0 / 45.0) * float(context["h_tensor_tau"])
    residual_specs = (
        (
            "tensor_initial_metric_residual",
            max(abs(float(context["h_tensor_tau"])), abs(metric_series)),
        ),
        (
            "tensor_initial_neutrino_residual",
            max(abs(float(context["pi_nu_tensor"])), abs(neutrino_series)),
        ),
        (
            "tensor_initial_collision_residual",
            max(
                abs(
                    float(context["collision_rate"])
                    * float(context["pi_gamma_tensor"])
                ),
                abs(collision_series),
            ),
        ),
    )
    tolerance = 1.0e-8
    for residual_name, scale in residual_specs:
        if residual_name not in context:
            raise ValueError(
                "Generated tensor initial data omitted declared constraint "
                f"{residual_name} at k={k_value}"
            )
        normalized_residual = abs(float(context[residual_name])) / max(
            float(scale),
            1.0e-30,
        )
        if not numpy.isfinite(normalized_residual):
            raise ValueError(
                "Generated tensor initial data produced non-finite "
                f"diagnostics for {residual_name} at k={k_value}"
            )
        if normalized_residual > tolerance:
            raise ValueError(
                "Generated tensor initial data violate the regular-series "
                f"constraint for {residual_name} at k={k_value} "
                f"({normalized_residual} > {tolerance})"
            )
