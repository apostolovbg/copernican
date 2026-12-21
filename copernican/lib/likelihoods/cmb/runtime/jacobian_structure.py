"""Conservative declared dependencies for normalized affine Jacobians."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import numpy
from scipy.sparse import csc_matrix

from ....model_adapter import _ALLOWED_CONSTANTS, _ALLOWED_MATH_FUNCS

_MAX_DECLARED_JACOBIAN_ENTRIES = 2_000_000
_PROBE_COLUMNS_PER_BATCH = 48


@dataclass(frozen=True, slots=True)
class DeclaredJacobianStructure:
    """Immutable row support and independent probe groups for one graph."""

    state_count: int
    rows: numpy.ndarray
    columns: numpy.ndarray
    groups: numpy.ndarray
    group_count: int


def _declared_dependencies(expression: Any) -> tuple[str, ...] | None:
    """Reject missing or inconsistent expression dependency metadata."""

    if expression is None or not hasattr(expression, "dependencies"):
        return None
    source = getattr(expression, "expression", None)
    if not isinstance(source, str):
        return None
    try:
        tree = ast.parse(source, mode="eval")
        declared = tuple(str(name) for name in expression.dependencies)
    except (SyntaxError, TypeError, ValueError):
        return None
    allowed = set(_ALLOWED_CONSTANTS) | set(_ALLOWED_MATH_FUNCS)
    names = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    } - allowed
    return declared if names == set(declared) else None


def _expression_dependency_mask(
    expression: Any, masks: Mapping[str, int]
) -> int | None:
    """Resolve one expression only when every input is classified."""

    dependencies = _declared_dependencies(expression)
    if dependencies is None or not set(dependencies).issubset(masks):
        return None
    result = 0
    for name in dependencies:
        result |= masks[name]
    return result


def compile_declared_jacobian_structure(
    *,
    state_slots: Iterable[Any],
    value_steps: Iterable[Any],
    derivative_steps: Iterable[Any],
    equation_steps: Iterable[Any],
    collision_runtimes: Iterable[Any],
    base_names: Iterable[str],
    suppressed_names: Iterable[str],
    affine_system: bool,
) -> DeclaredJacobianStructure | None:
    """Overapproximate affine dependencies or leave the solver on its fallback.

    Inputs outside the state are accepted only from the actual scalar base
    context or from an explicit suppressed collision output. Every declared
    collision block is included in full, even where current values are zero.
    """

    if not affine_system:
        return None
    slots = tuple(state_slots)
    values = tuple(value_steps)
    derivatives = tuple(derivative_steps)
    equations = tuple(equation_steps)
    collisions = tuple(collision_runtimes)
    count = len(slots)
    if (
        not count
        or count > _MAX_DECLARED_JACOBIAN_ENTRIES
        or any(str(slot.wrt) not in {"eta", "tau"} for slot in slots)
    ):
        return None
    indices = tuple(int(slot.index) for slot in slots)
    if set(indices) != set(range(count)) or len(set(indices)) != count:
        return None
    names = tuple(
        (
            str(slot.variable)
            if int(slot.order) == 0
            else f"__d{slot.order}_{slot.variable}_{slot.wrt}"
        )
        for slot in slots
    )
    if len(set(names)) != count:
        return None

    masks = {str(name): 0 for name in (*base_names, *suppressed_names)}
    for index, name in zip(indices, names):
        masks[name] = masks.get(name, 0) | (1 << index)
    known = set(masks)
    known.update(str(step.output_name) for step in values)
    known.update(str(step.output_name) for step in derivatives)
    masks.update({name: 0 for name in known if name not in masks})
    edges: dict[str, set[str]] = defaultdict(set)
    for step in values:
        dependencies = _declared_dependencies(step.compiled_expression)
        if dependencies is None or not set(dependencies).issubset(known):
            return None
        for dependency in dependencies:
            edges[dependency].add(str(step.output_name))
    for step in derivatives:
        if str(step.slot_name) not in known:
            return None
        edges[str(step.slot_name)].add(str(step.output_name))

    pending = deque(name for name, mask in masks.items() if mask)
    queued = set(pending)
    dependency_links = count
    while pending:
        name = pending.popleft()
        queued.remove(name)
        for target in edges[name]:
            combined = masks[target] | masks[name]
            if combined != masks[target]:
                dependency_links += (
                    combined.bit_count() - masks[target].bit_count()
                )
                if dependency_links > _MAX_DECLARED_JACOBIAN_ENTRIES:
                    return None
                masks[target] = combined
                if target not in queued:
                    pending.append(target)
                    queued.add(target)

    rows = [0] * count
    seen = set()
    for step in equations:
        index = int(step.state_index)
        if (
            index in seen
            or not 0 <= index < count
            or str(step.wrt) not in {"eta", "tau"}
        ):
            return None
        seen.add(index)
        if step.compiled_rhs is None:
            source = step.promote_from_index
            if source is None or not 0 <= int(source) < count:
                return None
            rows[index] |= 1 << int(source)
        else:
            dependencies = _expression_dependency_mask(
                step.compiled_rhs, masks
            )
            if dependencies is None:
                return None
            rows[index] |= dependencies
    if len(seen) != count:
        return None

    for runtime in collisions:
        coefficients = [runtime.rate_expression]
        coefficients.extend(item for row in runtime.matrix for item in row)
        if runtime.damping_coefficient is not None:
            coefficients.append(runtime.damping_coefficient)
        if any(
            _expression_dependency_mask(entry, masks) != 0
            for entry in coefficients
        ):
            return None
        targets = tuple(int(index) for index in runtime.target_slot_indices)
        damped = tuple(int(index) for index in runtime.damping_slot_indices)
        if any(not 0 <= index < count for index in (*targets, *damped)):
            return None
        target_mask = 0
        for index in targets:
            target_mask |= 1 << index
        for index in targets:
            rows[index] |= target_mask
        for index in damped:
            rows[index] |= 1 << index

    entries = sum(row.bit_count() for row in rows)
    if entries > _MAX_DECLARED_JACOBIAN_ENTRIES or entries * 4 >= count**2:
        return None
    row_indices: list[int] = []
    column_indices: list[int] = []
    for row_index, mask in enumerate(rows):
        while mask:
            lowest = mask & -mask
            row_indices.append(row_index)
            column_indices.append(lowest.bit_length() - 1)
            mask ^= lowest
    row_array = numpy.asarray(row_indices, dtype=numpy.intp)
    column_array = numpy.asarray(column_indices, dtype=numpy.intp)

    # Assign a color only when its occupied rows do not overlap this column.
    incidence = csc_matrix(
        (numpy.ones(entries, dtype=numpy.int8), (row_array, column_array)),
        shape=(count, count),
    )
    row_colors = [0] * count
    groups = numpy.empty(count, dtype=numpy.intp)
    order = sorted(
        range(count),
        key=lambda index: (
            -(incidence.indptr[index + 1] - incidence.indptr[index]),
            index,
        ),
    )
    for index in order:
        occupied = incidence.indices[
            incidence.indptr[index] : incidence.indptr[index + 1]
        ]
        forbidden = 0
        for row in occupied:
            forbidden |= row_colors[int(row)]
        color_bit = ~forbidden & (forbidden + 1)
        groups[index] = color_bit.bit_length() - 1
        for row in occupied:
            row_colors[int(row)] |= color_bit
    group_count = int(numpy.max(groups)) + 1
    if group_count >= count:
        return None
    for array in (row_array, column_array, groups):
        array.flags.writeable = False
    return DeclaredJacobianStructure(
        count, row_array, column_array, groups, group_count
    )


def evaluate_colored_jacobian(
    rhs: Callable[..., numpy.ndarray],
    eta: float,
    structure: DeclaredJacobianStructure,
) -> csc_matrix:
    """Recreate the existing affine unit probes in disjoint column groups."""

    count = structure.state_count
    rows = structure.rows
    columns = structure.columns
    groups = structure.groups
    origin = rhs(eta, numpy.zeros(count))
    values = numpy.empty(rows.size, dtype=float)
    for first in range(0, structure.group_count, _PROBE_COLUMNS_PER_BATCH):
        last = min(first + _PROBE_COLUMNS_PER_BATCH, structure.group_count)
        selected_columns = numpy.flatnonzero(
            (groups >= first) & (groups < last)
        )
        probes = numpy.zeros((count, last - first))
        probes[selected_columns, groups[selected_columns] - first] = 1.0
        result = rhs(eta, probes)
        selected = (groups[columns] >= first) & (groups[columns] < last)
        values[selected] = (
            result[rows[selected], groups[columns[selected]] - first]
            - origin[rows[selected]]
        )
    matrix = csc_matrix((values, (rows, columns)), shape=(count, count))
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix
