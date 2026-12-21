"""Retain exact source histories for one request and its refinements.

Memory pressure spills raw arrays to request-local files. Numerical bounds
and convergence certificates are never stored or borrowed by this owner.
"""

from __future__ import annotations

import hashlib
import os
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any, Iterator, Mapping
from zipfile import BadZipFile, ZipFile

import numpy

from ..durable_history import (
    NORMALIZED_HISTORY_SCALE_EXPONENTS,
    NORMALIZED_HISTORY_SCALES,
    _validate_history_vectors,
    active_durable_products,
)

_NATIVE_HISTORY_RESOURCES: ContextVar[list | None] = ContextVar(
    "native_history_resources", default=None
)
_NATIVE_HISTORY_MIRRORS: ContextVar[list | None] = ContextVar(
    "native_history_mirrors", default=None
)
NATIVE_HISTORY_MEMORY_CELLS = 16_000_000
_FINITE_CHECK_BLOCK_CELLS = 1_000_000
_MIRROR_BLOCK_CELLS = 2_000_000
_SPILL_COMPARISON_BLOCK_CELLS = 1_000_000


def _copy_history_arrays(
    histories: Mapping[str, numpy.ndarray],
) -> dict[str, numpy.ndarray]:
    """Own a validated history bundle before retaining it in memory."""

    return {
        str(name): numpy.array(values, dtype=float, copy=True)
        for name, values in histories.items()
    }


def _file_sha256(path: Path) -> str:
    """Hash a history spill in bounded memory."""

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _mapped_history_root(values):
    """Find the actual contiguous native allocation behind a column view."""

    visited = []
    while isinstance(values, numpy.ndarray) and not any(
        previous is values for previous in visited
    ):
        visited.append(values)
        if (
            isinstance(values, numpy.memmap)
            and values.ndim == 3
            and values.flags.c_contiguous
        ):
            return values
        values = values.base
    return None


def _mapped_complete_history_row(views):
    """Recognize exactly one mapped row whose every column is selected."""

    if "eta" not in views or len(views) < 2:
        return None
    states = [
        values for name, values in views.items() if name.startswith("state:")
    ]
    if len(states) != len(views) - 1:
        return None
    root = _mapped_history_root(states[0])
    if root is None or root.dtype != numpy.dtype(float) or root.shape[1] == 0:
        return None
    if len(states) != root.shape[2] or views["eta"].shape != (root.shape[1],):
        return None
    address = root.__array_interface__["data"][0]
    row_index = None
    columns = set()
    for values in states:
        if (
            values.dtype != root.dtype
            or values.shape != (root.shape[1],)
            or values.strides != (root.strides[1],)
            or _mapped_history_root(values) is not root
        ):
            return None
        offset = values.__array_interface__["data"][0] - address
        if offset < 0 or offset >= root.nbytes:
            return None
        candidate_row, remainder = divmod(offset, root.strides[0])
        if remainder >= root.strides[1] or remainder % root.dtype.itemsize:
            return None
        column = remainder // root.dtype.itemsize
        if column >= root.shape[2] or (
            row_index is not None and candidate_row != row_index
        ):
            return None
        row_index = candidate_row
        columns.add(column)
    if len(columns) != root.shape[2] or row_index is None:
        return None
    return root[row_index]


def _finite_source_histories(views, *, mirror=None):
    """Check selected mapped rows in bounded blocks or use the usual path."""

    row = _mapped_complete_history_row(views)
    if row is None:
        return all(
            numpy.all(numpy.isfinite(values)) for values in views.values()
        )
    if mirror is not None:
        owner, mode = mirror
        return numpy.all(numpy.isfinite(views["eta"])) and owner.verify(
            mode, row
        )
    block_rows = max(1, min(256, _FINITE_CHECK_BLOCK_CELLS // row.shape[1]))
    return numpy.all(numpy.isfinite(views["eta"])) and all(
        numpy.all(numpy.isfinite(row[start : start + block_rows]))
        for start in range(0, row.shape[0], block_rows)
    )


def with_native_history_storage(function):
    """Own native buffers until cleanup or explicit ownership transfer."""

    @wraps(function)
    def execute(*args, **kwargs):
        """Release mappings still owned by this scope on return or failure."""

        if _NATIVE_HISTORY_RESOURCES.get() is not None:
            return function(*args, **kwargs)
        resources = []
        token = _NATIVE_HISTORY_RESOURCES.set(resources)
        mirror_token = _NATIVE_HISTORY_MIRRORS.set([])
        try:
            return function(*args, **kwargs)
        finally:
            for array, stream in reversed(resources):
                array._mmap.close()
                stream.close()
            _NATIVE_HISTORY_MIRRORS.reset(mirror_token)
            _NATIVE_HISTORY_RESOURCES.reset(token)

    return execute


def allocate_native_history(shape: tuple[int, ...]) -> numpy.ndarray:
    """Store every native state, mapping large histories instead of splitting.

    Only the saved trajectory is file backed. Live RK and BDF states,
    equations, stages, substeps and boundary/collision callbacks are
    unchanged. The operating system's file cache is separate from this
    ndarray budget.
    """

    resources = _NATIVE_HISTORY_RESOURCES.get()
    if resources is None or numpy.prod(shape) <= NATIVE_HISTORY_MEMORY_CELLS:
        return numpy.empty(shape, dtype=float)
    stream = TemporaryFile(prefix="ccmbs-native-")
    try:
        history = numpy.memmap(stream, dtype=float, mode="w+", shape=shape)
    except (OSError, ValueError):
        stream.close()
        raise
    resources.append((history, stream))
    return history


def transfer_native_history_row(history, *, allow_durable=False):
    """Transfer a completed singleton mapping to its returned state views.

    The mapping and its temporary file then live as long as those views.
    Durable retention and mirrored or shared batch allocations keep their
    existing ownership and copying behavior unless a separate BDF history
    explicitly needs its mapping after the integration scope ends.
    """

    resources = _NATIVE_HISTORY_RESOURCES.get()
    if (
        resources is None
        or (active_durable_products() is not None and not allow_durable)
        or not isinstance(history, numpy.memmap)
        or history.ndim != 3
        or history.shape[0] != 1
        or not all(history.shape)
        or not history.flags.c_contiguous
        or _native_history_mirror(history) is not None
    ):
        return None
    for index, (candidate, stream) in enumerate(resources):
        if candidate is history:
            row = history[0]
            weakref.finalize(history, stream.close)
            del resources[index]
            return row
    return None


class _BlockedNativeMirror:
    """Mirror sequential native rows in bounded state-contiguous blocks."""

    def __init__(self, history, block_rows, blocks, stream):
        """Bind the mirror to its exact mapped trajectory and owner."""

        self.history = history
        self.block_rows = block_rows
        self.blocks = blocks
        self.stream = stream
        self.buffer = numpy.empty(
            (history.shape[0], block_rows, history.shape[2]), dtype=float
        )
        self.completed = 0
        self.filled = 0
        self.finished = False

    def append(self, start, values):
        """Copy a contiguous prefix extension before advancing its cursor."""

        if (
            self.finished
            or start != self.completed
            or values.ndim != 3
            or values.shape[0] != self.history.shape[0]
            or values.shape[2] != self.history.shape[2]
            or start + values.shape[1] > self.history.shape[1]
        ):
            raise ValueError("Native history mirror sequence differs")
        offset = 0
        while offset < values.shape[1]:
            count = min(
                self.block_rows - self.filled, values.shape[1] - offset
            )
            self.buffer[:, self.filled : self.filled + count, :] = values[
                :, offset : offset + count, :
            ]
            self.filled += count
            self.completed += count
            offset += count
            if self.filled == self.block_rows:
                self._flush()
        if self.completed == self.history.shape[1]:
            if self.filled:
                self._flush()
            self.blocks.setflags(write=False)
            self.finished = True

    def _flush(self):
        """Publish one complete or final partial block to its mapping."""

        block = (self.completed - self.filled) // self.block_rows
        selected = self.buffer[:, : self.filled, :].transpose(0, 2, 1)
        self.blocks[block, :, :, : self.filled] = numpy.ascontiguousarray(
            selected
        )
        self.filled = 0

    def verify(self, mode, row):
        """Check every finite source value against its mirror bit for bit."""

        if not self.finished:
            raise ValueError("Native history mirror is incomplete")
        for block, start in enumerate(range(0, row.shape[0], self.block_rows)):
            stop = min(start + self.block_rows, row.shape[0])
            original = row[start:stop]
            if not numpy.all(numpy.isfinite(original)):
                return False
            mirrored = self.blocks[block, mode, :, : stop - start].T
            if not numpy.array_equal(
                original.view(numpy.uint64), mirrored.view(numpy.uint64)
            ):
                raise ValueError("Native history mirror differs")
        return True

    def columns(self, mode, columns):
        """Gather full selected columns without rescanning other states."""

        if not self.finished:
            raise ValueError("Native history mirror is incomplete")
        rows = self.history.shape[1]
        result = numpy.empty((len(columns), rows), dtype=float)
        consecutive = columns == list(
            range(columns[0], columns[0] + len(columns))
        )
        for block, start in enumerate(range(0, rows, self.block_rows)):
            stop = min(start + self.block_rows, rows)
            source = self.blocks[block, mode, :, : stop - start]
            selected = (
                source[columns[0] : columns[0] + len(columns)]
                if consecutive
                else source[columns]
            )
            result[:, start:stop] = selected
        return result


def _enable_native_history_mirror(history):
    """Mirror oversized durable batch histories only while they are owned."""

    resources = _NATIVE_HISTORY_RESOURCES.get()
    mirrors = _NATIVE_HISTORY_MIRRORS.get()
    store = active_source_history_store()
    if (
        resources is None
        or mirrors is None
        or store is None
        or active_durable_products() is None
        or not isinstance(history, numpy.memmap)
        or history.ndim != 3
        or not history.flags.c_contiguous
        or history.dtype != numpy.dtype(float)
        or not all(history.shape)
        or history.shape[1] <= 2
        or not any(array is history for array, _ in resources)
        or history.shape[1] * (history.shape[2] + 1) * 8 <= store.max_bytes
    ):
        return
    if _native_history_mirror(history) is not None:
        raise ValueError("Native history mirror already exists")
    per_row = history.shape[0] * history.shape[2]
    if per_row > _MIRROR_BLOCK_CELLS:
        return
    block_rows = min(512, history.shape[1], _MIRROR_BLOCK_CELLS // per_row)
    block_count = (history.shape[1] + block_rows - 1) // block_rows
    stream = TemporaryFile(prefix="ccmbs-native-blocks-")
    blocks = None
    try:
        blocks = numpy.memmap(
            stream,
            dtype=float,
            mode="w+",
            shape=(
                block_count,
                history.shape[0],
                history.shape[2],
                block_rows,
            ),
        )
        mirror = _BlockedNativeMirror(history, block_rows, blocks, stream)
    except (OSError, ValueError, MemoryError):
        if blocks is not None:
            blocks._mmap.close()
        stream.close()
        raise
    resources.append((blocks, stream))
    mirrors.append(mirror)


def _native_history_mirror(history):
    """Find the mirror registered for this exact native allocation."""

    return next(
        (
            item
            for item in (_NATIVE_HISTORY_MIRRORS.get() or ())
            if item.history is history
        ),
        None,
    )


def _matching_native_history_mirror(row):
    """Recognize a complete mode row backed by its registered mirror."""

    if row is None:
        return None
    root = _mapped_history_root(row)
    mirror = _native_history_mirror(root)
    if mirror is None or not mirror.finished:
        return None
    offset = (
        row.__array_interface__["data"][0]
        - root.__array_interface__["data"][0]
    )
    mode, remainder = divmod(offset, root.strides[0])
    if remainder or not 0 <= mode < root.shape[0]:
        return None
    return mirror, mode


def _write_native_history_rows(history, start, values):
    """Write the live trajectory and the same completed rows to its mirror."""

    stop = start + values.shape[1]
    history[:, start:stop, :] = values
    mirror = _native_history_mirror(history)
    if mirror is not None:
        mirror.append(start, values)


def _native_history_mirror_usage(history):
    """Report bounded staging capacity and logical mapped mirror cells."""

    mirror = _native_history_mirror(history)
    return (2 * mirror.buffer.size, mirror.blocks.size) if mirror else (0, 0)


def _release_native_history_mirror(history):
    """Release a completed group's optional mirror as soon as it is unused."""

    mirror = _native_history_mirror(history)
    if mirror is None:
        return
    mirrors = _NATIVE_HISTORY_MIRRORS.get()
    resources = _NATIVE_HISTORY_RESOURCES.get()
    mirrors.remove(mirror)
    for index, (array, stream) in enumerate(resources):
        if array is mirror.blocks:
            resources.pop(index)
            array._mmap.close()
            stream.close()
            return
    raise ValueError("Native history mirror ownership differs")


class StageContextColumns:
    """Retain scheduled physical contexts without a dictionary per stage.

    Columns belong to the current schedule. Only requested rows become
    dictionaries, so clearing an executor's working cache cannot discard
    physical values already sampled for future stages.
    """

    def __init__(self, keys, columns, *, static=None):
        """Index exact RK coordinates and retain their compact columns."""

        self.rows = {key: index for index, key in enumerate(keys)}
        if len(self.rows) != len(keys):
            raise ValueError("Scheduled stage coordinates must be unique")
        self.columns = {
            name: numpy.asarray(values).view()
            for name, values in dict(columns).items()
        }
        self.static = dict(static or {})
        if any(
            numpy.ndim(values) == 0 or len(values) != len(keys)
            for values in self.columns.values()
        ):
            raise ValueError("Scheduled context columns must match stages")
        for values in self.columns.values():
            values.setflags(write=False)

    def get(self, key):
        """Materialize one exact row, leaving future columns intact."""

        index = self.rows.get(key)
        if index is None:
            return None
        context = dict(self.static)
        context.update(
            (name, values[index]) for name, values in self.columns.items()
        )
        return context


@dataclass(frozen=True)
class _SpilledSourceHistory:
    """Describe an integrity-checked array bundle owned by one request."""

    path: Path
    digest: str
    names: tuple[str, ...]


def _mapped_spill_origin(views):
    """Identify a complete native row without keeping its mapping alive."""

    row = _mapped_complete_history_row(views)
    if row is None:
        return None
    root = _mapped_history_root(row)
    if root is None:
        return None
    return root, row.__array_interface__["data"][0]


def _same_spilled_arrays(entry, views):
    """Check typed array digests using bounded, sequential native tiles."""

    if tuple(views) != entry.names:
        return False
    try:
        if _file_sha256(entry.path) != entry.digest:
            return False
        row = _mapped_complete_history_row(views)
        if row is None:
            return False
        state_names = [name for name in entry.names if name != "eta"]
        address = row.__array_interface__["data"][0]
        columns = {
            name: (views[name].__array_interface__["data"][0] - address)
            // row.strides[1]
            for name in state_names
        }
        digests = {name: hashlib.sha256() for name in entry.names}
        eta = views["eta"]
        for start in range(0, eta.size, _SPILL_COMPARISON_BLOCK_CELLS):
            stop = min(start + _SPILL_COMPARISON_BLOCK_CELLS, eta.size)
            block = numpy.ascontiguousarray(eta[start:stop])
            digests["eta"].update(memoryview(block).cast("B"))
        block_rows = max(1, _SPILL_COMPARISON_BLOCK_CELLS // row.shape[1])
        for start in range(0, row.shape[0], block_rows):
            stop = min(start + block_rows, row.shape[0])
            block = numpy.ascontiguousarray(row[start:stop].T)
            for name in state_names:
                digests[name].update(
                    memoryview(block[columns[name]]).cast("B")
                )
        with ZipFile(entry.path) as archive:
            expected = {
                f"arr_{index}.npy" for index in range(len(entry.names))
            }
            if set(archive.namelist()) != expected or len(
                archive.infolist()
            ) != len(expected):
                return False
            for index, name in enumerate(entry.names):
                values = views[name]
                with archive.open(f"arr_{index}.npy") as stream:
                    version = numpy.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = (
                            numpy.lib.format.read_array_header_1_0(stream)
                        )
                    elif version == (2, 0):
                        shape, _, dtype = (
                            numpy.lib.format.read_array_header_2_0(stream)
                        )
                    else:
                        return False
                    if shape != values.shape or dtype != values.dtype:
                        return False
                    saved = hashlib.sha256()
                    remaining = values.nbytes
                    while remaining:
                        block = stream.read(
                            min(
                                remaining,
                                _SPILL_COMPARISON_BLOCK_CELLS
                                * values.dtype.itemsize,
                            )
                        )
                        if not block:
                            return False
                        saved.update(block)
                        remaining -= len(block)
                    if stream.read(1):
                        return False
                    if saved.digest() != digests[name].digest():
                        return False
        return True
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


class RequestSourceHistoryStore:
    """Own compatible raw histories until all nested refinements finish."""

    def __init__(self, *, max_bytes: int):
        """Use a memory budget without imposing a numerical work limit."""

        if int(max_bytes) < 0:
            raise ValueError(
                "Source-history memory budget must be nonnegative"
            )
        self.max_bytes = int(max_bytes)
        self._entries: dict[Any, Any] = {}
        self._sizes: dict[Any, int] = {}
        self._resident_bytes = 0
        self._peak_resident_bytes = 0
        self._directory: TemporaryDirectory | None = None
        self._sequence = 0
        self._mapped_spill_candidates = {}
        self.hits = 0
        self.misses = 0
        self.spills = 0
        self.shared_spills = 0
        self.shared_spill_bytes = 0
        self.loads = 0
        self.invalidations = 0

    def _remember_mapped_spill(self, origin, entry):
        """Forget the candidate when its original native mapping dies."""

        store_ref = weakref.ref(self)
        identity = origin[1]

        def forget(reference):
            """Remove only the candidate owned by this exact reference."""

            store = store_ref()
            if store is not None:
                candidate = store._mapped_spill_candidates.get(identity)
                if candidate is not None and candidate[0] is reference:
                    store._mapped_spill_candidates.pop(identity)

        self._mapped_spill_candidates[identity] = (
            weakref.ref(origin[0], forget),
            entry,
        )

    def set(self, key: Any, sources: Mapping[str, numpy.ndarray]) -> None:
        """Retain an exact source bundle, spilling older bundles if needed."""

        views = {
            str(name): numpy.asarray(values, dtype=float)
            for name, values in sources.items()
        }
        if not views or any(
            values.ndim != 1 or values.size == 0 for values in views.values()
        ):
            raise ValueError(
                "Retained source histories must be finite vectors"
            )
        size = sum(int(values.nbytes) for values in views.values())
        durable = active_durable_products()
        mirror = (
            _matching_native_history_mirror(
                _mapped_complete_history_row(views)
            )
            if durable is not None and size > self.max_bytes
            else None
        )
        if (
            NORMALIZED_HISTORY_SCALES in views
            or NORMALIZED_HISTORY_SCALE_EXPONENTS in views
        ):
            _validate_history_vectors(key, views)
        else:
            if not _finite_source_histories(views, mirror=mirror):
                raise ValueError(
                    "Retained source histories must be finite vectors"
                )
            if len({values.shape for values in views.values()}) != 1:
                raise ValueError("Retained source histories must share a grid")
        if size > self.max_bytes:
            if durable is not None:
                if mirror is None:
                    durable.set(key, views)
                else:
                    durable.set(key, views, _mirror=mirror)
                previous = self._entries.pop(key, None)
                if isinstance(previous, _SpilledSourceHistory):
                    previous.path.unlink(missing_ok=True)
                self._resident_bytes -= self._sizes.pop(key, 0)
                return
            if self._directory is None:
                self._directory = TemporaryDirectory(prefix="ccmbs-history-")
            path = Path(self._directory.name) / f"{self._sequence}.npz"
            names = tuple(views)
            origin = _mapped_spill_origin(views)
            candidate = (
                None
                if origin is None
                else self._mapped_spill_candidates.get(origin[1])
            )
            shared = False
            if (
                candidate is not None
                and candidate[0]() is origin[0]
                and _same_spilled_arrays(candidate[1], views)
            ):
                try:
                    os.link(candidate[1].path, path)
                    shared_bytes = path.stat().st_size
                except (AttributeError, NotImplementedError, OSError):
                    path.unlink(missing_ok=True)
                else:
                    digest = candidate[1].digest
                    self.shared_spills += 1
                    self.shared_spill_bytes += shared_bytes
                    shared = True
            if not shared:
                # Spills write original views without a full resident copy.
                numpy.savez(path, *(views[name] for name in names))
                digest = _file_sha256(path)
                self.spills += 1
            previous = self._entries.pop(key, None)
            if isinstance(previous, _SpilledSourceHistory):
                previous.path.unlink(missing_ok=True)
            self._resident_bytes -= self._sizes.pop(key, 0)
            entry = _SpilledSourceHistory(path, digest, names)
            self._entries[key] = entry
            if origin is not None:
                self._remember_mapped_spill(origin, entry)
            self._sequence += 1
            return
        arrays = _copy_history_arrays(views)
        if durable is not None:
            durable.set(key, arrays)
        for values in arrays.values():
            values.setflags(write=False)
        previous = self._entries.pop(key, None)
        if isinstance(previous, _SpilledSourceHistory):
            previous.path.unlink(missing_ok=True)
        self._resident_bytes -= self._sizes.pop(key, 0)
        self._entries[key] = arrays
        size = sum(int(values.nbytes) for values in arrays.values())
        self._sizes[key] = size
        self._resident_bytes += size
        self._peak_resident_bytes = max(
            self._peak_resident_bytes, self._resident_bytes
        )
        while self._resident_bytes > self.max_bytes:
            resident_key = next(iter(self._sizes))
            resident = self._entries[resident_key]
            if self._directory is None:
                self._directory = TemporaryDirectory(prefix="ccmbs-history-")
            path = Path(self._directory.name) / f"{self._sequence}.npz"
            self._sequence += 1
            names = tuple(resident)
            # Archive keys are controlled positional names; declared source
            # names never become paths or arguments to the archive writer.
            numpy.savez(path, *(resident[name] for name in names))
            self._entries[resident_key] = _SpilledSourceHistory(
                path, _file_sha256(path), names
            )
            self._resident_bytes -= self._sizes.pop(resident_key)
            self.spills += 1

    def get(self, key: Any) -> Mapping[str, numpy.ndarray] | None:
        """Read an exact bundle; corrupt spill contents cause a cache miss."""

        entry = self._entries.get(key)
        if entry is None:
            durable = active_durable_products()
            if durable is not None:
                sources = durable.get(key)
                if sources is not None:
                    # Populate request-local retention without republishing a
                    # validated product under a new producer identity.
                    self._retain_loaded(key, sources)
                    self.hits += 1
                    return dict(sources)
            self.misses += 1
            return None
        if isinstance(entry, _SpilledSourceHistory):
            try:
                if _file_sha256(entry.path) != entry.digest:
                    raise ValueError("Retained source-history digest changed")
                with numpy.load(entry.path, allow_pickle=False) as archive:
                    expected = {
                        f"arr_{index}" for index in range(len(entry.names))
                    }
                    if set(archive.files) != expected:
                        raise ValueError(
                            "Retained source-history fields changed"
                        )
                    sources = {
                        name: numpy.asarray(
                            archive[f"arr_{index}"], dtype=float
                        )
                        for index, name in enumerate(entry.names)
                    }
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                entry.path.unlink(missing_ok=True)
                self._entries.pop(key, None)
                self.invalidations += 1
                self.misses += 1
                return None
            self.loads += 1
        else:
            sources = entry
        for values in sources.values():
            values.setflags(write=False)
        self.hits += 1
        return dict(sources)

    def _retain_loaded(self, key, sources):
        """Keep readback request-local without writing it a second time."""

        # The persistent store remains authoritative for later lookups when
        # the request's memory budget cannot hold this bundle.
        if sum(values.nbytes for values in sources.values()) > self.max_bytes:
            return
        self._entries[key] = sources
        size = sum(int(values.nbytes) for values in sources.values())
        self._sizes[key] = size
        self._resident_bytes += size
        self._peak_resident_bytes = max(
            self._peak_resident_bytes, self._resident_bytes
        )
        while self._resident_bytes > self.max_bytes:
            oldest = next(iter(self._sizes))
            self._resident_bytes -= self._sizes.pop(oldest)
            self._entries.pop(oldest)

    def snapshot(self) -> dict[str, int]:
        """Expose retained work and memory accounting without local paths."""

        return {
            "entries": len(self._entries),
            "resident_bytes": self._resident_bytes,
            "peak_resident_bytes": self._peak_resident_bytes,
            "memory_budget_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "spills": self.spills,
            "shared_spills": self.shared_spills,
            "shared_spill_bytes": self.shared_spill_bytes,
            "loads": self.loads,
            "invalidations": self.invalidations,
        }

    def clear(self) -> None:
        """Release all retained arrays and request-local spill files."""

        self._entries.clear()
        self._mapped_spill_candidates.clear()
        self._sizes.clear()
        self._resident_bytes = 0
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None


_ACTIVE_SOURCE_HISTORY_STORE: ContextVar[RequestSourceHistoryStore | None] = (
    ContextVar("ccmbs_request_source_history_store", default=None)
)


def active_source_history_store() -> RequestSourceHistoryStore | None:
    """Return this execution context's request-owned raw history store."""

    return _ACTIVE_SOURCE_HISTORY_STORE.get()


@contextmanager
def retain_source_histories(
    *, max_bytes: int
) -> Iterator[RequestSourceHistoryStore]:
    """Retain nested refinement work and always release it at request exit."""

    current = active_source_history_store()
    if current is not None:
        yield current
        return
    store = RequestSourceHistoryStore(max_bytes=max_bytes)
    token = _ACTIVE_SOURCE_HISTORY_STORE.set(store)
    try:
        yield store
    finally:
        _ACTIVE_SOURCE_HISTORY_STORE.reset(token)
        store.clear()
