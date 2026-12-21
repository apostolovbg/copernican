"""Durable, identity-bound raw histories for completion attempts.

Only completed numerical arrays are reusable. Convergence assessments and
certificates are always recomputed by the current solver.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import struct
import tempfile
import time
import uuid
import weakref
import zipfile
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path

import numpy

from . import evidence_assets

_ACTIVE = ContextVar("ccmbs_durable_histories", default=None)
_MAPPED_TILE_CELLS = 2_000_000
_MAPPED_TILE_COLUMNS = 16
NORMALIZED_HISTORY_SCALES = "normalized_state_scales"
NORMALIZED_HISTORY_SCALE_EXPONENTS = "normalized_state_scale_exponents"


def _validate_history_vectors(key, products):
    """Validate shared-grid arrays and optional native normalization scales."""

    if not isinstance(products, Mapping) or not products:
        raise ValueError("durable history payload is invalid")
    if any(
        not isinstance(name, str)
        or not isinstance(values, numpy.ndarray)
        or values.ndim != 1
        or not values.size
        or not numpy.all(numpy.isfinite(values))
        for name, values in products.items()
    ):
        raise ValueError("durable history payload is invalid")
    native = (
        isinstance(key, tuple) and key and key[0] == "native_evolution_history"
    )
    scale_fields = {
        NORMALIZED_HISTORY_SCALES,
        NORMALIZED_HISTORY_SCALE_EXPONENTS,
    }
    present_scales = scale_fields.intersection(products)
    if present_scales and present_scales != scale_fields:
        raise ValueError("durable native history scales are incomplete")
    normalized = bool(present_scales)
    columns = {
        name: values
        for name, values in products.items()
        if name not in scale_fields
    }
    if not columns or len({values.shape for values in columns.values()}) != 1:
        raise ValueError("durable history payload is invalid")
    if normalized and not native:
        raise ValueError("normalized scales require a native history")
    if native:
        names = [name for name in columns if name.startswith("state:")]
        if (
            "eta" not in columns
            or not names
            or len(columns) != len(names) + 1
            or not numpy.all(numpy.diff(columns["eta"]) > 0)
        ):
            raise ValueError("durable native history is invalid")
        if normalized:
            from .runtime.scaled_arithmetic import decode_scale_exponents

            scales = products[NORMALIZED_HISTORY_SCALES]
            if (
                scales.shape != (len(names),)
                or numpy.any(scales < 0.5)
                or numpy.any(scales >= 1.0)
            ):
                raise ValueError("durable native history scales are invalid")
            decode_scale_exponents(
                products[NORMALIZED_HISTORY_SCALE_EXPONENTS], len(names)
            )


def _add_key_component(digest, value):
    """Include type and length so distinct values cannot concatenate."""

    if isinstance(value, numpy.generic):
        value = value.item()
    if value is None:
        tag, payload = b"n", b""
    elif isinstance(value, bool):
        tag, payload = b"b", bytes([value])
    elif isinstance(value, int):
        tag, payload = b"i", str(value).encode("ascii")
    elif isinstance(value, float):
        tag, payload = b"f", struct.pack("!d", value)
    elif isinstance(value, str):
        tag, payload = b"s", value.encode("utf-8")
    elif isinstance(value, bytes):
        tag, payload = b"y", value
    elif isinstance(value, tuple):
        digest.update(b"t" + struct.pack("!Q", len(value)))
        for item in value:
            _add_key_component(digest, item)
        return
    else:
        raise TypeError("unsupported durable history identity value")
    digest.update(tag + struct.pack("!Q", len(payload)) + payload)


def _key_digest(key):
    """Hash supported exact cache-key values with unambiguous type tags."""

    digest = hashlib.sha256()
    _add_key_component(digest, key)
    return digest.hexdigest()


def _visit_product(digest, value):
    """Hash every typed array, mapping and sequence without coercing data."""

    if isinstance(value, numpy.ndarray):
        if value.dtype.kind not in "biufc":
            raise ValueError("unsupported durable product array")
        _add_key_component(digest, ("array", value.dtype.str, value.shape))
        digest.update(numpy.ascontiguousarray(value).tobytes())
    elif isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("durable product keys must be strings")
        _add_key_component(digest, ("mapping", len(value)))
        for key in sorted(value):
            _add_key_component(digest, key)
            _visit_product(digest, value[key])
    elif isinstance(value, (tuple, list)):
        _add_key_component(digest, ("sequence", len(value)))
        for item in value:
            _visit_product(digest, item)
    else:
        _add_key_component(digest, value)


def product_fingerprint(product):
    """Identify actual arrays and metadata used to produce a calculation."""

    digest = hashlib.sha256()
    _visit_product(digest, product)
    return digest.hexdigest()


def _mapped_history_row(products):
    """Select only sorted, complete mapped native histories for streaming."""

    if (
        not isinstance(products, Mapping)
        or not products
        or any(
            not isinstance(name, str) or not isinstance(values, numpy.ndarray)
            for name, values in products.items()
        )
        or list(products) != sorted(products)
        or "eta" not in products
        or products["eta"].dtype != numpy.dtype(float)
    ):
        return None
    # The shared recognizer also proves every view is a unique full column
    # of one mapped row. Other bundles retain the general serializer.
    from .runtime.history_store import _mapped_complete_history_row

    row = _mapped_complete_history_row(products)
    if row is None or row.shape[0] > _MAPPED_TILE_CELLS:
        return None
    return row


def _mapped_history_arrays(row, products, mirror):
    """Yield the existing archive order in bounded state-contiguous tiles."""

    yield "eta", products["eta"]
    names = list(products)[1:]
    address = row.__array_interface__["data"][0]
    stride = row.strides[1]
    width = min(_MAPPED_TILE_COLUMNS, _MAPPED_TILE_CELLS // row.shape[0])
    for start in range(0, len(names), width):
        batch = names[start : start + width]
        columns = [
            (products[name].__array_interface__["data"][0] - address) // stride
            for name in batch
        ]
        tile = (
            mirror[0].columns(mirror[1], columns)
            if mirror is not None
            else numpy.ascontiguousarray(row[:, columns].T)
        )
        yield from zip(batch, tile)


def _write_mapped_histories(
    root, stem, identity, key_digest, producer, row, products, *, mirror=None
):
    """Hash and compress bounded tiles in the existing artifact form."""

    path = evidence_assets.contained_path(root, stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = hashlib.sha256()
    descriptions = {}
    history_items = {}

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".pending-", delete=False
        ) as archive:
            temporary = Path(archive.name)
            with zipfile.ZipFile(
                archive, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
            ) as output:

                def _write_array(name, values):
                    """Record the same logical bytes and NumPy member."""

                    array = numpy.ascontiguousarray(values)
                    if not numpy.all(numpy.isfinite(array)):
                        raise ValueError(
                            "retained numerical arrays must be finite"
                        )
                    raw = memoryview(array).cast("B")
                    content.update(
                        repr((name, array.dtype.str, array.shape)).encode()
                    )
                    content.update(raw)
                    array_name = f"array_{len(descriptions)}"
                    descriptions[array_name] = {
                        "dtype": array.dtype.str,
                        "shape": list(array.shape),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                    history_items[name] = {"kind": "array", "key": array_name}
                    with output.open(
                        array_name + ".npy", "w", force_zip64=True
                    ) as member:
                        numpy.lib.format.write_array(
                            member,
                            array,
                            allow_pickle=True,
                            pickle_kwargs=None,
                        )

                for name, values in _mapped_history_arrays(
                    row, products, mirror
                ):
                    _write_array(name, values)

            archive.seek(0)
            archive_digest = hashlib.file_digest(archive, "sha256").hexdigest()
            product_stem = stem + ".product-" + content.hexdigest()
            relative = f"{product_stem}-{archive_digest}.npz"
            binary = evidence_assets.contained_path(root, relative)
            archive.flush()
            os.fsync(archive.fileno())
        # Close before atomic replacement so publication also works on Windows.
        os.replace(temporary, binary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    def _scalar(value):
        """Encode the existing identity and producer scalar nodes."""

        return {"kind": "scalar", "value": value}

    tree = {
        "kind": "mapping",
        "items": {
            "identity": {
                "kind": "mapping",
                "items": {
                    name: _scalar(value) for name, value in identity.items()
                },
            },
            "key_sha256": _scalar(key_digest),
            "producer": _scalar(producer),
            "histories": {"kind": "mapping", "items": history_items},
        },
    }
    return evidence_assets.write_json_artifact(
        root,
        product_stem + ".json",
        {
            "schema_version": 1,
            "binary": {"path": relative, "sha256": archive_digest},
            "arrays": descriptions,
            "products": tree,
        },
    )


class DurableHistories:
    """Publish completed history bundles under exact producer identities."""

    def __init__(self, root, identity, producer, *, checkpoint_only=False):
        """Bind one attempt to its physics, numerical plan and provenance."""

        self.root = Path(root)
        self.identity = dict(identity)
        if not isinstance(checkpoint_only, bool):
            raise TypeError("Checkpoint-only retention must be boolean")
        self.checkpoint_only = checkpoint_only
        if set(self.identity) != {"physical", "numerical"} or any(
            not isinstance(value, str) or len(value) != 64
            for value in self.identity.values()
        ):
            raise ValueError("durable history identity is incomplete")
        self.producer = str(producer)
        self.scope = hashlib.sha256(
            json.dumps(self.identity, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.hits = 0
        self.writes = 0
        self.product_hits = 0
        self.product_writes = 0
        self.restart_pending = None
        self.restart_restored = False
        self.deferred_checkpoint_writes = 0
        self._verified_histories = {}
        self._verified_migrations = {}
        self._mapped_history_archives = weakref.WeakKeyDictionary()
        marker = evidence_assets.contained_path(
            self.root, f"resume/{self.scope}/migration.json"
        )
        self._migration_marker = (
            json.loads(marker.read_text(encoding="utf-8"))
            if marker.exists()
            else None
        )
        if self.checkpoint_only and self._migration_marker is not None:
            raise ValueError(
                "Migrated work requires a reviewed checkpoint transition"
            )

    def _stem(self, key):
        """Keep filenames independent of user declarations and local paths."""

        return f"resume/{self.scope}/{_key_digest(key)}"

    def _remove_retired_checkpoint(self, retired):
        """Remove only paths owned by an explicitly retired checkpoint."""

        index_path = retired["index"]
        index = evidence_assets.contained_path(self.root, index_path)
        if (Path(self.root).resolve() / index_path).is_symlink():
            raise ValueError("Retired checkpoint index is a symbolic link")
        if index.parent != (self.root / "resume" / self.scope).resolve():
            raise ValueError("Retired checkpoint scope differs")
        if index_path.endswith(".rk-index.json"):
            stem = index_path.removesuffix(".rk-index.json")
            chunk_prefix = stem + ".rk-chunk-"
        elif index_path.endswith(".bdf-index.json"):
            stem = index_path.removesuffix(".bdf-index.json")
            chunk_prefix = stem + ".bdf-chunk-"
        else:
            raise ValueError("Retired checkpoint index is invalid")
        for relative in retired["paths"]:
            if relative != index_path and not (
                relative.startswith(chunk_prefix)
                and (relative.endswith(".json") or relative.endswith(".npz"))
            ):
                raise ValueError("Retired checkpoint artifact is invalid")
            path = evidence_assets.contained_path(self.root, relative)
            if (
                path.parent != index.parent
                or (Path(self.root).resolve() / relative).is_symlink()
            ):
                raise ValueError("Retired checkpoint artifact escaped scope")
            path.unlink(missing_ok=True)

    def _start_checkpoint(self, stem, kind, key_sha256):
        """Record ownership before a first checkpoint can leave files."""

        if not self.checkpoint_only:
            return
        path = evidence_assets.contained_path(
            self.root, "resume/active-checkpoint.json"
        )
        if path.exists():
            return
        evidence_assets.write_json_artifact(
            self.root,
            "resume/active-checkpoint.json",
            {
                "schema_version": 1,
                "identity": self.identity,
                "index": None,
                "pending": {
                    "index": f"{stem}.{kind}-index.json",
                    "key_sha256": key_sha256,
                },
                "retired": None,
            },
        )

    def _checkpoint_is_active(self, relative):
        """Do not restore an unpublished or superseded checkpoint."""

        if not self.checkpoint_only:
            return True
        marker = evidence_assets.contained_path(
            self.root, "resume/active-checkpoint.json"
        )
        if not marker.exists():
            return False
        state = json.loads(marker.read_text(encoding="utf-8"))
        return (state.get("index") or {}).get("path") == relative

    def _checkpoint_write_allowed(self):
        """Preserve a previous attempt until its prefix has been restored."""

        if self.restart_pending is None:
            return True
        self.deferred_checkpoint_writes += 1
        if self.deferred_checkpoint_writes == 1:
            logging.getLogger(__name__).info(
                "Deferring checkpoint writes until the retained prefix "
                "has been restored."
            )
        return False

    def _checkpoint_restored(self, relative):
        """Release a protected prefix only after complete validation."""

        if self.restart_pending == relative:
            self.restart_pending = None
            self.restart_restored = True

    def _discard_inactive_checkpoint(self, stem, kind, key_sha256):
        """Remove an interrupted unpublished checkpoint before retrying it."""

        if not self.checkpoint_only:
            return
        relative = f"{stem}.{kind}-index.json"
        index_path = evidence_assets.contained_path(self.root, relative)
        if (Path(self.root).resolve() / relative).is_symlink():
            raise ValueError("Unpublished checkpoint index is a symbolic link")
        if self._checkpoint_is_active(relative):
            if index_path.exists():
                raise ValueError("Active checkpoint must be restored first")
            return
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            if (
                index.get("identity") != self.identity
                or index.get("key_sha256") != key_sha256
            ):
                raise ValueError("Unpublished checkpoint identity differs")
        prefix = index_path.name.removesuffix(f".{kind}-index.json")
        prefix += f".{kind}-chunk-"
        for candidate in index_path.parent.glob(prefix + "*"):
            if (
                candidate.is_symlink()
                or not candidate.is_file()
                or candidate.suffix not in (".json", ".npz")
            ):
                raise ValueError("Unpublished checkpoint artifact is invalid")
            candidate.unlink()
        index_path.unlink(missing_ok=True)

    def _recover_initial_checkpoint(self, marker):
        """Finish or discard an interrupted first checkpoint publication."""

        pending = marker["pending"]
        relative = pending["index"]
        path = evidence_assets.contained_path(self.root, relative)
        if path.parent != (self.root / "resume" / self.scope).resolve():
            raise ValueError("Pending checkpoint scope differs")
        if relative.endswith(".rk-index.json"):
            chunk_prefix = (
                path.name.removesuffix(".rk-index.json") + ".rk-chunk-"
            )
        elif relative.endswith(".bdf-index.json"):
            chunk_prefix = (
                path.name.removesuffix(".bdf-index.json") + ".bdf-chunk-"
            )
        else:
            raise ValueError("Pending checkpoint index is invalid")
        if not path.exists():
            for candidate in path.parent.glob(chunk_prefix + "*"):
                if (
                    candidate.is_symlink()
                    or not candidate.is_file()
                    or candidate.suffix not in (".json", ".npz")
                ):
                    raise ValueError("Pending checkpoint artifact is invalid")
                candidate.unlink()
            evidence_assets.contained_path(
                self.root, "resume/active-checkpoint.json"
            ).unlink()
            return None
        index = json.loads(path.read_text(encoding="utf-8"))
        if (
            index.get("schema_version") != 1
            or index.get("identity") != self.identity
            or index.get("key_sha256") != pending["key_sha256"]
            or not isinstance(index.get("chunks"), list)
            or not index["chunks"]
        ):
            raise ValueError("Pending checkpoint identity differs")
        previous = 0
        for chunk in index["chunks"]:
            artifact = chunk["artifact"]
            artifact_path = evidence_assets.contained_path(
                self.root, artifact["path"]
            )
            if artifact_path.parent != path.parent or not (
                artifact_path.name.startswith(chunk_prefix)
            ):
                raise ValueError("Pending checkpoint chunk escaped scope")
            payload = self._read_array_products(artifact)
            if (
                chunk.get("start") != previous
                or chunk.get("stop", -1) < previous
                or payload.get("identity") != self.identity
                or payload.get("key_sha256") != index["key_sha256"]
                or payload.get("start") != previous
                or payload.get("stop") != chunk["stop"]
            ):
                raise ValueError("Pending checkpoint chunk differs")
            previous = chunk["stop"]
        marker["index"] = {
            "path": relative,
            "sha256": evidence_assets._file_sha256(path),
        }
        marker["index_snapshot"] = index
        marker.pop("pending")
        evidence_assets.write_json_artifact(
            self.root, "resume/active-checkpoint.json", marker
        )
        return marker

    def _publish_checkpoint(self, entry):
        """Switch the one active checkpoint before removing its predecessor."""

        if not self.checkpoint_only:
            return
        marker_path = evidence_assets.contained_path(
            self.root, "resume/active-checkpoint.json"
        )
        marker = (
            json.loads(marker_path.read_text(encoding="utf-8"))
            if marker_path.exists()
            else None
        )
        if marker is not None:
            if marker.get("identity") != self.identity:
                raise ValueError("Active checkpoint has another identity")
            if marker.get("retired") is not None:
                self._remove_retired_checkpoint(marker["retired"])
        retired = None
        if (
            marker is not None
            and marker["index"] is None
            and (marker["pending"]["index"] != entry["path"])
        ):
            raise ValueError("First checkpoint publication differs")
        if (
            marker is not None
            and marker["index"] is not None
            and marker["index"]["path"] != entry["path"]
        ):
            old_entry = marker["index"]
            old = evidence_assets.read_json_artifact(self.root, old_entry)
            if old.get("identity") != self.identity:
                raise ValueError("Previous checkpoint identity differs")
            paths = []
            for chunk in old["chunks"]:
                artifact = chunk["artifact"]
                manifest = evidence_assets.read_json_artifact(
                    self.root, artifact
                )
                paths.extend((manifest["binary"]["path"], artifact["path"]))
            paths.append(old_entry["path"])
            retired = {"index": old_entry["path"], "paths": paths}
        updated = {
            "schema_version": 1,
            "identity": self.identity,
            "index": entry,
            "index_snapshot": evidence_assets.read_json_artifact(
                self.root, entry
            ),
            "retired": retired,
        }
        evidence_assets.write_json_artifact(
            self.root, "resume/active-checkpoint.json", updated
        )
        if retired is not None:
            self._remove_retired_checkpoint(retired)
            updated["retired"] = None
            evidence_assets.write_json_artifact(
                self.root, "resume/active-checkpoint.json", updated
            )

    def _recover_checkpoint_index(self, marker):
        """Recover an interrupted append only after validating its prefix."""

        entry = marker["index"]
        path = evidence_assets.contained_path(self.root, entry["path"])
        snapshot = marker["index_snapshot"]
        encoded = (
            json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != entry["sha256"]:
            raise ValueError("Active checkpoint snapshot differs")
        digest = evidence_assets._file_sha256(path)
        if digest == entry["sha256"]:
            return
        current = json.loads(path.read_text(encoding="utf-8"))
        original_chunks = snapshot.get("chunks")
        chunks = current.get("chunks")
        if (
            snapshot.get("identity") != self.identity
            or current.get("identity") != self.identity
            or current.get("schema_version") != snapshot.get("schema_version")
            or current.get("key_sha256") != snapshot.get("key_sha256")
            or not isinstance(original_chunks, list)
            or not isinstance(chunks, list)
            or len(chunks) <= len(original_chunks)
            or chunks[: len(original_chunks)] != original_chunks
        ):
            raise ValueError("Interrupted checkpoint is not an exact append")
        previous = original_chunks[-1]["stop"]
        for chunk in chunks[len(original_chunks) :]:
            payload = self._read_array_products(chunk["artifact"])
            if (
                chunk.get("start") != previous
                or chunk.get("stop", -1) < previous
                or payload.get("identity") != self.identity
                or payload.get("key_sha256") != current["key_sha256"]
                or payload.get("start") != previous
                or payload.get("stop") != chunk["stop"]
            ):
                raise ValueError("Interrupted checkpoint chunk differs")
            previous = chunk["stop"]
        marker["index"]["sha256"] = digest
        marker["index_snapshot"] = current
        evidence_assets.write_json_artifact(
            self.root, "resume/active-checkpoint.json", marker
        )

    def _read_manifest(self, entry):
        """Verify migration lineage before borrowing a retained manifest."""

        manifest = evidence_assets.read_json_artifact(self.root, entry)
        if self._migration_marker is not None:
            from .verified_migration import _verify_migration_scope

            _verify_migration_scope(
                self.root,
                self.identity,
                self._migration_marker,
                entry,
                manifest,
                self._verified_migrations,
            )
        elif "migration" in manifest or "migration" in entry:
            from .verified_migration import verify_migrated_artifact

            verify_migrated_artifact(
                self.root,
                entry,
                self.identity,
                manifest=manifest,
                proof_cache=self._verified_migrations,
            )
        return manifest

    def _read_array_products(self, entry, *, materialize=False):
        """Verify any migration lineage before reading retained arrays."""

        self._read_manifest(entry)
        return evidence_assets.read_array_products(
            self.root, entry, materialize=materialize
        )

    def _share_mapped_history(self, stem, key_digest, row, products, mirror):
        """Publish a separate key when this live mirror has identical data."""

        candidate = self._mapped_history_archives.get(mirror[0], {}).get(
            mirror[1]
        )
        if candidate is None:
            return None
        manifest = self._read_manifest(candidate)
        items = manifest["products"]["items"]
        expected_identity = {
            "kind": "mapping",
            "items": {
                name: {"kind": "scalar", "value": value}
                for name, value in self.identity.items()
            },
        }
        if items["identity"] != expected_identity or items["producer"] != {
            "kind": "scalar",
            "value": self.producer,
        }:
            raise ValueError("durable history sharing provenance differs")
        nodes = items["histories"]["items"]
        if list(nodes) != list(products):
            return None
        content = hashlib.sha256()
        for name, values in _mapped_history_arrays(row, products, mirror):
            array = numpy.ascontiguousarray(values)
            if not numpy.all(numpy.isfinite(array)):
                raise ValueError("retained numerical arrays must be finite")
            raw = memoryview(array).cast("B")
            content.update(repr((name, array.dtype.str, array.shape)).encode())
            content.update(raw)
            description = {
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            node = nodes[name]
            if (
                node.get("kind") != "array"
                or manifest["arrays"].get(node.get("key")) != description
            ):
                return None
        binary = evidence_assets.contained_path(
            self.root, manifest["binary"]["path"]
        )
        archive_digest = manifest["binary"]["sha256"]
        if evidence_assets._file_sha256(binary) != archive_digest:
            raise ValueError("numerical product binary digest differs")
        product_stem = stem + ".product-" + content.hexdigest()
        relative = f"{product_stem}-{archive_digest}.npz"
        target = evidence_assets.contained_path(self.root, relative)
        with tempfile.TemporaryDirectory(
            dir=target.parent, prefix=".pending-"
        ) as directory:
            link = Path(directory) / "shared.npz"
            try:
                os.link(binary, link)
            except OSError as error:
                unavailable = {
                    getattr(errno, name, None)
                    for name in (
                        "EACCES",
                        "EMLINK",
                        "ENOSYS",
                        "ENOTSUP",
                        "EOPNOTSUPP",
                        "EPERM",
                        "EXDEV",
                    )
                }
                unavailable.discard(None)
                if error.errno in unavailable or getattr(
                    error, "winerror", None
                ) in {1, 50}:
                    return None
                raise
            os.replace(link, target)
        manifest["binary"]["path"] = relative
        items["key_sha256"] = {"kind": "scalar", "value": key_digest}
        return evidence_assets.write_json_artifact(
            self.root, product_stem + ".json", manifest
        )

    def get_product(self, key):
        """Read a linked product tree under its exact dependency identity."""

        if self.checkpoint_only:
            return None

        stem = self._stem(key)
        pointer = evidence_assets.contained_path(
            self.root, stem + ".product-index.json"
        )
        if not pointer.exists():
            return None
        index = json.loads(pointer.read_text(encoding="utf-8"))
        key_digest = _key_digest(key)
        if (
            index.get("schema_version") != 1
            or index.get("identity") != self.identity
            or index.get("key_sha256") != key_digest
        ):
            raise ValueError("durable product identity differs")
        payload = self._read_array_products(
            index["artifact"], materialize=True
        )
        if (
            not isinstance(payload, dict)
            or payload.get("identity") != self.identity
            or payload.get("key_sha256") != key_digest
            or payload.get("producer") != index.get("producer")
            or "product" not in payload
        ):
            raise ValueError("durable product link differs")
        self.product_hits += 1
        return payload["product"]

    def set_product(self, key, product):
        """Atomically publish a completed tree with immutable provenance."""

        if self.checkpoint_only:
            return

        hits = self.product_hits
        existing = self.get_product(key)
        self.product_hits = hits
        if existing is not None:
            return
        stem = self._stem(key)
        key_digest = _key_digest(key)
        artifact = evidence_assets.write_array_products(
            self.root,
            stem + ".product-" + uuid.uuid4().hex,
            {
                "identity": self.identity,
                "key_sha256": key_digest,
                "producer": self.producer,
                "product": product,
            },
        )
        evidence_assets.write_json_artifact(
            self.root,
            stem + ".product-index.json",
            {
                "schema_version": 1,
                "identity": self.identity,
                "key_sha256": key_digest,
                "producer": self.producer,
                "artifact": artifact,
            },
        )
        self.product_writes += 1

    def get(self, key):
        """Verify the linked artifact before returning actual raw arrays."""

        if self.checkpoint_only:
            return None

        stem = self._stem(key)
        pointer = evidence_assets.contained_path(
            self.root, stem + ".index.json"
        )
        if not pointer.exists():
            return None
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != 1
            or payload.get("identity") != self.identity
            or payload.get("key_sha256") != _key_digest(key)
        ):
            raise ValueError("durable history identity differs")
        retained = self._read_array_products(
            payload["artifact"], materialize=True
        )
        if (
            not isinstance(retained, dict)
            or retained.get("identity") != self.identity
            or retained.get("key_sha256") != _key_digest(key)
            or retained.get("producer") != payload.get("producer")
        ):
            raise ValueError("durable history link differs")
        products = retained.get("histories")
        _validate_history_vectors(key, products)
        self.hits += 1
        self._verified_histories[_key_digest(key)] = key
        return products

    def verified_history_token(self, key):
        """Return a token only for a history validated in this attempt."""

        token = _key_digest(key)
        return token if token in self._verified_histories else None

    def verifies_history_wave(self, token, wave):
        """Bind an observed wave to its verified raw-history identity."""

        key = self._verified_histories.get(token)
        return bool(isinstance(key, tuple) and key and key[-1] == float(wave))

    def _same_mirrored_native_history(self, key, products, row, mirror):
        """Check a verified existing native history in bounded memory."""

        digest = _key_digest(key)
        pointer = evidence_assets.contained_path(
            self.root, self._stem(key) + ".index.json"
        )
        if not pointer.exists():
            return False
        index = json.loads(pointer.read_text(encoding="utf-8"))
        if (
            index.get("schema_version") != 1
            or index.get("identity") != self.identity
            or index.get("key_sha256") != digest
        ):
            raise ValueError("durable history identity differs")
        manifest = self._read_manifest(index["artifact"])
        try:
            eta_node = manifest["products"]["items"]["histories"]["items"][
                "eta"
            ]
        except (KeyError, TypeError):
            return False
        if not isinstance(eta_node, dict) or eta_node.get("kind") != "array":
            return False
        retained = evidence_assets.read_array_products(
            self.root,
            index["artifact"],
            array_paths=(("histories", "eta"),),
        )
        if (
            not isinstance(retained, dict)
            or retained.get("identity") != self.identity
            or retained.get("key_sha256") != digest
            or retained.get("producer") != index.get("producer")
        ):
            raise ValueError("durable history link differs")
        existing = retained.get("histories")
        if (
            not isinstance(existing, dict)
            or not existing
            or set(existing) != set(products)
            or any(
                not isinstance(name, str)
                or not isinstance(
                    values, (numpy.ndarray, evidence_assets.RetainedArrayInfo)
                )
                or len(values.shape) != 1
                or not values.shape[0]
                for name, values in existing.items()
            )
            or len({values.shape for values in existing.values()}) != 1
            or not isinstance(existing.get("eta"), numpy.ndarray)
            or len(existing) < 2
            or any(
                name != "eta" and not name.startswith("state:")
                for name in existing
            )
            or not numpy.all(numpy.diff(existing["eta"]) > 0)
        ):
            return False
        for name, values in _mapped_history_arrays(row, products, mirror):
            original = existing[name]
            if isinstance(original, numpy.ndarray):
                if not numpy.array_equal(original, values):
                    return False
                continue
            array = numpy.ascontiguousarray(values)
            if (
                array.dtype.str != original.dtype
                or array.shape != original.shape
                or hashlib.sha256(memoryview(array).cast("B")).hexdigest()
                != original.sha256
            ):
                # Numeric equality can still hold across dtypes or signed
                # zeros. Let the original materializing path decide.
                return False
        self._verified_histories[digest] = key
        return True

    def set(self, key, products, *, _mirror=None):
        """Publish arrays before an atomic index with original provenance."""

        if self.checkpoint_only:
            return
        if (
            NORMALIZED_HISTORY_SCALES in products
            or NORMALIZED_HISTORY_SCALE_EXPONENTS in products
        ):
            _validate_history_vectors(key, products)

        stem = self._stem(key)
        row = None
        if (
            _mirror is not None
            and isinstance(key, tuple)
            and key
            and key[0] == "native_evolution_history"
            and evidence_assets.contained_path(
                self.root, stem + ".index.json"
            ).exists()
        ):
            row = _mapped_history_row(products)
            if row is not None:
                from .runtime.history_store import (
                    _matching_native_history_mirror,
                )

                if _matching_native_history_mirror(row) == _mirror:
                    try:
                        verified_mirror = _mirror[0].verify(_mirror[1], row)
                    except ValueError:
                        verified_mirror = False
                    if verified_mirror and self._same_mirrored_native_history(
                        key, products, row, _mirror
                    ):
                        return
        hits = self.hits
        existing = self.get(key)
        self.hits = hits
        if (
            existing is not None
            and set(existing) == set(products)
            and all(
                numpy.array_equal(existing[name], products[name])
                for name in existing
            )
        ):
            self._verified_histories[_key_digest(key)] = key
            return
        if row is None:
            row = _mapped_history_row(products)
        if row is not None:
            if _mirror is not None:
                from .runtime.history_store import (
                    _matching_native_history_mirror,
                )

                if _matching_native_history_mirror(row) != _mirror:
                    raise ValueError("Native history mirror binding differs")
            artifact = (
                self._share_mapped_history(
                    stem, _key_digest(key), row, products, _mirror
                )
                if _mirror is not None
                else None
            )
            if artifact is None:
                artifact = _write_mapped_histories(
                    self.root,
                    stem,
                    self.identity,
                    _key_digest(key),
                    self.producer,
                    row,
                    products,
                    mirror=_mirror,
                )
        else:
            content = hashlib.sha256()
            for name, values in sorted(products.items()):
                array = numpy.asarray(values)
                content.update(
                    repr((name, array.dtype.str, array.shape)).encode()
                )
                content.update(array.tobytes())
            # Immutable products keep an older index valid on interruption.
            product_stem = stem + ".product-" + content.hexdigest()
            artifact = evidence_assets.write_array_products(
                self.root,
                product_stem,
                {
                    "identity": self.identity,
                    "key_sha256": _key_digest(key),
                    "producer": self.producer,
                    "histories": products,
                },
            )
        evidence_assets.write_json_artifact(
            self.root,
            stem + ".index.json",
            {
                "schema_version": 1,
                "identity": self.identity,
                "key_sha256": _key_digest(key),
                "producer": self.producer,
                "artifact": artifact,
            },
        )
        if row is not None and _mirror is not None:
            self._mapped_history_archives.setdefault(_mirror[0], {})[
                _mirror[1]
            ] = artifact
        self.writes += 1
        self._verified_histories[_key_digest(key)] = key


class RKCheckpoint:
    """Persist completed RK intervals as immutable, identity-bound chunks."""

    def __init__(
        self, durable, key, *, interval_seconds=30.0, stats_fields=None
    ):
        """Bind a grouped trajectory to its exact schedule and producer."""

        self.durable = durable
        self.key = key
        self.stats_fields = frozenset(
            stats_fields
            if stats_fields is not None
            else (
                "rk_stage_count",
                "total_substep_count",
                "maximum_substeps",
                "split_interval_count",
                "split_group_count",
                "completed_work",
            )
        )
        self.interval_seconds = float(interval_seconds)
        if self.interval_seconds < 0 or not numpy.isfinite(
            self.interval_seconds
        ):
            raise ValueError(
                "Checkpoint interval must be finite and nonnegative"
            )
        self.stem = durable._stem(("rk_checkpoint", key))
        self.key_sha256 = _key_digest(key)
        self.entries = []
        self.saved_nodes = 0
        self.restored_intervals = 0
        self.restored_rk_stages = 0
        self.published_chunks = 0
        self.last_save = time.monotonic()

    def restore(self, histories):
        """Validate and restore a complete, contiguous saved history prefix."""

        from .runtime.history_store import _write_native_history_rows

        relative = self.stem + ".rk-index.json"
        if not self.durable._checkpoint_is_active(relative):
            return None
        pointer = evidence_assets.contained_path(self.durable.root, relative)
        if not pointer.exists():
            return None
        index = json.loads(pointer.read_text(encoding="utf-8"))
        if (
            index.get("schema_version") != 1
            or index.get("identity") != self.durable.identity
            or index.get("key_sha256") != self.key_sha256
            or not isinstance(index.get("chunks"), list)
            or not index["chunks"]
        ):
            raise ValueError("RK checkpoint identity or index differs")
        next_node = 0
        last_stats = None
        for entry in index["chunks"]:
            if not isinstance(entry, dict):
                raise ValueError("RK checkpoint chunk link is invalid")
            start, stop = entry.get("start"), entry.get("stop")
            if (
                not isinstance(start, int)
                or not isinstance(stop, int)
                or start != next_node
                or stop <= start
                or stop > histories.shape[1]
            ):
                raise ValueError("RK checkpoint chunks are not contiguous")
            payload = self.durable._read_array_products(
                entry["artifact"], materialize=True
            )
            values = payload.get("histories")
            if (
                payload.get("identity") != self.durable.identity
                or payload.get("key_sha256") != self.key_sha256
                or payload.get("start") != start
                or payload.get("stop") != stop
                or not isinstance(values, numpy.ndarray)
                or values.shape
                != (histories.shape[0], stop - start, histories.shape[2])
                or not numpy.all(numpy.isfinite(values))
                or not isinstance(payload.get("stats"), dict)
            ):
                raise ValueError("RK checkpoint payload differs")
            _write_native_history_rows(histories, start, values)
            last_stats = payload["stats"]
            next_node = stop
        if set(last_stats) != self.stats_fields or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in last_stats.values()
        ):
            raise ValueError("RK checkpoint work counters are invalid")
        self.entries = list(index["chunks"])
        self.saved_nodes = next_node
        self.restored_intervals = next_node - 1
        self.restored_rk_stages = last_stats.get("rk_stage_count", 0)
        self.durable._checkpoint_restored(relative)
        return next_node - 1, dict(last_stats)

    def record(self, histories, completed_interval, stats):
        """Publish only newly completed nodes when the time budget elapses."""

        now = time.monotonic()
        # A retired prefix only matters once a publication is due. Avoid a
        # filesystem lookup on every completed native integration interval.
        if now - self.last_save < self.interval_seconds:
            return
        if not self.durable._checkpoint_write_allowed():
            self.last_save = now
            return
        if (
            self.durable.checkpoint_only
            and self.entries
            and not (
                evidence_assets.contained_path(
                    self.durable.root, self.stem + ".rk-index.json"
                ).exists()
            )
        ):
            self.entries = []
            self.saved_nodes = 0
        stop = int(completed_interval) + 1
        if stop <= self.saved_nodes:
            return
        if not self.entries:
            self.durable._discard_inactive_checkpoint(
                self.stem, "rk", self.key_sha256
            )
        self.durable._start_checkpoint(self.stem, "rk", self.key_sha256)
        start = self.saved_nodes
        artifact = evidence_assets.write_array_products(
            self.durable.root,
            self.stem + ".rk-chunk-" + uuid.uuid4().hex,
            {
                "identity": self.durable.identity,
                "key_sha256": self.key_sha256,
                "producer": self.durable.producer,
                "start": start,
                "stop": stop,
                "histories": numpy.asarray(histories[:, start:stop, :]),
                "stats": stats,
            },
        )
        entries = [
            *self.entries,
            {"start": start, "stop": stop, "artifact": artifact},
        ]
        index_entry = evidence_assets.write_json_artifact(
            self.durable.root,
            self.stem + ".rk-index.json",
            {
                "schema_version": 1,
                "identity": self.durable.identity,
                "key_sha256": self.key_sha256,
                "chunks": entries,
            },
        )
        self.durable._publish_checkpoint(index_entry)
        self.entries = entries
        self.saved_nodes = stop
        self.published_chunks += 1
        self.last_save = time.monotonic()


class BDFCheckpoint:
    """Persist accepted BDF steps and incremental sampled histories."""

    def __init__(self, durable, key, *, interval_seconds=30.0):
        """Bind a trajectory to its complete solver and physical identity."""

        self.durable = durable
        self.key = key
        self.interval_seconds = float(interval_seconds)
        if (
            not numpy.isfinite(self.interval_seconds)
            or self.interval_seconds < 0
        ):
            raise ValueError(
                "Checkpoint interval must be finite and nonnegative"
            )
        self.stem = durable._stem(("bdf_checkpoint", key))
        self.key_sha256 = _key_digest(key)
        self.entries = []
        self.saved_nodes = 0
        self.last_save = time.monotonic()
        self.restored_steps = 0
        self.restored_nfev = 0
        self.restored_samples = 0
        self.published_chunks = 0
        self._restore_ready = False

    def due(self):
        """Return whether another accepted step should be persisted."""

        now = time.monotonic()
        if now - self.last_save < self.interval_seconds:
            return False
        if not self.durable._checkpoint_write_allowed():
            self.last_save = now
            return False
        return True

    def restore(self, history):
        """Validate an exact prefix and return its latest solver snapshot."""

        self._restore_ready = False
        relative = self.stem + ".bdf-index.json"
        if not self.durable._checkpoint_is_active(relative):
            return None
        pointer = evidence_assets.contained_path(self.durable.root, relative)
        if not pointer.exists():
            return None
        index = json.loads(pointer.read_text(encoding="utf-8"))
        if (
            not isinstance(index, dict)
            or index.get("schema_version") != 1
            or index.get("identity") != self.durable.identity
            or index.get("key_sha256") != self.key_sha256
            or not isinstance(index.get("chunks"), list)
            or not index["chunks"]
        ):
            raise ValueError("BDF checkpoint identity or index differs")
        if not isinstance(history, numpy.ndarray) or history.ndim != 2:
            raise ValueError("BDF checkpoint history shape is invalid")
        next_node = 0
        previous_steps = 0
        previous_t = float("-inf")
        last_state = None
        for entry in index["chunks"]:
            if not isinstance(entry, dict):
                raise ValueError("BDF checkpoint chunk link is invalid")
            start, stop = entry.get("start"), entry.get("stop")
            if (
                not isinstance(start, int)
                or not isinstance(stop, int)
                or start != next_node
                or stop < start
                or stop > history.shape[1]
            ):
                raise ValueError("BDF checkpoint chunks are not contiguous")
            payload = evidence_assets.read_array_products(
                self.durable.root,
                entry["artifact"],
                materialize=True,
                array_destinations={("history",): history[:, start:stop]},
            )
            if not isinstance(payload, dict):
                raise ValueError("BDF checkpoint payload differs")
            values = payload.get("history")
            state = payload.get("state")
            if (
                payload.get("identity") != self.durable.identity
                or payload.get("key_sha256") != self.key_sha256
                or payload.get("producer") != entry.get("producer")
                or payload.get("start") != start
                or payload.get("stop") != stop
                or not isinstance(values, numpy.ndarray)
                or values.shape != (history.shape[0], stop - start)
                or not isinstance(state, dict)
            ):
                raise ValueError("BDF checkpoint payload differs")
            steps, epoch = state.get("accepted_steps"), state.get("t")
            if (
                not isinstance(steps, int)
                or isinstance(steps, bool)
                or steps <= previous_steps
                or not isinstance(epoch, (int, float))
                or not numpy.isfinite(epoch)
                or epoch <= previous_t
                or state.get("evaluated") != stop
            ):
                raise ValueError("BDF checkpoint progression is invalid")
            next_node, previous_steps, previous_t = stop, steps, epoch
            last_state = state
        self.entries = list(index["chunks"])
        self.saved_nodes = next_node
        self.restored_steps = last_state["accepted_steps"]
        nfev = last_state.get("nfev")
        if not isinstance(nfev, int) or isinstance(nfev, bool) or nfev < 0:
            raise ValueError("BDF checkpoint work counters are invalid")
        self.restored_nfev = nfev
        self.restored_samples = next_node
        self._restore_ready = True
        return last_state

    def confirm_restore(self):
        """Release the prefix after the solver validates its full snapshot."""

        if not self._restore_ready:
            raise ValueError("BDF checkpoint has not been restored")
        self.durable._checkpoint_restored(self.stem + ".bdf-index.json")
        self._restore_ready = False

    def record(self, history, evaluated, state):
        """Atomically publish new samples and one completed solver step."""

        now = time.monotonic()
        if (
            self.durable.checkpoint_only
            and self.entries
            and not (
                evidence_assets.contained_path(
                    self.durable.root, self.stem + ".bdf-index.json"
                ).exists()
            )
        ):
            self.entries = []
            self.saved_nodes = 0
        stop = int(evaluated)
        if stop < self.saved_nodes or stop > history.shape[1]:
            raise ValueError("BDF checkpoint sample count is invalid")
        if now - self.last_save < self.interval_seconds:
            return
        if not self.durable._checkpoint_write_allowed():
            self.last_save = now
            return
        if not self.entries:
            self.durable._discard_inactive_checkpoint(
                self.stem, "bdf", self.key_sha256
            )
        self.durable._start_checkpoint(self.stem, "bdf", self.key_sha256)
        start = self.saved_nodes
        artifact = evidence_assets.write_array_products(
            self.durable.root,
            self.stem + ".bdf-chunk-" + uuid.uuid4().hex,
            {
                "identity": self.durable.identity,
                "key_sha256": self.key_sha256,
                "producer": self.durable.producer,
                "start": start,
                "stop": stop,
                "history": numpy.asarray(history[:, start:stop]),
                "state": state,
            },
        )
        entries = [
            *self.entries,
            {
                "start": start,
                "stop": stop,
                "producer": self.durable.producer,
                "artifact": artifact,
            },
        ]
        index_entry = evidence_assets.write_json_artifact(
            self.durable.root,
            self.stem + ".bdf-index.json",
            {
                "schema_version": 1,
                "identity": self.durable.identity,
                "key_sha256": self.key_sha256,
                "chunks": entries,
            },
        )
        self.durable._publish_checkpoint(index_entry)
        self.entries = entries
        self.saved_nodes = stop
        self.published_chunks += 1
        self.last_save = time.monotonic()


def active_durable_histories():
    """Return the explicitly scoped completion-attempt history store."""

    return _ACTIVE.get()


def active_durable_products():
    """Keep request-local products separate from checkpoint-only storage."""

    store = active_durable_histories()
    return store if store is not None and not store.checkpoint_only else None


@contextmanager
def without_durable_histories():
    """Suspend persistent work retention within this execution scope."""

    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@contextmanager
def _exclusive_file_lease(path):
    """Hold an OS-released, nonblocking exclusive lease on one file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            if not stream.read(1):
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno in (errno.EACCES, errno.EAGAIN):
                    raise BlockingIOError(
                        "File lease is already held"
                    ) from error
                raise
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def _checkpoint_lease(store):
    """Prevent concurrent writers from retiring each other's checkpoints."""

    path = evidence_assets.contained_path(
        store.root, "resume/.active-checkpoint.lock"
    )
    with _exclusive_file_lease(path):
        marker = evidence_assets.contained_path(
            store.root, "resume/active-checkpoint.json"
        )
        if marker.exists():
            state = json.loads(marker.read_text(encoding="utf-8"))
            if (
                state.get("schema_version") != 1
                or state.get("identity") != store.identity
            ):
                raise ValueError("Active checkpoint has another identity")
            if state.get("index") is None:
                state = store._recover_initial_checkpoint(state)
            if state is not None and state.get("retired") is not None:
                store._remove_retired_checkpoint(state["retired"])
                state["retired"] = None
                evidence_assets.write_json_artifact(
                    store.root, "resume/active-checkpoint.json", state
                )
            if state is not None:
                store._recover_checkpoint_index(state)
                store.restart_pending = state["index"]["path"]
        else:
            scope = evidence_assets.contained_path(
                store.root, f"resume/{store.scope}"
            )
            if any(scope.glob("*.rk-index.json")) or any(
                scope.glob("*.bdf-index.json")
            ):
                raise ValueError(
                    "Existing checkpoints require a reviewed transition"
                )
        yield


@contextmanager
def retain_durable_histories(
    root, identity, producer, *, checkpoint_only=False
):
    """Enable restart-safe reuse within this completion attempt."""

    store = DurableHistories(
        root, identity, producer, checkpoint_only=checkpoint_only
    )
    lease = _checkpoint_lease(store) if checkpoint_only else nullcontext()
    with lease:
        token = _ACTIVE.set(store)
        try:
            yield store
        finally:
            _ACTIVE.reset(token)
