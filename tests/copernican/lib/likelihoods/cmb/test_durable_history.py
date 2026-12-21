"""Exercise completion history persistence across process boundaries."""

import errno
import gc as garbage_collector
import hashlib
import json
import os
import subprocess  # nosec B404 - fixed local Python test producers.
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy

from copernican.lib.likelihoods.cmb import durable_history, evidence_assets
from copernican.lib.likelihoods.cmb.runtime import cache, history_store
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)


class DurableHistoryTestCase(unittest.TestCase):
    """Reject stale and damaged raw work without borrowing a certificate."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(cache.clear_cmb_caches)
        cache.clear_cmb_caches()
        self.root = Path(self.directory.name)
        self.identity = {"physical": "a" * 64, "numerical": "b" * 64}
        self.key = ("mode", 0.3, (b"weights", 63))
        self.values = {"source": numpy.array([1.0, 2.0, 3.0])}

    def test_normalized_native_scales_require_exact_exponent_encoding(self):
        """Reject incomplete and malformed retained-exponent scales."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            encode_scale_exponents,
        )

        mantissa = durable_history.NORMALIZED_HISTORY_SCALES
        exponent = durable_history.NORMALIZED_HISTORY_SCALE_EXPONENTS
        key = ("native_evolution_history", "mode")
        products = {
            "eta": numpy.array([0.0, 1.0]),
            "state:x": numpy.array([1.0, 2.0]),
            mantissa: numpy.array([0.5]),
            exponent: encode_scale_exponents([-(2**80)]),
        }
        durable_history._validate_history_vectors(key, products)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            durable_history._validate_history_vectors(
                key,
                {
                    name: value
                    for name, value in products.items()
                    if name != exponent
                },
            )
        with self.assertRaisesRegex(ValueError, "invalid"):
            durable_history._validate_history_vectors(
                key, {**products, exponent: numpy.array([49.5])}
            )

    def _mapped_products(self):
        """Use a permuted complete mapped row spanning multiple tiles."""

        mapped = numpy.memmap(
            self.root / "native.dat", mode="w+", dtype=float, shape=(2, 37, 19)
        )
        self.addCleanup(mapped._mmap.close)
        mapped[:] = numpy.random.default_rng(17).standard_normal(mapped.shape)
        mapped[1, 0, 2] = -0.0
        products = {"eta": numpy.arange(37, dtype=float)[::-1]}
        products.update(
            (f"state:s{column:02d}", mapped[1, :, 18 - column])
            for column in range(19)
        )
        return mapped, products

    def _with_mirrored_histories(self, inspect):
        """Exercise a real request-owned mapped history and blocked mirror."""

        @history_store.with_native_history_storage
        def run():
            with (
                durable_history.retain_durable_histories(
                    self.root, self.identity, "cases/first"
                ) as store,
                retain_source_histories(max_bytes=0),
                mock.patch.object(
                    history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
                ),
            ):
                history = history_store.allocate_native_history((1, 37, 19))
                history_store._enable_native_history_mirror(history)
                values = numpy.random.default_rng(42).standard_normal(
                    history.shape
                )
                history_store._write_native_history_rows(history, 0, values)
                eta = numpy.arange(37, dtype=float)
                states = {
                    f"s{index:02d}": history[0, :, index]
                    for index in range(history.shape[2])
                }
                inspect(store, history, eta, states)

        run()

    def _native_history_manifest(self, store, label):
        """Return the real pointer and manifest for a native-history key."""

        key = ("native_evolution_history", (label,))
        path = store.root / (store._stem(key) + ".index.json")
        pointer = json.loads(path.read_text(encoding="utf-8"))
        manifest = evidence_assets.read_json_artifact(
            store.root, pointer["artifact"]
        )
        return key, path, pointer, manifest

    def test_mirrored_histories_share_reference_safe_binary_storage(self):
        """Independent keys survive removal of their peer's archive link."""

        def inspect(store, history, eta, states):
            cache.set_cmb_evolution_history(("first",), eta, states)
            cache.set_cmb_evolution_history(("second",), eta, states)
            first = self._native_history_manifest(store, "first")
            second = self._native_history_manifest(store, "second")
            self.assertNotEqual(
                first[2]["key_sha256"], second[2]["key_sha256"]
            )
            self.assertNotEqual(first[2]["artifact"], second[2]["artifact"])
            first_binary = store.root / first[3]["binary"]["path"]
            second_binary = store.root / second[3]["binary"]["path"]
            self.assertNotEqual(first_binary, second_binary)
            self.assertTrue(os.path.samefile(first_binary, second_binary))
            for entry in (first, second):
                restored = store.get(entry[0])
                numpy.testing.assert_array_equal(restored["eta"], eta)
                for name, values in states.items():
                    numpy.testing.assert_array_equal(
                        restored[f"state:{name}"], values
                    )
            first[1].unlink()
            (store.root / first[2]["artifact"]["path"]).unlink()
            first_binary.unlink()
            reopened = durable_history.DurableHistories(
                store.root, self.identity, "cases/reopened"
            )
            restored = reopened.get(second[0])
            numpy.testing.assert_array_equal(
                restored["state:s00"], states["s00"]
            )
            owner = history_store._native_history_mirror(history)
            reference = weakref.ref(owner)
            history_store._release_native_history_mirror(history)
            del owner
            garbage_collector.collect()
            self.assertIsNone(reference())

        self._with_mirrored_histories(inspect)

    def test_mirrored_sharing_rejects_different_content_and_scope(self):
        """Different data, state mapping and producers cannot share a link."""

        def inspect(store, history, eta, states):
            cache.set_cmb_evolution_history(("base",), eta, states)
            base = self._native_history_manifest(store, "base")
            base_binary = store.root / base[3]["binary"]["path"]
            cache.set_cmb_evolution_history(("grid",), eta + 0.125, states)
            changed_grid = self._native_history_manifest(store, "grid")
            self.assertFalse(
                os.path.samefile(
                    base_binary, store.root / changed_grid[3]["binary"]["path"]
                )
            )
            permuted = dict(states)
            permuted["s00"], permuted["s01"] = states["s01"], states["s00"]
            cache.set_cmb_evolution_history(("permuted",), eta, permuted)
            changed_states = self._native_history_manifest(store, "permuted")
            self.assertFalse(
                os.path.samefile(
                    base_binary,
                    store.root / changed_states[3]["binary"]["path"],
                )
            )
            with durable_history.retain_durable_histories(
                self.root, self.identity, "cases/other"
            ) as other:
                cache.set_cmb_evolution_history(("producer",), eta, states)
                different = self._native_history_manifest(other, "producer")
                self.assertFalse(
                    os.path.samefile(
                        base_binary,
                        other.root / different[3]["binary"]["path"],
                    )
                )
            other_identity = {**self.identity, "physical": "c" * 64}
            with durable_history.retain_durable_histories(
                self.root, other_identity, "cases/first"
            ) as other:
                cache.set_cmb_evolution_history(("identity",), eta, states)
                different = self._native_history_manifest(other, "identity")
                self.assertFalse(
                    os.path.samefile(
                        base_binary,
                        other.root / different[3]["binary"]["path"],
                    )
                )
            old_value = history[0, 3, 5].copy()
            history[0, 3, 5] += 1
            with self.assertRaisesRegex(ValueError, "mirror differs"):
                cache.set_cmb_evolution_history(("changed",), eta, states)
            history[0, 3, 5] = old_value
            self.assertIsNone(
                store.get(("native_evolution_history", ("changed",)))
            )

        self._with_mirrored_histories(inspect)

    def test_mirrored_sharing_survives_link_and_index_failures(self):
        """Unsupported links fall back; interrupted indexes stay intact."""

        def inspect(store, _history, eta, states):
            cache.set_cmb_evolution_history(("base",), eta, states)
            base = self._native_history_manifest(store, "base")
            with mock.patch.object(
                durable_history.os,
                "link",
                side_effect=OSError(
                    getattr(errno, "ENOTSUP", errno.EPERM),
                    "links unavailable",
                ),
            ):
                cache.set_cmb_evolution_history(("fallback",), eta, states)
            fallback = self._native_history_manifest(store, "fallback")
            self.assertFalse(
                os.path.samefile(
                    store.root / base[3]["binary"]["path"],
                    store.root / fallback[3]["binary"]["path"],
                )
            )
            numpy.testing.assert_array_equal(
                store.get(fallback[0])["eta"], eta
            )
            with (
                mock.patch.object(
                    durable_history.os,
                    "link",
                    side_effect=OSError(errno.EIO, "link I/O failure"),
                ),
                self.assertRaisesRegex(OSError, "link I/O failure"),
            ):
                cache.set_cmb_evolution_history(("io-error",), eta, states)
            self.assertIsNone(
                store.get(("native_evolution_history", ("io-error",)))
            )
            self.assertFalse(list(store.root.rglob(".pending-*")))
            replace = durable_history.os.replace

            def interrupt_link(source, destination):
                if str(destination).endswith(".npz"):
                    raise OSError("interrupted archive link")
                return replace(source, destination)

            with (
                mock.patch.object(
                    durable_history.os, "replace", side_effect=interrupt_link
                ),
                self.assertRaisesRegex(OSError, "interrupted archive link"),
            ):
                cache.set_cmb_evolution_history(("rename-error",), eta, states)
            self.assertIsNone(
                store.get(("native_evolution_history", ("rename-error",)))
            )
            self.assertFalse(list(store.root.rglob(".pending-*")))
            cache.set_cmb_evolution_history(("old",), eta + 0.125, states)
            old = self._native_history_manifest(store, "old")
            old_index = old[1].read_bytes()
            cache.set_cmb_evolution_history(("prime",), eta, states)
            original_write = evidence_assets.write_json_artifact

            def interrupt(root, relative, payload):
                if str(relative) == old[1].relative_to(root).as_posix():
                    raise InterruptedError("interrupted index")
                return original_write(root, relative, payload)

            with (
                mock.patch.object(
                    evidence_assets,
                    "write_json_artifact",
                    side_effect=interrupt,
                ),
                self.assertRaisesRegex(InterruptedError, "interrupted index"),
            ):
                cache.set_cmb_evolution_history(("old",), eta, states)
            self.assertEqual(old[1].read_bytes(), old_index)
            numpy.testing.assert_array_equal(
                store.get(old[0])["eta"], eta + 0.125
            )

        self._with_mirrored_histories(inspect)

    def test_mirrored_sharing_rejects_a_damaged_shared_archive(self):
        """Both linked keys and future reuse reject modified bytes."""

        def inspect(store, _history, eta, states):
            cache.set_cmb_evolution_history(("first",), eta, states)
            cache.set_cmb_evolution_history(("second",), eta, states)
            first = self._native_history_manifest(store, "first")
            second = self._native_history_manifest(store, "second")
            binary = store.root / second[3]["binary"]["path"]
            with binary.open("ab") as stream:
                stream.write(b"corrupt")
            for entry in (first, second):
                with self.assertRaisesRegex(ValueError, "binary digest"):
                    store.get(entry[0])
            with self.assertRaisesRegex(ValueError, "binary digest"):
                cache.set_cmb_evolution_history(("third",), eta, states)

        self._with_mirrored_histories(inspect)

    def test_existing_mirrored_history_compares_without_materializing(self):
        """An identical archive is checked without loading every array."""

        def inspect(store, _history, eta, states):
            cache.set_cmb_evolution_history(("same",), eta, states)
            original = self._native_history_manifest(store, "same")
            original_index = original[1].read_bytes()
            writes = store.writes
            with mock.patch.object(
                store, "get", side_effect=AssertionError("materialized")
            ):
                cache.set_cmb_evolution_history(("same",), eta, states)
            signed_zero = eta.copy()
            signed_zero[0] = -0.0
            cache.set_cmb_evolution_history(("same",), signed_zero, states)
            self.assertEqual(original[1].read_bytes(), original_index)
            self.assertEqual(store.writes, writes)
            self.assertIsNotNone(store.verified_history_token(original[0]))
            with durable_history.retain_durable_histories(
                self.root, self.identity, "cases/next"
            ) as reopened:
                with mock.patch.object(
                    reopened, "get", side_effect=AssertionError("materialized")
                ):
                    cache.set_cmb_evolution_history(("same",), eta, states)
                self.assertEqual(reopened.writes, 0)
                self.assertEqual(original[1].read_bytes(), original_index)
                self.assertIsNotNone(
                    reopened.verified_history_token(original[0])
                )

        self._with_mirrored_histories(inspect)

    def test_existing_mirrored_history_preserves_signed_zero_equality(self):
        """Different zero encodings retain NumPy's equality semantics."""

        def inspect(store, history, eta, states):
            mirror = history_store._native_history_mirror(history)

            def set_zero(value):
                history[0, 0, 0] = value
                mirror.blocks.setflags(write=True)
                mirror.blocks[0, 0, 0, 0] = value
                mirror.blocks.setflags(write=False)

            set_zero(-0.0)
            cache.set_cmb_evolution_history(("same",), eta, states)
            original = self._native_history_manifest(store, "same")
            original_index = original[1].read_bytes()
            writes = store.writes
            set_zero(0.0)
            with mock.patch.object(store, "get", wraps=store.get) as get:
                cache.set_cmb_evolution_history(("same",), eta, states)
            get.assert_called_once()
            self.assertEqual(original[1].read_bytes(), original_index)
            self.assertEqual(store.writes, writes)

        self._with_mirrored_histories(inspect)

    def test_existing_mirrored_history_detects_changes_and_corruption(self):
        """Changed values publish normally; damaged archives fail closed."""

        def inspect(store, _history, eta, states):
            cache.set_cmb_evolution_history(("same",), eta, states)
            original = self._native_history_manifest(store, "same")
            changed_eta = eta.copy()
            changed_eta[-1] += 0.25
            cache.set_cmb_evolution_history(("same",), changed_eta, states)
            changed = self._native_history_manifest(store, "same")
            self.assertNotEqual(
                changed[2]["artifact"], original[2]["artifact"]
            )
            numpy.testing.assert_array_equal(
                store.get(changed[0])["eta"], changed_eta
            )
            binary = store.root / changed[3]["binary"]["path"]
            with binary.open("ab") as stream:
                stream.write(b"corrupt")
            previous_index = changed[1].read_bytes()
            with self.assertRaisesRegex(ValueError, "binary digest"):
                cache.set_cmb_evolution_history(("same",), changed_eta, states)
            self.assertEqual(changed[1].read_bytes(), previous_index)

        self._with_mirrored_histories(inspect)

    def test_existing_mirrored_history_rejects_forged_producer(self):
        """A matching archive cannot bypass the linked producer check."""

        def inspect(store, _history, eta, states):
            cache.set_cmb_evolution_history(("same",), eta, states)
            existing = self._native_history_manifest(store, "same")
            pointer = dict(existing[2], producer="cases/forged")
            existing[1].write_text(json.dumps(pointer), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "history link differs"):
                cache.set_cmb_evolution_history(("same",), eta, states)

        self._with_mirrored_histories(inspect)

    def test_existing_mirrored_history_rejects_invalid_array_digest(self):
        """The bounded comparison still verifies each retained array."""

        def inspect(store, _history, eta, states):
            cache.set_cmb_evolution_history(("same",), eta, states)
            existing = self._native_history_manifest(store, "same")
            manifest = existing[3]
            node = manifest["products"]["items"]["histories"]["items"][
                "state:s00"
            ]
            manifest["arrays"][node["key"]]["sha256"] = "0" * 64
            altered = evidence_assets.write_json_artifact(
                store.root, "forged-history.json", manifest
            )
            pointer = dict(existing[2], artifact=altered)
            existing[1].write_text(json.dumps(pointer), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "array differs"):
                cache.set_cmb_evolution_history(("same",), eta, states)

        self._with_mirrored_histories(inspect)

    def test_existing_mirrored_history_preserves_native_grid_validation(self):
        """A matching archive with an invalid native grid is rejected."""

        def inspect(store, _history, eta, states):
            descending = eta[::-1].copy()
            cache.set_cmb_evolution_history(("same",), descending, states)
            with self.assertRaisesRegex(
                ValueError, "native history is invalid"
            ):
                cache.set_cmb_evolution_history(("same",), descending, states)

        self._with_mirrored_histories(inspect)

    def test_mapped_writer_matches_general_artifact_and_readback(self):
        """Mapped tiles preserve the exact existing digest and archive form."""

        _, products = self._mapped_products()
        fast = durable_history.DurableHistories(
            self.root / "fast", self.identity, "cases/first"
        )
        baseline = durable_history.DurableHistories(
            self.root / "baseline", self.identity, "cases/first"
        )
        with mock.patch.object(
            durable_history,
            "_write_mapped_histories",
            wraps=durable_history._write_mapped_histories,
        ) as writer:
            fast.set(self.key, products)
            writer.assert_called_once()
        with mock.patch.object(
            durable_history, "_mapped_history_row", return_value=None
        ):
            baseline.set(self.key, products)
        relative = fast._stem(self.key) + ".index.json"
        index = json.loads((fast.root / relative).read_text())
        self.assertEqual(
            index, json.loads((baseline.root / relative).read_text())
        )
        entry = index["artifact"]
        fast_manifest = evidence_assets.read_json_artifact(fast.root, entry)
        baseline_manifest = evidence_assets.read_json_artifact(
            baseline.root, entry
        )
        self.assertEqual(fast_manifest, baseline_manifest)
        binary = fast_manifest["binary"]["path"]
        self.assertEqual(
            (fast.root / binary).read_bytes(),
            (baseline.root / binary).read_bytes(),
        )
        restored = fast.get(self.key)
        for name, values in products.items():
            numpy.testing.assert_array_equal(restored[name], values)

    def test_mapped_writer_falls_back_for_other_histories(self):
        """Unsorted, partial, duplicated and mixed arrays use the old path."""

        _, products = self._mapped_products()
        cases = [
            dict(reversed(list(products.items()))),
            {
                name: values
                for name, values in products.items()
                if name != "state:s00"
            },
            {**products, "state:s00": products["state:s01"]},
            {**products, "eta": products["eta"].astype(numpy.float32)},
            {**products, "unrelated": products["eta"]},
        ]
        store = durable_history.DurableHistories(
            self.root / "fallback", self.identity, "cases/first"
        )
        with mock.patch.object(
            durable_history,
            "_write_mapped_histories",
            side_effect=AssertionError("unexpected mapped writer"),
        ):
            for index, case in enumerate(cases):
                key = ("fallback", index)
                store.set(key, case)
                restored = store.get(key)
                for name, values in case.items():
                    numpy.testing.assert_array_equal(restored[name], values)
            with mock.patch.object(durable_history, "_MAPPED_TILE_CELLS", 20):
                store.set(("oversized",), products)

    def test_mapped_writer_publishes_when_duplicate_archive_cannot_fit(self):
        """One archive is sufficient even when another copy cannot fit."""

        _, products = self._mapped_products()
        store = durable_history.DurableHistories(
            self.root / "single-archive", self.identity, "cases/first"
        )
        with mock.patch(
            "shutil.copyfileobj", side_effect=OSError("disk budget exceeded")
        ):
            try:
                store.set(self.key, products)
            except OSError as error:
                self.fail(f"Publishing needed a duplicate archive: {error}")
        restored = store.get(self.key)
        for name, values in products.items():
            numpy.testing.assert_array_equal(restored[name], values)

    def test_mapped_writer_cleans_up_if_archive_promotion_fails(self):
        """Interrupted archive publication leaves the old index readable."""

        mapped, products = self._mapped_products()
        store = durable_history.DurableHistories(
            self.root / "promotion", self.identity, "cases/first"
        )
        store.set(self.key, products)
        index_path = store.root / (store._stem(self.key) + ".index.json")
        old_index = index_path.read_bytes()
        old_values = store.get(self.key)["state:s15"].copy()
        mapped[1, 4, 3] = 2.0
        for operation in ("os.fsync", "os.replace"):
            with (
                self.subTest(operation=operation),
                mock.patch(operation, side_effect=OSError("interrupted")),
                self.assertRaisesRegex(OSError, "interrupted"),
            ):
                store.set(self.key, products)
            self.assertEqual(index_path.read_bytes(), old_index)
            self.assertFalse(list(store.root.rglob(".pending-*")))
            numpy.testing.assert_array_equal(
                store.get(self.key)["state:s15"], old_values
            )
        with (
            mock.patch(
                "numpy.lib.format.write_array", side_effect=KeyboardInterrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            store.set(self.key, products)
        self.assertEqual(index_path.read_bytes(), old_index)
        self.assertFalse(list(store.root.rglob(".pending-*")))
        numpy.testing.assert_array_equal(
            store.get(self.key)["state:s15"], old_values
        )

    def test_mapped_writer_rejects_nonfinite_and_preserves_old_index(self):
        """Failed streamed writes cannot publish invalid or partial data."""

        mapped, products = self._mapped_products()
        store = durable_history.DurableHistories(
            self.root / "atomic", self.identity, "cases/first"
        )
        for value in (numpy.nan, numpy.inf, -numpy.inf):
            mapped[1, 4, 3] = value
            with self.assertRaisesRegex(ValueError, "arrays must be finite"):
                store.set(self.key, products)
            self.assertIsNone(store.get(self.key))
        mapped[1, 4, 3] = 1.0
        products["eta"][5] = numpy.nan
        with self.assertRaisesRegex(ValueError, "arrays must be finite"):
            store.set(self.key, products)
        products["eta"][5] = 31.0
        store.set(self.key, products)
        index_path = store.root / (store._stem(self.key) + ".index.json")
        old_index = index_path.read_bytes()
        old_values = store.get(self.key)["state:s15"].copy()
        mapped[1, 4, 3] = 2.0
        with (
            mock.patch.object(
                evidence_assets,
                "_atomic_write",
                side_effect=OSError("interrupted publication"),
            ),
            self.assertRaisesRegex(OSError, "interrupted publication"),
        ):
            store.set(self.key, products)
        self.assertEqual(index_path.read_bytes(), old_index)
        numpy.testing.assert_array_equal(
            store.get(self.key)["state:s15"], old_values
        )
        original_write = evidence_assets.write_json_artifact

        def interrupt_index(root, relative, payload):
            if str(relative).endswith(".index.json"):
                raise OSError("interrupted index")
            return original_write(root, relative, payload)

        with (
            mock.patch.object(
                evidence_assets,
                "write_json_artifact",
                side_effect=interrupt_index,
            ),
            self.assertRaisesRegex(OSError, "interrupted index"),
        ):
            store.set(self.key, products)
        self.assertEqual(index_path.read_bytes(), old_index)
        numpy.testing.assert_array_equal(
            store.get(self.key)["state:s15"], old_values
        )

    def test_bdfcheckpoint_due_respects_elapsed_interval(self):
        """BDFCheckpoint.due uses the configured monotonic time budget."""

        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first"
        )
        with mock.patch.object(
            durable_history.time, "monotonic", return_value=1
        ):
            checkpoint = durable_history.BDFCheckpoint(
                store, self.key, interval_seconds=3
            )
        self.assertIsInstance(checkpoint, durable_history.BDFCheckpoint)
        with mock.patch.object(
            durable_history.time, "monotonic", return_value=3
        ):
            self.assertFalse(checkpoint.due())
        with mock.patch.object(
            durable_history.time, "monotonic", return_value=4
        ):
            self.assertTrue(checkpoint.due())

    def test_rk_checkpoint_validates_identity_chunks_and_atomic_index(self):
        """Partial histories reject changed identities and damaged chunks."""

        shape = (2, 6, 3)
        histories = numpy.arange(numpy.prod(shape), dtype=float).reshape(shape)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first"
        )
        key = ("mode", 0.3, "schedule-a")
        checkpoint = durable_history.RKCheckpoint(
            store, key, interval_seconds=0
        )
        self.assertIsNone(checkpoint.restore(numpy.empty(shape)))
        checkpoint.record(histories, 1, stats)
        old_index = evidence_assets.contained_path(
            self.root, checkpoint.stem + ".rk-index.json"
        ).read_bytes()
        original_write = evidence_assets.write_json_artifact

        def interrupt_index(root, relative, payload):
            if str(relative).endswith(".rk-index.json"):
                raise RuntimeError("interrupted checkpoint index")
            return original_write(root, relative, payload)

        with (
            mock.patch.object(
                evidence_assets,
                "write_json_artifact",
                side_effect=interrupt_index,
            ),
            self.assertRaisesRegex(RuntimeError, "checkpoint index"),
        ):
            checkpoint.record(histories, 3, stats)
        self.assertEqual(
            evidence_assets.contained_path(
                self.root, checkpoint.stem + ".rk-index.json"
            ).read_bytes(),
            old_index,
        )
        restored = durable_history.RKCheckpoint(
            durable_history.DurableHistories(
                self.root, self.identity, "cases/resume"
            ),
            key,
            interval_seconds=0,
        )
        output = numpy.empty(shape)
        self.assertEqual(restored.restore(output), (1, stats))
        numpy.testing.assert_array_equal(output[:, :2], histories[:, :2])
        restored.record(histories, 3, stats)
        output = numpy.empty(shape)
        self.assertEqual(restored.restore(output), (3, stats))
        numpy.testing.assert_array_equal(output[:, :4], histories[:, :4])
        self.assertIsNone(
            durable_history.RKCheckpoint(
                store, ("mode", 0.3, "schedule-b")
            ).restore(numpy.empty(shape))
        )
        changed = {**self.identity, "physical": "c" * 64}
        self.assertIsNone(
            durable_history.RKCheckpoint(
                durable_history.DurableHistories(
                    self.root, changed, "cases/changed"
                ),
                key,
            ).restore(numpy.empty(shape))
        )
        artifact = restored.entries[-1]["artifact"]
        path = evidence_assets.contained_path(self.root, artifact["path"])
        path.write_bytes(path.read_bytes() + b"damaged")
        with self.assertRaises(ValueError):
            restored.restore(numpy.empty(shape))

    def test_checkpoint_only_retires_prior_prefix_and_recomputes_it(self):
        """Keep one restart prefix and retain request-local sources."""

        histories = numpy.arange(18.0).reshape(1, 6, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            self.assertIsNone(durable_history.active_durable_products())
            with retain_source_histories(max_bytes=0) as sources:
                sources.set(self.key, self.values)
                numpy.testing.assert_array_equal(
                    sources.get(self.key)["source"], self.values["source"]
                )
                self.assertEqual(store.writes, 0)
            first = durable_history.RKCheckpoint(
                store, ("first",), interval_seconds=0
            )
            second = durable_history.RKCheckpoint(
                store, ("second",), interval_seconds=0
            )
            first.record(histories, 1, stats)
            first_index = self.root / (first.stem + ".rk-index.json")
            first_artifact = first.entries[0]["artifact"]
            first_binary = evidence_assets.read_json_artifact(
                self.root, first_artifact
            )["binary"]["path"]
            second.record(histories, 2, stats)
            self.assertFalse(first_index.exists())
            self.assertFalse((self.root / first_artifact["path"]).exists())
            self.assertFalse((self.root / first_binary).exists())
            first.record(histories, 3, stats)
            self.assertFalse(
                (self.root / (second.stem + ".rk-index.json")).exists()
            )
            self.assertEqual(len(first.entries), 1)
            restored = numpy.empty_like(histories)
            self.assertEqual(first.restore(restored), (3, stats))
            numpy.testing.assert_array_equal(restored[:, :4], histories[:, :4])
            with self.assertRaises((BlockingIOError, OSError)):
                with durable_history.retain_durable_histories(
                    self.root,
                    self.identity,
                    "cases/concurrent",
                    checkpoint_only=True,
                ):
                    pass
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/retry", checkpoint_only=True
        ) as store:
            fresh = durable_history.RKCheckpoint(store, ("first",))
            restored = numpy.empty_like(histories)
            self.assertEqual(fresh.restore(restored), (3, stats))
            numpy.testing.assert_array_equal(restored[:, :4], histories[:, :4])
        with self.assertRaisesRegex(ValueError, "another identity"):
            with durable_history.retain_durable_histories(
                self.root,
                {**self.identity, "physical": "c" * 64},
                "cases/changed",
                checkpoint_only=True,
            ):
                pass

    def test_rk_checkpoint_skips_filesystem_checks_until_due(self):
        """An inactive prefix is rechecked when a publication is due."""

        histories = numpy.arange(18.0).reshape(1, 6, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            with mock.patch.object(
                durable_history.time, "monotonic", return_value=0
            ):
                first = durable_history.RKCheckpoint(
                    store, ("first",), interval_seconds=0
                )
                second = durable_history.RKCheckpoint(
                    store, ("second",), interval_seconds=0
                )
                first.record(histories, 1, stats)
                second.record(histories, 2, stats)
            first.interval_seconds = 30
            original = evidence_assets.contained_path
            with (
                mock.patch.object(
                    durable_history.time, "monotonic", return_value=1
                ),
                mock.patch.object(
                    evidence_assets, "contained_path", wraps=original
                ) as contained_path,
            ):
                first.record(histories, 1, stats)
                contained_path.assert_not_called()
            self.assertEqual(first.published_chunks, 1)
            with mock.patch.object(
                durable_history.time, "monotonic", return_value=31
            ):
                first.record(histories, 1, stats)
            self.assertEqual(first.published_chunks, 2)
            self.assertEqual(len(first.entries), 1)
            restored = numpy.empty_like(histories)
            self.assertEqual(first.restore(restored), (1, stats))
            numpy.testing.assert_array_equal(restored[:, :2], histories[:, :2])

    def test_checkpoint_only_retires_bdf_and_rk_across_modes(self):
        """An interleaved BDF prefix is rebuilt after an RK replacement."""

        history = numpy.arange(8.0).reshape(2, 4)
        state = {"accepted_steps": 2, "t": 1.0, "evaluated": 2, "nfev": 5}
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            bdf = durable_history.BDFCheckpoint(
                store, ("bdf",), interval_seconds=0
            )
            rk_checkpoint = durable_history.RKCheckpoint(
                store, ("rk",), interval_seconds=0
            )
            bdf.record(history, 2, state)
            rk_checkpoint.record(numpy.arange(12.0).reshape(1, 4, 3), 1, stats)
            self.assertFalse(
                (self.root / (bdf.stem + ".bdf-index.json")).exists()
            )
            final_state = {
                "accepted_steps": 4,
                "t": 2.0,
                "evaluated": 4,
                "nfev": 9,
            }
            bdf.record(history, 4, final_state)
            self.assertFalse(
                (self.root / (rk_checkpoint.stem + ".rk-index.json")).exists()
            )
            restored = numpy.empty_like(history)
            self.assertEqual(bdf.restore(restored), final_state)
            numpy.testing.assert_array_equal(restored, history)

    def test_restart_protects_later_rk_and_bdf_until_restored(self):
        """Earlier attempts cannot replace the last interrupted prefix."""

        rk_history = numpy.arange(12.0).reshape(1, 4, 3)
        bdf_history = numpy.arange(8.0).reshape(2, 4)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        state = {"accepted_steps": 2, "t": 1.0, "evaluated": 2, "nfev": 5}
        for target_kind in ("rk", "bdf"):
            with self.subTest(target=target_kind):
                root = self.root / target_kind
                with durable_history.retain_durable_histories(
                    root,
                    self.identity,
                    "cases/interrupted",
                    checkpoint_only=True,
                ) as store:
                    if target_kind == "rk":
                        target = durable_history.RKCheckpoint(
                            store, ("later",), interval_seconds=0
                        )
                        target.record(rk_history, 1, stats)
                    else:
                        target = durable_history.BDFCheckpoint(
                            store, ("later",), interval_seconds=0
                        )
                        target.record(bdf_history, 2, state)
                    original = (
                        root / "resume/active-checkpoint.json"
                    ).read_bytes()
                with self.assertRaisesRegex(
                    RuntimeError, "interrupted replay"
                ):
                    with durable_history.retain_durable_histories(
                        root,
                        self.identity,
                        "cases/replay-interrupted",
                        checkpoint_only=True,
                    ) as store:
                        early = durable_history.RKCheckpoint(
                            store, ("earlier",), interval_seconds=0
                        )
                        early.record(rk_history, 1, stats)
                        self.assertEqual(store.deferred_checkpoint_writes, 1)
                        raise RuntimeError("interrupted replay")
                with durable_history.retain_durable_histories(
                    root, self.identity, "cases/retry", checkpoint_only=True
                ) as store:
                    earlier = durable_history.RKCheckpoint(
                        store, ("earlier",), interval_seconds=0
                    )
                    earlier.record(rk_history, 1, stats)
                    self.assertEqual(store.deferred_checkpoint_writes, 1)
                    self.assertEqual(
                        (root / "resume/active-checkpoint.json").read_bytes(),
                        original,
                    )
                    if target_kind == "rk":
                        target = durable_history.RKCheckpoint(
                            store, ("later",), interval_seconds=0
                        )
                        target.record(rk_history, 1, stats)
                        restored = numpy.empty_like(rk_history)
                        self.assertEqual(target.restore(restored), (1, stats))
                        numpy.testing.assert_array_equal(
                            restored[:, :2], rk_history[:, :2]
                        )
                    else:
                        target = durable_history.BDFCheckpoint(
                            store, ("later",), interval_seconds=0
                        )
                        self.assertFalse(target.due())
                        target.record(bdf_history, 2, state)
                        restored = numpy.empty_like(bdf_history)
                        self.assertEqual(target.restore(restored), state)
                        numpy.testing.assert_array_equal(
                            restored[:, :2], bdf_history[:, :2]
                        )
                        earlier.record(rk_history, 1, stats)
                        self.assertFalse(store.restart_restored)
                        self.assertIsNotNone(store.restart_pending)
                        target.confirm_restore()
                    self.assertTrue(store.restart_restored)
                    self.assertIsNone(store.restart_pending)
                    earlier.record(rk_history, 2, stats)
                    self.assertEqual(
                        earlier.restore(numpy.empty_like(rk_history)),
                        (2, stats),
                    )
                    self.assertEqual(len(list(root.rglob("*.npz"))), 1)

    def test_failed_restart_keeps_retained_checkpoint_protected(self):
        """A corrupted target cannot authorize another checkpoint write."""

        histories = numpy.arange(12.0).reshape(1, 4, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            target = durable_history.RKCheckpoint(
                store, ("later",), interval_seconds=0
            )
            target.record(histories, 1, stats)
            artifact = target.entries[0]["artifact"]
        path = self.root / artifact["path"]
        path.write_bytes(path.read_bytes() + b"damaged")
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/retry", checkpoint_only=True
        ) as store:
            target = durable_history.RKCheckpoint(store, ("later",))
            with self.assertRaises(ValueError):
                target.restore(numpy.empty_like(histories))
            earlier = durable_history.RKCheckpoint(
                store, ("earlier",), interval_seconds=0
            )
            earlier.record(histories, 1, stats)
            self.assertIsNotNone(store.restart_pending)
            self.assertFalse(store.restart_restored)
            self.assertEqual(store.deferred_checkpoint_writes, 1)

    def test_first_checkpoint_recovers_or_cleans_interrupted_publication(self):
        """The first index is recovered, or unindexed chunks are removed."""

        histories = numpy.arange(12.0).reshape(1, 4, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            checkpoint = durable_history.RKCheckpoint(
                store, ("mode",), interval_seconds=0
            )
            with (
                mock.patch.object(
                    store,
                    "_publish_checkpoint",
                    side_effect=OSError("interrupted publication"),
                ),
                self.assertRaisesRegex(OSError, "interrupted publication"),
            ):
                checkpoint.record(histories, 1, stats)
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/retry", checkpoint_only=True
        ) as store:
            checkpoint = durable_history.RKCheckpoint(store, ("mode",))
            restored = numpy.empty_like(histories)
            self.assertEqual(checkpoint.restore(restored), (1, stats))
            numpy.testing.assert_array_equal(restored[:, :2], histories[:, :2])

        incomplete = self.root / "incomplete"
        original_write = evidence_assets.write_array_products

        def interrupt_chunk(*args, **kwargs):
            original_write(*args, **kwargs)
            raise OSError("interrupted chunk")

        with durable_history.retain_durable_histories(
            incomplete, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            checkpoint = durable_history.RKCheckpoint(
                store, ("mode",), interval_seconds=0
            )
            with (
                mock.patch.object(
                    evidence_assets,
                    "write_array_products",
                    side_effect=interrupt_chunk,
                ),
                self.assertRaisesRegex(OSError, "interrupted chunk"),
            ):
                checkpoint.record(histories, 1, stats)
            self.assertTrue(list(incomplete.rglob("*.npz")))
        with durable_history.retain_durable_histories(
            incomplete, self.identity, "cases/retry", checkpoint_only=True
        ):
            self.assertFalse(list(incomplete.rglob("*.npz")))
            self.assertFalse(
                (incomplete / "resume/active-checkpoint.json").exists()
            )

    def test_checkpoint_recovers_an_interrupted_index_append(self):
        """A durable append remains restartable if marker publication fails."""

        histories = numpy.arange(18.0).reshape(1, 6, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        original_write = evidence_assets.write_json_artifact

        def interrupt_marker(root, relative, payload):
            if relative == "resume/active-checkpoint.json":
                raise OSError("interrupted marker")
            return original_write(root, relative, payload)

        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            checkpoint = durable_history.RKCheckpoint(
                store, ("mode",), interval_seconds=0
            )
            checkpoint.record(histories, 1, stats)
            with (
                mock.patch.object(
                    evidence_assets,
                    "write_json_artifact",
                    side_effect=interrupt_marker,
                ),
                self.assertRaisesRegex(OSError, "interrupted marker"),
            ):
                checkpoint.record(histories, 3, stats)
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/retry", checkpoint_only=True
        ) as store:
            checkpoint = durable_history.RKCheckpoint(store, ("mode",))
            restored = numpy.empty_like(histories)
            self.assertEqual(checkpoint.restore(restored), (3, stats))
            numpy.testing.assert_array_equal(restored[:, :4], histories[:, :4])

    def test_unpublished_replacement_is_cleaned_before_retry(self):
        """An interrupted switch cannot restore or accumulate an orphan."""

        histories = numpy.arange(12.0).reshape(1, 4, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            first = durable_history.RKCheckpoint(
                store, ("first",), interval_seconds=0
            )
            second = durable_history.RKCheckpoint(
                store, ("second",), interval_seconds=0
            )
            first.record(histories, 1, stats)
            with (
                mock.patch.object(
                    store,
                    "_publish_checkpoint",
                    side_effect=OSError("interrupted switch"),
                ),
                self.assertRaisesRegex(OSError, "interrupted switch"),
            ):
                second.record(histories, 2, stats)
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/retry", checkpoint_only=True
        ) as store:
            second = durable_history.RKCheckpoint(
                store, ("second",), interval_seconds=0
            )
            self.assertIsNone(second.restore(numpy.empty_like(histories)))
            second.record(histories, 2, stats)
            self.assertEqual(store.deferred_checkpoint_writes, 1)
            first = durable_history.RKCheckpoint(store, ("first",))
            self.assertEqual(
                first.restore(numpy.empty_like(histories)), (1, stats)
            )
            second.record(histories, 2, stats)
            restored = numpy.empty_like(histories)
            self.assertEqual(second.restore(restored), (2, stats))
            numpy.testing.assert_array_equal(restored[:, :3], histories[:, :3])
            self.assertEqual(len(list(self.root.rglob("*.npz"))), 1)

    def test_checkpoint_retirement_rejects_symbolic_links(self):
        """Retirement cannot follow a chunk link to unrelated data."""

        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        )
        stem = store._stem(("rk_checkpoint", ("mode",)))
        index = stem + ".rk-index.json"
        scope = self.root / "resume" / store.scope
        scope.mkdir(parents=True)
        victim = scope / "unrelated.json"
        victim.write_text("keep", encoding="utf-8")
        link = self.root / (stem + ".rk-chunk-example.json")
        try:
            link.symlink_to(victim)
        except OSError as error:
            self.skipTest(f"symbolic links unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "escaped scope"):
            store._remove_retired_checkpoint(
                {
                    "index": index,
                    "paths": [link.relative_to(self.root).as_posix()],
                }
            )
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep")

    def test_checkpoint_retirement_finishes_after_interruption(self):
        """An interruption leaves the new prefix and pending cleanup intact."""

        histories = numpy.arange(12.0).reshape(1, 4, 3)
        stats = {
            "rk_stage_count": 4,
            "total_substep_count": 1,
            "maximum_substeps": 1,
            "split_interval_count": 0,
            "split_group_count": 0,
            "completed_work": 2,
        }
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/first", checkpoint_only=True
        ) as store:
            first = durable_history.RKCheckpoint(
                store, ("first",), interval_seconds=0
            )
            second = durable_history.RKCheckpoint(
                store, ("second",), interval_seconds=0
            )
            first.record(histories, 1, stats)
            with (
                mock.patch.object(
                    store,
                    "_remove_retired_checkpoint",
                    side_effect=OSError("interrupted cleanup"),
                ),
                self.assertRaisesRegex(OSError, "interrupted cleanup"),
            ):
                second.record(histories, 2, stats)
            self.assertTrue(
                (self.root / (first.stem + ".rk-index.json")).exists()
            )
        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/retry", checkpoint_only=True
        ) as store:
            self.assertFalse(
                (self.root / (first.stem + ".rk-index.json")).exists()
            )
            restored = numpy.empty_like(histories)
            second = durable_history.RKCheckpoint(store, ("second",))
            self.assertEqual(second.restore(restored), (2, stats))
            numpy.testing.assert_array_equal(restored[:, :3], histories[:, :3])

    def test_suspended_durable_scope_restores_outer_store_on_failure(self):
        """An ordinary request cannot leak into an enclosing durable store."""

        with durable_history.retain_durable_histories(
            self.root, self.identity, "cases/outer"
        ) as outer:
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                with durable_history.without_durable_histories():
                    self.assertIsNone(
                        durable_history.active_durable_histories()
                    )
                    raise RuntimeError("interruption")
            self.assertIs(durable_history.active_durable_histories(), outer)
        self.assertIsNone(durable_history.active_durable_histories())

    def test_interrupted_producer_reloads_in_fresh_process(self):
        """Completed source and independent native histories survive exit."""

        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.assertIsNone(durable_history.active_durable_histories())
            with durable_history.retain_durable_histories(
                self.root, self.identity, "cases/attempt"
            ) as active:
                self.assertIs(
                    durable_history.active_durable_histories(), active
                )
                with retain_source_histories(max_bytes=0):
                    cache.set_cmb_source_history(self.key, self.values)
                    cache.set_cmb_evolution_history(
                        (self.key, "independent", 64),
                        numpy.array([1.0, 2.0, 3.0]),
                        {"delta": numpy.array([4.0, 5.0, 6.0])},
                    )
                    raise RuntimeError("interruption")
        code = """
import json, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import cache
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
key = ("mode", 0.3, (b"weights", 63))
identity = {"physical": "a" * 64, "numerical": "b" * 64}
with retain_durable_histories(sys.argv[1], identity, "cases/retry") as durable:
    with retain_source_histories(max_bytes=0):
        source = cache.get_cmb_source_history(key)["source"].tolist()
        eta, states = cache.get_cmb_evolution_history((key, "independent", 64))
        missing = cache.get_cmb_evolution_history((key, "independent", 128))
        print(json.dumps([source, eta.tolist(), states["delta"].tolist(),
                          missing, durable.hits]))
"""
        # Fixed interpreter and test-owned script; no shell or user code.
        completed = subprocess.run(  # nosec B603
            [sys.executable, "-c", code, str(self.root)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        values = json.loads(completed.stdout)
        self.assertEqual(values[:3], [[1, 2, 3], [1, 2, 3], [4, 5, 6]])
        self.assertIsNone(values[3])
        self.assertEqual(values[4], 2)

    def test_changed_dependencies_and_exact_keys_do_not_reuse_work(self):
        """Physics, numerical settings and independent tiers stay separate."""

        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first"
        )
        store.set(self.key, self.values)
        token = store.verified_history_token(self.key)
        self.assertIsNotNone(token)
        self.assertFalse(store.verifies_history_wave(token, 0.3))
        wave_key = ("source", 0.3)
        store.set(wave_key, self.values)
        wave_token = store.verified_history_token(wave_key)
        self.assertTrue(store.verifies_history_wave(wave_token, 0.3))
        self.assertFalse(store.verifies_history_wave(wave_token, 0.4))
        with self.assertRaises(TypeError):
            durable_history._add_key_component(hashlib.sha256(), object())
        self.assertNotEqual(
            durable_history._key_digest(("ab", "c")),
            durable_history._key_digest(("a", "bc")),
        )
        with self.assertRaisesRegex(ValueError, "keys must be strings"):
            durable_history._visit_product(hashlib.sha256(), {1: "invalid"})
        self.assertNotEqual(
            durable_history.product_fingerprint({"grid": numpy.arange(3)}),
            durable_history.product_fingerprint({"grid": numpy.arange(4)}),
        )
        numpy.testing.assert_array_equal(
            store.get(self.key)["source"], [1, 2, 3]
        )
        self.assertIsNone(store.get(("mode", 0.3, (b"weights", 95))))
        for changed in ("physical", "numerical"):
            identity = dict(self.identity)
            identity[changed] = "c" * 64
            self.assertIsNone(
                durable_history.DurableHistories(
                    self.root, identity, "cases/other"
                ).get(self.key)
            )

    def test_checkpoint_only_resume_matches_fresh_scalar_evolution(self):
        """Checkpoint-only restart reproduces a cold physical trajectory."""

        code = """
import hashlib, json, os, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    RKCheckpoint, retain_durable_histories, without_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import execution, mode_evolution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
raw = test_cmb._speedup_contract(
    test_cmb._declared_scalar_hierarchy_contract(
        include_massive_neutrino=True))
raw["numerical"].update(k_sample_count=4, k_max=0.03)
contract = test_cmb._prepare_declared_contract(raw)
identity = {"physical": "a" * 64, "numerical": "b" * 64}
mode_evolution._can_batch_declared_evolution = lambda **kwargs: False
if sys.argv[2] == "interrupted":
    def interrupted_checkpoint(store, key, **kwargs):
        checkpoint = RKCheckpoint(store, key, interval_seconds=0, **kwargs)
        original_record = checkpoint.record
        def interrupt(histories, interval, stats):
            original_record(histories, interval, stats)
            if interval == 3:
                os._exit(42)
        checkpoint.record = interrupt
        return checkpoint
    execution.RKCheckpoint = interrupted_checkpoint
scope = (without_durable_histories() if sys.argv[2] == "cold" else
         retain_durable_histories(
             sys.argv[1], identity, "cases/" + sys.argv[2],
             checkpoint_only=True))
with scope as store:
    if sys.argv[2] == "resumed":
        import numpy
        earlier = RKCheckpoint(store, ("earlier",), interval_seconds=0)
        earlier.record(numpy.zeros((1, 4, 1)), 1, {
            "rk_stage_count": 4, "total_substep_count": 1,
            "maximum_substeps": 1, "split_interval_count": 0,
            "split_group_count": 0, "completed_work": 2})
        assert store.deferred_checkpoint_writes == 1
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), source_probe=(0.001,),
            requested_spectra=("TT",),
            performance_timer=execution.PhaseTimer())
        digests = {name: hashlib.sha256(values.tobytes()).hexdigest()
                   for name, values in result.sources[0.001].items()}
        print(json.dumps({"digests": digests,
            "restored": result.runtime_envelope.get(
                "scalar_checkpoint_restored_intervals", 0),
            "restart_restored": store.restart_restored if store else False}))
"""
        outputs = []
        for attempt in ("interrupted", "resumed", "cold"):
            result = subprocess.run(  # nosec B603 - fixed test producer.
                [sys.executable, "-c", code, str(self.root), attempt],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(
                result.returncode,
                42 if attempt == "interrupted" else 0,
                result.stderr,
            )
            if attempt != "interrupted":
                outputs.append(json.loads(result.stdout))
        self.assertEqual(outputs[0]["restored"], 3)
        self.assertTrue(outputs[0]["restart_restored"])
        self.assertEqual(outputs[0]["digests"], outputs[1]["digests"])
        self.assertEqual(len(list(self.root.rglob("*.rk-index.json"))), 1)
        self.assertFalse(list(self.root.rglob("*.product-index.json")))

    def test_interrupted_scalar_split_resumes_in_fresh_process(self):
        """A scalar massive-neutrino trajectory survives process exit."""

        code = """
import hashlib, json, os, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    RKCheckpoint, retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import execution, mode_evolution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
raw = test_cmb._speedup_contract(
    test_cmb._declared_scalar_hierarchy_contract(
        include_massive_neutrino=True))
raw["numerical"].update(k_sample_count=4, k_max=0.03)
if sys.argv[2] == "schedule":
    raw["numerical"]["evolution_eta_sample_count"] = 128
contract = test_cmb._prepare_declared_contract(raw)
identity = {"physical": "a" * 64, "numerical": "b" * 64}
if sys.argv[2] == "changed":
    identity["physical"] = "c" * 64
mode_evolution._can_batch_declared_evolution = lambda **kwargs: False
if sys.argv[2] == "interrupted":
    def interrupted_checkpoint(store, key, **kwargs):
        checkpoint = RKCheckpoint(store, key, interval_seconds=0, **kwargs)
        original_record = checkpoint.record
        def interrupt(histories, interval, stats):
            original_record(histories, interval, stats)
            if interval == 3:
                os._exit(42)
        checkpoint.record = interrupt
        return checkpoint
    execution.RKCheckpoint = interrupted_checkpoint
with retain_durable_histories(sys.argv[1], identity, "cases/" + sys.argv[2]):
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), source_probe=(0.001,),
            requested_spectra=("TT",),
            performance_timer=execution.PhaseTimer())
        digests = {name: hashlib.sha256(values.tobytes()).hexdigest()
                   for name, values in result.sources[0.001].items()}
        print(json.dumps({"digests": digests,
            "restored": result.runtime_envelope.get(
                "scalar_checkpoint_restored_intervals", 0),
            "new": result.runtime_envelope["probe_new_modes"]}))
"""
        outcomes = []
        for attempt in (
            "interrupted",
            "resumed",
            "repeat",
            "changed",
            "schedule",
        ):
            # The interpreter and producer are fixed test-owned inputs.
            result = subprocess.run(  # nosec B603
                [sys.executable, "-c", code, str(self.root), attempt],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(
                result.returncode,
                42 if attempt == "interrupted" else 0,
                result.stderr,
            )
            if attempt != "interrupted":
                outcomes.append(json.loads(result.stdout))
        self.assertEqual(outcomes[0]["restored"], 3)
        self.assertEqual(outcomes[1]["new"], 0)
        self.assertEqual(outcomes[2]["restored"], 0)
        self.assertEqual(outcomes[3]["restored"], 0)
        self.assertGreater(outcomes[3]["new"], 0)
        self.assertEqual(outcomes[0]["digests"], outcomes[1]["digests"])

    def test_interrupted_native_rk_resumes_in_fresh_process(self):
        """A partial physical trajectory survives its producer's exit."""

        code = """
import hashlib, json, os, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    RKCheckpoint, retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import execution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
raw = test_cmb._speedup_contract(
    test_cmb._declared_scalar_hierarchy_contract(
        include_massive_neutrino=True))
raw["numerical"].update(k_sample_count=4, k_max=0.03)
if sys.argv[2] == "schedule":
    raw["numerical"]["evolution_eta_sample_count"] = 128
contract = test_cmb._prepare_declared_contract(raw)
identity = {"physical": "a" * 64, "numerical": "b" * 64}
if sys.argv[2] == "changed":
    identity["numerical"] = "c" * 64
restored = []
original_restore = RKCheckpoint.restore
def observe_restore(checkpoint, histories):
    result = original_restore(checkpoint, histories)
    if result is not None:
        restored.append(result[0])
    return result
RKCheckpoint.restore = observe_restore
if sys.argv[2] == "interrupted":
    def interrupted_checkpoint(store, key):
        checkpoint = RKCheckpoint(store, key, interval_seconds=0)
        original_record = checkpoint.record
        def interrupt(histories, interval, stats):
            original_record(histories, interval, stats)
            if interval == 3:
                os._exit(42)
        checkpoint.record = interrupt
        return checkpoint
    execution.RKCheckpoint = interrupted_checkpoint
with retain_durable_histories(sys.argv[1], identity, "cases/" + sys.argv[2]):
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), source_probe=(0.001, 0.03),
            requested_spectra=("TT",),
            performance_timer=execution.PhaseTimer())
        digests = {str(k): {name: hashlib.sha256(values.tobytes()).hexdigest()
                            for name, values in sources.items()}
                   for k, sources in result.sources.items()}
        print(json.dumps({"digests": digests, "restored": restored,
                          "new": result.runtime_envelope["probe_new_modes"]}))
"""
        outcomes = []
        for attempt in (
            "interrupted",
            "resumed",
            "repeat",
            "changed",
            "schedule",
        ):
            # The interpreter and producer are fixed test-owned inputs.
            result = subprocess.run(  # nosec B603
                [sys.executable, "-c", code, str(self.root), attempt],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(
                result.returncode,
                42 if attempt == "interrupted" else 0,
                result.stderr,
            )
            if attempt != "interrupted":
                outcomes.append(json.loads(result.stdout))
        self.assertIn(3, outcomes[0]["restored"])
        self.assertEqual(outcomes[1]["new"], 0)
        self.assertEqual(outcomes[2]["restored"], [])
        self.assertEqual(outcomes[3]["restored"], [])
        self.assertGreater(outcomes[3]["new"], 0)
        self.assertEqual(outcomes[0]["digests"], outcomes[1]["digests"])

    def test_interrupted_primary_batch_resumes_in_fresh_process(self):
        """Ordinary completed modes survive a producer's abrupt exit."""

        code = """
import hashlib, inspect, json, os, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import cache, execution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
raw = test_cmb._speedup_contract(
    test_cmb._declared_scalar_hierarchy_contract(
        include_massive_neutrino=True))
raw["numerical"].update(k_sample_count=4, k_max=0.03)
contract = test_cmb._prepare_declared_contract(raw)
identity = {"physical": "a" * 64, "numerical": "b" * 64}
if sys.argv[2] == "changed":
    identity["numerical"] = "c" * 64
if sys.argv[2] == "interrupted":
    original = cache.set_cmb_source_history
    def stop_after_save(key, sources):
        original(key, sources)
        if any(frame.function == "retain_completed_primary_mode"
               for frame in inspect.stack()):
            os._exit(42)
    cache.set_cmb_source_history = stop_after_save
with retain_durable_histories(sys.argv[1], identity, "cases/" + sys.argv[2]):
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), requested_spectra=("TT",),
            performance_timer=execution.PhaseTimer())
        arrays = {"TT": result.spectra["TT"], **result.transfer_components}
        digests = {name: hashlib.sha256(values.tobytes()).hexdigest()
                   for name, values in arrays.items()}
        print(json.dumps({"digests": digests, "hits": result.runtime_envelope[
            "source_history_cache_hit_count"]}))
"""
        outcomes = []
        for attempt in ("interrupted", "resumed", "repeat", "changed"):
            # The interpreter and producer are fixed test-owned inputs.
            result = subprocess.run(  # nosec B603
                [sys.executable, "-c", code, str(self.root), attempt],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(
                result.returncode,
                42 if attempt == "interrupted" else 0,
                result.stderr,
            )
            if attempt != "interrupted":
                outcomes.append(json.loads(result.stdout))
        self.assertGreaterEqual(outcomes[0]["hits"], 1)
        self.assertGreater(outcomes[1]["hits"], outcomes[0]["hits"])
        self.assertEqual(outcomes[2]["hits"], 0)
        self.assertEqual(outcomes[0]["digests"], outcomes[1]["digests"])

    def test_interrupted_ordinary_pilot_batch_reuses_native_and_sources(self):
        """A multi-mode ordinary pilot persists each accepted mode on exit."""

        code = """
import hashlib, json, os, sys
from pathlib import Path
from copernican.lib.likelihoods.cmb.durable_history import (
    _key_digest, retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import cache, execution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
root, attempt = Path(sys.argv[1]), sys.argv[2]
raw = test_cmb._speedup_contract(
    test_cmb._declared_scalar_hierarchy_contract())
raw['numerical'].update(k_sample_count=5, k_min=0.0001, k_max=0.03)
raw['perturbations']['accuracy_controls'] = {
    'adaptive_evolution': {'enabled': True, 'minimum_nodes': 32,
        'maximum_nodes': 1024, 'relative_tolerance': 0.02,
        'validation_mode_count': 5}}
contract = test_cmb._prepare_declared_contract(raw)
identity = {'physical': 'a' * 64, 'numerical': 'b' * 64}
if attempt == 'changed':
    identity['physical'] = 'c' * 64
expected_path = root / 'ordinary-pilot-expected.json'
expected = (json.loads(expected_path.read_text())
            if attempt != 'interrupted' else None)
def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()
def native_digest(epoch, histories):
    return {'eta': digest(epoch), 'histories': {
        name: digest(value) for name, value in histories.items()}}
def source_digest(sources):
    return {name: digest(value) for name, value in sources.items()}
native_saved, observed = {}, {}
original_set_native = cache.set_cmb_evolution_history
original_set_source = cache.set_cmb_source_history
original_get_native = cache.get_cmb_evolution_history
original_get_source = cache.get_cmb_source_history
def set_native(key, epoch, histories):
    original_set_native(key, epoch, histories)
    if isinstance(key, tuple) and key and key[0] == 'native_evolution':
        native_saved[float(key[2])] = {
            'key': list(key), 'digest': native_digest(epoch, histories)}
def is_multi_pilot_callback():
    callback, multi = False, False
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == 'retain_completed_native_mode':
            callback = True
        if (frame.f_code.co_name == '_evolve_declared_modes_batched'
                and frame.f_code.co_filename.endswith('/mode_evolution.py')):
            multi = len(frame.f_locals['mode_k_values']) > 1
        frame = frame.f_back
    return callback and multi
def set_source(key, sources):
    original_set_source(key, sources)
    if attempt == 'interrupted' and is_multi_pilot_callback():
        wave = float(key[-1])
        expected_path.write_text(json.dumps({
            'wave': wave, 'native': native_saved[wave]['digest'],
            'native_key': native_saved[wave]['key'],
            'source_key_sha256': _key_digest(key),
            'source': source_digest(sources)}))
        os._exit(42)
def get_source(key):
    result = original_get_source(key)
    if (expected is not None and isinstance(key, tuple) and key
            and key[-1] == expected['wave']):
        if attempt == 'changed':
            native = original_get_native(tuple(expected['native_key']))
            (root / 'ordinary-pilot-changed.json').write_text(
                json.dumps({'miss': result is None,
                            'native_miss': native is None}))
            os._exit(0)
        if (result is not None
                and _key_digest(key) == expected['source_key_sha256']):
            observed['source'] = source_digest(result)
    return result
def get_native(key):
    result = original_get_native(key)
    matching_wave = (isinstance(key, tuple) and key and (
        _key_digest(key) == _key_digest(tuple(expected['native_key']))
        or _key_digest(key) == expected['source_key_sha256']
    )) if expected is not None else False
    if matching_wave and result is not None:
        observed['native'] = native_digest(*result)
    return result
cache.set_cmb_evolution_history = set_native
cache.set_cmb_source_history = set_source
cache.get_cmb_evolution_history = get_native
cache.get_cmb_source_history = get_source
with retain_durable_histories(root, identity, 'cases/' + attempt):
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), requested_spectra=('TT',),
            performance_timer=execution.PhaseTimer())
if attempt == 'interrupted':
    raise RuntimeError('ordinary pilot boundary was not observed')
observed['spectra'] = {name: digest(values)
                       for name, values in result.spectra.items()}
observed['transfers'] = {name: digest(values) for name, values
                         in result.transfer_components.items()}
output = root / ('ordinary-pilot-' + attempt + '.json')
output.write_text(json.dumps(observed))
"""
        for attempt, expected_exit in (
            ("interrupted", 42),
            ("resumed", 0),
            ("repeat", 0),
            ("changed", 0),
        ):
            result = subprocess.run(  # nosec B603 - fixed local test script.
                [sys.executable, "-c", code, str(self.root), attempt],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(result.returncode, expected_exit, result.stderr)
        expected = json.loads(
            (self.root / "ordinary-pilot-expected.json").read_text()
        )
        resumed = json.loads(
            (self.root / "ordinary-pilot-resumed.json").read_text()
        )
        repeated = json.loads(
            (self.root / "ordinary-pilot-repeat.json").read_text()
        )
        changed = json.loads(
            (self.root / "ordinary-pilot-changed.json").read_text()
        )
        self.assertEqual(resumed["native"], expected["native"])
        self.assertEqual(resumed["source"], expected["source"])
        self.assertEqual(resumed["spectra"], repeated["spectra"])
        self.assertEqual(resumed["transfers"], repeated["transfers"])
        self.assertTrue(changed["miss"])
        self.assertTrue(changed["native_miss"])

    def test_interrupted_multi_mode_probe_resumes_in_fresh_process(self):
        """A completed hierarchy mode survives interruption of its peers."""

        code = """
import hashlib, json, os, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.runtime import cache, execution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
raw = test_cmb._speedup_contract(
    test_cmb._declared_scalar_hierarchy_contract(
        include_massive_neutrino=True))
raw["numerical"].update(k_sample_count=4, k_max=0.03)
contract = test_cmb._prepare_declared_contract(raw)
identity = {"physical": "a" * 64, "numerical": "b" * 64}
if sys.argv[2] == "interrupted":
    original = cache.set_cmb_source_history
    def stop_after_save(key, sources):
        original(key, sources)
        os._exit(42)
    cache.set_cmb_source_history = stop_after_save
with retain_durable_histories(sys.argv[1], identity, "cases/" + sys.argv[2]):
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), source_probe=(0.001, 0.03),
            requested_spectra=("TT",),
            performance_timer=execution.PhaseTimer())
        digests = {str(k): {name: hashlib.sha256(values.tobytes()).hexdigest()
                            for name, values in sources.items()}
                   for k, sources in result.sources.items()}
        print(json.dumps({"digests": digests,
                          "new": result.runtime_envelope["probe_new_modes"],
                          "saved": result.runtime_envelope[
                              "durable_source_modes_checkpointed"]}))
"""
        outcomes = []
        for attempt in ("interrupted", "resumed", "repeat"):
            # The interpreter and producer are fixed test-owned inputs.
            result = subprocess.run(  # nosec B603
                [sys.executable, "-c", code, str(self.root), attempt],
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(
                result.returncode,
                42 if attempt == "interrupted" else 0,
                result.stderr,
            )
            if attempt != "interrupted":
                outcomes.append(json.loads(result.stdout))
        self.assertEqual(outcomes[0]["new"], 1)
        self.assertEqual(outcomes[0]["saved"], 1)
        self.assertEqual(outcomes[1]["new"], 0)
        self.assertEqual(outcomes[1]["saved"], 0)
        self.assertEqual(outcomes[0]["digests"], outcomes[1]["digests"])

    def test_real_declared_sources_resume_in_fresh_process(self):
        """A physical mode is identical after its producer has exited."""

        code = """
import hashlib, json, os, sys
from copernican.lib.likelihoods.cmb.durable_history import (
    retain_durable_histories,
)
from copernican.lib.likelihoods.cmb.durable_history import DurableHistories
from copernican.lib.likelihoods.cmb.runtime import execution
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    retain_source_histories,
)
from tests.copernican.lib.likelihoods.cmb import test_cmb
raw = test_cmb._analytic_signal_contract(decay_rate=float(sys.argv[4]))
raw["numerical"].update(ode_rtol=1e-9, ode_atol=1e-12,
                        evolution_eta_sample_count=int(sys.argv[3]))
contract = test_cmb._prepare_declared_contract(raw)
identity = {"physical": "a" * 64, "numerical": "b" * 64}
waves = (0.001,) if sys.argv[2] == "interrupted" else (0.001, 0.002)
background_signatures = []
original_get = DurableHistories.get
def record_background(self, key):
    if (isinstance(key, tuple) and len(key) > 8
            and ("explicit_evolution_grid", 1) in key
            and execution._DECLARED_TIME_FEATURE_VERSION in key):
        background_signatures.append(key[8])
    return original_get(self, key)
DurableHistories.get = record_background
with retain_durable_histories(
        sys.argv[1], identity, "cases/" + sys.argv[2]) as durable:
    with retain_source_histories(max_bytes=0):
        result = execution._compute_custom_cmb_spectrum_data_impl(
            contract, (2,), performance_timer=execution.PhaseTimer(),
            requested_spectra=("TT",), source_probe=waves)
        digests = [hashlib.sha256(
                       result.sources[k]["signal_source"].tobytes()
                   ).hexdigest()
                   for k in waves]
        print(json.dumps({"digests": digests,
                          "new": result.runtime_envelope["probe_new_modes"],
                          "hits": durable.hits,
                          "background_hits": durable.product_hits,
                          "background_writes": durable.product_writes,
                          "background": background_signatures[0]}), flush=True)
        if sys.argv[2] == "interrupted":
            os._exit(42)
"""
        outcomes = []
        for attempt, nodes, decay in (
            ("interrupted", 256, "0.0001"),
            ("resumed", 256, "0.0001"),
            ("repeat", 256, "0.0001"),
            ("changed", 128, "0.0001"),
            ("physics", 256, "0.0002"),
        ):
            # Fixed interpreter and test-owned script; no shell or user code.
            result = subprocess.run(  # nosec B603
                [
                    sys.executable,
                    "-c",
                    code,
                    str(self.root),
                    attempt,
                    str(nodes),
                    decay,
                ],
                capture_output=True,
                text=True,
                timeout=45,
            )
            self.assertEqual(
                result.returncode,
                42 if attempt == "interrupted" else 0,
                result.stderr,
            )
            outcomes.append(json.loads(result.stdout))
        self.assertEqual(outcomes[0]["new"], 1)
        self.assertGreater(outcomes[0]["background_writes"], 0)
        self.assertGreater(outcomes[1]["background_hits"], 0)
        self.assertEqual(outcomes[0]["background"], outcomes[1]["background"])
        resumed_hits = int(
            outcomes[0]["background"] == outcomes[1]["background"]
        )
        self.assertEqual(outcomes[1]["hits"], resumed_hits)
        self.assertEqual(outcomes[1]["new"], 2 - resumed_hits)
        if resumed_hits:
            self.assertEqual(
                outcomes[0]["digests"][0], outcomes[1]["digests"][0]
            )
        repeat_hits = (
            2
            if outcomes[2]["background"] == outcomes[1]["background"]
            else int(outcomes[2]["background"] == outcomes[0]["background"])
        )
        self.assertEqual(outcomes[2]["hits"], repeat_hits)
        self.assertEqual(repeat_hits, 2)
        self.assertEqual(outcomes[2]["new"], 2 - repeat_hits)
        if repeat_hits == 2:
            self.assertEqual(outcomes[1]["digests"], outcomes[2]["digests"])
        self.assertEqual(outcomes[3]["new"], 2)
        self.assertEqual(outcomes[3]["hits"], 0)
        self.assertEqual(outcomes[4]["new"], 2)
        self.assertEqual(outcomes[4]["hits"], 0)

    def test_tampering_and_interrupted_replacement_are_rejected(self):
        """An interrupted publication preserves the old complete product."""

        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first"
        )
        store.set(self.key, self.values)
        original = evidence_assets.write_json_artifact

        def interrupt_index(root, relative, payload):
            if relative.endswith(".index.json"):
                raise RuntimeError("interrupted publication")
            return original(root, relative, payload)

        with (
            mock.patch.object(
                evidence_assets,
                "write_json_artifact",
                side_effect=interrupt_index,
            ),
            self.assertRaisesRegex(RuntimeError, "interrupted publication"),
        ):
            store.set(self.key, {"source": numpy.array([7.0, 8.0, 9.0])})
        numpy.testing.assert_array_equal(
            store.get(self.key)["source"], [1, 2, 3]
        )
        index = evidence_assets.contained_path(
            self.root, store._stem(self.key) + ".index.json"
        )
        pointer = json.loads(index.read_text())
        product = evidence_assets.contained_path(
            self.root, pointer["artifact"]["path"]
        )
        product.write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            store.get(self.key)

    def test_missing_escaped_and_cross_key_artifacts_are_rejected(self):
        """A valid archive for a different mode is not valid reuse."""

        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first"
        )
        other_key = ("mode", 0.4, (b"weights", 63))
        store.set(self.key, self.values)
        store.set(other_key, {"source": numpy.array([4.0, 5.0, 6.0])})
        index = self.root / (store._stem(self.key) + ".index.json")
        other_index = self.root / (store._stem(other_key) + ".index.json")
        pointer = json.loads(index.read_text())
        original = dict(pointer)
        pointer["artifact"] = json.loads(other_index.read_text())["artifact"]
        index.write_text(json.dumps(pointer))
        with self.assertRaisesRegex(ValueError, "link differs"):
            store.get(self.key)
        pointer["artifact"] = {"path": "../escaped.json", "sha256": "a"}
        index.write_text(json.dumps(pointer))
        with self.assertRaisesRegex(ValueError, "relative and contained"):
            store.get(self.key)
        index.write_text(json.dumps(original))
        manifest_path = self.root / original["artifact"]["path"]
        binary = json.loads(manifest_path.read_text())["binary"]["path"]
        (self.root / binary).unlink()
        with self.assertRaises(FileNotFoundError):
            store.get(self.key)

    def test_general_products_validate_link_and_preserve_producer(self):
        """An interrupted product replacement cannot borrow another key."""

        store = durable_history.DurableHistories(
            self.root, self.identity, "cases/first"
        )
        key = ("projection", "input", 0)
        other = ("projection", "input", 1)
        self.assertIsNone(store.get_product(key))
        store.set_product(key, {"grid": numpy.arange(3.0)})
        store.set_product(other, {"grid": numpy.arange(4.0)})
        numpy.testing.assert_array_equal(
            store.get_product(key)["grid"], numpy.arange(3.0)
        )
        index = self.root / (store._stem(key) + ".product-index.json")
        other_index = self.root / (store._stem(other) + ".product-index.json")
        pointer = json.loads(index.read_text())
        self.assertEqual(pointer["producer"], "cases/first")
        pointer["artifact"] = json.loads(other_index.read_text())["artifact"]
        index.write_text(json.dumps(pointer))
        with self.assertRaisesRegex(ValueError, "product link differs"):
            store.get_product(key)


if __name__ == "__main__":
    unittest.main()
