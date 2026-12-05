"""Request-lifetime raw-history reuse and integrity controls."""

import gc as garbage_collector
import json
import unittest
import weakref
from contextvars import Context
from pathlib import Path
from unittest import mock

import numpy

from copernican.lib.likelihoods.cmb.runtime import history_store
from copernican.lib.likelihoods.cmb.runtime.history_store import (
    RequestSourceHistoryStore,
    _SpilledSourceHistory,
    active_source_history_store,
    retain_source_histories,
)


class RequestSourceHistoryStoreTestCase(unittest.TestCase):
    """Check exact identities, bounded retention and unconditional cleanup."""

    def require_hard_links(self):
        """Skip assertions when the temporary volume cannot create links."""

        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.write_bytes(b"probe")
            try:
                history_store.os.link(source, Path(directory) / "link")
            except (AttributeError, NotImplementedError, OSError):
                self.skipTest("Temporary filesystem does not support links")

    def test_scheduled_columns_survive_working_cache_eviction(self):
        """Scalar and momentum rows keep exact future values compactly."""

        keys = [(0, 0.0), (0, 0.5), (0, 1.0), (1, 0.0)]
        epochs = numpy.array([2.0, 3.0, 4.0, 4.0])
        velocities = numpy.arange(12.0).reshape(4, 3)
        columns = history_store.StageContextColumns(
            keys,
            {"eta": epochs, "velocity": velocities},
            static={"mass": 0.06},
        )
        working_cache = {}
        for key, epoch, velocity in zip(keys, epochs, velocities):
            working_cache[key] = columns.get(key)
            self.assertEqual(working_cache[key]["eta"], epoch)
            numpy.testing.assert_array_equal(
                working_cache[key]["velocity"], velocity
            )
            self.assertEqual(working_cache[key]["mass"], 0.06)
            working_cache.clear()
        self.assertIsNone(columns.get((2, 0.0)))
        self.assertEqual(columns.get((0, 0.0))["eta"], 2.0)
        row = columns.get((0, 0.5))
        row.pop("eta")
        self.assertIn("eta", columns.get((0, 0.5)))
        self.assertTrue(
            numpy.shares_memory(columns.columns["velocity"], velocities)
        )
        with self.assertRaises(ValueError):
            columns.get((0, 0.5))["velocity"][0] = -1.0
        with self.assertRaisesRegex(ValueError, "unique"):
            history_store.StageContextColumns([keys[0]] * 2, {})
        with self.assertRaisesRegex(ValueError, "match stages"):
            history_store.StageContextColumns(keys, {"eta": epochs[:2]})

    def test_native_mapping_preserves_full_arrays_and_cleans_up_on_error(self):
        self.assertEqual(
            history_store.allocate_native_history((3, 2)).shape, (3, 2)
        )
        mappings = []

        def operation(fail=False):
            values = history_store.allocate_native_history((2, 5, 3))
            mappings.append(values)
            values[:] = numpy.arange(30).reshape(2, 5, 3)
            if fail:
                raise RuntimeError("forced consumer failure")
            return values.copy()

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 4
        ):
            execute = history_store.with_native_history_storage(operation)
            result = execute()
            self.assertIsInstance(result, numpy.ndarray)
            numpy.testing.assert_array_equal(
                result, numpy.arange(30).reshape(2, 5, 3)
            )
            self.assertTrue(mappings[-1]._mmap.closed)
            with self.assertRaisesRegex(RuntimeError, "consumer failure"):
                history_store.with_native_history_storage(operation)(True)
            self.assertTrue(mappings[-1]._mmap.closed)
        self.assertIsNone(history_store._NATIVE_HISTORY_RESOURCES.get())

    def test_singleton_mapping_transfer_follows_the_last_returned_view(self):
        """The sink owns its file after the native allocation scope exits."""

        references = []

        @history_store.with_native_history_storage
        def produce():
            history = history_store.allocate_native_history((1, 5, 3))
            history[:] = numpy.arange(15).reshape(1, 5, 3)
            stream = history_store._NATIVE_HISTORY_RESOURCES.get()[0][1]
            row = history_store.transfer_native_history_row(history)
            self.assertIsNotNone(row)
            self.assertTrue(numpy.shares_memory(row, history))
            references.append((weakref.ref(history), weakref.ref(stream)))
            return row[:, 1]

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            values = produce()
        self.assertIsNone(history_store._NATIVE_HISTORY_RESOURCES.get())
        numpy.testing.assert_array_equal(values, numpy.arange(15)[1::3])
        self.assertIsNotNone(references[0][0]())
        self.assertFalse(references[0][1]().closed)
        values[0] = -12.0
        self.assertEqual(values[0], -12.0)
        del values
        garbage_collector.collect()
        self.assertIsNone(references[0][0]())
        self.assertIsNone(references[0][1]())

    def test_transfer_rejects_shared_or_unmanaged_mappings(self):
        """Other allocations retain ordinary scope cleanup and ownership."""

        import tempfile

        mappings = []

        @history_store.with_native_history_storage
        def produce():
            history = history_store.allocate_native_history((2, 5, 3))
            mappings.append(history)
            self.assertIsNone(
                history_store.transfer_native_history_row(history)
            )
            self.assertIsNone(
                history_store.transfer_native_history_row(
                    numpy.ones((1, 5, 3))
                )
            )
            with tempfile.TemporaryFile() as stream:
                external = numpy.memmap(
                    stream, dtype=float, mode="w+", shape=(1, 5, 3)
                )
                self.assertIsNone(
                    history_store.transfer_native_history_row(external)
                )
                external._mmap.close()

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            produce()
        self.assertTrue(mappings[0]._mmap.closed)

    def test_transfer_does_not_change_durable_scope_ownership(self):
        """Restartable histories keep their established ownership path."""

        import tempfile

        from copernican.lib.likelihoods.cmb import durable_history

        mappings = []

        @history_store.with_native_history_storage
        def produce():
            history = history_store.allocate_native_history((1, 5, 3))
            mappings.append(history)
            self.assertIsNone(
                history_store.transfer_native_history_row(history)
            )

        with (
            tempfile.TemporaryDirectory() as directory,
            durable_history.retain_durable_histories(
                directory,
                {"physical": "a" * 64, "numerical": "b" * 64},
                "cases/durable",
            ),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
        ):
            produce()
        self.assertTrue(mappings[0]._mmap.closed)

    def test_blocked_mirror_retains_and_verifies_multiple_mode_rows(self):
        """Real durable writes use verified blocks and reject changed bytes."""

        import tempfile

        from copernican.lib.likelihoods.cmb import durable_history

        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        originals = numpy.arange(66.0).reshape(2, 11, 3)
        originals[1, 0, 1] = 0.0
        mappings = []

        @history_store.with_native_history_storage
        def retain(directory):
            with (
                durable_history.retain_durable_histories(
                    directory, identity, "cases/first"
                ) as durable,
                retain_source_histories(max_bytes=0) as store,
            ):
                history = history_store.allocate_native_history((2, 11, 3))
                history_store._enable_native_history_mirror(history)
                mirror = history_store._native_history_mirror(history)
                self.assertIsNotNone(mirror)
                mappings.append((history, mirror.blocks))
                for index in range(11):
                    history_store._write_native_history_rows(
                        history, index, originals[:, index : index + 1]
                    )
                self.assertTrue(mirror.finished)
                self.assertEqual(mirror.block_rows, 2)
                self.assertTrue(mirror.verify(0, history[0]))
                numpy.testing.assert_array_equal(
                    mirror.columns(1, [2, 0]),
                    numpy.stack((originals[1, :, 2], originals[1, :, 0])),
                )
                with self.assertRaisesRegex(ValueError, "mirror sequence"):
                    mirror.append(11, numpy.ones((2, 1, 3)))
                staging, mapped = history_store._native_history_mirror_usage(
                    history
                )
                self.assertEqual(staging, 24)
                self.assertEqual(mapped, 72)
                with mock.patch.object(
                    durable_history,
                    "_write_mapped_histories",
                    wraps=durable_history._write_mapped_histories,
                ) as writer:
                    for mode in range(2):
                        views = {
                            "eta": numpy.arange(11.0),
                            **{
                                f"state:s{column}": history[
                                    mode, :, 2 - column
                                ]
                                for column in range(3)
                            },
                        }
                        store.set(("mode", mode), views)
                        retained = store.get(("mode", mode))
                        for name, values in views.items():
                            self.assertEqual(
                                retained[name].tobytes(), values.tobytes()
                            )
                    self.assertEqual(writer.call_count, 2)
                    self.assertTrue(
                        all(
                            call.kwargs["mirror"]
                            for call in writer.call_args_list
                        )
                    )
                self.assertEqual(durable.writes, 2)
                baseline = durable_history.DurableHistories(
                    Path(directory) / "baseline", identity, "cases/first"
                )
                baseline.set(("mode", 1), views)
                index = durable._stem(("mode", 1)) + ".index.json"
                self.assertEqual(
                    json.loads((Path(directory) / index).read_text()),
                    json.loads((baseline.root / index).read_text()),
                )
                partial = {"eta": views["eta"], "state:s0": views["state:s0"]}
                with mock.patch.object(
                    durable_history,
                    "_write_mapped_histories",
                    side_effect=AssertionError("unexpected mapped writer"),
                ):
                    store.set(("partial",), partial)
                self.assertEqual(
                    store.get(("partial",))["state:s0"].tobytes(),
                    partial["state:s0"].tobytes(),
                )
                history[1, 0, 1] = -0.0
                with self.assertRaisesRegex(ValueError, "mirror differs"):
                    store.set(("changed",), views)
                history[1, 0, 1] = numpy.nan
                with self.assertRaisesRegex(ValueError, "finite vectors"):
                    store.set(("nonfinite",), views)
                history[1, 0, 1] = 0.0
                mirror.blocks.setflags(write=True)
                mirror.blocks[0, 1, 1, 0] = -0.0
                mirror.blocks.setflags(write=False)
                with self.assertRaisesRegex(ValueError, "mirror differs"):
                    store.set(("corrupt-mirror",), views)
                history_store._release_native_history_mirror(history)
                self.assertTrue(mirror.blocks._mmap.closed)
                self.assertFalse(history._mmap.closed)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "_MIRROR_BLOCK_CELLS", 12),
        ):
            retain(directory)
        self.assertTrue(mappings[0][0]._mmap.closed)
        self.assertTrue(mappings[0][1]._mmap.closed)
        self.assertIsNone(history_store._NATIVE_HISTORY_MIRRORS.get())

    def test_blocked_mirror_cleans_up_after_out_of_order_write(self):
        """A broken trajectory cannot survive or leak its temporary files."""

        import tempfile

        from copernican.lib.likelihoods.cmb import durable_history

        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        mappings = []

        @history_store.with_native_history_storage
        def retain(directory):
            with (
                durable_history.retain_durable_histories(
                    directory, identity, "cases/first"
                ),
                retain_source_histories(max_bytes=0),
            ):
                history = history_store.allocate_native_history((1, 5, 3))
                history_store._enable_native_history_mirror(history)
                mirror = history_store._native_history_mirror(history)
                mappings.extend((history, mirror.blocks))
                history_store._write_native_history_rows(
                    history, 1, numpy.ones((1, 1, 3))
                )

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            self.assertRaisesRegex(ValueError, "mirror sequence differs"),
        ):
            retain(directory)
        self.assertTrue(all(values._mmap.closed for values in mappings))
        self.assertIsNone(history_store._NATIVE_HISTORY_MIRRORS.get())

    def test_spilled_histories_reuse_exact_arrays_after_memory_pressure(self):
        """A small memory budget changes storage, not the retained values."""

        with retain_source_histories(max_bytes=16) as store:
            self.assertIsInstance(store, RequestSourceHistoryStore)
            expected = numpy.linspace(-1.0, 1.0, 33)
            for index in range(5):
                store.set(("physics", index), {"file": expected + index})
            for index in range(5):
                loaded = store.get(("physics", index))
                numpy.testing.assert_array_equal(
                    loaded["file"], expected + index
                )
            self.assertIsNone(store.get(("changed_physics", 0)))
            snapshot = store.snapshot()
            self.assertEqual(snapshot["entries"], 5)
            self.assertEqual(snapshot["spills"], 5)
            self.assertEqual(snapshot["loads"], 5)
            self.assertLessEqual(snapshot["resident_bytes"], 16)
            directory = store._directory.name
        self.assertEqual(store.snapshot()["entries"], 0)
        from pathlib import Path

        self.assertFalse(Path(directory).exists())

    def test_identical_mapped_spills_share_only_verified_exact_bytes(self):
        """Independent keys share one file only for the same typed history."""

        self.require_hard_links()

        @history_store.with_native_history_storage
        def exercise():
            native = history_store.allocate_native_history((1, 11, 3))
            native[:] = numpy.arange(33.0).reshape(1, 11, 3)
            eta = numpy.arange(11.0)
            views = {
                "eta": eta,
                **{
                    f"state:{index}": native[0, :, index] for index in range(3)
                },
            }
            original = {name: values.copy() for name, values in views.items()}
            with retain_source_histories(max_bytes=0) as store:
                store.set("first", views)
                store.set("second", views)
                first = store._entries["first"]
                second = store._entries["second"]
                self.assertTrue(first.path.samefile(second.path))
                self.assertEqual(store.snapshot()["spills"], 1)
                self.assertEqual(store.snapshot()["shared_spills"], 1)
                self.assertEqual(
                    store.snapshot()["shared_spill_bytes"],
                    first.path.stat().st_size,
                )
                for key in ("first", "second"):
                    result = store.get(key)
                    for name, values in original.items():
                        numpy.testing.assert_array_equal(result[name], values)

                # Numeric equality alone would conflate signed zeros.
                native[0, 0, 0] = -0.0
                store.set("signed", views)
                self.assertFalse(
                    first.path.samefile(store._entries["signed"].path)
                )
                self.assertTrue(
                    numpy.signbit(store.get("signed")["state:0"][0])
                )
                self.assertFalse(
                    numpy.signbit(store.get("first")["state:0"][0])
                )
                eta[-1] += 0.5
                store.set("changed-eta", views)
                self.assertEqual(store.snapshot()["shared_spills"], 1)
                self.assertEqual(store.snapshot()["spills"], 3)

                # Replacing one linked key preserves the other key's bytes.
                store.set("first", {"other": numpy.ones(11)})
                self.assertFalse(first.path.exists())
                for name, values in original.items():
                    numpy.testing.assert_array_equal(
                        store.get("second")[name], values
                    )
                self.assertTrue(second.path.exists())

        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                history_store, "_SPILL_COMPARISON_BLOCK_CELLS", 4
            ),
        ):
            exercise()

    def test_mapped_spill_rejects_tampering_and_link_failure(self):
        """Corruption and unsupported hard links fall back to fresh work."""

        @history_store.with_native_history_storage
        def exercise():
            native = history_store.allocate_native_history((1, 6, 2))
            native[:] = numpy.arange(12.0).reshape(1, 6, 2)
            views = {
                "eta": numpy.arange(6.0),
                "state:first": native[0, :, 0],
                "state:second": native[0, :, 1],
            }
            with retain_source_histories(max_bytes=0) as store:
                store.set("corrupt", views)
                store._entries["corrupt"].path.write_bytes(b"corrupt")
                store.set("replacement", views)
                self.assertIsNone(store.get("corrupt"))
                self.assertIsNotNone(store.get("replacement"))
                self.assertEqual(store.snapshot()["shared_spills"], 0)
                with mock.patch.object(
                    history_store.os,
                    "link",
                    side_effect=OSError("links unavailable"),
                ):
                    store.set("fallback", views)
                self.assertEqual(store.snapshot()["spills"], 3)
                self.assertEqual(store.snapshot()["shared_spills"], 0)
                for name, values in views.items():
                    numpy.testing.assert_array_equal(
                        store.get("fallback")[name], values
                    )

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            exercise()

    def test_spill_sharing_requires_the_same_row_and_field_order(self):
        """Keep separate rows or reordered fields in separate spills."""

        @history_store.with_native_history_storage
        def exercise():
            native = history_store.allocate_native_history((2, 6, 2))
            native[0] = numpy.arange(12.0).reshape(6, 2)
            native[1] = native[0]
            eta = numpy.arange(6.0)
            first = {
                "eta": eta,
                "state:first": native[0, :, 0],
                "state:second": native[0, :, 1],
            }
            other_row = {
                "eta": eta,
                "state:first": native[1, :, 0],
                "state:second": native[1, :, 1],
            }
            reordered = {
                "eta": eta,
                "state:second": native[0, :, 1],
                "state:first": native[0, :, 0],
            }
            with retain_source_histories(max_bytes=0) as store:
                store.set("first", first)
                store.set("other-row", other_row)
                store.set("reordered", reordered)
                self.assertEqual(store.snapshot()["spills"], 3)
                self.assertEqual(store.snapshot()["shared_spills"], 0)
                for key, expected in (
                    ("first", first),
                    ("other-row", other_row),
                    ("reordered", reordered),
                ):
                    result = store.get(key)
                    self.assertEqual(tuple(result), tuple(expected))
                    for name, values in expected.items():
                        numpy.testing.assert_array_equal(result[name], values)

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            exercise()

    def test_linked_spill_detects_tampering_for_both_keys(self):
        """Each linked key independently verifies and rejects corrupt data."""

        self.require_hard_links()

        @history_store.with_native_history_storage
        def exercise():
            native = history_store.allocate_native_history((1, 6, 2))
            native[:] = numpy.arange(12.0).reshape(1, 6, 2)
            views = {
                "eta": numpy.arange(6.0),
                "state:first": native[0, :, 0],
                "state:second": native[0, :, 1],
            }
            with retain_source_histories(max_bytes=0) as store:
                store.set("first", views)
                store.set("second", views)
                store._entries["first"].path.write_bytes(b"corrupt")
                self.assertIsNone(store.get("first"))
                self.assertIsNone(store.get("second"))
                self.assertEqual(store.snapshot()["invalidations"], 2)

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            exercise()

    def test_interrupted_spill_link_preserves_prior_key(self):
        """An interrupted link never replaces the existing verified spill."""

        self.require_hard_links()

        @history_store.with_native_history_storage
        def exercise():
            native = history_store.allocate_native_history((1, 6, 2))
            native[:] = numpy.arange(12.0).reshape(1, 6, 2)
            views = {
                "eta": numpy.arange(6.0),
                "state:first": native[0, :, 0],
                "state:second": native[0, :, 1],
            }
            with retain_source_histories(max_bytes=0) as store:
                store.set("first", views)
                link = history_store.os.link

                def interrupt(source, target):
                    link(source, target)
                    raise KeyboardInterrupt("link interrupted")

                with (
                    mock.patch.object(
                        history_store.os, "link", side_effect=interrupt
                    ),
                    self.assertRaisesRegex(KeyboardInterrupt, "interrupted"),
                ):
                    store.set("second", views)
                self.assertNotIn("second", store._entries)
                numpy.testing.assert_array_equal(
                    store.get("first")["state:first"], views["state:first"]
                )
                store.set("second", views)
                for name, values in views.items():
                    numpy.testing.assert_array_equal(
                        store.get("second")[name], values
                    )

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            exercise()

    def test_spill_candidate_does_not_keep_native_mapping_alive(self):
        """The deduplication index expires with the original mapping."""

        store = RequestSourceHistoryStore(max_bytes=0)
        self.addCleanup(store.clear)
        native_refs = []

        @history_store.with_native_history_storage
        def produce():
            native = history_store.allocate_native_history((1, 6, 2))
            native[:] = numpy.arange(12.0).reshape(1, 6, 2)
            native_refs.append(weakref.ref(native))
            store.set(
                "native",
                {
                    "eta": numpy.arange(6.0),
                    "state:first": native[0, :, 0],
                    "state:second": native[0, :, 1],
                },
            )
            self.assertEqual(len(store._mapped_spill_candidates), 1)

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            produce()
        garbage_collector.collect()
        self.assertIsNone(native_refs[0]())
        self.assertEqual(store._mapped_spill_candidates, {})
        numpy.testing.assert_array_equal(
            store.get("native")["state:first"], numpy.arange(0.0, 12.0, 2.0)
        )

    def test_stale_spill_callback_preserves_new_candidate(self):
        """An old weak reference cannot remove its replacement candidate."""

        self.require_hard_links()

        @history_store.with_native_history_storage
        def exercise():
            native = history_store.allocate_native_history((1, 6, 2))
            native[:] = numpy.arange(12.0).reshape(1, 6, 2)
            views = {
                "eta": numpy.arange(6.0),
                "state:first": native[0, :, 0],
                "state:second": native[0, :, 1],
            }
            with retain_source_histories(max_bytes=0) as store:
                store.set("first", views)
                identity = next(iter(store._mapped_spill_candidates))
                old_reference = store._mapped_spill_candidates[identity][0]
                store.set("second", views)
                forget = old_reference.__callback__
                forget(old_reference)
                self.assertIs(
                    store._mapped_spill_candidates[identity][1],
                    store._entries["second"],
                )

        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            exercise()

    def test_resident_sources_cannot_alias_the_producer(self):
        """Producer and consumer mutation cannot change retained raw work."""

        store = RequestSourceHistoryStore(max_bytes=1024)
        original = numpy.arange(4, dtype=float)
        store.set("exact", {"source": original})
        original[:] = -1
        product = store.get("exact")
        numpy.testing.assert_array_equal(product["source"], numpy.arange(4))
        with self.assertRaises(ValueError):
            product["source"][0] = 99
        product.pop("source")
        self.assertIn("source", store.get("exact"))
        store.clear()
        self.assertEqual(store.snapshot()["resident_bytes"], 0)

    def test_corrupt_spill_is_rejected_without_borrowing_a_certificate(self):
        """Invalid retained bytes produce a miss and must be evolved again."""

        with retain_source_histories(max_bytes=0) as store:
            store.set("exact", {"source": numpy.arange(4, dtype=float)})
            reference = store._entries["exact"]
            self.assertIsInstance(reference, _SpilledSourceHistory)
            reference.path.write_bytes(b"invalid history archive")
            self.assertIsNone(store.get("exact"))
            self.assertEqual(store.snapshot()["invalidations"], 1)
            self.assertEqual(store.snapshot()["entries"], 0)

    def test_nested_refinement_shares_only_the_current_execution_context(self):
        """Nested work shares its owner; independent contexts start empty."""

        self.assertIsNone(active_source_history_store())
        with retain_source_histories(max_bytes=1024) as outer:
            outer.set("exact", {"source": numpy.arange(4, dtype=float)})
            with retain_source_histories(max_bytes=0) as inner:
                self.assertIs(inner, outer)
                self.assertIsNotNone(inner.get("exact"))
            self.assertIsNone(Context().run(active_source_history_store))
            self.assertIs(active_source_history_store(), outer)
        self.assertIsNone(active_source_history_store())

    def test_exception_exit_releases_spills_and_context(self):
        """A failed solve cannot leak retained arrays into another request."""

        with self.assertRaisesRegex(RuntimeError, "failed solve"):
            with retain_source_histories(max_bytes=0) as store:
                store.set("exact", {"source": numpy.arange(4, dtype=float)})
                raise RuntimeError("failed solve")
        self.assertIsNone(active_source_history_store())
        self.assertEqual(store.snapshot()["entries"], 0)

    def test_invalid_sources_are_rejected_before_retention(self):
        """Malformed products cannot become reusable source histories."""

        with self.assertRaises(ValueError):
            RequestSourceHistoryStore(max_bytes=-1)
        with retain_source_histories(max_bytes=1024) as store:
            for sources in (
                {},
                {"source": numpy.array([])},
                {"source": numpy.array([numpy.nan])},
                {"source": numpy.ones((2, 2))},
                {"first": numpy.ones(2), "second": numpy.ones(3)},
            ):
                with self.subTest(names=tuple(sources)):
                    with self.assertRaises(ValueError):
                        store.set("invalid", sources)
            self.assertEqual(store.snapshot()["entries"], 0)

    def test_replacement_releases_old_spills_and_tracks_new_values(self):
        """Replacing a retained identity removes its previous spill file."""

        with retain_source_histories(max_bytes=0) as store:
            store.set("exact", {"source": numpy.zeros(4)})
            first = store._entries["exact"].path
            store.set("exact", {"source": numpy.ones(4)})
            self.assertFalse(first.exists())
            numpy.testing.assert_array_equal(
                store.get("exact")["source"], numpy.ones(4)
            )
