"""Focused tests for the declared CMB cache module."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy

from copernican.lib.cmb_identity import CCMBS_ID
from copernican.lib.likelihoods.cmb.runtime import cache


class CacheModuleTestCase(unittest.TestCase):
    """Exercise declared cache helpers directly."""

    def test_stage_context_cache_evicts_least_recently_used(self):
        """A stage cache keeps its capacity and preserves retained values."""

        store = cache._StageContextCache(limit=2)
        store["a"] = 1
        store["b"] = 2
        self.assertEqual(store.get("a"), 1)
        store["c"] = 3
        self.assertEqual(len(store), 2)
        self.assertIsNone(store.get("b"))
        self.assertEqual(store.get("a"), 1)
        store["a"] = 4
        self.assertEqual(store.get("a"), 4)
        self.assertEqual(store.get("missing", 5), 5)
        with self.assertRaises(ValueError):
            cache._StageContextCache(limit=0)

    def test_resolution_hints_are_isolated_controls_and_parameter_scoped(self):
        cache.clear_cmb_caches()
        self.addCleanup(cache.clear_cmb_caches)
        self.assertFalse(cache.has_cmb_spectrum("point"))
        self.assertIsNone(cache.get_cmb_resolution_hint("point"))
        controls = {"_numerical_overrides": {"eta_sample_count": 768}}
        cache.set_cmb_resolution_hint("point", controls)
        controls["_numerical_overrides"]["eta_sample_count"] = 1
        self.assertEqual(
            cache.get_cmb_resolution_hint("point")["_numerical_overrides"][
                "eta_sample_count"
            ],
            768,
        )
        self.assertIsNone(
            cache.get_cmb_resolution_hint("different-parameters")
        )
        with self.assertRaises(ValueError):
            cache.set_cmb_resolution_hint("point", {"certificate": True})
        cache.clear_cmb_result_caches()
        self.assertIsNotNone(cache.get_cmb_resolution_hint("point"))
        cache.clear_cmb_parameter_caches()
        self.assertIsNone(cache.get_cmb_resolution_hint("point"))

    def test_selected_native_histories_survive_spill_without_certificates(
        self,
    ):
        """The same RK arrays survive refinement pressure and leave at exit."""

        from copernican.lib.likelihoods.cmb.runtime.history_store import (
            retain_source_histories,
        )

        eta = numpy.linspace(0.0, 1.0, 5)
        state = numpy.arange(5, dtype=float)
        self.assertIsNone(cache.get_cmb_evolution_history("absent"))
        cache.set_cmb_evolution_history("outside", eta, {"eta": state})
        with retain_source_histories(max_bytes=0) as store:
            cache.set_cmb_evolution_history("mode", eta, {"eta": state})
            cache.set_cmb_source_history("pressure", {"source": state})
            epoch, histories = cache.get_cmb_evolution_history("mode")
            numpy.testing.assert_array_equal(epoch, eta)
            numpy.testing.assert_array_equal(histories["eta"], state)
            self.assertFalse(histories["eta"].flags.writeable)
            self.assertIsNone(cache.get_cmb_evolution_history("changed_mode"))
            self.assertGreater(store.snapshot()["loads"], 0)
            self.assertEqual(set(histories), {"eta"})
        self.assertIsNone(cache.get_cmb_evolution_history("mode"))

    def test_normalized_native_history_survives_spill_and_durable_readback(
        self,
    ):
        """Keep compact per-state scales and normalized samples together."""

        from copernican.lib.likelihoods.cmb.durable_history import (
            retain_durable_histories,
        )
        from copernican.lib.likelihoods.cmb.runtime.history_store import (
            retain_source_histories,
        )
        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        eta = numpy.arange(5, dtype=float)
        tiny = numpy.nextafter(0.0, 1.0)
        histories = NormalizedHistories(
            {"z": numpy.arange(5, dtype=float), "a": numpy.full(5, 0.25)},
            [2.0, tiny],
        )
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with tempfile.TemporaryDirectory() as root:
            with (
                retain_durable_histories(Path(root), identity, "first"),
                retain_source_histories(max_bytes=0),
            ):
                cache.set_cmb_evolution_history("mode", eta, histories)
            with (
                retain_durable_histories(Path(root), identity, "second"),
                retain_source_histories(max_bytes=0),
            ):
                restored_eta, restored = cache.get_cmb_evolution_history(
                    "mode"
                )
                numpy.testing.assert_array_equal(restored_eta, eta)
                self.assertIsInstance(restored, NormalizedHistories)
                self.assertGreater(
                    float((restored["a"] * 1.0e300).as_float()[0]), 0.0
                )
                numpy.testing.assert_array_equal(
                    restored["z"].as_float(), numpy.arange(5) * 2.0
                )

    def test_normalized_history_retains_extended_scale_exponents(self):
        """Spill and durable readback keep scales below binary64 range."""

        from copernican.lib.likelihoods.cmb.durable_history import (
            retain_durable_histories,
        )
        from copernican.lib.likelihoods.cmb.runtime.history_store import (
            retain_source_histories,
        )
        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
            ScaledArray,
        )

        eta = numpy.arange(3, dtype=float)
        histories = NormalizedHistories(
            {"z": [1.0, 2.0, 3.0], "a": [0.25, 0.5, 0.75]},
            ScaledArray([0.5, 0.75], [-(2**15000), -2148]),
        )

        def verify(restored):
            self.assertEqual(
                restored.scales[restored._indices["z"]].exponent, -(2**15000)
            )
            expected = (histories["a"] * 1e300 * 1e300).as_float()
            actual = (restored["a"] * 1e300 * 1e300).as_float()
            numpy.testing.assert_array_equal(actual, expected)
            self.assertGreater(float(actual[0]), 0.0)

        with retain_source_histories(max_bytes=0):
            cache.set_cmb_evolution_history("spill", eta, histories)
            restored_eta, restored = cache.get_cmb_evolution_history("spill")
            numpy.testing.assert_array_equal(restored_eta, eta)
            verify(restored)

        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with tempfile.TemporaryDirectory() as root:
            with (
                retain_durable_histories(Path(root), identity, "first"),
                retain_source_histories(max_bytes=0),
            ):
                cache.set_cmb_evolution_history("durable", eta, histories)
            with (
                retain_durable_histories(Path(root), identity, "second"),
                retain_source_histories(max_bytes=0),
            ):
                restored_eta, restored = cache.get_cmb_evolution_history(
                    "durable"
                )
                numpy.testing.assert_array_equal(restored_eta, eta)
                verify(restored)

    def test_oversized_history_spills_without_a_resident_copy(self):
        """Oversized views spill directly instead of duplicating the matrix."""

        from copernican.lib.likelihoods.cmb.runtime import history_store

        store = history_store.RequestSourceHistoryStore(max_bytes=0)
        self.addCleanup(store.clear)
        matrix = numpy.arange(24, dtype=float).reshape(8, 3)
        histories = {
            "eta": numpy.arange(8, dtype=float),
            "state:a": matrix[:, 0],
            "state:b": matrix[:, 1],
        }
        with mock.patch.object(
            history_store,
            "_copy_history_arrays",
            side_effect=AssertionError("oversized history was copied"),
        ):
            store.set("oversized", histories)
        self.assertEqual(store.snapshot()["spills"], 1)
        self.assertEqual(store.snapshot()["resident_bytes"], 0)
        retained = store.get("oversized")
        self.assertIsNotNone(retained)
        for name, values in histories.items():
            numpy.testing.assert_array_equal(retained[name], values)

    def test_mapped_native_validation_checks_only_selected_row(self):
        """Mapped columns use bounded checks without inspecting other modes."""

        from copernican.lib.likelihoods.cmb.runtime import history_store

        with tempfile.TemporaryFile() as stream:
            matrix = numpy.memmap(
                stream, dtype=float, mode="w+", shape=(2, 520, 7)
            )
            matrix[:] = numpy.arange(matrix.size).reshape(matrix.shape)
            matrix[0, 0, 0] = numpy.nan
            eta = numpy.arange(520, dtype=float)
            values = {
                "eta": eta,
                **{
                    f"state:{index}": numpy.asarray(matrix[1, :, index])
                    for index in reversed(range(7))
                },
            }
            store = history_store.RequestSourceHistoryStore(max_bytes=2**25)
            with mock.patch.object(
                numpy, "isfinite", wraps=numpy.isfinite
            ) as isfinite:
                store.set("mapped", values)
            scanned = [
                call.args[0]
                for call in isfinite.call_args_list
                if isinstance(call.args[0], numpy.ndarray)
                and call.args[0].ndim == 2
            ]
            self.assertTrue(scanned)
            self.assertTrue(all(block.shape[0] <= 256 for block in scanned))
            retained = store.get("mapped")
            for name, expected in values.items():
                numpy.testing.assert_array_equal(retained[name], expected)
            store.clear()

            # A NaN in an unselected column must not reject a partial bundle.
            matrix[1, 0, 0] = numpy.nan
            partial = {
                name: value
                for name, value in values.items()
                if name != "state:0"
            }
            with mock.patch.object(
                numpy, "isfinite", wraps=numpy.isfinite
            ) as isfinite:
                store.set("partial", partial)
            self.assertFalse(
                any(
                    isinstance(call.args[0], numpy.ndarray)
                    and call.args[0].ndim == 2
                    for call in isfinite.call_args_list
                )
            )
            for name, expected in partial.items():
                numpy.testing.assert_array_equal(
                    store.get("partial")[name], expected
                )
            store.clear()
            matrix._mmap.close()

    def test_mapped_native_validation_rejects_nonfinite_and_bad_vectors(self):
        """Block edges and general mappings retain the original rejections."""

        from copernican.lib.likelihoods.cmb.runtime import history_store

        with tempfile.TemporaryFile() as stream:
            matrix = numpy.memmap(
                stream, dtype=float, mode="w+", shape=(1, 520, 7)
            )
            matrix[:] = 1.0
            eta = numpy.arange(520, dtype=float)
            values = {
                "eta": eta,
                **{
                    f"state:{index}": numpy.asarray(matrix[0, :, index])
                    for index in range(7)
                },
            }
            store = history_store.RequestSourceHistoryStore(max_bytes=2**25)
            for row in (0, 255, 256, 519):
                for column in (0, 3, 6):
                    for nonfinite in (numpy.nan, numpy.inf, -numpy.inf):
                        with self.subTest(
                            row=row, column=column, value=nonfinite
                        ):
                            matrix[0, row, column] = nonfinite
                            with self.assertRaisesRegex(
                                ValueError, "finite vectors"
                            ):
                                store.set("invalid", values)
                            matrix[0, row, column] = 1.0
            eta[256] = numpy.inf
            with self.assertRaisesRegex(ValueError, "finite vectors"):
                store.set("invalid eta", values)
            eta[256] = 256.0
            with self.assertRaisesRegex(ValueError, "share a grid"):
                store.set(
                    "different lengths", {"eta": eta, "state:x": eta[:-1]}
                )
            with self.assertRaisesRegex(ValueError, "finite vectors"):
                store.set("bad rank", {"eta": eta, "state:x": matrix[0]})
            with self.assertRaisesRegex(ValueError, "finite vectors"):
                store.set("empty", {})
            store.clear()
            matrix._mmap.close()

    def test_durable_oversized_history_avoids_request_local_spill(self):
        """Durable products remain authoritative above the memory budget."""

        from copernican.lib.likelihoods.cmb.runtime import history_store

        store = history_store.RequestSourceHistoryStore(max_bytes=0)
        durable = mock.Mock()
        histories = {"state": numpy.arange(8, dtype=float)}
        with (
            mock.patch.object(
                history_store,
                "active_durable_products",
                return_value=durable,
            ),
            mock.patch.object(
                history_store,
                "_copy_history_arrays",
                side_effect=AssertionError("oversized history was copied"),
            ),
        ):
            store.set("durable", histories)
        durable.set.assert_called_once()
        self.assertEqual(store.snapshot()["spills"], 0)
        self.assertEqual(store.snapshot()["resident_bytes"], 0)

    def test_performance_record_retains_scoped_work_separately_from_times(
        self,
    ):
        """Nested work records stay serializable without becoming seconds."""

        self.addCleanup(cache.clear_cmb_caches)
        cache.clear_cmb_caches()
        scopes = {"evolution:rk": {"completed": 10, "total": 20}}
        record = cache.record_cmb_performance(
            {
                "evolution_seconds": 3.0,
                "request_elapsed_seconds": 5.0,
                "work_scopes": scopes,
            }
        )
        self.assertEqual(record["phase_seconds"], {"evolution_seconds": 3.0})
        self.assertEqual(record["heartbeat"]["work_scopes"], scopes)
        self.assertEqual(record["heartbeat"]["request_elapsed_seconds"], 5.0)

    def test_entry_limited_graph_cache_does_not_walk_payloads(self):
        """Entry eviction must not inspect large compiled graph payloads."""

        cache_store = cache._BoundedCacheStore(limit=1)
        with mock.patch.object(
            cache,
            "_numpy_payload_bytes",
            side_effect=AssertionError("entry-only cache walked a graph"),
        ):
            first = object()
            second = object()
            cache_store.set("first", first)
            self.assertIs(cache_store.get("first"), first)
            cache_store.set("first", second)
            cache_store.set("second", first)
            self.assertIsNone(cache_store.get("first"))
            self.assertIs(cache_store.get("second"), first)
            cache_store.prune(lambda key: key == "second")
            self.assertEqual(cache_store.snapshot()["entries"], 0)

    def test_byte_budget_survives_replacement_eviction_and_pruning(self):
        """Measured array bytes remain bounded after every store operation."""

        cache_store = cache._BoundedCacheStore(limit=10, max_bytes=32)
        small = numpy.ones(2, dtype=numpy.float64)
        large = numpy.ones(4, dtype=numpy.float64)
        cache_store.set("first", small)
        cache_store.set("first", large)
        self.assertEqual(cache_store._bytes, 32)
        cache_store.set("second", small)
        self.assertIsNone(cache_store.get("first"))
        self.assertEqual(cache_store._bytes, 16)
        cache_store.prune(lambda key: key == "second")
        self.assertEqual(cache_store._bytes, 0)
        cache_store.set("oversized", numpy.ones(5))
        self.assertIsNone(cache_store.get("oversized"))
        cache_store.set("last", large)
        cache_store.clear()
        self.assertEqual(cache_store._bytes, 0)
        self.assertEqual(cache_store._entry_bytes, {})

    def test_request_refinement_survives_global_history_eviction(self):
        """Nested solves retain exact raw work without enlarging global LRU."""

        self.addCleanup(cache.clear_cmb_caches)
        cache.clear_cmb_caches()

        def refined_request():
            for mode in range(4):
                cache.set_cmb_source_history(
                    ("physical_graph", mode),
                    {"source": numpy.arange(8, dtype=float) + mode},
                )
            for mode in range(4):
                product = cache.get_cmb_source_history(
                    ("physical_graph", mode)
                )
                numpy.testing.assert_array_equal(
                    product["source"], numpy.arange(8, dtype=float) + mode
                )
            self.assertIsNone(
                cache.get_cmb_source_history(("changed_physical_graph", 0))
            )
            accounting = cache.cmb_source_history_scope_stats()
            self.assertEqual(accounting["entries"], 4)
            self.assertGreater(accounting["spills"], 0)
            self.assertGreater(
                cache.cmb_cache_stats()["source_history"]["evictions"], 0
            )
            cache.clear_cmb_parameter_caches()
            self.assertIsNone(
                cache.get_cmb_source_history(("physical_graph", 0))
            )
            return accounting

        with (
            mock.patch.object(cache._CMB_SOURCE_HISTORY_CACHE, "limit", 1),
            mock.patch.object(
                cache._CMB_SOURCE_HISTORY_CACHE, "max_bytes", 64
            ),
        ):
            evaluate = cache.retain_cmb_source_histories(refined_request)
            self.assertEqual(evaluate()["entries"], 4)
        self.assertEqual(cache.cmb_source_history_scope_stats(), {})

    def test_bounded_cache_store_tracks_hits_misses_and_evictions(self):
        """The internal bounded cache should expose explicit accounting."""

        cache_store = cache._BoundedCacheStore(limit=1)
        self.assertIsNone(cache_store.get("missing"))

        cache_store.set("alpha", 1)
        self.assertEqual(cache_store.get("alpha"), 1)
        self.assertEqual(cache_store.snapshot()["entries"], 1)

        cache_store.set("beta", 2)
        self.assertEqual(cache_store.snapshot()["evictions"], 1)
        cache_store.prune(lambda key: key == "beta")
        self.assertEqual(cache_store.snapshot()["entries"], 0)

        cache_store.clear()
        snapshot = cache_store.snapshot()
        self.assertEqual(snapshot["entries"], 0)
        self.assertEqual(snapshot["hits"], 0)
        self.assertEqual(snapshot["misses"], 0)

    def test_cache_module_functions_round_trip_values(self):
        """The module cache helpers should store every cache family."""

        cache.clear_cmb_caches()
        self.assertIsNone(cache.get_cmb_initial_state("direct-missing"))
        self.assertIsNone(
            cache.set_cmb_initial_state("direct-initial", ("state",))
        )
        self.assertEqual(
            cache.get_cmb_initial_state("direct-initial"),
            ("state",),
        )
        self.assertIsNone(cache.get_cmb_hierarchy_schedule("direct-missing"))
        self.assertIsNone(
            cache.set_cmb_hierarchy_schedule("direct-schedule", (1, 2, 4))
        )
        self.assertEqual(
            cache.get_cmb_hierarchy_schedule("direct-schedule"),
            (1, 2, 4),
        )
        self.assertIsNone(cache.get_declared_symbol_plan("plan"))
        cache.set_declared_symbol_plan("plan", {"step": 1})
        self.assertEqual(
            cache.get_declared_symbol_plan("plan"),
            {"step": 1},
        )

        self.assertIsNone(cache.get_declared_graph_execution_plan("graph"))
        cache.set_declared_graph_execution_plan("graph", {"node": 1})
        self.assertEqual(
            cache.get_declared_graph_execution_plan("graph"),
            {"node": 1},
        )

        self.assertIsNone(cache.get_runtime_assets("runtime"))
        cache.set_runtime_assets("runtime", {"asset": 1})
        self.assertEqual(
            cache.get_runtime_assets("runtime"),
            {"asset": 1},
        )

        self.assertIsNone(cache.get_declared_momentum_topology("topology"))
        cache.set_declared_momentum_topology(
            "topology",
            {"nodes": 2},
        )
        self.assertEqual(
            cache.get_declared_momentum_topology("topology"),
            {"nodes": 2},
        )

        self.assertIsNone(cache.get_declared_momentum_grid("momentum"))
        cache.set_declared_momentum_grid(
            "momentum",
            {"grid": 1},
        )
        self.assertEqual(
            cache.get_declared_momentum_grid("momentum"),
            {"grid": 1},
        )

        self.assertIsNone(cache.get_cmb_background("bg"))
        cache.set_cmb_background("bg", {"a": 1.0})
        self.assertEqual(
            cache.get_cmb_background("bg"),
            {"a": 1.0},
        )

        self.assertIsNone(
            cache.get_reionization_calibration_seed("reionization")
        )
        cache.set_reionization_calibration_seed(
            "reionization",
            2.5,
        )
        self.assertEqual(
            cache.get_reionization_calibration_seed("reionization"),
            2.5,
        )

        self.assertIsNone(cache.get_cmb_spectrum("spec"))
        cache.set_cmb_spectrum("spec", {"tt": 2.0})
        self.assertEqual(
            cache.get_cmb_spectrum("spec"),
            {"tt": 2.0},
        )

        self.assertIsNone(cache.get_cmb_lensing("lensing"))
        cache.set_cmb_lensing("lensing", {"lensed_TT": numpy.ones(2)})
        self.assertTrue(
            numpy.array_equal(
                cache.get_cmb_lensing("lensing")["lensed_TT"],
                numpy.ones(2),
            )
        )

        self.assertIsNone(cache.get_cmb_transfer("transfer"))
        cache.set_cmb_transfer(
            "transfer",
            {"temperature": numpy.ones((2, 2))},
        )
        self.assertTrue(
            numpy.array_equal(
                cache.get_cmb_transfer("transfer")["temperature"],
                numpy.ones((2, 2)),
            )
        )

        x_values = numpy.array([0.1, 0.2])
        cache.store_bessel_inputs("xsig", x_values)
        self.assertTrue(
            numpy.array_equal(
                cache.get_bessel_inputs("xsig"),
                x_values,
            )
        )
        self.assertIsNone(cache.get_bessel_values((2, "xsig")))
        cache.set_bessel_values((2, "xsig"), ("j", "jp"))
        self.assertEqual(
            cache.get_bessel_values((2, "xsig")),
            ("j", "jp"),
        )

        kernel_key = ((2, 3), "xsig")
        self.assertIsNone(
            cache.get_declared_projection_kernel_batch(kernel_key)
        )
        cache.set_declared_projection_kernel_batch(
            kernel_key,
            "batch",
        )
        self.assertTrue(hasattr(cache, "set_declared_projection_kernel_batch"))
        self.assertEqual(
            cache.get_declared_projection_kernel_batch(kernel_key),
            "batch",
        )

        cache.record_cmb_performance(
            {"projection_seconds": 0.25},
            cache_hit=True,
        )
        cache.record_cmb_phase("lensing", 0.5)
        self.assertTrue(callable(cache.record_cmb_performance))
        self.assertTrue(callable(cache.record_cmb_phase))

        stats = cache.cmb_cache_stats()
        self.assertIn("background", stats)
        self.assertIn("declared_spectrum", stats)
        self.assertIn("declared_transfer", stats)
        self.assertIn("source_history", stats)
        self.assertIn("runtime_assets", stats)
        self.assertIn("declared_momentum_topology", stats)
        self.assertNotIn("custom_background", stats)
        self.assertNotIn("custom_spectrum", stats)
        self.assertEqual(stats["declared_symbol_plan"]["entries"], 1)
        self.assertEqual(
            stats["declared_graph_execution_plan"]["entries"],
            1,
        )
        self.assertEqual(
            stats["declared_momentum_grid"]["entries"],
            1,
        )
        performance = cache.cmb_performance_stats()
        self.assertEqual(int(performance["requests"]), 1)
        self.assertEqual(int(performance["cache_hits"]), 1)
        self.assertEqual(
            performance["phase_seconds"]["projection_seconds"],
            0.25,
        )
        self.assertEqual(performance["phase_seconds"]["lensing"], 0.5)

        cache.clear_cmb_caches()
        cleared_stats = cache.cmb_cache_stats()
        self.assertEqual(cleared_stats["declared_symbol_plan"]["entries"], 0)
        self.assertEqual(
            cleared_stats["declared_graph_execution_plan"]["entries"],
            0,
        )
        self.assertEqual(
            cleared_stats["runtime_assets"]["entries"],
            0,
        )
        self.assertEqual(
            cleared_stats["declared_momentum_grid"]["entries"],
            0,
        )

    def test_cache_inventory_and_parameter_invalidation_are_explicit(self):
        """Parameter invalidation must retain process-local structure."""

        cache.clear_cmb_caches()
        cache.set_runtime_assets("runtime", "assets")
        cache.set_declared_momentum_topology("topology", "nodes")
        cache.set_declared_momentum_grid("grid", "bound-grid")
        cache.set_cmb_background("background", "tables")
        source_key = ("contract", "model", "solver", "grid", 0.1)
        cache.set_cmb_source_history(
            source_key,
            {"temperature": numpy.asarray([1.0, 2.0])},
        )
        cache.set_cmb_initial_state(
            ("initial", 0.1),
            (numpy.asarray([1.0]), (), {}),
        )
        cache.set_cmb_hierarchy_schedule(
            ("schedule", 0.1),
            numpy.asarray([1, 2, 4], dtype=int),
        )
        self.assertTrue(callable(cache.set_cmb_source_history))
        self.assertTrue(
            numpy.array_equal(
                cache.get_cmb_source_history(source_key)["temperature"],
                numpy.asarray([1.0, 2.0]),
            )
        )
        cache.set_cmb_spectrum("spectrum", "result")

        inventory = cache.cmb_cache_inventory()
        self.assertEqual(
            inventory["runtime_assets"]["category"],
            "structural",
        )
        self.assertEqual(
            inventory["declared_momentum_grid"]["category"],
            "parameter",
        )
        self.assertEqual(
            inventory["declared_spectrum"]["category"],
            "result",
        )
        self.assertGreater(int(inventory["runtime_assets"]["owner_pid"]), 0)

        cache.clear_cmb_parameter_caches()
        stats = cache.cmb_cache_stats()
        self.assertEqual(stats["runtime_assets"]["entries"], 1)
        self.assertEqual(stats["declared_momentum_topology"]["entries"], 1)
        self.assertEqual(stats["declared_momentum_grid"]["entries"], 0)
        self.assertEqual(stats["background"]["entries"], 0)
        self.assertEqual(stats["declared_spectrum"]["entries"], 0)
        self.assertEqual(stats["source_history"]["entries"], 0)
        self.assertEqual(stats["initial_state"]["entries"], 0)
        self.assertEqual(stats["hierarchy_schedule"]["entries"], 0)

    def test_result_and_request_accounting_helpers_are_explicit(self):
        """Result invalidation and request mutation should stay observable."""

        cache.clear_cmb_caches()
        cache.set_cmb_spectrum("spectrum", "result")
        cache.clear_cmb_result_caches()
        self.assertIsNone(cache.get_cmb_spectrum("spectrum"))

        cache.record_cmb_performance(
            {"projection_seconds": 0.25},
            workload="joint_mcmc",
        )
        cache.extend_latest_cmb_request_phase("lensing", 0.5)
        self.assertEqual(
            cache.latest_cmb_performance_record()["phase_seconds"]["lensing"],
            0.5,
        )
        fail_request = cache.fail_latest_cmb_request
        self.assertTrue(callable(fail_request))
        fail_request(
            {"category": "test"},
            stop_phase="lensing",
        )
        failed = cache.latest_cmb_performance_record()
        self.assertEqual(failed["outcome"], "failure")
        self.assertEqual(failed["stop_phase"], "lensing")

        topology = {"nodes": 2}
        cache.set_declared_momentum_topology("topology", topology)
        self.assertIs(
            cache.get_declared_momentum_topology("topology"),
            topology,
        )

    def test_warm_performance_quantiles_are_deterministic(self):
        """Warm acceptance samples must report stable median and p95 values."""

        cache.clear_cmb_caches()
        self.assertTrue(callable(cache.cmb_performance_quantiles))
        self.assertTrue(callable(cache.set_reionization_calibration_seed))
        for elapsed_seconds in (1.0, 2.0, 3.0, 4.0, 5.0):
            cache.record_cmb_performance(
                {"total_seconds": elapsed_seconds},
                workload="joint_mcmc",
                cache_state="warm",
            )

        report = cache.cmb_performance_quantiles(
            workload="joint_mcmc",
            cache_state="warm",
        )

        self.assertEqual(report["sample_count"], 5)
        self.assertEqual(report["median_seconds"], 3.0)
        self.assertEqual(report["p95_seconds"], 4.8)

    def test_cache_source_does_not_import_camb(self):
        """The declared cache module should remain CAMB-free."""

        source_text = Path(cache.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import camb", source_text)

    def test_runtime_cache_identity_separates_static_and_request_work(self):
        """Runtime identities must keep request work out of static keys."""

        identity = cache.RuntimeCacheIdentity(
            contract_static=("graph", 1),
            model_static=("model_values", 2),
            request_specific=("ells", (20, 30)),
        )
        changed_request = cache.RuntimeCacheIdentity(
            contract_static=identity.contract_static,
            model_static=identity.model_static,
            request_specific=("ells", (20, 40)),
        )

        self.assertNotEqual(identity, changed_request)
        self.assertIs(
            type(identity),
            cache.RuntimeCacheIdentity,
        )
        self.assertEqual(
            identity.contract_static,
            changed_request.contract_static,
        )
        self.assertEqual(
            identity.model_static,
            changed_request.model_static,
        )
        self.assertNotEqual(hash(identity), hash(changed_request))
        self.assertEqual(identity.execution_solver, CCMBS_ID)

        cache.clear_cmb_caches()
        cache.remember_cmb_request_identity(identity)
        self.assertEqual(
            cache.latest_cmb_request_identity(),
            identity,
        )
        cache.set_cmb_spectrum(identity, "spectrum")
        self.assertEqual(
            cache.latest_cmb_request_identity(),
            identity,
        )
        cache.clear_cmb_result_caches()
        self.assertEqual(
            cache.latest_cmb_request_identity(),
            identity,
        )
        cache.clear_cmb_caches()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
