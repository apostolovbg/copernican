"""Direct tests for declared hierarchy-evolution ownership."""

import copy
import math
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy
from scipy.interpolate import PchipInterpolator

from copernican.lib.likelihoods.cmb.runtime import (
    evolution,
    history_store,
    mode_evolution,
)


class _EarlyHistoryCaptured(BaseException):
    """Stop a real solver after its bounded physical prefix is measured."""

    def __init__(self, phi):
        self.phi = float(phi)
        super().__init__(self.phi)


class _ModeHistoryCaptured(BaseException):
    """Stop after real mode histories, before angular projection."""


class ModeEvolutionTestCase(unittest.TestCase):
    """Exercise hierarchy scheduling apart from public orchestration."""

    def test_declared_narrow_and_oscillatory_drives_use_local_time_nodes(self):
        """A real BDF mode cannot skip declared time-only forcing."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        for kind in ("narrow", "oscillatory"):
            with self.subTest(kind=kind):
                raw = test_cmb._analytic_signal_contract(decay_rate=0.0)
                raw["model_parameters"].update(
                    {"seed": 0.0, "center": 5000.1234, "width": 0.01}
                )
                if kind == "narrow":
                    raw["perturbations"]["derived"]["pulse"] = {
                        "expression": "exp(-((eta-center)/width)**2)/width"
                    }
                    rhs = "pulse"
                else:
                    rhs = "sin(2*pi*eta/1000)**2"
                raw["perturbations"]["equations"]["evolve_signal_mode"][
                    "rhs"
                ] = rhs
                contract = test_cmb._prepare_declared_contract(raw)
                observed = {}
                execution = test_cmb.cmb_execution
                compute = execution._compute_custom_cmb_spectrum_data_impl

                def capture(inputs):
                    runtime = mode_evolution.build_declared_mode_evolution(
                        inputs
                    )
                    sink = {}
                    runtime.evolve_declared_mode(
                        0.001,
                        history_sink=sink,
                        collect_diagnostics=False,
                        count_as_primary_evolution=False,
                    )
                    observed.update(sink)
                    raise _ModeHistoryCaptured()

                with (
                    mock.patch.object(
                        test_cmb.cmb_execution,
                        "build_declared_mode_evolution",
                        side_effect=capture,
                    ),
                    self.assertRaises(_ModeHistoryCaptured),
                ):
                    compute(
                        contract,
                        (20,),
                        source_probe=(0.001,),
                        requested_spectra=("TT",),
                        performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                    )
                if kind == "narrow":
                    expected = math.sqrt(math.pi)
                    time_boundaries = observed["evolution_eta"]
                    self.assertLess(
                        numpy.min(abs(time_boundaries - 5000.1234)),
                        0.001,
                    )
                    with_time_boundaries = time_boundaries.size
                    self.assertGreater(
                        with_time_boundaries, observed["source_eta"].size
                    )
                else:
                    first, last = observed["source_eta"][[0, -1]]
                    expected = (last - first) / 2 - 1000 / (8 * math.pi) * (
                        math.sin(4 * math.pi * last / 1000)
                        - math.sin(4 * math.pi * first / 1000)
                    )
                actual = observed["source_histories"]["signal_mode"][-1]
                self.assertLess(abs(float(actual) / expected - 1), 0.001)
                test_cmb.cmb_execution.cache.clear_cmb_caches()

    def test_wave_dependent_narrow_sources_reach_source_grid(self):
        """All requested waves retain their own source feature locations."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._analytic_signal_contract(decay_rate=0.0)
        raw["model_parameters"].update(
            {"seed": 1.0, "center": 5000.1234, "width": 0.01}
        )
        signal_source = raw["perturbations"]["sources"]["signal_source"]
        signal_source["expression"] = (
            "exp(-((eta-center-100*k)/width)**2)/width * signal_mode"
        )
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            runtime = mode_evolution.build_declared_mode_evolution(inputs)
            for wave in (0.001, 0.002):
                sink = {}
                runtime.evolve_declared_mode(
                    wave,
                    history_sink=sink,
                    collect_diagnostics=False,
                    count_as_primary_evolution=False,
                )
                observed[wave] = sink
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001, 0.002),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        for wave, sink in observed.items():
            source_eta = sink["source_eta"]
            self.assertLess(
                numpy.min(abs(source_eta - (5000.1234 + 100 * wave))), 0.001
            )
            integral = numpy.trapz(
                sink["source_arrays"]["signal_source"], source_eta
            )
            self.assertLess(abs(integral / math.sqrt(math.pi) - 1), 0.01)

    def test_feature_boundaries_preserve_amplified_retained_state(self):
        """A missed impulse must not erase a below-binary64 input state."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )
        from copernican.lib.likelihoods.cmb.runtime.time_features import (
            compile_declared_time_features,
            resolve_declared_time_features,
        )

        expression = SimpleNamespace(
            expression="exp(-((eta-0.391234)/0.00001)**2)",
            dependencies=("eta",),
        )
        plan = SimpleNamespace(
            value_steps=(),
            source_steps=(),
            derivative_steps=(),
            equation_slot_plans=(SimpleNamespace(compiled_rhs=expression),),
        )
        features = compile_declared_time_features(plan, {})
        nodes, unresolved = resolve_declared_time_features(
            features, 0.0, 1.0, {}, 0.00125
        )
        self.assertFalse(unresolved)
        initial = ScaledArray([0.5, 0.0], [-1075, 0])
        gain = 1e300

        def rhs(_eta, _state):
            raise AssertionError("Retained evolution requires the scaled RHS")

        def scaled_rhs(eta, state, scales):
            factors = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * factors
            pulse = math.exp(-(((eta - 0.391234) / 0.00001) ** 2)) / 0.00001
            terms = (
                0 * physical[0] / scales[0],
                gain * physical[0] * pulse / scales[1],
            )
            return ScaledArray(
                numpy.stack([value.mantissa for value in terms]),
                numpy.stack([value.exponent for value in terms]),
            )

        trajectory = mode_evolution._integrate_scaled_continuous_history(
            rhs,
            initial,
            numpy.linspace(0.0, 1.0, 9),
            initial_time_scale=1.0,
            rtol=1e-8,
            atol=1e-11,
            affine_system=True,
            vectorized_rhs=rhs,
            normalized_rhs=scaled_rhs,
            retain_normalized=True,
            feature_boundaries=nodes[1:-1],
        )
        self.assertEqual(initial[0].as_float(), 0.0)
        actual = (
            ScaledArray(trajectory.values[1, -1]) * trajectory.scales[1]
        ).as_float()
        expected = (gain * initial[0] * math.sqrt(math.pi)).as_float()
        self.assertGreater(actual, 0.0)
        self.assertLess(abs(actual / expected - 1), 0.002)

    def test_unsupported_explicit_source_is_reported_by_runtime(self):
        """An unsupported time function remains visible to acceptance."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._analytic_signal_contract(decay_rate=0.0)
        signal_source = raw["perturbations"]["sources"]["signal_source"]
        signal_source["expression"] = "cosh(eta/20000) * signal_mode"
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            observed.update(inputs.runtime_envelope)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        self.assertTrue(
            any(
                "cosh" in item
                for item in observed["unresolved_explicit_time_features"]
            )
        )

    def test_generic_native_grids_honor_declared_count_and_overrides(self):
        """Keep the base and comparison meshes on their requested tiers."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._analytic_signal_contract()
        raw["numerical"]["evolution_eta_sample_count"] = 192
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            runtime = mode_evolution.build_declared_mode_evolution(inputs)
            observed["scalar_bdf_primary_only"] = (
                runtime.scalar_bdf_primary_only
            )
            observed["source"] = inputs.source_grids["eta"].copy()
            for name, count in (("base", None), ("coarse", 64), ("fine", 256)):
                observed[name] = runtime.mode_grids_for_k(
                    0.001, evolution_sample_count_override=count
                )[0]["eta"]
            without_count = replace(
                inputs,
                numerics=replace(
                    inputs.numerics, evolution_eta_sample_count=None
                ),
            )
            observed["default"] = mode_evolution.build_declared_mode_evolution(
                without_count
            ).mode_grids_for_k(0.001)[0]["eta"]
            runtime.history_capture_k_values.add(0.001)
            with mock.patch.object(
                mode_evolution.cache, "set_cmb_evolution_history"
            ) as retain:
                runtime.record_stage_diagnostic_histories(
                    0,
                    0.001,
                    evolution_eta=observed["base"],
                    evolution_histories={},
                    source_eta=observed["source"],
                    source_histories={},
                    source_arrays={},
                )
            observed["history_key"] = retain.call_args.args[0]
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )

        source = observed["source"]
        self.assertEqual(source.size, 128)
        self.assertTrue(observed["scalar_bdf_primary_only"])
        for name, count in (("base", 192), ("coarse", 64), ("fine", 256)):
            grid = observed[name]
            self.assertEqual(grid.size, count)
            numpy.testing.assert_array_equal(grid[[0, -1]], source[[0, -1]])
            self.assertTrue(numpy.all(numpy.diff(grid) > 0))
        numpy.testing.assert_array_equal(observed["default"], source)
        self.assertEqual(
            observed["history_key"][-2:],
            (0.001, ("explicit_evolution_grid", 1)),
        )
        self.assertTrue(numpy.all(numpy.isin(source, observed["base"])))
        self.assertTrue(numpy.all(numpy.isin(source, observed["fine"])))

    def test_retry_initial_state_revalidates_exact_signed_values(self):
        """Reject different initial bits and restore the active context."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._analytic_signal_contract(decay_rate=0.0)
        raw["model_parameters"]["seed"] = 0.0
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            runtime = mode_evolution.build_declared_mode_evolution(inputs)
            sink = {}
            runtime.evolve_declared_mode(
                0.001,
                history_sink=sink,
                capture_initial_state=True,
                collect_diagnostics=False,
                count_as_primary_evolution=False,
            )
            initial = sink["initial_state"]
            before = runtime.snapshot()
            observed["matching"] = runtime.revalidate_retry_initial_state(
                0.001, initial
            )
            altered = initial.copy()
            altered[0] = -0.0
            observed["signed_zero"] = runtime.revalidate_retry_initial_state(
                0.001, altered
            )
            after = runtime.snapshot()
            observed["context_restored"] = (
                before["active_grids"] is after["active_grids"]
                and before["active_k_value"] == after["active_k_value"]
            )
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        self.assertTrue(observed["matching"])
        self.assertFalse(observed["signed_zero"])
        self.assertTrue(observed["context_restored"])

    def test_retry_rechecks_generated_initial_constraints(self):
        """An exact retry must rerun generated constraint validation."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["perturbations"]["accuracy_controls"][
            "continuous_collision_solver"
        ] = True
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            with mock.patch.object(
                mode_evolution,
                "_can_batch_declared_evolution",
                return_value=False,
            ):
                runtime = mode_evolution.build_declared_mode_evolution(inputs)
            observed["eligible"] = runtime.scalar_bdf_primary_only
            sink = {}
            with (
                mock.patch.object(
                    mode_evolution,
                    "_integrate_scaled_continuous_history",
                    side_effect=_ModeHistoryCaptured,
                ),
                self.assertRaises(_ModeHistoryCaptured),
            ):
                runtime.evolve_declared_mode(
                    0.001,
                    history_sink=sink,
                    capture_initial_state=True,
                    collect_diagnostics=False,
                    count_as_primary_evolution=False,
                )
            inputs.initial_state_diagnostics_by_k.clear()
            validate = (
                mode_evolution._validate_generated_scalar_initial_constraints
            )
            with mock.patch.object(
                mode_evolution,
                "_validate_generated_scalar_initial_constraints",
                wraps=validate,
            ) as checked:
                observed["matching"] = runtime.revalidate_retry_initial_state(
                    0.001, sink["initial_state"]
                )
                observed["checks"] = checked.call_count
            observed["diagnostics"] = inputs.initial_state_diagnostics_by_k
            altered = sink["initial_state"].copy()
            altered[0] = numpy.nextafter(altered[0], numpy.inf)
            observed["changed"] = runtime.revalidate_retry_initial_state(
                0.001, altered
            )
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        self.assertTrue(observed["eligible"])
        self.assertTrue(observed["matching"])
        self.assertFalse(observed["changed"])
        self.assertGreater(observed["checks"], 0)
        self.assertIn("0.001", observed["diagnostics"])
        self.assertTrue(
            observed["diagnostics"]["0.001"]["constraint_diagnostics"]
        )

    def test_retry_excludes_end_boundary_shooting(self):
        """A changed ODE tolerance can change the boundary solve itself."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._analytic_signal_contract(decay_rate=1.0e-4)
        raw["perturbations"]["initial_conditions"].pop("signal_seed")
        raw["perturbations"]["boundary_conditions"]["signal_end"] = {
            "target": {"variable": "signal_mode", "wrt": "tau", "order": 0},
            "expression": "0.5",
            "anchor": "end",
        }
        contract = test_cmb._prepare_declared_contract(raw)
        observed = []

        def capture(inputs):
            runtime = mode_evolution.build_declared_mode_evolution(inputs)
            observed.append(runtime.scalar_bdf_primary_only)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        self.assertEqual(observed, [False])

    def test_generated_fallback_grids_honor_declared_count(self):
        """Generated fallback meshes honor the same native-grid controls."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"]["evolution_eta_sample_count"] = 192
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            runtime = mode_evolution.build_declared_mode_evolution(inputs)
            manifest = dict(inputs.manifest_summary)
            manifest["initial_condition_family_names"] = ()
            fallback = mode_evolution.build_declared_mode_evolution(
                replace(inputs, manifest_summary=manifest)
            )
            for name, owner, wave in (
                ("nonadiabatic", fallback, 0.001),
                ("zero_wave", runtime, 0.0),
            ):
                observed[name] = (
                    owner.mode_grids_for_k(wave)[0]["eta"],
                    owner.mode_grids_for_k(
                        wave, evolution_sample_count_override=64
                    )[0]["eta"],
                )
            observed["source"] = inputs.source_grids["eta"]
            observed["adiabatic_key"] = inputs.source_history_cache_key(0.001)
            observed["zero_wave_key"] = inputs.source_history_cache_key(0.0)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        for base, coarse in (observed["nonadiabatic"], observed["zero_wave"]):
            self.assertEqual((base.size, coarse.size), (192, 64))
            numpy.testing.assert_array_equal(
                base[[0, -1]], observed["source"][[0, -1]]
            )
            numpy.testing.assert_array_equal(
                coarse[[0, -1]], observed["source"][[0, -1]]
            )
        self.assertNotEqual(
            observed["adiabatic_key"][-1], ("explicit_evolution_grid", 1)
        )
        self.assertEqual(
            observed["zero_wave_key"][-1], ("explicit_evolution_grid", 1)
        )

    def test_scaled_coordinate_and_initial_drive_helpers(self):
        """Keep a nonzero drive and expose its declared coordinate values."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        scale = mode_evolution._positive_initial_scale(
            ScaledArray(tiny) * 0.25
        )
        self.assertEqual(scale.as_float(), 0.0)
        self.assertEqual((scale / ScaledArray(tiny)).as_float(), 0.25)
        maximum = mode_evolution._maximum_scaled_scales(
            ScaledArray([0.0, 0.5, 0.75], [0, -2148, -2148]),
            ScaledArray([0.5, 0.75, 0.5], [-(2**80), -2148, -2147]),
        )
        numpy.testing.assert_array_equal(
            maximum.exponent, [-(2**80), -2148, -2147]
        )
        numpy.testing.assert_array_equal(maximum.mantissa, [0.5, 0.75, 0.5])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            mode_evolution._positive_initial_scale(ScaledArray(numpy.inf))
        scaled_context = ScaledContext({"a": 0.5})
        coordinate = mode_evolution._ScaledCoordinateContext(scaled_context)
        self.assertIn("a", coordinate)
        self.assertEqual(coordinate["a"], 0.5)

    def test_scaled_value_and_collision_programs_preserve_small_products(self):
        """Evaluate both ordered values and collision expressions at scale."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledContext,
        )

        step = SimpleNamespace(
            output_name="small",
            compiled_expression=SimpleNamespace(expression="1e-300*1e-300"),
        )
        context = ScaledContext({"gain": 1e300})
        executor = mode_evolution._compile_scaled_value_program((step,))
        executor(context, {})
        entry = SimpleNamespace(expression="small*gain")
        result = mode_evolution._evaluate_scaled_collision_expression(
            entry, context
        )
        self.assertAlmostEqual(result.as_float() / 1e-300, 1.0)

    def test_stage_cache_eviction_preserves_kinetic_histories(self):
        """Evicted stage values reproduce all real mode and source arrays."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract(
                include_massive_neutrino=True
            )
        )
        contract = test_cmb._prepare_declared_contract(raw)
        execution = test_cmb.cmb_execution
        build = execution.build_declared_mode_evolution
        original_set = mode_evolution.cache._StageContextCache.__setitem__
        evictions = {512: [], 1: []}
        histories = []

        def observe_set(store, key, value):
            if len(store) == store.limit and key not in store:
                observed = evictions[store.limit]
                if not any(existing is store for existing in observed):
                    observed.append(store)
            original_set(store, key, value)

        self.addCleanup(execution.cache.clear_cmb_caches)
        for limit in (512, 1):
            execution.cache.clear_cmb_caches()
            captured = {}

            def capture(inputs):
                mesh = inputs.background.eta_grid
                selected = mesh <= 100.0
                bounded = replace(
                    inputs.background,
                    **{
                        field.name: getattr(inputs.background, field.name)[
                            selected
                        ]
                        for field in fields(inputs.background)
                        if isinstance(
                            getattr(inputs.background, field.name),
                            numpy.ndarray,
                        )
                        and getattr(inputs.background, field.name).shape
                        == mesh.shape
                    },
                )
                replacements = {
                    "background": bounded,
                    "shared_generated_mode_grids": None,
                }
                for prefix in ("active", "source"):
                    grid = getattr(inputs, prefix + "_grids")["eta"]
                    for suffix in (
                        "_grids",
                        "_declared_background_histories",
                        "_coordinate_rate_histories",
                    ):
                        replacements[prefix + suffix] = {
                            key: numpy.asarray(value)[grid <= 100.0]
                            for key, value in getattr(
                                inputs, prefix + suffix
                            ).items()
                        }
                runtime = build(replace(inputs, **replacements))
                states, _ = runtime.evolve_declared_mode(
                    0.001, history_sink=captured, collect_diagnostics=False
                )
                if limit == 1:
                    name = next(iter(states))
                    self.assertIsInstance(
                        history_store._mapped_history_root(
                            captured["source_histories"][name]
                        ),
                        numpy.memmap,
                    )
                    before = float(captured["source_histories"][name][0])
                    states[name][0] += 1.0
                    self.assertEqual(
                        captured["source_histories"][name][0], before
                    )
                raise _ModeHistoryCaptured()

            with (
                mock.patch.object(
                    mode_evolution.cache, "_STAGE_CONTEXT_CACHE_LIMIT", limit
                ),
                mock.patch.object(
                    history_store,
                    "NATIVE_HISTORY_MEMORY_CELLS",
                    1 if limit == 1 else 16_000_000,
                ),
                mock.patch.object(
                    mode_evolution.cache._StageContextCache,
                    "__setitem__",
                    observe_set,
                ),
                mock.patch.object(
                    execution, "build_declared_mode_evolution", capture
                ),
                self.assertRaises(_ModeHistoryCaptured),
            ):
                execution._compute_custom_cmb_spectrum_data(
                    contract, numpy.asarray((20,)), requested_spectra=("TT",)
                )
            histories.append(captured)
        self.assertGreaterEqual(len(evictions[1]), 3)
        for category in (
            "evolution_histories",
            "source_histories",
            "source_arrays",
        ):
            self.assertEqual(
                histories[0][category].keys(), histories[1][category].keys()
            )
            for name in histories[0][category]:
                numpy.testing.assert_array_equal(
                    histories[0][category][name], histories[1][category][name]
                )
        numpy.testing.assert_array_equal(
            histories[0]["evolution_eta"], histories[1]["evolution_eta"]
        )

    def test_vector_jacobian_columns_match_actual_scalar_declared_rhs(self):
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        observed = []

        def compare(rhs, initial, eta, **kwargs):
            self.assertTrue(kwargs["affine_system"])
            vectorized = kwargs["vectorized_rhs"]
            self.assertIsNotNone(vectorized)
            scale = numpy.maximum(abs(initial), 1e-12)
            probes = numpy.column_stack(
                (initial, numpy.diag(scale), -numpy.diag(scale))
            )
            expected = numpy.column_stack(
                [rhs(float(eta[0]), state) for state in probes.T]
            )
            actual = vectorized(float(eta[0]), probes)
            numpy.testing.assert_allclose(
                actual, expected, rtol=2e-13, atol=1e-30
            )
            observed.append(actual)
            raise _ModeHistoryCaptured()

        raw = test_cmb._speedup_contract(
            test_cmb._declared_vector_hierarchy_contract()
        )
        contract = test_cmb._prepare_declared_contract(raw)
        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                mode_evolution,
                "_integrate_scaled_continuous_history",
                side_effect=compare,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb.compute_cmb_spectrum_from_contract(
                contract,
                numpy.asarray((20, 30, 40)),
                spectra=("BB",),
            )
        self.assertTrue(observed)

    def test_build_scaled_stage_context_keeps_tiny_boundary_operands(self):
        """Resolve scalar and vector stage values before float conversion."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        state = ScaledArray(numpy.array([[0.25, 0.5]])) * tiny
        step = SimpleNamespace(
            output_name="result",
            compiled_expression=SimpleNamespace(expression="1e300*x"),
        )
        options = dict(
            base={},
            physical=state,
            bindings=(("x", 0),),
            derivative_steps=(),
            generated=False,
            independent_steps=(),
            dependent_steps=(),
            stage_steps=(step,),
            relation_targets=(),
            suppressed={},
        )
        single = mode_evolution._build_scaled_stage_context(
            scalar=True, **options
        )
        batch = mode_evolution._build_scaled_stage_context(
            scalar=False, **options
        )
        self.assertGreater(float(single["result"].as_float()), 0.0)
        numpy.testing.assert_array_equal(
            batch["result"].as_float(),
            (state[0] * 1.0e300).as_float(),
        )
        self.assertEqual(
            single["result"].as_float(), batch["result"].as_float()[0]
        )

    def test_scaled_end_boundary_residual_preserves_tiny_operand(self):
        """An amplified underflowed operand must still satisfy its boundary."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        operand = ScaledArray(tiny) * 0.25
        context = ScaledContext({"x": operand})
        entry = SimpleNamespace(
            name="terminal",
            compiled_expression=SimpleNamespace(expression="1e300*x"),
        )
        target = operand * 1.0e300
        self.assertEqual(operand.as_float(), 0.0)
        self.assertGreater(target.as_float(), 0.0)
        self.assertEqual(
            mode_evolution._scaled_end_boundary_residual(
                entry, target, context
            ),
            0.0,
        )

    def test_scaled_mode_rhs_matches_declared_scalar_graph(self):
        """Use the real scalar declarations for normalized Jacobian columns."""

        from copernican.lib.likelihoods.cmb.runtime import scaled_arithmetic
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["perturbations"]["accuracy_controls"][
            "continuous_collision_solver"
        ] = True
        contract = test_cmb._prepare_declared_contract(raw)
        observed = []

        def capture(rhs, initial, eta, **kwargs):
            """Compare real graph probes before starting the long solve."""

            scales = numpy.maximum(numpy.abs(initial), 1e-12)
            probes = numpy.column_stack((initial, numpy.diag(scales)))
            expected = (
                numpy.column_stack(
                    [rhs(float(eta[0]), state) for state in probes.T]
                )
                / scales[:, None]
            )
            actual = kwargs["normalized_rhs"](
                float(eta[0]), probes / scales[:, None], scales
            ).as_float()
            single = kwargs["normalized_rhs"](
                float(eta[0]), probes[:, 0] / scales, scales
            ).as_float()
            numpy.testing.assert_allclose(
                actual, expected, rtol=2e-12, atol=1e-12
            )
            numpy.testing.assert_array_equal(single, actual[:, 0])
            structure = kwargs["jacobian_structure"]
            self.assertIsNotNone(structure)

            def scaled_rhs(time, values):
                return kwargs["normalized_rhs"](
                    time, values, scales
                ).as_float()

            grouped = mode_evolution.evaluate_colored_jacobian(
                scaled_rhs, float(eta[0]), structure
            ).toarray()
            baseline = scaled_rhs(float(eta[0]), numpy.eye(len(initial)))
            baseline -= scaled_rhs(float(eta[0]), numpy.zeros(len(initial)))[
                :, None
            ]
            numpy.testing.assert_array_equal(grouped, baseline)
            observed.append(actual)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                mode_evolution,
                "_integrate_scaled_continuous_history",
                side_effect=capture,
            ),
            mock.patch.object(
                scaled_arithmetic, "_NORMALIZED_BDF_VERSION", "scaled-v1"
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                contract,
                numpy.asarray((20,)),
                requested_spectra=("TT",),
                workload="fixed_parameter_diagnostic",
            )
        self.assertTrue(observed)

    def test_normalized_bdf_version_selects_continuous_representation(self):
        """The versioned identity and continuous storage select together."""

        from copernican.lib.likelihoods.cmb.runtime import scaled_arithmetic
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._prepare_declared_contract(
            test_cmb._analytic_signal_contract()
        )
        representations = {}

        def capture(_rhs, _initial, _eta, **kwargs):
            representations[version] = kwargs["retain_normalized"]
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        for version in (None, "scaled-v1"):
            test_cmb.cache.clear_cmb_caches()
            with (
                mock.patch.object(
                    scaled_arithmetic,
                    "_NORMALIZED_BDF_VERSION",
                    version,
                ),
                mock.patch.object(
                    mode_evolution,
                    "_integrate_scaled_continuous_history",
                    side_effect=capture,
                ),
                self.assertRaises(_ModeHistoryCaptured),
            ):
                test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                    contract,
                    (20,),
                    source_probe=(0.001,),
                    requested_spectra=("TT",),
                    performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                )
        self.assertEqual(representations, {None: False, "scaled-v1": True})

    def test_scaled_mode_rhs_matches_state_dependent_collision(self):
        """Keep a nonlinear declared collision block in the continuous RHS."""

        from copernican.lib.likelihoods.cmb.runtime import scaled_arithmetic
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._split_collision_contract()
        operator = raw["perturbations"]["collision_operators"]["thomson_drag"]
        operator["rate_expression"] = (
            "collision_rate*(1.0+0.1*theta_b*theta_b)"
        )
        operator["expression"] = (
            "collision_rate*(1.0+0.1*theta_b*theta_b)"
            "*((theta_b/k)/3.0-theta_gamma1)"
        )
        contract = test_cmb._prepare_declared_contract(raw)
        observed = []

        def capture(rhs, initial, eta, **kwargs):
            """Compare nonlinear probes with the ordinary declared owner."""

            self.assertFalse(kwargs["affine_system"])
            self.assertIsNone(kwargs["jacobian_structure"])
            scales = numpy.maximum(numpy.abs(initial), 1e-12)
            probes = numpy.column_stack((initial, initial * 1.1))
            expected = (
                numpy.column_stack(
                    [rhs(float(eta[0]), state) for state in probes.T]
                )
                / scales[:, None]
            )
            actual = kwargs["normalized_rhs"](
                float(eta[0]), probes / scales[:, None], scales
            ).as_float()
            single = kwargs["normalized_rhs"](
                float(eta[0]), probes[:, 0] / scales, scales
            ).as_float()
            numpy.testing.assert_allclose(
                actual, expected, rtol=2e-12, atol=1e-12
            )
            numpy.testing.assert_array_equal(single, actual[:, 0])
            observed.append(actual)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                mode_evolution,
                "_integrate_scaled_continuous_history",
                side_effect=capture,
            ),
            mock.patch.object(
                scaled_arithmetic, "_NORMALIZED_BDF_VERSION", "scaled-v1"
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                source_probe=(0.01,),
            )
        self.assertTrue(observed)

    def test_normalized_history_reaches_declared_source_expression(self):
        """The real source owner must amplify a retained subnormal state."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._split_collision_contract()
        for index in range(32):
            raw["perturbations"]["derived"][f"unused_{index}"] = {
                "expression": "theta_gamma0*2"
            }
        raw["perturbations"]["sources"]["temperature_monopole"][
            "expression"
        ] = "1e300*theta_gamma0"
        contract = test_cmb._prepare_declared_contract(raw)
        build = test_cmb.cmb_execution.build_declared_mode_evolution
        observed = []
        tiny = numpy.nextafter(0.0, 1.0)

        def capture(inputs):
            """Invoke the declared native-source owner on scaled histories."""

            runtime = build(inputs)
            function = runtime.evolve_declared_mode
            while hasattr(function, "__wrapped__"):
                function = function.__wrapped__
            cells = dict(
                zip(function.__code__.co_freevars, function.__closure__)
            )
            size = len(inputs.active_grids["eta"])
            columns = {}
            scales = []
            for slot in inputs.runtime_spec.state_slots:
                if slot.order != 0:
                    continue
                columns[slot.variable] = numpy.full(
                    size, 0.25 if slot.variable == "theta_gamma0" else 0.0
                )
                scales.append(tiny if slot.variable == "theta_gamma0" else 1.0)
            histories = NormalizedHistories(columns, scales)
            context = cells["_build_array_context"].cell_contents(
                histories, k_value=0.01
            )
            sources = cells["_evaluate_declared_sources"].cell_contents(
                context, k_value=0.01
            )
            bounded_context = cells["_build_array_context"].cell_contents(
                histories, k_value=0.01, retain_source_values=True
            )
            bounded_sources = cells[
                "_evaluate_declared_sources"
            ].cell_contents(bounded_context, k_value=0.01)
            self.assertLess(len(bounded_context), len(context))
            numpy.testing.assert_array_equal(
                (bounded_context["unused_0"] * 1.0e300).as_float(),
                (context["unused_0"] * 1.0e300).as_float(),
            )
            self.assertEqual(set(bounded_sources), set(sources))
            for name in sources:
                numpy.testing.assert_array_equal(
                    bounded_sources[name], sources[name]
                )
            observed.append(sources["temperature_monopole"])
            resolved_sources = cells[
                "_evaluate_source_histories"
            ].cell_contents(
                0.01,
                histories,
                collect_diagnostics=False,
                required_source_names={"temperature_monopole"},
                evaluation_grids=(
                    inputs.active_grids,
                    inputs.active_declared_background_histories,
                    inputs.active_coordinate_rate_histories,
                ),
            )
            numpy.testing.assert_array_equal(
                resolved_sources["temperature_monopole"],
                sources["temperature_monopole"],
            )
            with mock.patch.object(
                history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
            ):
                mapped_histories = (
                    mode_evolution._interpolate_declared_histories(
                        inputs.active_grids["eta"],
                        histories,
                        inputs.active_grids["eta"],
                    )
                )
                self.assertIsInstance(
                    history_store._mapped_history_root(
                        mapped_histories.normalized["theta_gamma0"]
                    ),
                    numpy.memmap,
                )
                mapped_sources = cells[
                    "_evaluate_source_histories"
                ].cell_contents(
                    0.01,
                    mapped_histories,
                    collect_diagnostics=False,
                    required_source_names={"temperature_monopole"},
                    evaluation_grids=(
                        inputs.active_grids,
                        inputs.active_declared_background_histories,
                        inputs.active_coordinate_rate_histories,
                    ),
                )
                numpy.testing.assert_array_equal(
                    mapped_sources["temperature_monopole"],
                    resolved_sources["temperature_monopole"],
                )
                indices = numpy.arange(0, size, 2)
                with mock.patch.object(
                    mode_evolution,
                    "_select_normalized_histories",
                    wraps=mode_evolution._select_normalized_histories,
                ) as select:
                    selected_sources = cells[
                        "_evaluate_source_histories"
                    ].cell_contents(
                        0.01,
                        histories,
                        collect_diagnostics=False,
                        source_grid_indices=indices,
                        required_source_names={"temperature_monopole"},
                    )
                select.assert_called_once()
                numpy.testing.assert_array_equal(
                    selected_sources["temperature_monopole"],
                    resolved_sources["temperature_monopole"][indices],
                )
                raw_histories = {
                    name: numpy.zeros_like(values)
                    for name, values in columns.items()
                }
                raw_histories["theta_gamma0"][:] = 1e-300
                raw_sources = cells[
                    "_evaluate_source_histories"
                ].cell_contents(
                    0.01,
                    raw_histories,
                    collect_diagnostics=False,
                    required_source_names={"temperature_monopole"},
                    evaluation_grids=(
                        inputs.active_grids,
                        inputs.active_declared_background_histories,
                        inputs.active_coordinate_rate_histories,
                    ),
                )
                build_context = cells["_build_array_context"].cell_contents
                eager_raw = build_context(raw_histories, k_value=0.01)
                with mock.patch.object(
                    mode_evolution, "_RAW_SOURCE_GRAPH_CACHE_BYTES", 0
                ):
                    bounded_raw = build_context(
                        raw_histories, k_value=0.01, retain_source_values=True
                    )
                    self.assertEqual(set(bounded_raw), set(eager_raw))
                    for name in eager_raw:
                        numpy.testing.assert_array_equal(
                            bounded_raw[name], eager_raw[name]
                        )
                    bounded_sources = cells[
                        "_evaluate_declared_sources"
                    ].cell_contents(bounded_raw, k_value=0.01)
                    eager_sources = cells[
                        "_evaluate_declared_sources"
                    ].cell_contents(eager_raw, k_value=0.01)
                    self.assertEqual(set(bounded_sources), set(eager_sources))
                    for name in eager_sources:
                        numpy.testing.assert_array_equal(
                            bounded_sources[name], eager_sources[name]
                        )
                with mock.patch.object(
                    mode_evolution,
                    "_copy_declared_source_histories",
                    wraps=mode_evolution._copy_declared_source_histories,
                ) as copy_sources:
                    selected_raw = cells[
                        "_evaluate_source_histories"
                    ].cell_contents(
                        0.01,
                        raw_histories,
                        collect_diagnostics=False,
                        source_grid_indices=indices,
                        required_source_names={"temperature_monopole"},
                    )
                copy_sources.assert_called_once()
                numpy.testing.assert_array_equal(
                    selected_raw["temperature_monopole"],
                    raw_sources["temperature_monopole"][indices],
                )
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                source_probe=(0.01,),
            )
        self.assertGreater(float(observed[0][0]), 0.0)
        self.assertAlmostEqual(
            float(observed[0][0]) / (tiny * 1e300 * 0.25), 1.0
        )

    def test_generated_isw_source_depends_on_neighboring_histories(self):
        """Check both metric history gradients on a nonuniform grid."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        contract = test_cmb._prepare_declared_contract(raw)
        build = test_cmb.cmb_execution.build_declared_mode_evolution
        observed = []

        def capture(inputs):
            runtime = build(inputs)
            function = runtime.evolve_declared_mode
            while hasattr(function, "__wrapped__"):
                function = function.__wrapped__
            cells = dict(
                zip(function.__code__.co_freevars, function.__closure__)
            )
            context_for = cells["_build_array_context"].cell_contents
            source_for = cells["_evaluate_declared_sources"].cell_contents
            eta = numpy.asarray(inputs.active_grids["eta"])
            optical_depth = numpy.asarray(inputs.active_grids["tau"])
            center = int(numpy.argmin(numpy.abs(optical_depth - 1.0)))
            self.assertGreater(center, 0)
            self.assertLess(center, len(eta) - 1)
            self.assertGreater(numpy.exp(-optical_depth[center]), 0.1)
            names = [
                slot.variable
                for slot in inputs.runtime_spec.state_slots
                if slot.order == 0
            ]
            for neighbor in (center - 1, center + 1):
                columns = {name: numpy.zeros_like(eta) for name in names}
                columns["Phi"][neighbor] = 1.0
                for retained in (False, True):
                    histories = (
                        NormalizedHistories(columns, [1.0] * len(names))
                        if retained
                        else columns
                    )
                    context = context_for(histories, k_value=0.01)
                    source = source_for(
                        context,
                        k_value=0.01,
                        required_source_names={"temperature_isw"},
                    )["temperature_isw"]
                    psi = context["Psi"]
                    if retained:
                        psi = psi.as_float()
                    expected = numpy.exp(-optical_depth[center]) * (
                        numpy.gradient(columns["Phi"], eta, edge_order=2)[
                            center
                        ]
                        + numpy.gradient(psi, eta, edge_order=2)[center]
                    )
                    self.assertNotEqual(float(source[center]), 0.0)
                    numpy.testing.assert_allclose(
                        source[center], expected, rtol=1e-12, atol=0.0
                    )
                    observed.append(float(source[center]))
            numpy.testing.assert_allclose(
                observed[::2], observed[1::2], rtol=1e-12, atol=0.0
            )
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                source_probe=(0.01,),
            )
        self.assertEqual(len(observed), 4)

    def test_normalized_generated_mode_reaches_source_diagnostics(self):
        """Exercise the full source and constraint path on a bounded grid."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
            ScaledContext,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["perturbations"]["accuracy_controls"][
            "continuous_collision_solver"
        ] = True
        contract = test_cmb._prepare_declared_contract(raw)
        build = test_cmb.cmb_execution.build_declared_mode_evolution
        integrate = mode_evolution._integrate_scaled_continuous_history
        context_init = ScaledContext.__init__
        resolve = mode_evolution._resolve_scaled_graph_context
        observed = []

        def normalized(*args, **kwargs):
            kwargs["retain_normalized"] = True
            return integrate(*args, **kwargs)

        def cache_all(context, base, *, cache_base=True):
            context_init(context, base, cache_base=True)

        def resolve_all(context, plan, **kwargs):
            kwargs["required_names"] = None
            kwargs["retained_names"] = None
            return resolve(context, plan, **kwargs)

        def capture(inputs):
            runtime = build(inputs)
            function = runtime.evolve_declared_mode
            while hasattr(function, "__wrapped__"):
                function = function.__wrapped__
            cells = dict(
                zip(function.__code__.co_freevars, function.__closure__)
            )
            grids = runtime.mode_grids_for_k(0.001)
            length = len(grids[0]["eta"])

            def subset(table):
                return {
                    key: (
                        numpy.asarray(value)[:12]
                        if numpy.asarray(value).ndim and len(value) == length
                        else value
                    )
                    for key, value in table.items()
                }

            short = tuple(subset(table) for table in grids)
            cells["_mode_grids_for_k"].cell_contents = lambda *a, **k: short
            cells["source_grids"].cell_contents = short[0]
            source = cells["_evaluate_source_histories"].cell_contents
            source_cells = dict(
                zip(source.__code__.co_freevars, source.__closure__)
            )
            source_cells[
                "source_declared_background_histories"
            ].cell_contents = short[1]
            rate_cell = source_cells["source_coordinate_rate_histories"]
            rate_cell.cell_contents = short[2]
            sink = {}
            with mock.patch.object(
                mode_evolution,
                "_integrate_scaled_continuous_history",
                side_effect=normalized,
            ):
                states, sources = runtime.evolve_declared_mode(
                    0.001, history_sink=sink, collect_diagnostics=True
                )
                first_diagnostics = copy.deepcopy(
                    runtime.snapshot()["scalar_constraint_diagnostics"]
                )
                runtime.snapshot()["scalar_constraint_diagnostics"].clear()
                with (
                    mock.patch.object(ScaledContext, "__init__", cache_all),
                    mock.patch.object(
                        mode_evolution,
                        "_resolve_scaled_graph_context",
                        side_effect=resolve_all,
                    ),
                ):
                    cached_states, cached_sources = (
                        runtime.evolve_declared_mode(
                            0.001, collect_diagnostics=True
                        )
                    )
                self.assertEqual(
                    runtime.snapshot()["scalar_constraint_diagnostics"],
                    first_diagnostics,
                )
            self.assertIsInstance(states, NormalizedHistories)
            self.assertIsInstance(cached_states, NormalizedHistories)
            self.assertEqual(set(sources), set(cached_sources))
            for name in sources:
                numpy.testing.assert_array_equal(
                    sources[name], cached_sources[name]
                )
            self.assertIsInstance(
                sink["evolution_histories"], NormalizedHistories
            )
            self.assertIsInstance(
                history_store._mapped_history_root(
                    sink["evolution_histories"].normalized["Phi"]
                ),
                numpy.memmap,
            )
            self.assertIn("Phi", sink["native_context"])
            numpy.testing.assert_array_equal(
                sink["native_context"]["Phi"],
                sink["evolution_histories"]["Phi"].as_float(),
            )
            for name in states:
                numpy.testing.assert_array_equal(
                    sink["native_context"][name], states[name].as_float()
                )
            full_context = cells["_build_array_context"].cell_contents(
                states, k_value=0.001
            )
            for step in (
                *inputs.execution_plan.value_steps,
                *inputs.execution_plan.derivative_steps,
            ):
                if step.output_name in full_context:
                    values = full_context[step.output_name].as_float()
                    if numpy.asarray(values).shape == (12,):
                        numpy.testing.assert_array_equal(
                            sink["native_context"][step.output_name], values
                        )
            self.assertIn("temperature_monopole", sources)
            for values in sources.values():
                self.assertEqual(values.shape, (12,))
                self.assertTrue(numpy.all(numpy.isfinite(values)))
            observed.append(True)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                source_probe=(0.001,),
            )
        self.assertTrue(observed)

    def test_normalized_end_boundary_drives_real_shooting(self):
        """The continuous endpoint must remain usable by the shooter."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._analytic_signal_contract(decay_rate=1.0e-4)
        contract["perturbations"]["initial_conditions"].pop("signal_seed")
        contract["perturbations"]["boundary_conditions"]["signal_end"] = {
            "target": {"variable": "signal_mode", "wrt": "tau", "order": 0},
            "expression": "0.5",
            "anchor": "end",
        }
        integrate = mode_evolution._integrate_scaled_continuous_history
        calls = []

        def normalized(*args, **kwargs):
            kwargs["retain_normalized"] = True
            result = integrate(*args, **kwargs)
            calls.append(result)
            return result

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                mode_evolution,
                "_integrate_scaled_continuous_history",
                side_effect=normalized,
            ),
        ):
            spectra = test_cmb.cmb.compute_cmb_spectrum_from_contract(
                contract, numpy.arange(20, 30, dtype=int), spectra=("TT",)
            )
        self.assertTrue(calls)
        self.assertTrue(numpy.all(numpy.isfinite(spectra)))

    def test_affine_initial_scale_probes_preserve_zero_and_tiny_chains(self):
        from copernican.lib.likelihoods.cmb.runtime.mode_evolution import (
            _integrate_scaled_continuous_history,
        )

        eta = numpy.linspace(0, 2, 81)
        calls = {"scalar": 0, "vector": 0}

        def rhs(eta_value, x):
            calls["scalar" if x.ndim == 1 else "vector"] += 1
            return numpy.array(
                (
                    -x[0],
                    1e-10 * x[0] - 2 * x[1],
                    1e-20 * x[1] - 3 * x[2],
                    numpy.zeros_like(x[3]),
                )
            )

        args = dict(initial_time_scale=0.01, rtol=1e-9, atol=1e-12)
        initial = numpy.array((1.0, 0.0, 0.0, 0.0))
        vector = _integrate_scaled_continuous_history(
            rhs, initial, eta, affine_system=True, vectorized_rhs=rhs, **args
        )
        self.assertGreater(calls["vector"], 0)
        scalar = _integrate_scaled_continuous_history(
            rhs, initial, eta, **args
        )
        exact = numpy.array(
            (
                numpy.exp(-eta),
                1e-10 * (numpy.exp(-eta) - numpy.exp(-2 * eta)),
                1e-30
                * (
                    0.5 * numpy.exp(-eta)
                    - numpy.exp(-2 * eta)
                    + 0.5 * numpy.exp(-3 * eta)
                ),
                numpy.zeros_like(eta),
            )
        )
        numpy.testing.assert_allclose(vector, exact, rtol=2e-7, atol=1e-40)
        numpy.testing.assert_allclose(vector, scalar, rtol=2e-7, atol=1e-40)
        numpy.testing.assert_array_equal(vector[3], numpy.zeros_like(eta))

    def test_integrate_scaled_continuous_history_preserves_subnormal_drive(
        self,
    ):
        """Integrate an amplified state without a raw-coordinate round trip."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        eta = numpy.linspace(0.0, 0.1, 17)
        initial = numpy.array([float(5e-323), 0.0])
        gain = 1.0e300

        def rhs(_eta, state):
            return numpy.array([-100.0 * state[0], gain * state[0] - state[1]])

        def normalized_rhs(_eta, state, scales):
            factor = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * ScaledArray(factor)
            return numpy.asarray(
                [
                    (-100.0 * physical[0] / scales[0]).as_float(),
                    (
                        (gain * physical[0] - physical[1]) / scales[1]
                    ).as_float(),
                ]
            )

        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                mode_evolution, "solve_ivp", side_effect=AssertionError
            ),
        ):
            trajectory = mode_evolution._integrate_scaled_continuous_history(
                rhs,
                initial,
                eta,
                initial_time_scale=0.1,
                rtol=1e-6,
                atol=1e-9,
                affine_system=True,
                vectorized_rhs=rhs,
                normalized_rhs=normalized_rhs,
                retain_normalized=True,
            )
        self.assertIsInstance(trajectory, mode_evolution._NormalizedTrajectory)
        self.assertIsInstance(
            history_store._mapped_history_root(trajectory.values), numpy.memmap
        )
        expected = (
            gain
            * initial[0]
            * (numpy.exp(-eta) - numpy.exp(-100 * eta))
            / 99.0
        )
        actual = (
            ScaledArray(trajectory.values[1]) * trajectory.scales[1]
        ).as_float()
        relative = numpy.max(numpy.abs(actual - expected)) / numpy.max(
            numpy.abs(expected)
        )
        self.assertLess(float(relative), 1e-4)
        self.assertGreater(numpy.count_nonzero(trajectory.values[0]), 0)
        self.assertGreater(
            numpy.count_nonzero(
                (trajectory.values[0] != 0)
                & (
                    (
                        ScaledArray(trajectory.values[0])
                        * trajectory.scales[0]
                    ).as_float()
                    == 0
                )
            ),
            0,
        )

    def test_integrate_scaled_radau_preserves_subnormal_drive(self):
        """Retain an amplified state across Radau's internal stages."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        eta = numpy.linspace(0.0, 0.1, 17)
        initial = numpy.array([float(5e-323), 0.0])
        gain = 1.0e300

        def rhs(_eta, state):
            return numpy.array([-100.0 * state[0], gain * state[0] - state[1]])

        def normalized_rhs(_eta, state, scales):
            factor = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * ScaledArray(factor)
            return numpy.asarray(
                [
                    (-100.0 * physical[0] / scales[0]).as_float(),
                    (
                        (gain * physical[0] - physical[1]) / scales[1]
                    ).as_float(),
                ]
            )

        trajectory = mode_evolution._integrate_scaled_continuous_history(
            rhs,
            initial,
            eta,
            initial_time_scale=0.1,
            rtol=1e-6,
            atol=1e-9,
            affine_system=True,
            vectorized_rhs=rhs,
            method="Radau",
            normalized_rhs=normalized_rhs,
            retain_normalized=True,
        )
        self.assertIsInstance(trajectory, mode_evolution._NormalizedTrajectory)
        expected = (
            gain
            * initial[0]
            * (numpy.exp(-eta) - numpy.exp(-100 * eta))
            / 99.0
        )
        actual = (
            ScaledArray(trajectory.values[1]) * trajectory.scales[1]
        ).as_float()
        relative = numpy.max(numpy.abs(actual - expected)) / numpy.max(
            numpy.abs(expected)
        )
        self.assertLess(float(relative), 1e-4)
        physical_driver = (
            ScaledArray(trajectory.values[0]) * trajectory.scales[0]
        ).as_float()
        self.assertTrue(
            numpy.any((trajectory.values[0] != 0) & (physical_driver == 0))
        )

    def test_scaled_stiff_restart_preserves_event_driven_subnormals(self):
        """Keep an underflowed driver when a new event activates its output."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        event, end, gain = 0.04, 0.1, 1.0e300
        integrate = mode_evolution._integrate_scaled_continuous_history
        for method in ("BDF", "Radau"):
            for power in (1, 2):
                for sign in (-1.0, 1.0):
                    with self.subTest(method=method, power=power, sign=sign):
                        initial = numpy.array([sign * 5e-323, 0.0])

                        def functions(after_event):
                            def rhs(_eta, state):
                                drive = (
                                    (gain * state[0]) ** power
                                    if after_event
                                    else numpy.zeros_like(state[0])
                                )
                                return numpy.asarray([-100 * state[0], drive])

                            def scaled_rhs(_eta, state, scales):
                                factors = (
                                    scales
                                    if state.ndim == 1
                                    else scales[:, None]
                                )
                                physical = ScaledArray(state) * factors
                                drive = (
                                    (gain * physical[0]) ** power
                                    if after_event
                                    else 0 * physical[0]
                                )
                                return numpy.asarray(
                                    [
                                        (
                                            -100 * physical[0] / scales[0]
                                        ).as_float(),
                                        (drive / scales[1]).as_float(),
                                    ]
                                )

                            return rhs, scaled_rhs

                        def solve(after_event, state, grid):
                            rhs, scaled_rhs = functions(after_event)
                            return integrate(
                                rhs,
                                state,
                                numpy.asarray(grid),
                                initial_time_scale=event,
                                rtol=1e-8,
                                atol=1e-11,
                                affine_system=power == 1,
                                vectorized_rhs=rhs if power == 1 else None,
                                method=method,
                                normalized_rhs=scaled_rhs,
                                retain_normalized=True,
                            )

                        first = solve(False, initial, (0.0, event))
                        retained = (
                            ScaledArray(first.values[:, -1]) * first.scales
                        )
                        self.assertNotEqual(retained.mantissa[0], 0.0)
                        self.assertEqual(retained.as_float()[0], 0.0)
                        second = solve(True, retained, (event, end))
                        actual = (
                            ScaledArray(second.values[1, -1])
                            * second.scales[1]
                        ).as_float()
                        expected = (
                            (gain * initial[0]) ** power
                            * (
                                numpy.exp(-100 * power * event)
                                - numpy.exp(-100 * power * end)
                            )
                            / (100 * power)
                        )
                        self.assertNotEqual(expected, 0.0)
                        self.assertAlmostEqual(
                            actual / expected, 1.0, places=5
                        )

    def test_scaled_restart_resolves_indirect_new_event_drive(self):
        """Propagate post-event scales through a newly coupled zero state."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        gain, event, end = 1e300, 0.04, 0.1
        initial = numpy.array([5e-323, 0.0, 0.0])

        def solve(state, after_event, eta, method):
            def rhs(_eta, values):
                drive = gain * values[0] if after_event else 0 * values[0]
                return numpy.asarray([-100 * values[0], drive, values[1]])

            def scaled_rhs(_eta, values, scales):
                factors = scales if values.ndim == 1 else scales[:, None]
                physical = ScaledArray(values) * factors
                drive = gain * physical[0] if after_event else 0 * physical[0]
                return numpy.asarray(
                    [
                        (-100 * physical[0] / scales[0]).as_float(),
                        (drive / scales[1]).as_float(),
                        (physical[1] / scales[2]).as_float(),
                    ]
                )

            return mode_evolution._integrate_scaled_continuous_history(
                rhs,
                state,
                numpy.asarray(eta),
                initial_time_scale=event,
                rtol=1e-8,
                atol=1e-11,
                affine_system=True,
                vectorized_rhs=rhs,
                method=method,
                normalized_rhs=scaled_rhs,
                retain_normalized=True,
            )

        duration = end - event
        expected = (
            gain
            * initial[0]
            * (
                numpy.exp(-100 * event) * (duration / 100 - 1 / 10000)
                + numpy.exp(-100 * end) / 10000
            )
        )
        for method in ("BDF", "Radau"):
            with self.subTest(method=method):
                first = solve(initial, False, (0.0, event), method)
                retained = ScaledArray(first.values[:, -1]) * first.scales
                self.assertEqual(retained.as_float()[0], 0.0)
                second = solve(retained, True, (event, end), method)
                actual = (
                    ScaledArray(second.values[2, -1]) * second.scales[2]
                ).as_float()
                self.assertAlmostEqual(actual / expected, 1.0, places=5)

    def test_scaled_restarts_preserve_a_long_decaying_driver(self):
        """Retain a decaying state through repeated scale changes."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        seed, rate = 5e-323, 50.0
        initial = numpy.array([seed])

        def rhs(_eta, state):
            return -rate * state

        def scaled_rhs(_eta, state, _scales):
            return -rate * state

        expected = ScaledArray(seed) * numpy.exp(-rate)
        for method in ("BDF", "Radau"):
            with self.subTest(method=method):
                state = initial
                for index in range(5):
                    trajectory = (
                        mode_evolution._integrate_scaled_continuous_history(
                            rhs,
                            state,
                            numpy.array([index / 5, (index + 1) / 5]),
                            initial_time_scale=0.2,
                            rtol=1e-8,
                            atol=1e-11,
                            affine_system=True,
                            vectorized_rhs=rhs,
                            method=method,
                            normalized_rhs=scaled_rhs,
                            retain_normalized=True,
                        )
                    )
                    state = (
                        ScaledArray(trajectory.values[:, -1])
                        * trajectory.scales
                    )
                self.assertEqual(state.as_float()[0], 0.0)
                self.assertLess(
                    abs(float((state[0] / expected).as_float()) - 1.0),
                    1e-4,
                )

    def test_retained_restart_rejects_unscaled_or_nonfinite_inputs(self):
        """Do not silently round retained states or accept invalid values."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        def rhs(_eta, state):
            return state * 0.0

        controls = dict(initial_time_scale=1.0, rtol=1e-6, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "require a scaled RHS"):
            mode_evolution._integrate_scaled_continuous_history(
                rhs, ScaledArray([0.5], [-1100]), [0.0, 1.0], **controls
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            mode_evolution._integrate_scaled_continuous_history(
                rhs,
                ScaledArray([float("nan")]),
                [0.0, 1.0],
                normalized_rhs=lambda _t, state, _scales: state,
                retain_normalized=True,
                **controls,
            )

    def test_scaled_restart_accepts_extreme_retained_exponents(self):
        """Restart without narrowing exponents to machine integers."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        initial = ScaledArray([0.75], numpy.array([-(2**150)], dtype=object))

        def rhs(_eta, _state):
            raise AssertionError("Retained evolution must use the scaled RHS")

        def scaled_rhs(_eta, state, _scales):
            return -state

        trajectory = mode_evolution._integrate_scaled_continuous_history(
            rhs,
            initial,
            numpy.array([0.0, 1.0]),
            initial_time_scale=1.0,
            rtol=1e-8,
            atol=1e-11,
            method="Radau",
            normalized_rhs=scaled_rhs,
            retain_normalized=True,
        )
        final = ScaledArray(trajectory.values[:, -1]) * trajectory.scales
        self.assertAlmostEqual(
            float((final / initial).as_float()[0]), numpy.exp(-1), places=7
        )
        self.assertLess(int(final.exponent[0]), -(2**150))

    def test_scaled_restart_propagates_an_underflowed_intermediate(self):
        """Resolve a newly activated chain before either tiny term rounds."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        initial = ScaledArray([0.5, 0.0, 0.0], [-2200, 0, 0])
        gain = 1e300

        def rhs(_eta, _state):
            raise AssertionError("Retained evolution must use the scaled RHS")

        def scaled_rhs(_eta, state, scales):
            factors = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * factors
            terms = (
                0 * physical[0] / scales[0],
                gain * physical[0] / scales[1],
                gain * physical[1] / scales[2],
            )
            return ScaledArray(
                numpy.stack([item.mantissa for item in terms]),
                numpy.stack([item.exponent for item in terms]),
            )

        expected = (initial[0] * gain * gain * 0.5).as_float()
        self.assertGreater(expected, 0.0)
        for method in ("BDF", "Radau"):
            with self.subTest(method=method):
                trajectory = (
                    mode_evolution._integrate_scaled_continuous_history(
                        rhs,
                        initial,
                        numpy.array([0.0, 1.0]),
                        initial_time_scale=1.0,
                        rtol=1e-8,
                        atol=1e-11,
                        affine_system=True,
                        vectorized_rhs=rhs,
                        method=method,
                        normalized_rhs=scaled_rhs,
                        retain_normalized=True,
                    )
                )
                final = (
                    ScaledArray(trajectory.values[:, -1]) * trajectory.scales
                )
                self.assertNotEqual(final.mantissa[1], 0.0)
                self.assertEqual(final.as_float()[1], 0.0)
                self.assertAlmostEqual(
                    final.as_float()[2] / expected, 1.0, places=7
                )

    def test_retained_restart_resumes_a_bdf_checkpoint(self):
        """Restore accepted BDF work after starting below binary64 range."""

        import tempfile
        from pathlib import Path

        from copernican.lib.likelihoods.cmb.durable_history import (
            BDFCheckpoint,
            DurableHistories,
        )
        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        initial = ScaledArray([0.5, 0.0], [-1075, 0])
        eta = numpy.linspace(0.0, 1.0, 65)
        calls = [0]

        def rhs(_eta, _state):
            raise AssertionError("Retained evolution must use the scaled RHS")

        def scaled_rhs(_eta, state, scales):
            calls[0] += 1
            factors = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * factors
            return numpy.asarray(
                [
                    (-physical[0] / scales[0]).as_float(),
                    (1e300 * physical[0] / scales[1]).as_float(),
                ]
            )

        def solve(factory=None):
            return mode_evolution._integrate_scaled_continuous_history(
                rhs,
                initial,
                eta,
                initial_time_scale=1.0,
                rtol=1e-8,
                atol=1e-11,
                affine_system=True,
                vectorized_rhs=rhs,
                normalized_rhs=scaled_rhs,
                retain_normalized=True,
                feature_boundaries=numpy.array([0.153, 0.389, 0.682]),
                checkpoint_factory=factory,
                rhs_calls=lambda: calls[0],
                restore_rhs_calls=lambda value: calls.__setitem__(0, value),
            )

        class Interrupted(BDFCheckpoint):
            def due(self):
                return True

            def record(self, history, evaluated, state):
                if state["order"] >= 3 and evaluated >= 2:
                    super().record(history, evaluated, state)
                    raise RuntimeError("interrupted")

        expected = solve()
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with tempfile.TemporaryDirectory() as root:
            store = DurableHistories(Path(root), identity, "cases/test")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                solve(
                    lambda *_: Interrupted(
                        store, ("mode",), interval_seconds=0
                    )
                )
            checkpoint = BDFCheckpoint(store, ("mode",))
            resumed = solve(lambda *_: checkpoint)
            self.assertGreater(checkpoint.restored_samples, 0)
            numpy.testing.assert_array_equal(resumed.values, expected.values)
            numpy.testing.assert_array_equal(
                resumed.scales.mantissa, expected.scales.mantissa
            )
            numpy.testing.assert_array_equal(
                resumed.scales.exponent, expected.scales.exponent
            )
            output = (
                ScaledArray(resumed.values[1, -1]) * resumed.scales[1]
            ).as_float()
            self.assertGreater(output, 0.0)

    def test_retained_bdf_checkpoint_crosses_coupled_activation(self):
        """Restore both sides of an event without rounding its tiny driver."""

        import tempfile

        from copernican.lib.likelihoods.cmb.durable_history import (
            BDFCheckpoint,
            DurableHistories,
        )
        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        event, end, gain = 0.04, 0.1, 1e300
        initial = numpy.array([5e-323, 0.0, 0.0])
        calls = [0]

        def solve(state, after_event, factory=None):
            def rhs(_eta, _state):
                raise AssertionError("Retained evolution requires scaled RHS")

            def scaled_rhs(_eta, values, scales):
                calls[0] += 1
                factors = scales if values.ndim == 1 else scales[:, None]
                physical = ScaledArray(values) * factors
                drive = gain * physical[0] if after_event else 0 * physical[0]
                terms = (
                    -100 * physical[0] / scales[0],
                    drive / scales[1],
                    physical[1] / scales[2],
                )
                return ScaledArray(
                    numpy.stack([term.mantissa for term in terms]),
                    numpy.stack([term.exponent for term in terms]),
                )

            bounds = (event, end) if after_event else (0.0, event)
            return mode_evolution._integrate_scaled_continuous_history(
                rhs,
                state,
                numpy.linspace(*bounds, 65),
                initial_time_scale=event,
                rtol=1e-8,
                atol=1e-11,
                affine_system=True,
                vectorized_rhs=rhs,
                normalized_rhs=scaled_rhs,
                retain_normalized=True,
                checkpoint_factory=factory,
                rhs_calls=lambda: calls[0],
                restore_rhs_calls=lambda value: calls.__setitem__(0, value),
            )

        class Interrupted(BDFCheckpoint):
            def due(self):
                return True

            def record(self, history, evaluated, state):
                if state["order"] >= 3 and evaluated >= 2:
                    super().record(history, evaluated, state)
                    raise RuntimeError("interrupted")

        before = solve(initial, False)
        event_state = ScaledArray(before.values[:, -1]) * before.scales
        self.assertNotEqual(event_state.mantissa[0], 0.0)
        self.assertEqual(event_state.as_float()[0], 0.0)
        after = solve(event_state, True)
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with tempfile.TemporaryDirectory() as root:
            store = DurableHistories(Path(root), identity, "cases/coupled")
            resumed_event = None
            for label, state, active, expected in (
                ("before", initial, False, before),
                ("after", event_state, True, after),
            ):
                with self.subTest(segment=label):
                    if active:
                        self.assertIsNotNone(resumed_event)
                        state = resumed_event
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        solve(
                            state,
                            active,
                            lambda *_: Interrupted(
                                store, (label,), interval_seconds=0
                            ),
                        )
                    checkpoint = BDFCheckpoint(store, (label,))
                    resumed = solve(state, active, lambda *_: checkpoint)
                    self.assertGreater(checkpoint.restored_samples, 0)
                    numpy.testing.assert_array_equal(
                        resumed.values, expected.values
                    )
                    numpy.testing.assert_array_equal(
                        resumed.scales.mantissa, expected.scales.mantissa
                    )
                    numpy.testing.assert_array_equal(
                        resumed.scales.exponent, expected.scales.exponent
                    )
                    if not active:
                        resumed_event = (
                            ScaledArray(resumed.values[:, -1]) * resumed.scales
                        )
                        numpy.testing.assert_array_equal(
                            resumed_event.mantissa, event_state.mantissa
                        )
                        numpy.testing.assert_array_equal(
                            resumed_event.exponent, event_state.exponent
                        )
        duration = end - event
        expected_output = (
            gain
            * initial[0]
            * (
                numpy.exp(-100 * event) * (duration / 100 - 1 / 10000)
                + numpy.exp(-100 * end) / 10000
            )
        )
        output = (
            ScaledArray(after.values[2, -1]) * after.scales[2]
        ).as_float()
        self.assertAlmostEqual(output / expected_output, 1.0, places=5)

    def test_scaled_radau_handles_nonlinear_subnormal_drive(self):
        """Compare a nonlinear retained-scale solve with its analytic curve."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        eta = numpy.linspace(0.0, 0.1, 17)
        initial = numpy.array([float(5e-323), 0.0])
        gain = 1.0e300

        def rhs(_eta, state):
            return numpy.array(
                [-100.0 * state[0], (gain * state[0]) ** 2 - state[1]]
            )

        def normalized_rhs(_eta, state, scales):
            factor = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * ScaledArray(factor)
            amplified = gain * physical[0]
            return numpy.asarray(
                [
                    (-100.0 * physical[0] / scales[0]).as_float(),
                    (
                        (amplified * amplified - physical[1]) / scales[1]
                    ).as_float(),
                ]
            )

        trajectory = mode_evolution._integrate_scaled_continuous_history(
            rhs,
            initial,
            eta,
            initial_time_scale=0.1,
            rtol=1e-6,
            atol=1e-9,
            affine_system=False,
            method="Radau",
            normalized_rhs=normalized_rhs,
            retain_normalized=True,
        )
        expected = (
            (gain * initial[0]) ** 2
            * (numpy.exp(-eta) - numpy.exp(-200 * eta))
            / 199.0
        )
        actual = (
            ScaledArray(trajectory.values[1]) * trajectory.scales[1]
        ).as_float()
        relative = numpy.max(numpy.abs(actual - expected)) / numpy.max(
            numpy.abs(expected)
        )
        self.assertLess(float(relative), 1e-4)

    def test_scaled_initial_drive_detects_underflowed_intermediate(self):
        """Choose a driven scale before a small product is amplified."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        eta = numpy.linspace(0.0, 0.1, 7)
        initial = numpy.array([1.0e-200, 0.0])

        def rhs(_eta, state):
            return numpy.array(
                [numpy.zeros_like(state[0]), state[0] * state[0] * 1.0e300]
            )

        def normalized_rhs(_eta, state, scales):
            factor = scales if state.ndim == 1 else scales[:, None]
            physical = ScaledArray(state) * ScaledArray(factor)
            first = ScaledArray(numpy.zeros_like(state[0]))
            second = physical[0] * physical[0] * 1.0e300 / scales[1]
            return ScaledArray(
                numpy.stack([first.mantissa, second.mantissa]),
                numpy.stack([first.exponent, second.exponent]),
            )

        trajectory = mode_evolution._integrate_scaled_continuous_history(
            rhs,
            initial,
            eta,
            initial_time_scale=0.1,
            rtol=1e-6,
            atol=1e-9,
            normalized_rhs=normalized_rhs,
            retain_normalized=True,
        )
        self.assertAlmostEqual((trajectory.scales[1] / 1e-101).as_float(), 1.0)
        self.assertAlmostEqual(
            (
                trajectory.values[1, -1] * trajectory.scales[1] / 1e-101
            ).as_float(),
            1.0,
            places=5,
        )

    def test_normalized_scale_propagation_retains_unrepresentable_drives(self):
        """Resolve tiny driven states before their later amplification."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        gain = math.ldexp(1.0, 1023)
        eta = numpy.linspace(0.0, 1.0, 5)

        def rhs(_eta, state):
            return numpy.array(
                [numpy.zeros_like(state[0]), gain * state[0], gain * state[1]]
            )

        for sign, varying in ((1.0, False), (-1.0, False), (1.0, True)):
            with self.subTest(sign=sign, varying=varying):

                def normalized_rhs(time, state, scales):
                    factor = ScaledArray(scales)
                    if state.ndim == 2:
                        factor = factor[:, None]
                    physical = ScaledArray(state) * factor
                    source = (
                        ScaledArray(numpy.ones_like(state[0]))
                        * ScaledArray(tiny)
                        * tiny
                        * (0.5 * sign * (1.0 + time if varying else 1.0))
                    )
                    rows = (source, gain * physical[0], gain * physical[1])
                    rows = tuple(
                        value / factor[index]
                        for index, value in enumerate(rows)
                    )
                    return ScaledArray(
                        numpy.stack([value.mantissa for value in rows]),
                        numpy.stack([value.exponent for value in rows]),
                    )

                trajectory = (
                    mode_evolution._integrate_scaled_continuous_history(
                        rhs,
                        numpy.zeros(3),
                        eta,
                        initial_time_scale=1.0,
                        rtol=1e-6,
                        atol=1e-9,
                        affine_system=True,
                        normalized_rhs=normalized_rhs,
                        retain_normalized=True,
                    )
                )
                expected = (
                    sign
                    * math.ldexp(1.0, -103)
                    * (5.0 / 24.0 if varying else 1.0 / 6.0)
                )
                actual = (
                    ScaledArray(trajectory.values[2, -1])
                    * trajectory.scales[2]
                ).as_float()
                self.assertEqual(trajectory.scales[0].as_float(), 0.0)
                self.assertNotEqual(trajectory.scales[0].mantissa, 0.0)
                self.assertLess(abs(actual - expected) / abs(expected), 1e-4)

    def test_normalized_initial_state_rejects_unrepresentable_coordinate(self):
        """Do not silently erase initial data when normalizing it."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        def normalized_rhs(_eta, _state, scales):
            return ScaledArray([2.0]) / ScaledArray(scales)

        with self.assertRaisesRegex(ValueError, "initial state underflowed"):
            mode_evolution._integrate_scaled_continuous_history(
                lambda _eta, state: numpy.full_like(state, 2.0),
                numpy.array([numpy.nextafter(0.0, 1.0)]),
                numpy.array([0.0, 1.0]),
                initial_time_scale=1.0,
                rtol=1e-6,
                atol=1e-9,
                normalized_rhs=normalized_rhs,
                retain_normalized=True,
            )

    def test_normalized_affine_jacobian_uses_guarded_structure(self):
        """Grouped normalized probes retain the original BDF trajectory."""

        from copernican.lib.likelihoods.cmb.runtime import jacobian_structure
        from copernican.lib.perturbation_contract import (
            _compile_expression_plan,
        )

        count = 16
        slots = tuple(
            SimpleNamespace(
                variable=f"x{index}", order=0, wrt="eta", index=index
            )
            for index in range(count)
        )
        equations = tuple(
            SimpleNamespace(
                state_index=index,
                wrt="eta",
                compiled_rhs=_compile_expression_plan(f"-x{index}"),
                promote_from_index=None,
            )
            for index in range(count)
        )
        structure = jacobian_structure.compile_declared_jacobian_structure(
            state_slots=slots,
            value_steps=(),
            derivative_steps=(),
            equation_steps=equations,
            collision_runtimes=(),
            base_names=(),
            suppressed_names=(),
            affine_system=True,
        )
        self.assertIsNotNone(structure)
        self.assertEqual(structure.group_count, 1)
        rates = numpy.linspace(0.1, 1.6, count)

        def rhs(_eta, state):
            factor = rates if state.ndim == 1 else rates[:, None]
            return -factor * state

        def normalized_rhs(eta, state, _scales):
            return rhs(eta, state)

        args = (rhs, numpy.linspace(0.1, 1.6, count), numpy.linspace(0, 1, 9))
        options = {
            "initial_time_scale": 0.1,
            "rtol": 1e-6,
            "atol": 1e-9,
            "affine_system": True,
            "vectorized_rhs": rhs,
            "normalized_rhs": normalized_rhs,
            "retain_normalized": True,
        }
        baseline = mode_evolution._integrate_scaled_continuous_history(
            *args, **options
        )
        with mock.patch.object(
            mode_evolution,
            "evaluate_colored_jacobian",
            wraps=mode_evolution.evaluate_colored_jacobian,
        ) as grouped:
            actual = mode_evolution._integrate_scaled_continuous_history(
                *args, jacobian_structure=structure, **options
            )
        self.assertGreater(grouped.call_count, 0)
        numpy.testing.assert_array_equal(actual.values, baseline.values)
        numpy.testing.assert_array_equal(
            actual.scales.mantissa, baseline.scales.mantissa
        )
        numpy.testing.assert_array_equal(
            actual.scales.exponent, baseline.scales.exponent
        )
        with mock.patch.object(
            mode_evolution,
            "evaluate_colored_jacobian",
            side_effect=AssertionError("non-affine route used grouped probes"),
        ):
            fallback = mode_evolution._integrate_scaled_continuous_history(
                *args,
                **{**options, "affine_system": False},
                jacobian_structure=structure,
            )
        self.assertTrue(numpy.all(numpy.isfinite(fallback.values)))

    def test_affine_continuous_jacobian_preserves_tiny_forced_stiff_states(
        self,
    ):
        from copernican.lib.likelihoods.cmb.runtime.mode_evolution import (
            _integrate_scaled_continuous_history,
        )

        eta = numpy.linspace(0, 2, 81)

        def rhs(eta_value, state):
            return numpy.array((-state[0], 1e-20 * state[0] - 1000 * state[1]))

        arguments = dict(initial_time_scale=0.01, rtol=1e-9, atol=1e-12)
        affine = _integrate_scaled_continuous_history(
            rhs,
            numpy.array((1.0, 0.0)),
            eta,
            affine_system=True,
            vectorized_rhs=rhs,
            **arguments,
        )
        general = _integrate_scaled_continuous_history(
            rhs, numpy.array((1.0, 0.0)), eta, affine_system=False, **arguments
        )
        expected = numpy.array(
            (
                numpy.exp(-eta),
                1e-20 * (numpy.exp(-eta) - numpy.exp(-1000 * eta)) / 999,
            )
        )
        numpy.testing.assert_allclose(affine, expected, rtol=2e-7, atol=1e-30)
        numpy.testing.assert_allclose(affine, general, rtol=2e-7, atol=1e-30)
        radau = _integrate_scaled_continuous_history(
            rhs,
            numpy.array((1.0, 0.0)),
            eta,
            affine_system=True,
            vectorized_rhs=rhs,
            method="Radau",
            **arguments,
        )
        numpy.testing.assert_allclose(radau, expected, rtol=2e-7, atol=1e-30)
        numpy.testing.assert_allclose(radau, general, rtol=2e-7, atol=1e-30)

    def test_sparse_stiff_jacobian_retains_tiny_states_and_new_nonzeros(self):
        """Changing matrix density must preserve an independent exact path."""

        from scipy.sparse import issparse

        amplitudes = numpy.geomspace(1.0, 1e-25, 16)
        rates = numpy.geomspace(1.0, 1000.0, amplitudes.size)
        eta = numpy.linspace(0, 1, 31)

        def rhs(eta_value, state):
            common = 0.01 * (1 - numpy.exp(-eta_value))
            columns = amplitudes[:, None] if state.ndim == 2 else amplitudes
            normalized = state / columns
            forcing = (rates - 1 - amplitudes.size * common) * numpy.exp(
                -eta_value
            )
            if state.ndim == 2:
                return columns * (
                    -rates[:, None] * normalized
                    + common * normalized.sum(axis=0)
                    + forcing[:, None]
                )
            return columns * (
                -rates * normalized + common * normalized.sum() + forcing
            )

        solve = mode_evolution.solve_ivp
        matrices = []

        def observe(*args, **kwargs):
            solver_jacobian = kwargs["jac"]

            def retain(eta_value, state):
                matrix = solver_jacobian(eta_value, state)
                self.assertTrue(issparse(matrix))
                matrices.append(matrix.copy())
                return matrix

            kwargs["jac"] = retain
            # Force an additional, later evaluation: new nonzeros cannot
            # disappear merely because startup selected sparse storage.
            retain(0.5, args[2])
            return solve(*args, **kwargs)

        for method in ("BDF", "Radau"):
            matrices.clear()
            with self.subTest(method=method):
                # SciPy first chooses its backend from the initial matrix.
                # Observe subsequent matrices only after that first choice.
                def first_then_observe(*args, **kwargs):
                    first = kwargs["jac"](0.0, args[2])
                    self.assertTrue(issparse(first))
                    matrices.append(first.copy())
                    return observe(*args, **kwargs)

                with mock.patch.object(
                    mode_evolution, "solve_ivp", side_effect=first_then_observe
                ):
                    actual = (
                        mode_evolution._integrate_scaled_continuous_history(
                            rhs,
                            amplitudes,
                            eta,
                            initial_time_scale=0.01,
                            rtol=1e-9,
                            atol=1e-12,
                            affine_system=True,
                            vectorized_rhs=rhs,
                            method=method,
                        )
                    )
                self.assertLess(matrices[0].nnz, matrices[1].nnz)
                self.assertEqual(matrices[1].nnz, amplitudes.size**2)
                numpy.testing.assert_allclose(
                    actual,
                    amplitudes[:, None] * numpy.exp(-eta),
                    rtol=2e-7,
                    atol=1e-35,
                )

    def test_one_pending_probe_keeps_its_compatible_native_executor(self):
        """Cache pressure cannot switch a final pending row to another ODE."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract(
                include_massive_neutrino=True
            )
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        build = mode_evolution.build_declared_mode_evolution
        scalar_calls = []
        observed_runtime = []

        def observe(inputs):
            runtime = build(inputs)
            observed_runtime.append(runtime)
            original = runtime.evolve_declared_mode

            def scalar(*args, **kwargs):
                scalar_calls.append(args[0])
                return original(*args, **kwargs)

            return replace(runtime, evolve_declared_mode=scalar)

        execution = test_cmb.cmb_execution
        execution.cache.clear_cmb_caches()
        self.addCleanup(execution.cache.clear_cmb_caches)
        with mock.patch.object(
            execution, "build_declared_mode_evolution", side_effect=observe
        ):
            single = execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=execution.PhaseTimer(),
                source_probe=(0.001,),
                requested_spectra=("TT",),
            )
        self.assertEqual(scalar_calls, [])
        self.assertEqual(single.runtime_envelope["batch_mode_count"], 1)
        self.assertLess(
            single.runtime_envelope["equation_context_required_state_count"],
            single.runtime_envelope["state_slot_count"],
        )
        # The costly production defect occurred in a singleton *reference*
        # partition. Exercise its override and retained native history too.
        runtime = observed_runtime[0]
        sinks = {}
        reference = runtime.evolve_declared_modes_batched(
            numpy.asarray((0.001,)),
            evolution_sample_count_override=32,
            history_sinks=sinks,
        )
        self.assertEqual(set(reference), {0})
        self.assertEqual(set(sinks), {0.001})
        retained_histories = tuple(
            sinks[0.001]["evolution_histories"].values()
        )
        self.assertTrue(retained_histories)
        retained_owner = retained_histories[0].base
        self.assertIsNotNone(retained_owner)
        self.assertTrue(
            all(values.base is retained_owner for values in retained_histories)
        )
        self.assertLess(
            sinks[0.001]["evolution_eta"].size,
            runtime.mode_grids_for_k(0.001)[0]["eta"].size,
        )
        self.assertEqual(scalar_calls, [])
        execution.cache.clear_cmb_caches()
        pair = execution._compute_custom_cmb_spectrum_data_impl(
            contract,
            (2,),
            performance_timer=execution.PhaseTimer(),
            source_probe=(0.001, 0.0011),
            requested_spectra=("TT",),
        )
        for name, values in single.sources[0.001].items():
            scale = numpy.max(abs(pair.sources[0.001][name]))
            self.assertLessEqual(
                numpy.max(abs(values - pair.sources[0.001][name])),
                2e-5 * scale,
            )

    def test_mapped_batched_history_preserves_real_sources(self):
        """Mapped interpolation matches the same real native histories."""

        import tempfile

        from copernican.lib.likelihoods.cmb import durable_history
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        execution = test_cmb.cmb_execution
        execution.cache.clear_cmb_caches()
        self.addCleanup(execution.cache.clear_cmb_caches)

        def probe():
            return execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=execution.PhaseTimer(),
                source_probe=(0.001,),
                requested_spectra=("TT",),
            )

        reference = probe()
        execution.cache.clear_cmb_caches()
        budget = 8 * int(reference.runtime_envelope["state_slot_count"])
        interpolate = mode_evolution._interpolate_declared_histories
        build = execution.build_declared_mode_evolution
        publication_events = []

        def observe_build(inputs):
            runtime = build(inputs)
            original = runtime.evolve_declared_modes_batched

            def observe_evolution(waves, **kwargs):
                publish = kwargs.get("prepublish_mode_callback")
                completed = kwargs.get("completed_mode_callback")

                if publish is not None:

                    def observe_publication(wave, payload):
                        publication_events.append(
                            ("publish", float(wave) in kwargs["history_sinks"])
                        )
                        return publish(wave, payload)

                    kwargs["prepublish_mode_callback"] = observe_publication
                if completed is not None:

                    def observe_completion(wave, payload):
                        sinks = kwargs.get("history_sinks")
                        publication_events.append(
                            ("complete", sinks is not None and wave in sinks)
                        )
                        return completed(wave, payload)

                    kwargs["completed_mode_callback"] = observe_completion
                return original(waves, **kwargs)

            return replace(
                runtime, evolve_declared_modes_batched=observe_evolution
            )

        def compare_native_histories(eta, histories, target, **kwargs):
            """Compare both routes before upstream roundoff can vary."""

            actual = interpolate(eta, histories, target, **kwargs)
            if kwargs:
                previous = interpolate(eta, histories, target)
                for name in histories:
                    numpy.testing.assert_array_equal(
                        actual[name], previous[name]
                    )
            return actual

        with (
            tempfile.TemporaryDirectory() as directory,
            durable_history.retain_durable_histories(
                directory,
                {"physical": "a" * 64, "numerical": "b" * 64},
                "cases/actual-mode",
            ),
            history_store.retain_source_histories(max_bytes=0),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", budget
            ),
            mock.patch.object(
                evolution,
                "_interpolate_native_history_rows",
                wraps=evolution._interpolate_native_history_rows,
            ) as streamed,
            mock.patch.object(
                mode_evolution,
                "_interpolate_declared_histories",
                side_effect=compare_native_histories,
            ),
            mock.patch.object(
                durable_history,
                "_write_mapped_histories",
                wraps=durable_history._write_mapped_histories,
            ) as writer,
            mock.patch.object(
                execution,
                "build_declared_mode_evolution",
                side_effect=observe_build,
            ),
        ):
            mapped = probe()
            self.assertTrue(
                any(
                    call.kwargs.get("mirror") for call in writer.call_args_list
                )
            )
        self.assertIn(("publish", False), publication_events)
        self.assertIn(("complete", True), publication_events)
        self.assertGreater(streamed.call_count, 0)
        self.assertGreater(
            mapped.runtime_envelope["evolution_peak_mapped_history_cells"], 0
        )
        self.assertGreater(
            mapped.runtime_envelope["evolution_peak_mirror_staging_cells"], 0
        )
        self.assertGreater(
            mapped.runtime_envelope["evolution_peak_mirrored_history_cells"], 0
        )
        numpy.testing.assert_array_equal(mapped.eta, reference.eta)
        self.assertEqual(
            set(mapped.sources[0.001]), set(reference.sources[0.001])
        )
        for name in reference.sources[0.001]:
            values = reference.sources[0.001][name]
            scale = numpy.max(abs(values))
            self.assertLessEqual(
                numpy.max(abs(mapped.sources[0.001][name] - values)),
                2e-5 * scale,
            )

    def test_singleton_transfers_real_mapped_history_without_copy(self):
        """Transferred and copied real trajectories remain bit identical."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        execution = test_cmb.cmb_execution
        execution.cache.clear_cmb_caches()
        self.addCleanup(execution.cache.clear_cmb_caches)
        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        inputs = []

        def capture(value):
            inputs.append(value)
            raise _ModeHistoryCaptured()

        with (
            mock.patch.object(
                execution, "build_declared_mode_evolution", side_effect=capture
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=execution.PhaseTimer(),
                source_probe=(0.001,),
                requested_spectra=("TT",),
            )
        wave = 0.001
        owners = []
        transfer = history_store.transfer_native_history_row

        def observe(history):
            row = transfer(history)
            if row is not None:
                owners.append(history)
            return row

        def evolve(transferred):
            runtime = mode_evolution.build_declared_mode_evolution(inputs[0])
            runtime.history_capture_k_values.add(wave)
            sinks = {}
            with (
                history_store.retain_source_histories(max_bytes=0),
                mock.patch.object(
                    history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
                ),
                mock.patch.object(
                    mode_evolution,
                    "transfer_native_history_row",
                    side_effect=observe if transferred else lambda _: None,
                ),
            ):
                result = runtime.evolve_declared_modes_batched(
                    numpy.asarray((wave,)), history_sinks=sinks
                )
                if transferred:
                    key = inputs[0].source_history_cache_prefix + (wave,)
                    cached = execution.cache.get_cmb_evolution_history(key)
                    name = next(iter(sinks[wave]["evolution_histories"]))
                    values = sinks[wave]["evolution_histories"][name]
                    saved = float(values[0])
                    values[0] = saved + 1.0
                    self.assertEqual(cached[1][name][0], saved)
                    self.assertEqual(
                        execution.cache.get_cmb_evolution_history(key)[1][
                            name
                        ][0],
                        saved,
                    )
                    values[0] = saved
            return sinks[wave], result[0]

        copied, copied_sources = evolve(False)
        retained, retained_sources = evolve(True)
        self.assertEqual(len(owners), 1)
        for field in ("evolution_eta", "source_eta"):
            numpy.testing.assert_array_equal(retained[field], copied[field])
        for field in ("evolution_histories", "source_arrays"):
            self.assertEqual(set(retained[field]), set(copied[field]))
            for name, values in copied[field].items():
                numpy.testing.assert_array_equal(retained[field][name], values)
                if field == "evolution_histories":
                    self.assertTrue(
                        numpy.shares_memory(retained[field][name], owners[0])
                    )
        for name, values in copied_sources.items():
            numpy.testing.assert_array_equal(retained_sources[name], values)
        self.assertGreater(
            inputs[0].runtime_envelope["evolution_mapped_history_transfers"], 0
        )

        callback_sinks = {}
        runtime = mode_evolution.build_declared_mode_evolution(inputs[0])

        def mutate_callback(actual_wave, payload):
            name = next(iter(payload["evolution_histories"]))
            original = callback_sinks[actual_wave]["evolution_histories"][name]
            old = float(original[0])
            payload["evolution_histories"][name][0] = old + 1.0
            self.assertEqual(original[0], old)

        with (
            history_store.retain_source_histories(max_bytes=0),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                mode_evolution, "transfer_native_history_row", wraps=transfer
            ) as attempt,
        ):
            runtime.evolve_declared_modes_batched(
                numpy.asarray((wave,)),
                history_sinks=callback_sinks,
                completed_mode_callback=mutate_callback,
            )
            attempt.assert_not_called()

        runtime = mode_evolution.build_declared_mode_evolution(inputs[0])
        runtime.history_capture_k_values.add(wave)
        interrupted = {}
        with (
            history_store.retain_source_histories(max_bytes=0),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(
                execution.cache,
                "set_cmb_evolution_history",
                side_effect=InterruptedError("stage interrupted"),
            ),
            self.assertRaisesRegex(InterruptedError, "stage interrupted"),
        ):
            runtime.evolve_declared_modes_batched(
                numpy.asarray((wave,)), history_sinks=interrupted
            )
        for name, values in copied["evolution_histories"].items():
            numpy.testing.assert_array_equal(
                interrupted[wave]["evolution_histories"][name], values
            )

    def test_singleton_publishes_before_retaining_its_owned_history(self):
        """Publish before copying and preserve completion callbacks."""

        import tempfile

        from copernican.lib.likelihoods.cmb import durable_history
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        execution = test_cmb.cmb_execution
        execution.cache.clear_cmb_caches()
        self.addCleanup(execution.cache.clear_cmb_caches)
        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        inputs = []

        def capture(value):
            inputs.append(value)
            raise _ModeHistoryCaptured()

        with (
            mock.patch.object(
                execution, "build_declared_mode_evolution", side_effect=capture
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=execution.PhaseTimer(),
                source_probe=(0.001,),
                requested_spectra=("TT",),
            )
        self.assertEqual(len(inputs), 1)
        runtime = mode_evolution.build_declared_mode_evolution(inputs[0])
        wave = 0.001
        runtime.history_capture_k_values.add(wave)
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        sinks, events = {}, []

        def publish(actual_wave, payload):
            self.assertNotIn(actual_wave, sinks)
            arrays = (
                payload["evolution_eta"],
                payload["source_eta"],
                *payload["evolution_histories"].values(),
                *payload["source_arrays"].values(),
            )
            self.assertTrue(
                all(not values.flags.writeable for values in arrays)
            )
            self.assertEqual(
                len(history_store._NATIVE_HISTORY_MIRRORS.get()), 1
            )
            execution.cache.set_cmb_evolution_history(
                ("early-publication", actual_wave),
                payload["evolution_eta"],
                payload["evolution_histories"],
            )
            events.append("published")

        def completed(actual_wave, payload):
            self.assertIn(actual_wave, sinks)
            self.assertEqual(history_store._NATIVE_HISTORY_MIRRORS.get(), [])
            for name, values in payload["evolution_histories"].items():
                numpy.testing.assert_array_equal(
                    sinks[actual_wave]["evolution_histories"][name], values
                )
            events.append("completed")

        with (
            tempfile.TemporaryDirectory() as directory,
            durable_history.retain_durable_histories(
                directory, identity, "cases/ownership-test"
            ) as store,
            history_store.retain_source_histories(max_bytes=0),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
        ):
            try:
                result = runtime.evolve_declared_modes_batched(
                    numpy.asarray((wave,)),
                    history_sinks=sinks,
                    prepublish_mode_callback=publish,
                    completed_mode_callback=completed,
                )
            except TypeError as error:
                self.fail(f"Mapped publication is unavailable: {error}")
            self.assertEqual(set(result), {0})
            self.assertEqual(events, ["published", "completed"])
            retained = store.get(
                ("native_evolution_history", ("early-publication", wave))
            )
            self.assertIsNotNone(retained)
            for name, values in sinks[wave]["evolution_histories"].items():
                numpy.testing.assert_array_equal(
                    retained[f"state:{name}"], values
                )
        self.assertIsNone(history_store._NATIVE_HISTORY_RESOURCES.get())

    def test_interrupted_early_publication_preserves_the_owned_sink(self):
        """An interrupted archive still leaves the independently owned row."""

        import tempfile

        from copernican.lib.likelihoods.cmb import durable_history
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        execution = test_cmb.cmb_execution
        execution.cache.clear_cmb_caches()
        self.addCleanup(execution.cache.clear_cmb_caches)
        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        inputs = []

        def capture(value):
            inputs.append(value)
            raise _ModeHistoryCaptured()

        with (
            mock.patch.object(
                execution, "build_declared_mode_evolution", side_effect=capture
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=execution.PhaseTimer(),
                source_probe=(0.001,),
                requested_spectra=("TT",),
            )
        runtime = mode_evolution.build_declared_mode_evolution(inputs[0])
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        sinks, recorded = {}, {}

        def interrupt(wave, payload):
            recorded.update(
                {
                    name: values.copy()
                    for name, values in payload["evolution_histories"].items()
                }
            )
            raise KeyboardInterrupt("interrupted publication")

        with (
            tempfile.TemporaryDirectory() as directory,
            durable_history.retain_durable_histories(
                directory, identity, "cases/ownership-interrupt"
            ),
            history_store.retain_source_histories(max_bytes=0),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
        ):
            try:
                with self.assertRaisesRegex(
                    KeyboardInterrupt, "interrupted publication"
                ):
                    runtime.evolve_declared_modes_batched(
                        numpy.asarray((0.001,)),
                        history_sinks=sinks,
                        prepublish_mode_callback=interrupt,
                    )
            except TypeError as error:
                self.fail(f"Mapped publication is unavailable: {error}")
        self.assertIn(0.001, sinks)
        for name, values in recorded.items():
            numpy.testing.assert_array_equal(
                sinks[0.001]["evolution_histories"][name], values
            )
        self.assertIsNone(history_store._NATIVE_HISTORY_RESOURCES.get())

        runtime.history_capture_k_values.add(0.001)
        for failure in ("stage", "completion"):
            sinks = {}

            def unexpected_publication(_wave, _payload):
                if failure == "stage":
                    self.fail("Publication followed an interrupted stage")

            def interrupt_completion(wave, _payload):
                self.assertIn(wave, sinks)
                raise InterruptedError("interrupted completion")

            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
                durable_history.retain_durable_histories(
                    directory, identity, "cases/ownership-interrupt"
                ),
                history_store.retain_source_histories(max_bytes=0),
                mock.patch.object(
                    history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
                ),
            ):
                if failure == "stage":
                    with (
                        mock.patch.object(
                            execution.cache,
                            "set_cmb_evolution_history",
                            side_effect=InterruptedError("interrupted stage"),
                        ),
                        self.assertRaisesRegex(InterruptedError, "stage"),
                    ):
                        runtime.evolve_declared_modes_batched(
                            numpy.asarray((0.001,)),
                            history_sinks=sinks,
                            prepublish_mode_callback=unexpected_publication,
                        )
                else:
                    with self.assertRaisesRegex(
                        InterruptedError, "completion"
                    ):
                        runtime.evolve_declared_modes_batched(
                            numpy.asarray((0.001,)),
                            history_sinks=sinks,
                            prepublish_mode_callback=unexpected_publication,
                            completed_mode_callback=interrupt_completion,
                        )
            self.assertIn(0.001, sinks)
            for name, values in recorded.items():
                numpy.testing.assert_array_equal(
                    sinks[0.001]["evolution_histories"][name], values
                )
            self.assertIsNone(history_store._NATIVE_HISTORY_RESOURCES.get())

    def test_singleton_rhs_rechecks_context_shape_at_each_stage(self):
        """A changed operand shape selects the grouped equation executor."""

        from copernican.lib.likelihoods.cmb.runtime.equation_kernel import (
            GroupedEquationProgram,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        original_resolve = (
            mode_evolution._resolve_declared_graph_context_ordered
        )
        original_grouped = GroupedEquationProgram.__call__
        original_scalar = mode_evolution.evaluate_scalar_equations
        original_row = mode_evolution._compile_batched_row_equation_program
        original_build = mode_evolution.build_declared_mode_evolution
        grouped_shapes = []
        row_shapes = []
        scalar_calls = []
        in_scalar = [False]
        direct_names = set()
        selected = []
        stage_count = 0

        class ShapedFloat(float):
            """Float subclass whose declared shape must still be checked."""

            shape = (1,)

        def remember_direct_names(inputs):
            direct_names.update(inputs.equation_direct_names)
            return original_build(inputs)

        def alternate_context(*args, **kwargs):
            nonlocal stage_count
            result = original_resolve(*args, **kwargs)
            if "derivative_steps" in kwargs:
                stage_count += 1
                result = dict(result)
                if not selected:
                    selected.append(
                        next(
                            name
                            for name in sorted(direct_names)
                            if name in result and numpy.isscalar(result[name])
                        )
                    )
                name = selected[0]
                if stage_count in (1, 5):
                    result[name] = float(result[name])
                elif stage_count == 2:
                    result[name] = numpy.asarray([result[name]])
                elif stage_count == 3:
                    result[name] = ShapedFloat(result[name])
                elif stage_count == 4:
                    result[name] = numpy.float64(result[name])
            return result

        def record_grouped(program, context, states, derivative, rates):
            if not in_scalar[0]:
                grouped_shapes.append(
                    numpy.asarray(context[selected[0]]).shape
                )
            return original_grouped(
                program, context, states, derivative, rates
            )

        def record_scalar(*args):
            scalar_calls.append(True)
            in_scalar[0] = True
            try:
                return original_scalar(*args)
            finally:
                in_scalar[0] = False

        def compile_row(*args):
            program = original_row(*args)

            def record_row(context, *operands):
                row_shapes.append(numpy.asarray(context[selected[0]]).shape)
                return program(context, *operands)

            return record_row

        def inspect_stages(initial, eta, **kwargs):
            rhs = kwargs["rhs"]
            active = numpy.ones(initial.shape[0], dtype=bool)
            with (
                mock.patch.object(
                    mode_evolution,
                    "_resolve_declared_graph_context_ordered",
                    side_effect=alternate_context,
                ),
                mock.patch.object(
                    GroupedEquationProgram, "__call__", record_grouped
                ),
                mock.patch.object(
                    mode_evolution, "evaluate_scalar_equations", record_scalar
                ),
                mock.patch.object(
                    mode_evolution,
                    "_compile_batched_row_equation_program",
                    side_effect=compile_row,
                ),
            ):
                stages = [
                    rhs(initial, step_index=0, blend=0.0, active=active)
                    for _ in range(5)
                ]
            self.assertEqual(stage_count, 5)
            self.assertEqual(len(scalar_calls), 3)
            self.assertEqual(row_shapes, [(1,)])
            self.assertEqual(grouped_shapes, [()])
            for stage in stages[1:]:
                numpy.testing.assert_array_equal(stages[0], stage)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        test_cmb.cache.clear_cmb_caches()
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=remember_direct_names,
            ),
            mock.patch.object(
                mode_evolution,
                "_integrate_batched_rk4",
                side_effect=inspect_stages,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                source_probe=(0.001,),
                requested_spectra=("TT",),
            )

    def test_collision_midpoint_dispatches_declared_rhs_and_operator(self):
        """Use declared operators and preserve inactive-step fallbacks."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"].update(k_sample_count=4, k_max=0.03)
        contract = test_cmb._prepare_declared_contract(raw)
        original_step = mode_evolution._forced_collision_midpoint_step

        def capture(initial, eta, **kwargs):
            collision_midpoint = kwargs["collision_midpoint"]
            self.assertIsNotNone(collision_midpoint)
            inactive = numpy.array([False])
            index = int(numpy.flatnonzero(~kwargs["active_intervals"][0])[0])
            required = kwargs["required_substeps"]
            required[0, index] = 64
            options = {
                "step_index": index,
                "left": 0.0,
                "right": 1.0 / 128,
                "dt": (eta[index + 1] - eta[index]) / 128,
                "active": inactive,
            }
            active_options = dict(options, active=numpy.array([True]))
            self.assertEqual(
                collision_midpoint(initial, **active_options), (None, 0)
            )
            tiny = initial.copy()
            tiny[0, 0] = numpy.nextafter(0.0, 1.0)
            self.assertEqual(collision_midpoint(tiny, **options), (None, 0))

            def exercise_callbacks(state, **step_options):
                evaluate_rhs = step_options["rhs"]
                evaluate_operator = step_options["operator"]
                self.assertEqual(evaluate_rhs(0.0, state).shape, state.shape)
                self.assertTrue(
                    numpy.all(numpy.isfinite(evaluate_operator(0.0)[0]))
                )
                return original_step(state, **step_options)

            with mock.patch.object(
                mode_evolution,
                "_forced_collision_midpoint_step",
                side_effect=exercise_callbacks,
            ):
                candidate, stages = collision_midpoint(initial, **options)
            self.assertEqual(stages, 3)
            self.assertEqual(candidate.shape, initial.shape)
            self.assertTrue(numpy.all(numpy.isfinite(candidate)))
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        test_cmb.cache.clear_cmb_caches()
        with (
            mock.patch.object(
                mode_evolution, "_integrate_batched_rk4", side_effect=capture
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                source_probe=(0.001,),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )

    def test_batch_record_checks_projected_collision_invariants_once(self):
        """Recorded fast projections validate their collision rule once."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
        )
        original_validate = (
            mode_evolution._validate_declared_conservation_rules
        )

        def capture_record(initial, eta, **kwargs):
            """Exercise the actual callback with fast modes enabled."""

            active = numpy.ones(initial.shape[0], dtype=bool)
            with mock.patch.object(
                mode_evolution,
                "_validate_declared_conservation_rules",
                wraps=original_validate,
            ) as validate:
                result = kwargs["record_step"](
                    initial,
                    step_index=0,
                    blend=0.0,
                    active=active,
                )
            self.assertEqual(result.shape, initial.shape)
            self.assertEqual(validate.call_count, 1)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                mode_evolution,
                "_integrate_batched_rk4",
                side_effect=capture_record,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (2,),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                source_probe=(0.001, 0.002),
                requested_spectra=("TT",),
            )

    def test_stiff_declared_block_uses_full_local_interval_equations(self):
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._split_collision_contract()
        raw["numerical"]["k_sample_count"] = 2
        contract = test_cmb._prepare_declared_contract(raw)
        integrate = mode_evolution._integrate_scaled_continuous_history
        with mock.patch.object(
            mode_evolution,
            "_integrate_scaled_continuous_history",
            wraps=integrate,
        ) as continuous:
            probe = (
                test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                    contract,
                    (2,),
                    performance_timer=test_cmb.cmb_execution.PhaseTimer(),
                    source_probe=(0.001, 0.002),
                    requested_spectra=("TT",),
                )
            )
        callbacks = {
            call.args[0].__name__ for call in continuous.call_args_list
        }
        self.assertIn("interval_rhs", callbacks)
        self.assertTrue(
            all(
                call.kwargs.get("method") == "Radau"
                for call in continuous.call_args_list
                if call.args[0].__name__ == "interval_rhs"
            )
        )
        self.assertTrue(probe.runtime_envelope["continuous_affine_system"])
        self.assertTrue(
            all(
                call.kwargs.get("affine_system")
                for call in continuous.call_args_list
            )
        )
        self.assertTrue(
            all(
                call.kwargs.get("vectorized_rhs") is not None
                for call in continuous.call_args_list
            )
        )
        self.assertGreater(
            probe.runtime_envelope["stiff_collision_intervals"], 0
        )
        for source in probe.sources.values():
            self.assertTrue(
                all(
                    numpy.all(numpy.isfinite(values))
                    for values in source.values()
                )
            )

    def test_prefix_is_additional_and_refinement_cannot_poison_shared_grid(
        self,
    ):
        """Real declared grids retain distinct controls and physical phase."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        build = mode_evolution.build_declared_mode_evolution
        observed = {}

        def capture(inputs):
            """Inspect actual owner meshes before starting any ODE work."""

            controls = replace(
                inputs.adaptive_controls,
                evolution_enabled=True,
                evolution_minimum_nodes=128,
            )
            runtime = build(replace(inputs, adaptive_controls=controls))
            k_value = float(inputs.k_values[-1])
            fine = runtime.mode_grids_for_k(k_value)[0]["eta"].copy()
            coarse = runtime.mode_grids_for_k(
                k_value,
                evolution_sample_count_override=32,
            )[0]["eta"]
            intermediate = runtime.mode_grids_for_k(
                k_value,
                evolution_sample_count_override=80,
            )[0]["eta"]
            unchanged = runtime.mode_grids_for_k(k_value)[0]["eta"]
            observed.update(
                fine=fine,
                coarse=coarse,
                intermediate=intermediate,
                unchanged=unchanged,
                k=k_value,
                tolerance=controls.evolution_relative_tolerance,
            )
            raise _ModeHistoryCaptured()

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        raw["numerical"]["evolution_eta_sample_count"] = 128
        contract = test_cmb._prepare_declared_contract(raw)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                contract,
                (20, 21),
                requested_spectra=("TT",),
                workload="fixed_parameter_diagnostic",
            )
        numpy.testing.assert_array_equal(
            observed["fine"], observed["unchanged"]
        )
        self.assertLess(len(observed["coarse"]), len(observed["intermediate"]))
        self.assertLess(len(observed["intermediate"]), len(observed["fine"]))
        self.assertGreater(len(observed["coarse"]), 32)
        self.assertLessEqual(
            observed["k"] * numpy.max(numpy.diff(observed["fine"])),
            numpy.sqrt(observed["tolerance"]) * (1.0 + 1e-12),
        )

    def test_native_reference_phase_work_follows_wave_cohorts(self):
        """A low wave need not resolve unrelated high-wave oscillations."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        build = mode_evolution.build_declared_mode_evolution
        observed = {}

        def capture(inputs):
            runtime = build(
                replace(
                    inputs,
                    numerics=replace(
                        inputs.numerics, evolution_eta_sample_count=128
                    ),
                    adaptive_controls=replace(
                        inputs.adaptive_controls,
                        evolution_enabled=True,
                        evolution_minimum_nodes=128,
                    ),
                )
            )
            observed["sampling_counts"] = []
            with mock.patch.object(
                mode_evolution,
                "sample_eta_background_grids",
                wraps=mode_evolution.sample_eta_background_grids,
            ) as sample_eta_background_grids:
                for name, wave in (
                    ("low", 0.001),
                    ("same", 0.0011),
                    ("high", 0.03),
                ):
                    observed[name] = runtime.mode_grids_for_k(
                        wave, evolution_sample_count_override=80
                    )[0]["eta"].copy()
                    observed["sampling_counts"].append(
                        sample_eta_background_grids.call_count
                    )
            observed["tolerance"] = (
                inputs.adaptive_controls.evolution_relative_tolerance
            )
            raise _ModeHistoryCaptured()

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
        )
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                contract,
                (20,),
                requested_spectra=("TT",),
                workload="fixed_parameter_diagnostic",
            )
        numpy.testing.assert_array_equal(observed["low"], observed["same"])
        self.assertEqual(*observed["sampling_counts"][:2])
        self.assertLess(len(observed["low"]), len(observed["high"]))
        for name, wave in (("low", 0.001), ("high", 0.03)):
            self.assertLessEqual(
                wave * numpy.max(numpy.diff(observed[name])),
                numpy.sqrt(observed["tolerance"]) * 128 / 80 * (1 + 1e-12),
            )

    def test_wave_features_remain_independent_with_shared_base_grid(self):
        """Two waves in one cohort keep distinct declared feature nodes."""

        from copernican.lib.perturbation_contract import (
            _compile_expression_plan,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract()
        )
        contract = test_cmb._prepare_declared_contract(raw)
        observed = {}

        def capture(inputs):
            slots = list(inputs.execution_plan.equation_slot_plans)
            slots[0] = replace(
                slots[0],
                compiled_rhs=_compile_expression_plan(
                    "exp(-((eta-5000-100000*k)/0.01)**2)"
                ),
            )
            plan = replace(
                inputs.execution_plan, equation_slot_plans=tuple(slots)
            )
            controls = replace(
                inputs.adaptive_controls,
                evolution_enabled=True,
                evolution_minimum_nodes=128,
            )
            runtime = mode_evolution.build_declared_mode_evolution(
                replace(
                    inputs, execution_plan=plan, adaptive_controls=controls
                )
            )
            observed["calls"] = []
            with mock.patch.object(
                mode_evolution,
                "sample_eta_background_grids",
                wraps=mode_evolution.sample_eta_background_grids,
            ) as sample_eta_background_grids:
                for wave in (0.001, 0.0011):
                    observed[wave] = runtime.mode_grids_for_k(
                        wave, evolution_sample_count_override=80
                    )[0]["eta"].copy()
                    observed["calls"].append(
                        sample_eta_background_grids.call_count
                    )
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cmb_execution.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                source_probe=(0.001, 0.0011),
                requested_spectra=("TT",),
                performance_timer=test_cmb.cmb_execution.PhaseTimer(),
            )
        for wave in (0.001, 0.0011):
            self.assertLess(
                numpy.min(abs(observed[wave] - (5000 + 100000 * wave))),
                0.001,
            )
        self.assertFalse(numpy.array_equal(observed[0.001], observed[0.0011]))
        self.assertEqual(observed["calls"][1] - observed["calls"][0], 1)

    def test_promoted_final_native_ladder_keeps_coarse_and_fine_ordered(self):
        """Background seeding cannot invert or freeze the evolution ladder."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        build = mode_evolution.build_declared_mode_evolution
        observed = {}

        def capture(inputs):
            runtime = build(
                replace(
                    inputs,
                    numerics=replace(
                        inputs.numerics, evolution_eta_sample_count=512
                    ),
                    adaptive_controls=replace(
                        inputs.adaptive_controls,
                        evolution_enabled=True,
                        evolution_minimum_nodes=128,
                    ),
                    declared_accuracy_controls={
                        **inputs.declared_accuracy_controls,
                        "accuracy_tier": "final",
                    },
                )
            )
            for name, count in (
                ("coarse", 128),
                ("middle", 320),
                ("fine", None),
            ):
                observed[name] = runtime.mode_grids_for_k(
                    0.03, evolution_sample_count_override=count
                )[0]["eta"].copy()
            observed["tolerance"] = (
                inputs.adaptive_controls.evolution_relative_tolerance
            )
            raise _ModeHistoryCaptured()

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
        )
        with (
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                contract,
                (20,),
                requested_spectra=("TT",),
                workload="fixed_parameter_diagnostic",
            )
        self.assertLess(len(observed["coarse"]), len(observed["middle"]))
        self.assertLess(len(observed["middle"]), len(observed["fine"]))
        self.assertLessEqual(
            0.03 * numpy.max(numpy.diff(observed["fine"])),
            numpy.sqrt(observed["tolerance"]) * 128 / 512 * (1 + 1e-12),
        )

    def test_new_k_anchors_preserve_existing_native_meshes(self):
        """Independent k quadrature refinement reuses exact native work."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        build = mode_evolution.build_declared_mode_evolution
        observed = []

        def capture(inputs):
            for waves in ((0.001, 0.03), (0.001, 0.002, 0.007, 0.03)):
                runtime = build(
                    replace(
                        inputs,
                        k_values=numpy.asarray(waves),
                        adaptive_controls=replace(
                            inputs.adaptive_controls, evolution_enabled=True
                        ),
                    )
                )
                observed.append(
                    runtime.mode_grids_for_k(
                        0.001, evolution_sample_count_override=64
                    )[0]["eta"].copy()
                )
            raise _ModeHistoryCaptured()

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
        )
        with mock.patch.object(
            test_cmb.cmb_execution,
            "build_declared_mode_evolution",
            side_effect=capture,
        ):
            with self.assertRaises(_ModeHistoryCaptured):
                test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                    contract,
                    (20,),
                    requested_spectra=("TT",),
                    workload="fixed_parameter_diagnostic",
                )
        numpy.testing.assert_array_equal(observed[0], observed[1])

    def test_superhorizon_polarization_matches_frozen_camb_after_decoupling(
        self,
    ):
        """Matched opacity isolates late instantaneous-equilibrium bias."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb
        from tests.project.lib import camb_reference

        fixture = camb_reference.load_lcdm_history_reference_fixture()
        eta = numpy.asarray(fixture["eta_mpc"])
        selected = eta >= 100.0
        eta = eta[selected]
        expected = {
            "e_gamma2": -numpy.asarray(fixture["histories"]["E_2"])[
                0, selected
            ]
            / 4.0,
        }
        raw = test_cmb._declared_scalar_hierarchy_contract()
        raw["param_map"].update(
            camb_reference.FIXED_LCDM_REFERENCE_CONTRACT["param_map"]
        )
        raw["numerical"].update(
            k_max=0.04,
            k_sample_count=2,
            eta_sample_count=1024,
            evolution_eta_sample_count=2048,
            source_grid_multiplier=1,
            photon_hierarchy_l_max=12,
            photon_polarization_hierarchy_l_max=12,
            neutrino_hierarchy_l_max=12,
            evolution_phase_step=0.1,
            initial_redshift=1e5,
            tight_coupling_ratio=2000.0,
        )
        raw["perturbations"]["numerics"] = dict(raw["numerical"])
        contract = test_cmb._prepare_declared_contract(raw)
        build = test_cmb.cmb_execution.build_declared_mode_evolution
        build_background = test_cmb.cmb_execution._build_custom_cmb_background
        reference = camb_reference.camb.get_background(
            camb_reference._make_camb_params(fixture["contract"])
        )

        def matched_opacity(*args, **kwargs):
            # Isolate the collision operator using independent thermal input.
            # Native recombination and reionization have separate comparisons.
            background = build_background(*args, **kwargs)
            opacity = reference.get_background_redshift_evolution(
                background.z_grid, vars=("opacity",)
            )["opacity"]
            return replace(
                background,
                tau_dot_grid=-opacity,
                tau_dot_of_eta=PchipInterpolator(
                    background.eta_grid,
                    -opacity,
                ),
            )

        coupling = mode_evolution._tight_coupling_is_active
        k = float(fixture["k_mpc_inv"][0])
        errors = {}
        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        for path in ("scalar", "batch", "streaming_only"):
            test_cmb.cache.clear_cmb_caches()
            captured = {}

            def capture(inputs):
                if path == "batch":
                    inputs = replace(
                        inputs,
                        k_values=numpy.asarray((k, 1.01 * k)),
                        stage_diagnostic_k_values=(k,),
                        stage_diagnostic_fields=tuple(expected),
                        stage_diagnostic_histories_by_k=captured,
                    )
                    runtime = build(inputs)
                    runtime.evolve_declared_modes_batched(inputs.k_values)
                    history = captured[f"{k:.12g}"]
                else:
                    runtime = build(inputs)
                    history = {}
                    runtime.evolve_declared_mode(
                        k, history_sink=history, collect_diagnostics=False
                    )
                captured["curves"] = {
                    name: numpy.interp(
                        eta,
                        history["evolution_eta"],
                        history["evolution_histories"][name],
                    )
                    for name in expected
                }
                raise _ModeHistoryCaptured()

            def select_coupling(**kwargs):
                if path == "streaming_only":
                    kwargs["expansion_rate"] = 0.0
                return coupling(**kwargs)

            with (
                self.subTest(path=path),
                mock.patch.object(
                    test_cmb.cmb_execution,
                    "build_declared_mode_evolution",
                    side_effect=capture,
                ),
                mock.patch.object(
                    test_cmb.cmb_execution,
                    "_build_custom_cmb_background",
                    side_effect=matched_opacity,
                ),
                mock.patch.object(
                    mode_evolution,
                    "_tight_coupling_is_active",
                    side_effect=select_coupling,
                ),
                self.assertRaises(_ModeHistoryCaptured),
            ):
                test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                    contract, numpy.asarray((20,)), requested_spectra=("TT",)
                )
            errors[path] = {
                name: float(
                    numpy.max(abs(captured["curves"][name] - values))
                    / numpy.max(abs(values))
                )
                for name, values in expected.items()
            }
        for path in ("scalar", "batch"):
            for name in expected:
                self.assertLess(errors[path][name], 0.02, errors)
        self.assertGreater(errors["streaming_only"]["e_gamma2"], 0.1, errors)

    def test_batched_damping_updates_selected_accepted_moments(self):
        """Selected moments follow exact damping; other states retain data."""

        initial = numpy.arange(1.0, 13.0).reshape(3, 4)
        accepted = initial.copy()
        rows = numpy.asarray((0, 2))
        slots = numpy.asarray((1, 3))
        rates = (0.5, 1.5)
        duration = 0.4
        expected = initial.copy()
        for row, rate in zip(rows, rates):
            for slot in slots:
                expected[row, slot] = initial[row, slot] * math.exp(
                    -rate * duration
                )
        mode_evolution._apply_batched_collision_damping(
            accepted,
            rows,
            slots,
            numpy.exp(-numpy.asarray(rates) * duration),
        )
        numpy.testing.assert_allclose(accepted, expected, rtol=1e-15)

    def test_continuous_history_is_invariant_under_state_unit_changes(self):
        """Tiny coupled states must retain their order-one physical effect."""

        eta = numpy.linspace(0.0, 2.0, 21)
        expected = 2.0 * numpy.exp(-eta) - numpy.exp(-2.0 * eta)
        for unit in (1e-28, 1e-14, 1.0, 1e14):
            with self.subTest(unit=unit):

                def rhs(time, state):
                    return numpy.asarray(
                        (-state[0] + state[1] / unit, -2.0 * state[1])
                    )

                history = mode_evolution._integrate_scaled_continuous_history(
                    rhs,
                    numpy.asarray((1.0, unit)),
                    eta,
                    initial_time_scale=1.0,
                    rtol=1e-7,
                    atol=1e-9,
                )
                numpy.testing.assert_allclose(
                    history[0], expected, rtol=2e-6, atol=1e-8
                )
                numpy.testing.assert_allclose(
                    history[1] / unit,
                    numpy.exp(-2.0 * eta),
                    rtol=2e-6,
                    atol=1e-8,
                )

    def test_continuous_bdf_initializes_unused_difference_rows(self):
        """An uncheckpointed BDF solve cannot read uninitialized rows."""

        from scipy.integrate import BDF

        eta = numpy.linspace(0.0, 1.0, 11)

        def rhs(epoch, state):
            return -state

        def integrate():
            return mode_evolution._integrate_scaled_continuous_history(
                rhs,
                numpy.array([1.0]),
                eta,
                initial_time_scale=1.0,
                rtol=1e-6,
                atol=1e-9,
            )

        expected = integrate()
        constructor = BDF.__init__

        def poison_unused_rows(solver, *args, **kwargs):
            constructor(solver, *args, **kwargs)
            solver.D[2:].view(numpy.uint64)[:] = 0x7FF0000000000001

        with (
            mock.patch.object(BDF, "__init__", new=poison_unused_rows),
            numpy.errstate(invalid="raise"),
        ):
            actual = integrate()
        numpy.testing.assert_array_equal(actual, expected)

    def test_continuous_callbacks_match_independent_normalized_generator(self):
        """BDF receives the physical derivative and Jacobian in new units."""

        unit = 1e-24
        solve = mode_evolution.solve_ivp

        def rhs(time, state):
            return numpy.asarray((-state[0] + state[1] / unit, -2 * state[1]))

        def observe(scaled_rhs, *args, **kwargs):
            scaled_jacobian = kwargs["jac"]
            point = numpy.asarray((0.5, 0.25))
            self.assertTrue(
                numpy.allclose(scaled_rhs(0.0, point), (0.0, -0.5))
            )
            self.assertTrue(
                numpy.allclose(
                    scaled_jacobian(0.0, point),
                    ((-1.0, 2.0), (0.0, -2.0)),
                    rtol=1e-8,
                    atol=1e-10,
                )
            )
            return solve(scaled_rhs, *args, **kwargs)

        with mock.patch.object(
            mode_evolution, "solve_ivp", side_effect=observe
        ):
            history = mode_evolution._integrate_scaled_continuous_history(
                rhs,
                numpy.asarray((1.0, unit)),
                numpy.asarray((0.0, 1.0)),
                initial_time_scale=1.0,
                rtol=1e-7,
                atol=1e-9,
            )
        self.assertAlmostEqual(
            history[0, -1],
            2 * math.exp(-1.0) - math.exp(-2.0),
            places=6,
        )

    def test_continuous_history_scales_initially_zero_driven_states(self):
        """The initial drive supplies the scale of an unseeded oscillator."""

        unit = 1e-24
        eta = numpy.linspace(0.0, 2.0, 21)

        def rhs(time, state):
            return numpy.asarray((state[1] / unit, -unit * state[0], 0.0))

        errors = []
        for tolerance in (1e-4, 1e-7):
            history = mode_evolution._integrate_scaled_continuous_history(
                rhs,
                numpy.asarray((1.0, 0.0, 0.0)),
                eta,
                initial_time_scale=1.0,
                rtol=tolerance,
                atol=tolerance / 100.0,
            )
            errors.append(float(numpy.max(abs(history[0] - numpy.cos(eta)))))
            numpy.testing.assert_array_equal(history[2], 0.0)
        self.assertLess(errors[1], errors[0] / 10.0)
        numpy.testing.assert_allclose(
            history[1] / unit, -numpy.sin(eta), rtol=2e-6, atol=1e-7
        )

    def test_continuous_history_resolves_indirectly_driven_tiny_states(self):
        """A zero higher moment must inherit the scale of its driving chain."""

        eta = numpy.linspace(0.0, 2.0, 21)
        for unit in (1e-28, 1.0, 1e14):
            with self.subTest(unit=unit):

                def rhs(time, state):
                    return numpy.asarray(
                        (
                            0.0,
                            unit * state[0],
                            unit * state[1],
                            state[2] / (unit * unit),
                        )
                    )

                history = mode_evolution._integrate_scaled_continuous_history(
                    rhs,
                    numpy.asarray((1.0, 0.0, 0.0, 0.0)),
                    eta,
                    initial_time_scale=1.0,
                    rtol=1e-7,
                    atol=1e-9,
                )
                numpy.testing.assert_allclose(
                    history[3],
                    eta**3 / 6.0,
                    rtol=2e-5,
                    atol=1e-8,
                )

    def test_scalar_early_metric_agrees_between_refined_rk_and_bdf(self):
        """Real hierarchy prefixes retain their regular mode in both solvers.

        Only evolution through the first visible source time is needed to
        expose the small-shear error. Run the actual compiled equations and
        collision operators, then stop before late evolution and projection.
        """

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        build = test_cmb.cmb_execution.build_declared_mode_evolution
        integrate_rk = mode_evolution._integrate_batched_rk4
        integrate_bdf = mode_evolution._integrate_scaled_continuous_history
        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        measurements = {}
        for label, continuous, phase, tolerance in (
            ("rk", False, 0.1, 1e-5),
            ("rk_refined", False, 0.025, 1e-5),
            ("bdf", True, 0.1, 1e-5),
            ("bdf_refined", True, 0.1, 2.5e-6),
        ):
            test_cmb.cache.clear_cmb_caches()
            raw = test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
            raw["numerical"].update(
                k_sample_count=2,
                evolution_phase_step=phase,
                ode_rtol=tolerance,
            )
            raw["perturbations"]["numerics"] = dict(raw["numerical"])
            raw["perturbations"]["accuracy_controls"][
                "continuous_collision_solver"
            ] = continuous
            contract = test_cmb._prepare_declared_contract(raw)
            prefix = {}

            def capture_inputs(inputs):
                prefix["end"] = float(inputs.source_grids["eta"][0])
                prefix["phi_index"] = inputs.runtime_spec.state_index_by_key[
                    ("Phi", "tau", 0)
                ]
                return build(inputs)

            def capture_rk(initial, eta, **kwargs):
                count = int(numpy.searchsorted(eta, prefix["end"])) + 1
                for name in ("required_substeps", "active_intervals"):
                    kwargs[name] = kwargs[name][:, : count - 1]
                history, _, _ = integrate_rk(initial, eta[:count], **kwargs)
                phi = numpy.interp(
                    prefix["end"],
                    eta[:count],
                    history[0, :, prefix["phi_index"]],
                )
                raise _EarlyHistoryCaptured(phi)

            def capture_bdf(rhs, initial, eta, **kwargs):
                early_eta = numpy.append(
                    eta[eta < prefix["end"]], prefix["end"]
                )
                history = integrate_bdf(rhs, initial, early_eta, **kwargs)
                raise _EarlyHistoryCaptured(history[prefix["phi_index"], -1])

            with (
                self.subTest(solver=label),
                mock.patch.object(
                    test_cmb.cmb_execution,
                    "build_declared_mode_evolution",
                    side_effect=capture_inputs,
                ),
                mock.patch.object(
                    mode_evolution,
                    "_integrate_batched_rk4",
                    side_effect=capture_rk,
                ) as rk_call,
                mock.patch.object(
                    mode_evolution,
                    "_integrate_scaled_continuous_history",
                    side_effect=capture_bdf,
                ) as bdf_call,
                self.assertRaises(_EarlyHistoryCaptured) as captured,
            ):
                test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                    contract,
                    numpy.asarray((20, 21)),
                    requested_spectra=("TT",),
                    workload="fixed_parameter_diagnostic",
                )
            measurements[label] = captured.exception.phi
            self.assertEqual(rk_call.call_count, int(not continuous))
            self.assertEqual(bdf_call.call_count, int(continuous))
            self.assertGreater(measurements[label], 0.3)
            self.assertLess(measurements[label], 0.8)
        self.assertLess(
            abs(measurements["bdf"] - measurements["bdf_refined"]),
            1e-4,
            measurements,
        )
        self.assertLess(
            abs(measurements["rk_refined"] - measurements["bdf_refined"]),
            abs(measurements["rk"] - measurements["bdf_refined"]),
            measurements,
        )
        self.assertLess(
            abs(measurements["rk_refined"] - measurements["bdf_refined"]),
            1e-3,
            measurements,
        )

    def test_singleton_batch_rhs_matches_scalar_equation_program(self):
        """Scalar-valued singleton RHS keeps exact declared derivatives."""

        from copernican.lib.likelihoods.cmb.runtime import execution
        from copernican.lib.likelihoods.cmb.runtime.performance import (
            PhaseTimer,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
        )
        captured = {}
        original_build = execution.build_declared_mode_evolution
        original_evaluate = mode_evolution.evaluate_scalar_equations

        def build(inputs):
            captured["inputs"] = inputs
            return original_build(inputs)

        def evaluate(grouped, reference, context, states, derivative, rates):
            original_evaluate(
                grouped, reference, context, states, derivative, rates
            )
            if captured.get("capture_rhs"):
                captured["context"] = dict(context)
                captured["states"] = states.copy()
                captured["derivative"] = derivative.copy()
                captured["rates"] = dict(rates)

        def capture_integrator(initial, eta, **kwargs):
            captured["capture_rhs"] = True
            try:
                captured["batch_derivative"] = kwargs["rhs"](
                    initial,
                    step_index=0,
                    blend=0.0,
                    active=numpy.asarray(
                        kwargs["active_intervals"], dtype=bool
                    )[:, 0],
                ).copy()
            finally:
                captured["capture_rhs"] = False
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                execution,
                "build_declared_mode_evolution",
                side_effect=build,
            ),
            mock.patch.object(
                mode_evolution,
                "evaluate_scalar_equations",
                side_effect=evaluate,
            ),
            mock.patch.object(
                mode_evolution,
                "_integrate_batched_rk4",
                side_effect=capture_integrator,
            ),
            self.assertRaises(_ModeHistoryCaptured),
        ):
            execution._compute_custom_cmb_spectrum_data_impl(
                contract,
                (20,),
                requested_spectra=("TT",),
                performance_timer=PhaseTimer(),
                source_probe=(0.02,),
            )

        inputs = captured["inputs"]
        context = captured["context"]
        states = captured["states"]
        rates = captured["rates"]
        self.assertEqual(states.ndim, 1)
        vector_names = tuple(
            name
            for name in sorted(inputs.equation_direct_names)
            if (
                getattr(context[name], "shape", ()) == (1,)
                or (
                    isinstance(context[name], (tuple, list))
                    and numpy.asarray(context[name]).shape == (1,)
                )
            )
        )
        self.assertFalse(vector_names)
        row_program = mode_evolution._compile_batched_row_equation_program(
            inputs.equation_program_specs,
            vector_names,
        )
        row_states = states[:, numpy.newaxis]
        row_derivative = numpy.zeros_like(row_states)
        row_program(context, row_states, row_derivative, rates)
        numpy.testing.assert_array_equal(
            captured["derivative"], row_derivative[:, 0]
        )
        numpy.testing.assert_array_equal(
            captured["batch_derivative"][0], captured["derivative"]
        )

    def test_generated_stage_hubble_rate_matches_declared_expansion(self):
        """RK stages must obey Hconf=aH/c after evaluating declared H(a)."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        metrics = {"maximum_relative_error": 0.0, "stage_count": 0}
        resolve = mode_evolution._resolve_declared_graph_context_ordered
        build = mode_evolution.build_declared_mode_evolution
        selected_modes = []

        def capture_runtime(inputs):
            """Retain one real accepted batch row without another solve."""

            runtime = build(inputs)
            selected_modes.append(float(inputs.k_values[0]))
            runtime.history_capture_k_values.add(selected_modes[-1])
            return runtime

        def observe(context, *args, **kwargs):
            if {"a", "H", "Hconf"}.issubset(context):
                expected = (
                    numpy.asarray(context["a"])
                    * numpy.asarray(context["H"])
                    / 299792.458
                )
                relative = numpy.abs(
                    numpy.asarray(context["Hconf"]) - expected
                ) / numpy.maximum(numpy.abs(expected), 1e-30)
                metrics["maximum_relative_error"] = max(
                    metrics["maximum_relative_error"],
                    float(numpy.max(relative)),
                )
                metrics["stage_count"] += 1
            return resolve(context, *args, **kwargs)

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(
                test_cmb._declared_scalar_hierarchy_contract()
            )
        )
        with (
            mock.patch.object(
                mode_evolution,
                "_resolve_declared_graph_context_ordered",
                side_effect=observe,
            ),
            mock.patch.object(
                test_cmb.cmb_execution,
                "build_declared_mode_evolution",
                side_effect=capture_runtime,
            ),
            mock.patch.object(
                mode_evolution.cache,
                "set_cmb_evolution_history",
                wraps=mode_evolution.cache.set_cmb_evolution_history,
            ) as retain,
        ):
            result = test_cmb.cmb_execution._compute_custom_cmb_spectrum_data(
                contract,
                numpy.asarray((20, 21)),
                requested_spectra=("TT",),
                workload="fixed_parameter_diagnostic",
            )
        self.assertGreater(metrics["stage_count"], 10)
        self.assertLess(metrics["maximum_relative_error"], 1e-12)
        self.assertTrue(retain.called)
        identity, epoch, histories = retain.call_args.args
        self.assertEqual(identity[-1], selected_modes[-1])
        self.assertIn("Phi", histories)
        self.assertEqual(histories["Phi"].shape, epoch.shape)
        envelope = result.runtime_envelope
        self.assertGreater(envelope["evolution_peak_state_cells"], 0)
        self.assertLessEqual(
            envelope["evolution_peak_state_cells"],
            envelope["evolution_history_cell_bound"],
        )
        self.assertEqual(
            envelope["evolution_history_cell_bound"],
            envelope["evolution_chunk_size"]
            * envelope["evolution_eta_sample_count"]
            * envelope["state_slot_count"],
        )

    def test_batch_capability_requires_a_shared_declared_schedule(self):
        """Batching remains available only for compatible scalar modes."""

        common = {
            "generated_scalar_hierarchy": True,
            "shared_mode_grids_enabled": True,
            "mode_count": 2,
            "has_momentum_runtimes": False,
            "has_end_boundaries": False,
            "adaptive_evolution_enabled": False,
            "adaptive_source_enabled": False,
            "adaptive_transfer_enabled": False,
            "adaptive_projection_enabled": False,
            "adaptive_k_enabled": False,
            "continuous_collision_solver": False,
            "has_declared_collision_operators": False,
            "state_slots": (SimpleNamespace(wrt="eta"),),
            "collision_runtimes": (
                SimpleNamespace(activation_strategy="always"),
            ),
        }
        self.assertTrue(mode_evolution._can_batch_declared_evolution(**common))
        self.assertTrue(
            mode_evolution._can_batch_declared_evolution(
                **{**common, "mode_count": 1}
            )
        )
        self.assertFalse(
            mode_evolution._can_batch_declared_evolution(
                **{**common, "mode_count": 0}
            )
        )
        self.assertFalse(
            mode_evolution._can_batch_declared_evolution(
                **{**common, "shared_mode_grids_enabled": False}
            )
        )

    def test_evolution_runtime_exposes_explicit_input_and_output_types(self):
        """The hierarchy owner publishes typed composition boundaries."""

        self.assertTrue(callable(mode_evolution.build_declared_mode_evolution))
        input_type = mode_evolution.DeclaredModeEvolutionInputs
        self.assertIn(
            "execution_plan",
            {field.name for field in fields(input_type)},
        )
        runtime_names = {
            field.name
            for field in fields(mode_evolution.DeclaredModeEvolutionRuntime)
        }
        self.assertIn("evolve_declared_mode", runtime_names)
        self.assertIn("snapshot", runtime_names)

    def test_evolution_owner_has_no_diagnostics_or_evidence_import(self):
        """Physics execution cannot depend on its diagnostic consumers."""

        source = Path(mode_evolution.__file__).read_text(encoding="utf-8")
        self.assertNotIn(".diagnostics import", source)
        self.assertNotIn(".evidence import", source)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
