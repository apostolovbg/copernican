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

    def test_scaled_coordinate_and_initial_drive_helpers(self):
        """Keep a nonzero drive and expose its declared coordinate values."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        self.assertEqual(
            mode_evolution._positive_initial_scale(ScaledArray(tiny) * 0.25),
            tiny,
        )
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
                runtime.evolve_declared_mode(
                    0.001, history_sink=captured, collect_diagnostics=False
                )
                raise _ModeHistoryCaptured()

            with (
                mock.patch.object(
                    mode_evolution.cache, "_STAGE_CONTEXT_CACHE_LIMIT", limit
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
        for category in ("evolution_histories", "source_arrays"):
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
            observed.append(actual)
            raise _ModeHistoryCaptured()

        self.addCleanup(test_cmb.cache.clear_cmb_caches)
        with (
            mock.patch.object(
                mode_evolution,
                "_integrate_scaled_continuous_history",
                side_effect=capture,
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
        with mock.patch.object(
            mode_evolution,
            "_integrate_scaled_continuous_history",
            side_effect=normalized,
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
        expected = (
            gain
            * initial[0]
            * (numpy.exp(-eta) - numpy.exp(-100 * eta))
            / 99.0
        )
        actual = trajectory.values[1] * trajectory.scales[1]
        relative = numpy.max(numpy.abs(actual - expected)) / numpy.max(
            numpy.abs(expected)
        )
        self.assertLess(float(relative), 1e-4)
        self.assertGreater(numpy.count_nonzero(trajectory.values[0]), 0)
        self.assertGreater(
            numpy.count_nonzero(
                (trajectory.values[0] != 0)
                & (trajectory.values[0] * trajectory.scales[0] == 0)
            ),
            0,
        )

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
        self.assertAlmostEqual(trajectory.scales[1] / 1e-101, 1.0)
        self.assertAlmostEqual(
            trajectory.values[1, -1] * trajectory.scales[1] / 1e-101,
            1.0,
            places=5,
        )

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
            for name, wave in (
                ("low", 0.001),
                ("same", 0.0011),
                ("high", 0.03),
            ):
                observed[name] = runtime.mode_grids_for_k(
                    wave, evolution_sample_count_override=80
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
        numpy.testing.assert_array_equal(observed["low"], observed["same"])
        self.assertLess(len(observed["low"]), len(observed["high"]))
        for name, wave in (("low", 0.001), ("high", 0.03)):
            self.assertLessEqual(
                wave * numpy.max(numpy.diff(observed[name])),
                numpy.sqrt(observed["tolerance"]) * 128 / 80 * (1 + 1e-12),
            )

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
