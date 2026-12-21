"""Focused tests for the declared CMB background module."""

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy

from copernican.lib.likelihoods.cmb.runtime import (
    background,
    cache,
    spectrum_projection,
)


class BackgroundModuleTestCase(unittest.TestCase):
    """Exercise declared background helpers directly."""

    def test_momentum_stage_cache_requires_matching_physical_inputs(self):
        """Reuse identical scalar q moments and reject different owners."""

        from copernican.lib.likelihoods.cmb.runtime import evolution
        from tests.copernican.lib.test_model_adapter import (
            DeclaredLCDMModelTestCase,
        )
        from tests.project.lib.scientific_acceptance import (
            completion_point_contract,
        )

        self.addCleanup(cache.clear_cmb_caches)
        plugin = DeclaredLCDMModelTestCase._build_plugin(
            "model_ref_planck2018.yml"
        )
        contract = completion_point_contract(plugin, "initial")
        physical = background._resolve_custom_cmb_physical_parameters(contract)
        parameters = background._momentum_model_parameters(contract)
        q_cache = {}
        args = {"a_values": 0.001, "z_values": 999.0}
        shared = {
            "momentum_grid_cache": q_cache,
            "momentum_grid_cache_parameters": parameters,
            "momentum_grid_cache_physical": physical,
        }
        with mock.patch.object(
            evolution,
            "_declared_momentum_grid_context",
            wraps=evolution._declared_momentum_grid_context,
        ) as calculate:
            expected = background._resolve_declared_background_context(
                contract, **args
            )
            first = background._resolve_declared_background_context(
                contract, **args, **shared
            )
            second = background._resolve_declared_background_context(
                contract, **args, **shared
            )
            self.assertEqual(calculate.call_count, 2)
            for result in (first, second):
                self.assertEqual(result.keys(), expected.keys())
                for name in expected:
                    numpy.testing.assert_array_equal(
                        result[name], expected[name]
                    )
            self.assertEqual(set(q_cache), {("background_only", 0.001)})
            for difference in (
                {"momentum_grid_cache_parameters": {**parameters, "H0": 1}},
                {
                    "momentum_grid_cache_physical": replace(
                        physical, Tcmb_K=physical.Tcmb_K + 0.1
                    )
                },
            ):
                result = background._resolve_declared_background_context(
                    contract, **args, **(shared | difference)
                )
                self.assertEqual(result["H"], expected["H"])
            self.assertEqual(calculate.call_count, 4)

    def test_conformal_time_mapping_inverts_and_preserves_expansion(self):
        """Analytic expansion histories retain consistent time derivatives."""

        scale_grid = numpy.geomspace(1e-5, 1.0, 257)
        samples = numpy.geomspace(2e-5, 0.97, 51)
        for exponent in (1.5, 2.0):
            with self.subTest(exponent=exponent):
                mapping = background._ConformalTimeMap(
                    scale_grid, 70.0 * scale_grid ** (-exponent), 0.1
                )
                scale = background._ConformalScale(mapping)
                expected_eta = 0.1 + (
                    background._C_LIGHT_KM_S
                    / 70.0
                    * (
                        samples ** (exponent - 1.0)
                        - scale_grid[0] ** (exponent - 1.0)
                    )
                    / (exponent - 1.0)
                )
                eta = mapping.eta_of_a(samples)
                numpy.testing.assert_allclose(eta, expected_eta, rtol=2e-7)
                numpy.testing.assert_allclose(scale(eta), samples, rtol=2e-13)
                self.assertTrue(numpy.all(mapping.hubble(eta) > 0))
                numpy.testing.assert_allclose(
                    scale.derivative()(eta),
                    scale(eta) ** 2
                    * mapping.hubble(eta)
                    / background._C_LIGHT_KM_S,
                    rtol=2e-14,
                )
                step = numpy.maximum(eta * 1e-5, 1e-7)
                finite_difference = (scale(eta + step) - scale(eta - step)) / (
                    2.0 * step
                )
                numpy.testing.assert_allclose(
                    finite_difference, scale.derivative()(eta), rtol=2e-6
                )
                if exponent == 1.5:
                    expected_second = (
                        0.5 * (70.0 / background._C_LIGHT_KM_S) ** 2
                    )
                    numpy.testing.assert_allclose(
                        scale.derivative(2)(eta), expected_second, rtol=2e-4
                    )
                for value in (eta[0], eta[-1], mapping.eta_grid[-1]):
                    self.assertAlmostEqual(
                        float(scale(value)),
                        float(scale(numpy.array([value]))[0]),
                        places=13,
                    )

        with self.assertRaisesRegex(ValueError, "expansion grid"):
            background._ConformalTimeMap(scale_grid, -scale_grid, 0.1)

    def test_conformal_time_inverse_brackets_varying_expansion(self):
        """Rapid positive expansion changes cannot escape their intervals."""

        scale_grid = numpy.exp(numpy.linspace(-10.0, 0.0, 25))
        for iteration in range(8):
            phase = numpy.arange(25) * 1.37 + iteration * 0.73
            hubble = 70.0 * numpy.exp(1.5 * numpy.sin(phase))
            mapping = background._ConformalTimeMap(scale_grid, hubble, 0.1)
            scale = numpy.exp(numpy.linspace(-9.97, -0.03, 100))
            eta = mapping.eta_of_a(scale)
            numpy.testing.assert_allclose(
                mapping.values(eta)[0], scale, rtol=1e-9
            )
            for time, expected in zip(eta[:5], scale[:5]):
                self.assertAlmostEqual(
                    float(mapping.values(float(time))[0] / expected),
                    1.0,
                    places=9,
                )

    def test_conformal_mapping_matches_declared_model_expansions(self):
        """Declared model backgrounds retain their H(a) off-grid."""

        import tempfile

        from scipy.integrate import cumulative_simpson

        from copernican.lib import (
            model_adapter,
            model_coder,
            model_spec_validator,
        )
        from tests.project.lib.scientific_acceptance import (
            completion_point_contract,
        )

        self.addCleanup(cache.clear_cmb_caches)
        cases = (
            ("model_lcdm.yml", "initial", 0.0),
            ("model_lcdm_mnu.yml", "mass_006", 0.0),
            ("model_wcdm.yml", "w_minus_09", 0.0),
            ("model_wcdm.yml", "w_minus_09", 0.02),
            ("model_w0wa.yml", "wa_plus_02", 0.0),
        )
        samples = numpy.geomspace(1e-7, 0.99, 300)
        for filename, point, curvature in cases:
            with self.subTest(model=filename, curvature=curvature):
                with tempfile.TemporaryDirectory() as directory:
                    model_path = Path("copernican/models") / filename
                    path = model_spec_validator.validate_and_cache_model(
                        model_path, directory
                    )
                    functions, model = model_coder.generate_callables(path)
                plugin = model_adapter.build_plugin(model, functions)
                contract = completion_point_contract(plugin, point)
                if curvature:
                    contract["param_map"]["omk"] = curvature
                    contract["model_parameters"]["Omega_k"] = curvature
                physical = background._resolve_custom_cmb_physical_parameters(
                    contract
                )
                numerics = background._resolve_custom_cmb_numerics(contract)
                result = background._build_custom_cmb_background_impl(
                    contract, physical, numerics
                )
                eta = result.eta_of_a(samples)
                scale_values = result.a_of_eta(eta)
                hubble_values = result.H_of_eta(eta)
                declared = background._resolve_declared_background_context(
                    contract, a_values=samples, z_values=1.0 / samples - 1.0
                )["H"]
                numpy.testing.assert_allclose(
                    scale_values, samples, rtol=2e-13
                )
                numpy.testing.assert_allclose(
                    hubble_values, declared, rtol=2e-4
                )
                numpy.testing.assert_allclose(
                    result.a_of_eta.derivative()(eta),
                    scale_values
                    * scale_values
                    * hubble_values
                    / background._C_LIGHT_KM_S,
                    rtol=2e-14,
                )
                loga = numpy.linspace(numpy.log(result.a_grid[0]), 0.0, 8001)
                fine_scale = numpy.exp(loga)
                fine_H = background._resolve_declared_background_context(
                    contract,
                    a_values=fine_scale,
                    z_values=1.0 / fine_scale - 1.0,
                )["H"]
                expected_eta = result.eta_grid[0] + cumulative_simpson(
                    background._C_LIGHT_KM_S / (fine_scale * fine_H),
                    x=loga,
                    initial=0.0,
                )
                indices = [25, 100, 400, 1000, 2500, 4000, 6000, 7990]
                numpy.testing.assert_allclose(
                    result.eta_of_a(fine_scale[indices]),
                    expected_eta[indices],
                    rtol=2e-5,
                )
                cache.clear_cmb_caches()

    def test_background_cache_reuses_k_sampling_but_not_momentum(self):
        """A k ladder reuses its background; independent q grids do not."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract(
                include_massive_neutrino=True
            )
        )
        changed_raw = copy.deepcopy(raw)
        changed_raw["perturbations"]["numerics"]["momentum_grids"][
            "massive_neutrino_default"
        ]["count"] = 16
        contract = test_cmb._prepare_declared_contract(raw)
        changed = test_cmb._prepare_declared_contract(changed_raw)
        physical = background._resolve_custom_cmb_physical_parameters(contract)
        numerics = background._CustomCMBNumerics(eta_sample_count=128)
        refined_k = replace(
            numerics, k_sample_count=128, k_grid_refinement_factor=2
        )
        refined_eta = replace(numerics, eta_sample_count=256)
        key = background._custom_cmb_background_cache_key
        self.assertEqual(
            key(contract, physical, numerics, None),
            key(contract, physical, refined_k, None),
        )
        self.assertNotEqual(
            key(contract, physical, numerics, None),
            key(contract, physical, refined_eta, None),
        )
        self.assertNotEqual(
            key(contract, physical, numerics, None),
            key(changed, physical, numerics, None),
        )
        self.assertNotEqual(
            key(contract, physical, numerics, None),
            key(
                {**contract, "_diagnostic_matrix_fast_path": True},
                physical,
                numerics,
                None,
            ),
        )
        cache.clear_cmb_caches()
        self.addCleanup(cache.clear_cmb_caches)
        original = background._build_custom_cmb_background_impl(
            contract, physical, numerics
        )
        reused = background._build_custom_cmb_background_impl(
            contract, physical, refined_k
        )
        refined = background._build_custom_cmb_background_impl(
            changed, physical, numerics
        )
        self.assertIs(reused, original)
        self.assertIsNot(refined, original)
        self.assertFalse(numpy.array_equal(original.H_grid, refined.H_grid))

    def test_scalar_recombination_retains_radau_background(self):
        """The reproducible scalar solver preserves the physical tables."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        raw = test_cmb._speedup_contract(
            test_cmb._declared_scalar_hierarchy_contract(
                include_massive_neutrino=True
            )
        )
        contract = test_cmb._prepare_declared_contract(raw)
        physical = background._resolve_custom_cmb_physical_parameters(contract)
        numerics = background._CustomCMBNumerics(eta_sample_count=128)
        original_solve = background.solve_ivp

        def standard_radau(*args, **kwargs):
            self.assertIs(kwargs["method"], background.ScalarRadau)
            self.assertEqual(kwargs["rtol"], 1e-6)
            self.assertEqual(kwargs["atol"], 1e-9)
            kwargs["method"] = "Radau"
            return original_solve(*args, **kwargs)

        def repeat_scalar_radau(*args, **kwargs):
            self.assertIs(kwargs["method"], background.ScalarRadau)
            first = None
            for count in range(12):
                # Vary live allocations around the actual stiff ODE solve.
                allocation = [numpy.empty(index + 1) for index in range(count)]
                result = original_solve(*args, **kwargs)
                self.assertTrue(result.success)
                if first is None:
                    first = result
                else:
                    numpy.testing.assert_array_equal(result.y, first.y)
                del allocation
            return first

        self.addCleanup(cache.clear_cmb_caches)
        cache.clear_cmb_caches()
        with mock.patch.object(
            background, "solve_ivp", side_effect=standard_radau
        ) as original:
            expected = background._build_custom_cmb_background_impl(
                contract, physical, numerics
            )
        self.assertEqual(original.call_count, 1)
        cache.clear_cmb_caches()
        with mock.patch.object(
            background, "solve_ivp", side_effect=repeat_scalar_radau
        ) as stable:
            actual = background._build_custom_cmb_background_impl(
                contract, physical, numerics
            )
        self.assertEqual(stable.call_count, 1)
        for name in (
            "x_e_grid",
            "tau_grid",
            "tau_dot_grid",
            "visibility_grid",
            "baryon_sound_speed_sq_grid",
        ):
            numpy.testing.assert_allclose(
                getattr(actual, name),
                getattr(expected, name),
                rtol=2e-12,
                atol=1e-18,
                err_msg=name,
            )

    def test_durable_background_tables_rebuild_actual_interpolators(self):
        """The same raw background can be assessed again after reload."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        self.addCleanup(cache.clear_cmb_caches)
        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(test_cmb._custom_contract())
        )
        physical = background._resolve_custom_cmb_physical_parameters(contract)
        original = background._build_custom_cmb_background_impl(
            contract,
            physical,
            background._CustomCMBNumerics(eta_sample_count=128),
        )
        original.resolution_evidence = {
            **original.resolution_evidence,
            "refinement": {"converged": True},
        }
        product = background._background_raw_product(original)
        restored = background._background_from_raw_product(product)
        self.assertNotIn("refinement", restored.resolution_evidence)
        numpy.testing.assert_array_equal(restored.eta_grid, original.eta_grid)
        sample = numpy.linspace(
            original.eta_grid[0], original.eta_grid[-1], 60
        )
        for name, values in original.sample(sample).items():
            numpy.testing.assert_array_equal(
                restored.sample(sample)[name], values
            )
        bad = dict(product, visibility_grid=numpy.ones(2))
        with self.assertRaisesRegex(ValueError, "background table"):
            background._background_from_raw_product(bad)
        old_eta = product["eta_grid"].copy()
        old_eta[len(old_eta) // 2] += 1e-4
        with self.assertRaisesRegex(ValueError, "conformal-time mapping"):
            background._background_from_raw_product(
                dict(product, eta_grid=old_eta)
            )

    def test_durable_background_reassesses_independent_refinement(self):
        """Warm raw backgrounds must repeat the original resolution test."""

        import tempfile

        from copernican.lib.likelihoods.cmb.durable_history import (
            retain_durable_histories,
        )
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._prepare_declared_contract(
            test_cmb._speedup_contract(test_cmb._custom_contract())
        )
        contract["_engine_accuracy_controls"] = {"accuracy_tier": "final"}
        physical = background._resolve_custom_cmb_physical_parameters(contract)
        numerics = background._CustomCMBNumerics(eta_sample_count=384)
        self.addCleanup(cache.clear_cmb_caches)
        with tempfile.TemporaryDirectory() as directory:
            identity = {"physical": "a" * 64, "numerical": "b" * 64}
            results = []
            for attempt in ("cold", "warm"):
                cache.clear_cmb_caches()
                with retain_durable_histories(
                    directory, identity, "cases/" + attempt
                ) as durable:
                    result = background._build_custom_cmb_background(
                        contract, physical, numerics
                    )
                    results.append(
                        (result, durable.product_hits, durable.product_writes)
                    )
            cold, warm = results
            self.assertGreaterEqual(cold[2], 2)
            self.assertGreaterEqual(warm[1], 2)
            self.assertEqual(warm[2], 0)
            numpy.testing.assert_array_equal(
                cold[0].eta_grid, warm[0].eta_grid
            )
            self.assertEqual(
                cold[0].resolution_evidence["refinement"],
                warm[0].resolution_evidence["refinement"],
            )
            self.assertTrue(
                warm[0].resolution_evidence["refinement"]["converged"]
            )

    def test_momentum_model_parameters_preserve_declared_precedence(self):
        """Kinetic parameters include both sources without shadowing maps."""
        self.assertEqual(
            background._momentum_model_parameters(
                {
                    "param_map": {"shared": 1, "mass": 2},
                    "model_parameters": {"shared": 3, "temperature": 4},
                }
            ),
            {"shared": 1, "mass": 2, "temperature": 4},
        )

    def test_bessel_column_partition_preserves_reference_values(self):
        """Workspace partitioning keeps every requested physical column."""

        from scipy.special import spherical_jn

        orders = (0, 2, 12)
        x = numpy.concatenate(([0.0], numpy.linspace(-100.0, 100.0, 201)))
        with mock.patch.object(
            background, "_BESSEL_RECURRENCE_CELL_BUDGET", 512
        ):
            values, derivatives = background._compute_spherical_bessel_batch(
                orders, x
            )
        for row, ell in enumerate(orders):
            # SciPy's negative-argument support varies by order; apply the
            # independent analytic parity to its positive reference.
            expected = spherical_jn(ell, abs(x)) * numpy.where(
                x < 0, (-1.0) ** ell, 1.0
            )
            expected_derivative = spherical_jn(
                ell, abs(x), derivative=True
            ) * numpy.where(x < 0, (-1.0) ** (ell + 1), 1.0)
            numpy.testing.assert_allclose(
                values[row], expected, rtol=2e-12, atol=2e-14
            )
            numpy.testing.assert_allclose(
                derivatives[row], expected_derivative, rtol=2e-12, atol=2e-14
            )

    def test_drag_depth_uses_euler_loading_and_complete_remaining_tail(self):
        """Constant opacity/R has its exact integral through the endpoint."""

        eta = numpy.linspace(0.0, 10.0, 21)
        opacity = numpy.full_like(eta, 2.0)
        loading = numpy.full_like(eta, 0.5)
        actual = background._remaining_baryon_drag_depth(eta, opacity, loading)
        numpy.testing.assert_allclose(actual, 4.0 * (10.0 - eta))
        numpy.testing.assert_allclose(
            background._remaining_baryon_drag_depth(
                eta, opacity, 2.0 * loading
            ),
            actual / 2.0,
        )
        # A last-scattering peak at eta=5 must not erase the later tail.
        self.assertEqual(actual[10], 20.0)
        self.assertEqual(actual[-1], 0.0)

    def test_drag_depth_rejects_nonphysical_or_disconnected_grids(self):
        """Invalid inputs cannot masquerade as an optically thin history."""

        for eta, opacity, loading in (
            ([0.0, 0.0], [1.0, 1.0], [1.0, 1.0]),
            ([0.0, 1.0], [1.0], [1.0, 1.0]),
            ([0.0, 1.0], [-1.0, 1.0], [1.0, 1.0]),
            ([0.0, 1.0], [1.0, 1.0], [0.0, 1.0]),
            ([0.0, 1.0], [1.0, numpy.nan], [1.0, 1.0]),
        ):
            with self.subTest(eta=eta, opacity=opacity, loading=loading):
                with self.assertRaisesRegex(ValueError, "physical grids"):
                    background._remaining_baryon_drag_depth(
                        eta, opacity, loading
                    )

    def test_reionization_redshift_and_scale_factor_laws_agree(self):
        """Equivalent a/z declarations see the actual stage redshifts."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        self.addCleanup(cache.clear_cmb_caches)
        histories = []
        for expression in ("exp(-0.5 / a)", "exp(-0.5 * (1.0 + z))"):
            raw = test_cmb._speedup_contract(test_cmb._custom_contract())
            reionization = raw["background"]["reionization"]
            reionization["calibration"] = {}
            reionization["quantities"].update(
                hydrogen_ionization_rate=f"20.0 * H_SI * {expression}",
                helium_ionization_rate=0.0,
                helium_double_ionization_rate=0.0,
            )
            contract = test_cmb._prepare_declared_contract(raw)
            summary = (
                background._summarize_declared_background_manifest_summary(
                    contract
                )["recombination_runtime"]
            )
            self.assertTrue(summary["reionization_ode"])
            self.assertEqual(
                summary["reionization_history"], "declared_ionization_rates"
            )
            physical = background._resolve_custom_cmb_physical_parameters(
                contract
            )
            history = background._build_custom_cmb_background_impl(
                contract,
                physical,
                background._CustomCMBNumerics(eta_sample_count=128),
            )
            histories.append(history)
        numpy.testing.assert_allclose(
            histories[0].x_e_grid,
            histories[1].x_e_grid,
            rtol=2.0e-12,
            atol=1.0e-13,
        )
        self.assertAlmostEqual(
            histories[0].reionization_tau,
            histories[1].reionization_tau,
            places=12,
        )

    def test_result_cache_keys_separate_evolution_validation_versions(self):
        """Older grid-only results cannot certify a tolerance-refined solve."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        for section in ("adaptive_evolution", "scalar_evolution_convergence"):
            contract = test_cmb._analytic_signal_contract()
            contract["_engine_accuracy_controls"] = {section: {}}
            for factory in (
                background._custom_cmb_spectrum_cache_key,
                background._custom_cmb_transfer_cache_key,
            ):
                with self.subTest(section=section, factory=factory.__name__):
                    with mock.patch.object(
                        background,
                        "_evolution_validation_cache_identity",
                        return_value=None,
                    ):
                        legacy = factory(contract, (20,), None, ("TT",))
                    with mock.patch.object(
                        background, "_EVOLUTION_VALIDATION_VERSION", 1
                    ):
                        old = factory(contract, (20,), None, ("TT",))
                    with mock.patch.object(
                        background, "_EVOLUTION_VALIDATION_VERSION", 2
                    ):
                        new = factory(contract, (20,), None, ("TT",))
                    self.assertNotEqual(old, new)
                    self.assertNotEqual(legacy, old)
                    contract["_engine_accuracy_controls"][section] = {
                        "enabled": False
                    }
                    with mock.patch.object(
                        background, "_EVOLUTION_VALIDATION_VERSION", 1
                    ):
                        old = factory(contract, (20,), None, ("TT",))
                    with mock.patch.object(
                        background, "_EVOLUTION_VALIDATION_VERSION", 2
                    ):
                        new = factory(contract, (20,), None, ("TT",))
                    self.assertEqual(old, new)
                    contract["_engine_accuracy_controls"][section] = {}

    def test_result_cache_keys_bind_time_feature_algorithm(self):
        """Changed time control cannot reuse an earlier cached spectrum."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._analytic_signal_contract()
        for factory in (
            background._custom_cmb_spectrum_cache_key,
            background._custom_cmb_transfer_cache_key,
        ):
            with self.subTest(factory=factory.__name__):
                keys = []
                for version in ("feature-v1", "feature-v2"):
                    with mock.patch.object(
                        background, "_DECLARED_TIME_FEATURE_VERSION", version
                    ):
                        keys.append(factory(contract, (20,), None, ("TT",)))
                self.assertNotEqual(*keys)

    def test_result_cache_keys_separate_normalized_bdf_versions(self):
        """A different continuous solver must not reuse old spectra."""

        from copernican.lib.likelihoods.cmb.runtime import scaled_arithmetic
        from tests.copernican.lib.likelihoods.cmb import test_cmb

        contract = test_cmb._analytic_signal_contract()
        for key_factory in (
            background._custom_cmb_spectrum_cache_key,
            background._custom_cmb_transfer_cache_key,
        ):
            with self.subTest(factory=key_factory.__name__):
                keys = []
                for version in (None, "scaled-v1", "scaled-v2", None):
                    with mock.patch.object(
                        scaled_arithmetic,
                        "_NORMALIZED_BDF_VERSION",
                        version,
                        create=True,
                    ):
                        keys.append(
                            key_factory(contract, (2, 20), None, ("TT",))
                        )
                with (
                    mock.patch.object(
                        scaled_arithmetic,
                        "_NORMALIZED_BDF_VERSION",
                        "scaled-v1",
                    ),
                    mock.patch.object(
                        scaled_arithmetic,
                        "_NORMALIZED_BDF_SCALE_SCHEMA",
                        "other-schema",
                    ),
                ):
                    keys.append(key_factory(contract, (2, 20), None, ("TT",)))
                self.assertEqual(keys[0], keys[3])
                self.assertNotEqual(keys[0], keys[1])
                self.assertNotEqual(keys[1], keys[2])
                self.assertNotEqual(keys[1], keys[4])

    def test_structural_cache_identity_ignores_model_label(self):
        """Renaming a theory must not duplicate background work."""

        contract = {
            "model_name": "TheoryOne",
            "param_map": {"H0": 67.4},
            "model_parameters": {"Tcmb_K": 2.7255},
            "perturbations": {"variables": {"state": {"kind": "x"}}},
        }
        renamed = dict(contract)
        renamed["model_name"] = "TheoryTwo"
        contract["_background_provider"] = object()
        renamed["_background_provider"] = object()

        self.assertEqual(
            background._contract_structural_cache_view(contract),
            background._contract_structural_cache_view(renamed),
        )

    def test_declared_electron_history_rejects_conflicts_and_invalid_bounds(
        self,
    ):
        """Supplied histories cannot be silently clipped or mixed."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        self.addCleanup(cache.clear_cmb_caches)
        for quantities, message in (
            ({"electron_fraction": "x_e_floor - 0.1"}, "floor"),
            ({"electron_fraction": 2.0}, "full ionization"),
            (
                {
                    "electron_fraction": "x_e_floor",
                    "hydrogen_ionization_rate": 0.0,
                },
                "not both",
            ),
        ):
            with self.subTest(quantities=quantities):
                raw = test_cmb._speedup_contract(test_cmb._custom_contract())
                raw["background"]["reionization"] = {
                    "quantities": quantities,
                }
                contract = test_cmb._prepare_declared_contract(raw)
                physical = background._resolve_custom_cmb_physical_parameters(
                    contract
                )
                with self.assertRaisesRegex(ValueError, message):
                    background._build_custom_cmb_background_impl(
                        contract,
                        physical,
                        background._CustomCMBNumerics(eta_sample_count=128),
                    )

    def test_manifest_summary_tracks_declared_background_metadata(self):
        """Manifest summaries should report declared background details."""

        contract = {
            "background": {
                "derived": {
                    "H": "1.0",
                    "rho_tot": "2.0",
                    "p_tot": "0.5",
                    "w_tot": "0.25",
                }
            },
            "param_map": {},
        }

        summary = background._summarize_declared_background_manifest_summary(
            contract
        )

        self.assertIn("H", summary["background_derived_names"])
        self.assertEqual(
            summary["recombination_runtime"]["hydrogen_model"],
            "peebles_case_b_ode",
        )
        self.assertTrue(hasattr(background._CustomCMBBackgroundData, "sample"))
        self.assertFalse(summary["recombination_runtime"]["reionization_ode"])
        self.assertEqual(
            summary["recombination_runtime"]["reionization_history"], "none"
        )

    def test_custom_spectrum_accessors_return_named_payloads(self):
        """Spectrum payload accessors should expose stable arrays."""

        spectrum_data = background.CustomCMBSpectrumData(
            ell_grid=numpy.array([20.0, 30.0]),
            k_grid=numpy.array([0.1, 0.2]),
            transfer_components={
                "temperature": numpy.array([1.0, 2.0]),
                "polarization_e": numpy.array([3.0, 4.0]),
            },
            spectra={
                "TT": numpy.array([5.0, 6.0]),
                "TE": numpy.array([7.0, 8.0]),
                "EE": numpy.array([9.0, 10.0]),
            },
        )

        self.assertIs(
            type(spectrum_data),
            background.CustomCMBSpectrumData,
        )
        self.assertTrue(
            numpy.array_equal(spectrum_data.Delta_l_T, numpy.array([1.0, 2.0]))
        )
        self.assertTrue(
            numpy.array_equal(spectrum_data.Delta_l_E, numpy.array([3.0, 4.0]))
        )
        self.assertTrue(
            numpy.array_equal(spectrum_data.C_l_TT, numpy.array([5.0, 6.0]))
        )
        self.assertTrue(
            numpy.array_equal(spectrum_data.C_l_TE, numpy.array([7.0, 8.0]))
        )
        self.assertTrue(
            numpy.array_equal(spectrum_data.C_l_EE, numpy.array([9.0, 10.0]))
        )

    def test_custom_transfer_payload_is_read_only(self):
        """Transfer-only payloads should freeze grids and component arrays."""

        transfer_data = background.CustomCMBTransferData(
            ell_grid=numpy.array([20.0, 30.0]),
            k_grid=numpy.array([0.1, 0.2]),
            transfer_components={
                "temperature": numpy.array([[1.0, 2.0], [3.0, 4.0]])
            },
            runtime_envelope={"accuracy_tier": "final"},
        )

        self.assertIs(
            type(transfer_data),
            background.CustomCMBTransferData,
        )
        self.assertEqual(
            transfer_data.runtime_envelope["accuracy_tier"],
            "final",
        )
        self.assertFalse(transfer_data.ell_grid.flags.writeable)
        self.assertFalse(
            transfer_data.transfer_components["temperature"].flags.writeable
        )

    def test_spectrum_payload_is_read_only_and_missing_values_fail(self):
        """Cached outputs must not fabricate or permit mutated spectra."""

        spectrum_data = background.CustomCMBSpectrumData(
            ell_grid=numpy.array([20, 30]),
            k_grid=numpy.array([0.1, 0.2]),
            transfer_components={
                "temperature": numpy.array([1.0, 2.0]),
            },
            spectra={"TT": numpy.array([3.0, 4.0])},
            spectrum_availability={"TT": "computed", "EE": "unrequested"},
        )

        with self.assertRaisesRegex(KeyError, "EE.*unrequested"):
            _ = spectrum_data.C_l_EE
        with self.assertRaisesRegex(KeyError, "polarization_e.*unavailable"):
            _ = spectrum_data.Delta_l_E
        with self.assertRaises(ValueError):
            spectrum_data.C_l_TT[0] = 0.0
        with self.assertRaises(TypeError):
            spectrum_data.spectra["TT"] = numpy.zeros(2)

    def test_background_source_does_not_import_camb(self):
        """The declared background module should remain CAMB-free."""

        source_text = Path(background.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import camb", source_text)

    def test_mode_bessel_batch_matches_individual_grids(self):
        """Shared mode radial recurrence must preserve individual values."""

        ell_signature = (2, 7, 20)
        mode_x = numpy.asarray(
            (
                (0.0, 0.2, 1.0, 4.0),
                (0.0, 0.5, 2.0, 8.0),
                (0.0, 0.9, 3.0, 12.0),
            ),
            dtype=float,
        )
        batched_values, batched_derivatives = (
            background._compute_spherical_bessel_mode_batch(
                ell_signature,
                mode_x,
            )
        )
        for mode_index, x_values in enumerate(mode_x):
            values, derivatives = background._compute_spherical_bessel_batch(
                ell_signature,
                x_values,
            )
            numpy.testing.assert_allclose(
                batched_values[:, mode_index, :],
                values,
                rtol=1.0e-13,
                atol=1.0e-13,
            )
            numpy.testing.assert_allclose(
                batched_derivatives[:, mode_index, :],
                derivatives,
                rtol=1.0e-13,
                atol=1.0e-13,
            )

    def test_bessel_batch_matches_reference_at_zero_and_negative_arguments(
        self,
    ):
        """Radial values and derivatives preserve endpoint parity limits."""

        ell_signature = (0, 1, 2, 5, 12)
        x_values = numpy.asarray((-2.5, -0.4, 0.0, 0.4, 2.5))
        values, derivatives = background._compute_spherical_bessel_batch(
            ell_signature,
            x_values,
        )
        ell_array = numpy.asarray(ell_signature, dtype=int)[:, None]
        positive_x = numpy.abs(x_values)
        expected_values = background.spherical_jn(
            ell_array,
            positive_x[None, :],
        )
        expected_derivatives = background.spherical_jn(
            ell_array,
            positive_x[None, :],
            derivative=True,
        )
        negative_mask = x_values < 0.0
        value_parity = numpy.where(ell_array % 2 == 0, 1.0, -1.0)
        derivative_parity = -value_parity
        expected_values[:, negative_mask] *= value_parity
        expected_derivatives[:, negative_mask] *= derivative_parity
        numpy.testing.assert_allclose(
            values,
            expected_values,
            rtol=1.0e-12,
            atol=1.0e-14,
        )
        numpy.testing.assert_allclose(
            derivatives,
            expected_derivatives,
            rtol=1.0e-12,
            atol=1.0e-14,
        )

    def test_sparse_high_order_bessel_batch_matches_reference(self):
        """Sparse high-order requests must retain the SciPy radial values."""

        ell_signature = (0, 1, 2, 80, 400, 1600)
        x_values = numpy.asarray((1.0e-8, 0.2, 12.0, 250.0, 1800.0))
        values, derivatives = background._compute_spherical_bessel_batch(
            ell_signature,
            x_values,
        )
        ell_array = numpy.asarray(ell_signature, dtype=int)[:, None]
        expected_values = background.spherical_jn(
            ell_array,
            x_values[None, :],
        )
        expected_derivatives = background.spherical_jn(
            ell_array,
            x_values[None, :],
            derivative=True,
        )

        numpy.testing.assert_allclose(
            values,
            expected_values,
            rtol=1.0e-10,
            atol=1.0e-14,
        )
        numpy.testing.assert_allclose(
            derivatives,
            expected_derivatives,
            rtol=1.0e-10,
            atol=1.0e-14,
        )

    def test_projection_kernels_preserve_signed_parity_and_zero_limits(self):
        """All sector kernels remain finite and parity-consistent at ends."""

        x_values = numpy.asarray((-1.25, 0.0, 1.25), dtype=float)
        x_signature = "slice-twenty-two-kernel-endpoints"
        cache.store_bessel_inputs(x_signature, x_values)
        kernel_batch = background._get_cached_declared_projection_kernel_batch(
            (2, 3),
            x_signature,
            required_sectors=("vector", "tensor"),
        )
        for array in (
            kernel_batch.j_l_second_derivative,
            kernel_batch.e_kernel,
            kernel_batch.b_kernel,
            kernel_batch.vector_temperature_1,
            kernel_batch.vector_temperature_2,
            kernel_batch.vector_e,
            kernel_batch.vector_b,
            kernel_batch.tensor_temperature,
            kernel_batch.tensor_e,
            kernel_batch.tensor_b,
        ):
            self.assertTrue(numpy.all(numpy.isfinite(array)))
        self.assertAlmostEqual(
            float(kernel_batch.j_l_second_derivative[0, 1]),
            2.0 / 15.0,
        )
        self.assertAlmostEqual(
            float(kernel_batch.e_kernel[0, 1]),
            numpy.sqrt(24.0) / 15.0,
        )
        self.assertAlmostEqual(
            float(kernel_batch.vector_temperature_2[0, 1]),
            1.0 / 5.0,
        )
        self.assertAlmostEqual(
            float(kernel_batch.vector_e[0, 1]),
            numpy.sqrt(8.0) / 10.0,
        )
        self.assertAlmostEqual(
            float(kernel_batch.tensor_temperature[0, 1]),
            1.0 / 5.0,
        )
        self.assertAlmostEqual(
            float(kernel_batch.tensor_e[0, 1]),
            1.0 / 15.0,
        )
        parity = numpy.ones(2, dtype=float)
        numpy.testing.assert_allclose(
            kernel_batch.e_kernel[0, (0, 2)],
            kernel_batch.e_kernel[0, 2] * parity,
            rtol=1.0e-12,
            atol=1.0e-14,
        )
        numpy.testing.assert_allclose(
            kernel_batch.b_kernel[0, (0, 2)],
            kernel_batch.b_kernel[0, 2] * numpy.asarray((-1.0, 1.0)),
            rtol=1.0e-12,
            atol=1.0e-14,
        )
        numpy.testing.assert_allclose(
            kernel_batch.tensor_e[0, (0, 2)],
            kernel_batch.tensor_e[0, 2] * parity,
            rtol=1.0e-12,
            atol=1.0e-14,
        )

    def test_projection_rejects_incompatible_sector_before_integration(self):
        """The projector must reject a sector before multiplying histories."""

        x_signature = "slice-twenty-two-sector-rejection"
        cache.store_bessel_inputs(
            x_signature,
            numpy.asarray((0.5, 1.0), dtype=float),
        )
        kernel_batch = background._get_cached_declared_projection_kernel_batch(
            (2,),
            x_signature,
        )
        with self.assertRaisesRegex(ValueError, "incompatible with sector"):
            spectrum_projection._declared_graph_projection(
                projection="line_of_sight_vector_temperature",
                kernel="spherical_bessel_window",
                sector="scalar",
                kernel_batch=kernel_batch,
                k_value=1.0,
                eta_weights=numpy.ones(2, dtype=float),
                chi_grid=numpy.zeros(2, dtype=float),
                source_chi=1.0,
                source_histories={
                    "signal": numpy.ones(2, dtype=float),
                },
            )

    def test_projection_kernel_rebuild_uses_mode_grid_after_cache_eviction(
        self,
    ) -> None:
        """An input-cache eviction must not lose the active mode grid."""

        cache.clear_cmb_parameter_caches()
        try:
            x_signature = "slice-deterministic-projection-eviction-active"
            x_values = numpy.asarray((0.25, 0.75, 1.5), dtype=float)
            for index in range(513):
                cache.store_bessel_inputs(
                    f"slice-deterministic-projection-eviction-{index}",
                    x_values,
                )
            self.assertIsNone(cache.get_bessel_inputs(x_signature))

            kernel_batch = (
                background._get_cached_declared_projection_kernel_batch(
                    (2, 5),
                    x_signature,
                    x_values=x_values,
                    required_sectors=("scalar",),
                )
            )
            expected_values = background._compute_spherical_bessel_batch(
                (2, 5),
                x_values,
            )[0]

            numpy.testing.assert_allclose(
                kernel_batch.j_l,
                expected_values,
                rtol=1.0e-14,
                atol=1.0e-14,
            )
        finally:
            cache.clear_cmb_parameter_caches()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
