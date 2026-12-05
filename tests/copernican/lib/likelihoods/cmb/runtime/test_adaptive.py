"""Focused tests for declared CMB adaptive refinement controls."""

from __future__ import annotations

import unittest
import weakref
from unittest import mock

import numpy

from copernican.lib.likelihoods.cmb.errors import classify_exception
from copernican.lib.likelihoods.cmb.runtime.adaptive import (
    AdaptiveControls,
    AdaptiveNonConvergenceError,
    ConvergenceEstimate,
    HistoryConvergence,
    LOSQuadratureControls,
    estimate_convergence,
    estimate_history_convergence,
    informative_k_indices,
    nested_coarse_indices,
    nested_phase_aware_k_grid,
    phase_aware_eta_grid,
    phase_aware_k_grid,
    phase_aware_k_grid_requirements,
    phase_aware_k_grid_status,
    physical_history_anchors,
    rate_transition_eta_nodes,
    require_convergence,
    resolve_adaptive_controls,
    resolve_feature_eta_grid,
    resolve_los_quadrature_controls,
)


class AdaptiveControlsTestCase(unittest.TestCase):
    """Validate physical grid refinement and convergence failure behavior."""

    def test_history_convergence_preserves_dense_and_anchor_metrics(self):
        """Keep reported metrics for distinct states and physical anchors."""

        coarse_eta = numpy.array([0.0, 1.0, 2.0])
        fine_eta = numpy.array([0.0, 0.5, 1.0, 1.5, 2.0])
        coarse = {
            "wave": numpy.array([-1.0, 0.0, 1.0]),
            "tiny": numpy.array([0.0, 0.125, 0.0]),
        }
        fine = {
            "wave": numpy.array([-1.0, -0.25, 0.25, 0.625, 1.0]),
            "tiny": numpy.array([0.0, 0.125, 0.25, 0.0625, 0.0]),
        }
        expected = {
            "local": HistoryConvergence(
                absolute_error=0.25,
                relative_error=2.0,
                anchor_absolute_errors={
                    "start": 0.0,
                    "physical": 0.25,
                    "end": 0.0,
                },
                anchor_relative_errors={
                    "start": 0.0,
                    "physical": 1.0,
                    "end": 0.0,
                },
                sample_count=11,
                converged=False,
                local_relative_error=2.0,
                worst_history="wave",
                worst_eta=0.875,
                worst_absolute_error=0.25,
                worst_normalization_scale=0.125,
            ),
            "history_amplitude": HistoryConvergence(
                absolute_error=0.25,
                relative_error=0.5,
                anchor_absolute_errors={
                    "start": 0.0,
                    "physical": 0.25,
                    "end": 0.0,
                },
                anchor_relative_errors={
                    "start": 0.0,
                    "physical": 0.375,
                    "end": 0.0,
                },
                sample_count=11,
                converged=False,
                local_relative_error=2.0,
                worst_history="tiny",
                worst_eta=1.0,
                worst_absolute_error=0.125,
                worst_normalization_scale=0.25,
            ),
        }
        for normalization, expected_result in expected.items():
            with self.subTest(normalization=normalization):
                actual = estimate_history_convergence(
                    coarse_eta,
                    coarse,
                    fine_eta,
                    fine,
                    relative_tolerance=0.01,
                    absolute_tolerance=1e-12,
                    feature_eta={"start": 0.0, "physical": 0.75, "end": 2.0},
                    relative_scale=normalization,
                )
                self.assertEqual(actual, expected_result)

    def test_history_convergence_releases_dense_samples_before_anchors(self):
        """Anchor evaluation does not retain dense samples for every state."""

        coarse_eta = numpy.linspace(0.0, 1.0, 17)
        fine_eta = numpy.linspace(0.0, 1.0, 33)
        coarse = {
            f"state_{index}": numpy.sin(coarse_eta * (index + 1))
            for index in range(6)
        }
        fine = {
            f"state_{index}": numpy.sin(fine_eta * (index + 1))
            for index in range(6)
        }
        original_interp = numpy.interp
        for normalization in ("local", "history_amplitude"):
            dense_refs = []
            live_at_anchors = []

            def observe_interp(coordinates, grid, values, *args, **kwargs):
                """Track output lifetime without retaining sampled arrays."""

                if numpy.ndim(coordinates) == 0:
                    live_at_anchors.append(
                        sum(ref() is not None for ref in dense_refs)
                    )
                result = original_interp(
                    coordinates, grid, values, *args, **kwargs
                )
                if numpy.ndim(coordinates) != 0:
                    dense_refs.append(weakref.ref(result))
                return result

            with self.subTest(normalization=normalization):
                with mock.patch.object(
                    numpy, "interp", side_effect=observe_interp
                ):
                    estimate_history_convergence(
                        coarse_eta,
                        coarse,
                        fine_eta,
                        fine,
                        relative_tolerance=0.01,
                        absolute_tolerance=1e-12,
                        feature_eta={"start": 0.0, "peak": 0.4, "end": 1.0},
                        relative_scale=normalization,
                    )
                self.assertEqual(len(dense_refs), 2 * len(coarse))
                self.assertTrue(live_at_anchors)
                self.assertLessEqual(max(live_at_anchors), 2)

    def test_strided_history_anchors_match_full_grid_interpolation(self):
        """Use exact neighboring nodes for every physical anchor."""

        coarse_eta = numpy.array([-4.0, -3.9, -1.0, 0.0, 1.0, 6.0])
        fine_eta = numpy.array([-4.0, -3.1, -0.5, 0.0, 2.0, 4.0, 6.0])
        coarse_owner = numpy.zeros((coarse_eta.size, 16))
        fine_owner = numpy.zeros((fine_eta.size, 16))
        coarse = coarse_owner[:, 3]
        fine = fine_owner[:, 3]
        coarse[:] = [-3.0, -1.0, 0.0, 0.5, 0.0, 2.0]
        fine[:] = [-3.0, -1.25, 0.1, 0.75, -0.25, 1.0, 2.0]
        anchors = {
            "start": -4.0,
            "fine_node": -3.1,
            "coarse_node": -1.0,
            "shared_node": 0.0,
            "near_end": numpy.nextafter(6.0, -numpy.inf),
            "end": 6.0,
        }
        original_interp = numpy.interp
        common = numpy.unique(
            numpy.concatenate((coarse_eta, fine_eta, list(anchors.values())))
        )
        samples = numpy.unique(
            numpy.concatenate((common, 0.5 * (common[:-1] + common[1:])))
        )
        scale = max(
            float(
                numpy.max(
                    numpy.abs(original_interp(samples, coarse_eta, coarse))
                )
            ),
            float(
                numpy.max(numpy.abs(original_interp(samples, fine_eta, fine)))
            ),
            1e-12,
        )
        for normalization in ("local", "history_amplitude"):
            scalar_calls = []

            def observe_interp(coordinate, grid, values, *args, **kwargs):
                result = original_interp(
                    coordinate, grid, values, *args, **kwargs
                )
                if numpy.ndim(coordinate) == 0:
                    source_grid, source_values = (
                        (coarse_eta, coarse)
                        if len(scalar_calls) % 2 == 0
                        else (fine_eta, fine)
                    )
                    expected = original_interp(
                        coordinate, source_grid, source_values
                    )
                    self.assertEqual(len(grid), 2)
                    self.assertEqual(
                        float(result).hex(), float(expected).hex()
                    )
                    scalar_calls.append(float(result))
                return result

            with self.subTest(normalization=normalization):
                with mock.patch.object(
                    numpy, "interp", side_effect=observe_interp
                ):
                    actual = estimate_history_convergence(
                        coarse_eta,
                        {"wave": coarse},
                        fine_eta,
                        {"wave": fine},
                        relative_tolerance=0.01,
                        absolute_tolerance=1e-12,
                        feature_eta=anchors,
                        relative_scale=normalization,
                    )
                self.assertEqual(len(scalar_calls), 2 * len(anchors))
                for name, coordinate in anchors.items():
                    coarse_value = float(
                        original_interp(coordinate, coarse_eta, coarse)
                    )
                    fine_value = float(
                        original_interp(coordinate, fine_eta, fine)
                    )
                    difference = abs(fine_value - coarse_value)
                    denominator = (
                        scale
                        if normalization == "history_amplitude"
                        else max(
                            abs(coarse_value),
                            abs(fine_value),
                            scale * 1e-8,
                            1e-12,
                        )
                    )
                    self.assertEqual(
                        actual.anchor_absolute_errors[name], difference
                    )
                    self.assertEqual(
                        actual.anchor_relative_errors[name],
                        (
                            difference / denominator
                            if difference > 1e-12
                            else 0.0
                        ),
                    )

    def test_informative_selection_progresses_across_unsplittable_gaps(self):
        """A large logarithmic gap between adjacent nodes cannot be split."""

        waves = numpy.r_[1e-6, numpy.linspace(0.01, 0.3, 98)]
        for count in range(1, waves.size + 1):
            indices = informative_k_indices(
                waves, count=count, feature_k=(0.003, 0.008, 0.015)
            )
            self.assertEqual(len(indices), count)
            self.assertEqual(tuple(sorted(set(indices))), indices)
            if count > 1:
                self.assertEqual(
                    (indices[0], indices[-1]), (0, waves.size - 1)
                )

    def test_rate_switches_are_located_independently_of_output_mesh(self):
        """Changing event-sampling seeds keeps the same physical crossings."""

        def evaluate(epoch):
            return numpy.exp(-epoch), numpy.full(epoch.shape, 0.2)

        results = []
        for count in (9, 41):
            eta = numpy.linspace(0.0, 4.0, count)
            results.append(
                rate_transition_eta_nodes(
                    eta,
                    *evaluate(eta),
                    numpy.asarray((0.05, 0.1)),
                    ratios=(2.0, 0.5),
                    evaluate_rates=evaluate,
                )
            )
        for root in (numpy.log(2.5), numpy.log(10.0)):
            for nodes in results:
                self.assertLess(numpy.min(abs(nodes - root)), 1e-12)
        numpy.testing.assert_allclose(
            results[0], results[1], atol=1e-12, rtol=0
        )
        self.assertEqual(results[0].size, 2)
        with self.assertRaises(ValueError):
            rate_transition_eta_nodes(
                eta,
                *evaluate(eta),
                numpy.asarray((0.1,)),
                ratios=(-1.0,),
                evaluate_rates=evaluate,
            )

    def test_feature_sampling_resolves_localized_and_aliased_rates(self):
        """Measured profiles reveal features invisible to the seed mesh."""

        eta = numpy.linspace(0.0, 1.0, 4097)
        profiles = {
            "opacity": numpy.exp(-(((eta - 0.371) / 0.005) ** 2)),
            "oscillatory": 0.5 + 0.5 * numpy.sin(64 * numpy.pi * eta),
        }
        scales = {name: numpy.ones(eta.size) for name in profiles}
        resolved = resolve_feature_eta_grid(
            eta,
            numpy.linspace(0.0, 1.0, 9),
            profiles=profiles,
            scales=scales,
            relative_tolerance=0.002,
        )
        self.assertEqual(resolved[0], eta[0])
        self.assertEqual(resolved[-1], eta[-1])
        self.assertLess(resolved.size, eta.size // 2)
        for values in profiles.values():
            approximation = numpy.interp(
                eta, resolved, numpy.interp(resolved, eta, values)
            )
            self.assertLessEqual(numpy.max(abs(approximation - values)), 0.002)
        with self.assertRaises(ValueError):
            resolve_feature_eta_grid(
                eta,
                eta[[0, -1]],
                profiles=profiles,
                scales={name: numpy.zeros(eta.size) for name in profiles},
                relative_tolerance=0.002,
            )
        with self.assertRaises(ValueError):
            resolve_feature_eta_grid(
                eta[::-1],
                eta[[0, -1]],
                profiles=profiles,
                scales=scales,
                relative_tolerance=0.002,
            )

    def test_normalized_history_convergence_matches_physical_histories(self):
        """Preserve dense samples, anchors and both norms with mixed scales."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        coarse_eta = numpy.array([0.0, 0.4, 1.0])
        fine_eta = numpy.array([0.0, 0.2, 0.4, 0.7, 1.0])
        coarse = {"x": numpy.array([-1.0, 0.5, 2.0])}
        fine = {"x": numpy.array([-1.0, -0.1, 0.6, 1.2, 2.0])}
        normalized_coarse = NormalizedHistories(
            {"x": coarse["x"] / 2.0}, [2.0]
        )
        normalized_fine = NormalizedHistories({"x": fine["x"] * 4.0}, [0.25])
        for norm in ("local", "history_amplitude"):
            with self.subTest(norm=norm):
                options = dict(
                    relative_tolerance=0.03,
                    absolute_tolerance=1e-12,
                    relative_scale=norm,
                    feature_eta={"start": 0.0, "middle": 0.35, "end": 1.0},
                )
                reference = estimate_history_convergence(
                    coarse_eta, coarse, fine_eta, fine, **options
                )
                for left, right in (
                    (normalized_coarse, fine),
                    (coarse, normalized_fine),
                    (normalized_coarse, normalized_fine),
                ):
                    result = estimate_history_convergence(
                        coarse_eta, left, fine_eta, right, **options
                    )
                    self.assertEqual(result.converged, reference.converged)
                    self.assertEqual(
                        result.worst_history, reference.worst_history
                    )
                    self.assertEqual(
                        result.sample_count, reference.sample_count
                    )
                    self.assertAlmostEqual(
                        result.relative_error,
                        reference.relative_error,
                        places=14,
                    )
                    self.assertAlmostEqual(
                        result.absolute_error,
                        reference.absolute_error,
                        places=14,
                    )
                    self.assertAlmostEqual(
                        result.local_relative_error,
                        reference.local_relative_error,
                        places=14,
                    )
                    self.assertAlmostEqual(
                        result.worst_eta, reference.worst_eta, places=14
                    )
                    for anchor in options["feature_eta"]:
                        self.assertAlmostEqual(
                            result.anchor_absolute_errors[anchor],
                            reference.anchor_absolute_errors[anchor],
                            places=14,
                        )
                        self.assertAlmostEqual(
                            result.anchor_relative_errors[anchor],
                            reference.anchor_relative_errors[anchor],
                            places=14,
                        )

    def test_normalized_convergence_reuses_grid_searches_across_states(self):
        """The number of physical-grid searches must not grow with states."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        coarse_eta = numpy.linspace(0.0, 1.0, 17)
        fine_eta = numpy.linspace(0.0, 1.0, 33)

        def compare(state_count):
            coarse = NormalizedHistories(
                {
                    f"x{index}": numpy.sin(coarse_eta)
                    for index in range(state_count)
                },
                numpy.full(state_count, 1.0e-100),
            )
            fine = NormalizedHistories(
                {
                    f"x{index}": numpy.sin(fine_eta)
                    for index in range(state_count)
                },
                numpy.full(state_count, 1.0e-100),
            )
            with mock.patch.object(
                numpy, "searchsorted", wraps=numpy.searchsorted
            ) as searches:
                result = estimate_history_convergence(
                    coarse_eta,
                    coarse,
                    fine_eta,
                    fine,
                    relative_tolerance=0.01,
                    absolute_tolerance=1.0e-110,
                    relative_scale="history_amplitude",
                )
            self.assertTrue(result.converged)
            return searches.call_count

        self.assertLessEqual(compare(64), compare(1))

    def test_normalized_history_convergence_detects_rounded_subnormals(self):
        """A rounded raw comparison must not hide an over-tolerance error."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        grid = numpy.array([0.0, 1.0, 2.0])
        coarse = NormalizedHistories({"x": [1.49, 1.49, 1.49]}, [tiny])
        fine = NormalizedHistories({"x": [-0.49, -0.49, -0.49]}, [tiny])
        result = estimate_history_convergence(
            grid,
            coarse,
            grid,
            fine,
            relative_tolerance=0.1,
            absolute_tolerance=tiny,
            relative_scale="history_amplitude",
        )
        rounded = estimate_history_convergence(
            grid,
            {"x": coarse["x"].as_float()},
            grid,
            {"x": fine["x"].as_float()},
            relative_tolerance=0.1,
            absolute_tolerance=tiny,
            relative_scale="history_amplitude",
        )
        self.assertTrue(rounded.converged)
        self.assertFalse(result.converged)
        self.assertGreater(result.relative_error, 1.0)
        self.assertEqual(result.worst_history, "x")
        self.assertGreater(result.anchor_relative_errors["early"], 1.0)

        below_coarse = NormalizedHistories({"x": [0.25] * 3}, [tiny])
        below_fine = NormalizedHistories({"x": [0.5] * 3}, [tiny])
        below = estimate_history_convergence(
            grid,
            below_coarse,
            grid,
            below_fine,
            relative_tolerance=0.1,
            absolute_tolerance=0.0,
            relative_scale="history_amplitude",
        )
        self.assertEqual(below.absolute_error, 0.0)
        self.assertAlmostEqual(below.relative_error, 0.5)
        self.assertFalse(below.converged)

    def test_normalized_convergence_matches_exact_subnormal_oracle(self):
        """Use rational interpolation to check tiny dense-grid errors."""

        from fractions import Fraction

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        coarse_grid = numpy.array([0.0, 0.5, 1.0])
        fine_grid = numpy.array([0.0, 0.25, 0.75, 1.0])
        coarse_values = numpy.array([0.25, 1.0, -0.5])
        fine_values = numpy.array([-0.5, 0.125, 0.75, 0.5])
        coarse = NormalizedHistories({"x": coarse_values}, [tiny])
        fine = NormalizedHistories({"x": fine_values}, [2.0 * tiny])
        anchor_eta = {"early": 0.25, "recombination": 0.5, "late": 0.75}

        def fractions(values):
            return [Fraction.from_float(float(value)) for value in values]

        coarse_nodes = fractions(coarse_grid)
        fine_nodes = fractions(fine_grid)
        tiny_fraction = Fraction.from_float(float(tiny))
        coarse_exact = [
            value * tiny_fraction for value in fractions(coarse_values)
        ]
        fine_exact = [
            value * 2 * tiny_fraction for value in fractions(fine_values)
        ]
        anchors = {
            name: Fraction.from_float(value)
            for name, value in anchor_eta.items()
        }
        common = sorted(
            set(coarse_nodes + fine_nodes + list(anchors.values()))
        )
        dense = sorted(
            set(
                common
                + [
                    (left + right) / 2
                    for left, right in zip(common, common[1:])
                ]
            )
        )

        def interpolate(nodes, values, coordinate):
            index = min(
                next(
                    (
                        i
                        for i in range(len(nodes) - 1)
                        if coordinate <= nodes[i + 1]
                    ),
                    len(nodes) - 2,
                ),
                len(nodes) - 2,
            )
            fraction = (coordinate - nodes[index]) / (
                nodes[index + 1] - nodes[index]
            )
            return (
                values[index] + (values[index + 1] - values[index]) * fraction
            )

        coarse_samples = [
            interpolate(coarse_nodes, coarse_exact, point) for point in dense
        ]
        fine_samples = [
            interpolate(fine_nodes, fine_exact, point) for point in dense
        ]
        amplitude = max(abs(value) for value in coarse_samples + fine_samples)
        local_floor = amplitude * Fraction.from_float(1.0e-8)
        differences = [
            abs(coarse_value - fine_value)
            for coarse_value, fine_value in zip(coarse_samples, fine_samples)
        ]
        local = [
            difference / max(abs(coarse_value), abs(fine_value), local_floor)
            for difference, coarse_value, fine_value in zip(
                differences, coarse_samples, fine_samples
            )
        ]
        for mode in ("local", "history_amplitude"):
            with self.subTest(mode=mode):
                result = estimate_history_convergence(
                    coarse_grid,
                    coarse,
                    fine_grid,
                    fine,
                    relative_tolerance=0.1,
                    absolute_tolerance=0.0,
                    relative_scale=mode,
                    feature_eta=anchor_eta,
                )
                ratios = (
                    local
                    if mode == "local"
                    else [d / amplitude for d in differences]
                )
                peak = max(range(len(dense)), key=lambda index: ratios[index])
                self.assertAlmostEqual(
                    result.relative_error, float(ratios[peak]), places=14
                )
                self.assertAlmostEqual(
                    result.local_relative_error, float(max(local)), places=14
                )
                self.assertEqual(result.worst_eta, float(dense[peak]))
                self.assertEqual(result.sample_count, len(dense))
                self.assertFalse(result.converged)
                for name, coordinate in anchors.items():
                    index = dense.index(coordinate)
                    self.assertAlmostEqual(
                        result.anchor_relative_errors[name],
                        float(ratios[index]),
                        places=14,
                    )

    def test_normalized_convergence_preserves_threshold_and_zero_cases(self):
        """Keep decisions exact around the reported relative-error limit."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        grid = numpy.array([0.0, 1.0, 2.0])
        coarse = NormalizedHistories(
            {"tiny": [0.75] * 3, "zero": [0.0] * 3}, [tiny, 1.0]
        )
        fine = NormalizedHistories(
            {"tiny": [0.5] * 3, "zero": [0.0] * 3}, [tiny, 1.0]
        )
        options = dict(absolute_tolerance=0.0, relative_scale="local")
        measured = estimate_history_convergence(
            grid, coarse, grid, fine, relative_tolerance=0.0, **options
        )
        self.assertAlmostEqual(measured.relative_error, 1.0 / 3.0)
        for tolerance, expected in (
            (numpy.nextafter(measured.relative_error, 0.0), False),
            (measured.relative_error, True),
            (numpy.nextafter(measured.relative_error, 1.0), True),
        ):
            with self.subTest(tolerance=tolerance):
                result = estimate_history_convergence(
                    grid,
                    coarse,
                    grid,
                    fine,
                    relative_tolerance=tolerance,
                    **options,
                )
                self.assertEqual(result.converged, expected)
                self.assertEqual(
                    result.relative_error, measured.relative_error
                )

    def test_normalized_history_convergence_interpolates_before_rounding(self):
        """An amplified fractional endpoint survives between-grid sampling."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        coarse_grid = numpy.array([0.0, 1.0])
        fine_grid = numpy.array([0.0, 0.5, 1.0])
        coarse = NormalizedHistories({"x": [0.0, tiny]}, [1e300])
        endpoint = tiny * 1e300
        fine = {"x": [0.0, endpoint / 2.0, endpoint]}
        result = estimate_history_convergence(
            coarse_grid,
            coarse,
            fine_grid,
            fine,
            relative_tolerance=1e-8,
            absolute_tolerance=1e-35,
            relative_scale="history_amplitude",
            feature_eta={"midpoint": 0.5},
        )
        self.assertTrue(result.converged)
        self.assertLess(result.anchor_absolute_errors["midpoint"], 1e-35)

    def test_normalized_history_convergence_checks_column_shape(self):
        """A mixed comparison still requires the declared physical grid."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        with self.assertRaisesRegex(ValueError, "does not match"):
            estimate_history_convergence(
                numpy.array([0.0, 1.0, 2.0]),
                NormalizedHistories({"x": [1.0, 2.0]}, [1.0]),
                numpy.array([0.0, 1.0, 2.0]),
                {"x": [1.0, 1.0, 1.0]},
                relative_tolerance=0.1,
                absolute_tolerance=1e-12,
            )

    def test_amplitude_norm_handles_zeros_without_hiding_tiny_state_errors(
        self,
    ):
        """A shifted zero is bounded by its own state, never another state."""

        eta = numpy.linspace(0.0, 2.0 * numpy.pi, 257)
        fine = numpy.sin(eta)
        arguments = {
            "coarse_eta": eta,
            "coarse_histories": {"wave": numpy.sin(eta + 0.001)},
            "fine_eta": eta,
            "fine_histories": {"wave": fine},
            "relative_tolerance": 0.01,
            "absolute_tolerance": 1e-30,
        }
        pointwise = estimate_history_convergence(**arguments)
        physical = estimate_history_convergence(
            **arguments, relative_scale="history_amplitude"
        )
        self.assertFalse(pointwise.converged)
        self.assertTrue(physical.converged)
        self.assertLess(physical.relative_error, 0.002)
        self.assertGreater(physical.local_relative_error, 0.9)
        for estimate in (pointwise, physical):
            self.assertAlmostEqual(
                estimate.relative_error,
                estimate.worst_absolute_error
                / estimate.worst_normalization_scale,
            )
        tiny = 1e-20 * fine
        arguments["coarse_histories"]["tiny"] = 1.2 * tiny
        arguments["fine_histories"]["tiny"] = tiny
        changed = estimate_history_convergence(
            **arguments, relative_scale="history_amplitude"
        )
        self.assertFalse(changed.converged)
        self.assertGreater(changed.relative_error, 0.15)
        with self.assertRaises(ValueError):
            estimate_history_convergence(**arguments, relative_scale="unknown")

    def test_amplitude_norm_rejects_between_anchor_spikes(self):
        """Global state normalization still tests every physical interval."""

        eta = numpy.linspace(0.0, 1.0, 65)
        fine = numpy.ones(65)
        fine[19] += 0.1
        estimate = estimate_history_convergence(
            eta,
            {"state": numpy.ones(65)},
            eta,
            {"state": fine},
            relative_tolerance=0.01,
            absolute_tolerance=1e-12,
            relative_scale="history_amplitude",
        )
        self.assertFalse(estimate.converged)
        self.assertGreater(estimate.relative_error, 0.09)

    def test_history_tolerances_apply_to_each_state_independently(self):
        """A tiny absolute error cannot combine with another state's scale."""

        eta = numpy.linspace(0.0, 1.0, 9)
        estimate = estimate_history_convergence(
            eta,
            {"large": numpy.ones(9), "tiny": numpy.full(9, 5e-15)},
            eta,
            {"large": numpy.full(9, 1.001), "tiny": numpy.full(9, 1e-15)},
            relative_tolerance=0.01,
            absolute_tolerance=1e-12,
            relative_scale="history_amplitude",
        )
        self.assertGreater(estimate.absolute_error, 1e-12)
        self.assertLess(estimate.relative_error, 0.002)
        self.assertTrue(estimate.converged)
        self.assertAlmostEqual(estimate.local_relative_error, 0.004)

    def test_history_failure_retains_its_own_absolute_error_and_scale(self):
        """The worst relative history need not own the global absolute peak."""

        eta = numpy.asarray((0.0, 1.0, 2.0))
        estimate = estimate_history_convergence(
            eta,
            {
                "large": numpy.asarray((100.0, 100.0, 100.0)),
                "small": numpy.asarray((0.8, 0.8, 0.8)),
            },
            eta,
            {
                "large": numpy.asarray((100.0, 101.0, 100.0)),
                "small": numpy.asarray((0.8, 1.0, 0.8)),
            },
            relative_tolerance=0.05,
            absolute_tolerance=1e-12,
            relative_scale="history_amplitude",
        )
        self.assertFalse(estimate.converged)
        self.assertEqual(estimate.worst_history, "small")
        self.assertEqual(estimate.worst_eta, 1.0)
        self.assertEqual(estimate.absolute_error, 1.0)
        self.assertAlmostEqual(estimate.worst_absolute_error, 0.2)
        self.assertEqual(estimate.worst_normalization_scale, 1.0)
        self.assertAlmostEqual(estimate.relative_error, 0.2)

    def test_public_symbols_are_exposed(self) -> None:
        """The adaptive module keeps its control and diagnostic API stable."""

        self.assertTrue(callable(estimate_convergence))
        self.assertTrue(callable(phase_aware_eta_grid))
        self.assertTrue(callable(phase_aware_k_grid))
        self.assertTrue(callable(phase_aware_k_grid_requirements))
        self.assertTrue(callable(phase_aware_k_grid_status))
        self.assertTrue(callable(nested_phase_aware_k_grid))
        self.assertTrue(callable(informative_k_indices))
        self.assertTrue(callable(physical_history_anchors))
        self.assertTrue(callable(require_convergence))
        self.assertTrue(callable(resolve_adaptive_controls))
        self.assertEqual(
            AdaptiveControls.__name__,
            "AdaptiveControls",
        )
        self.assertEqual(
            ConvergenceEstimate.__name__,
            "ConvergenceEstimate",
        )
        self.assertEqual(
            HistoryConvergence.__name__,
            "HistoryConvergence",
        )
        self.assertTrue(callable(estimate_history_convergence))

    def test_controls_resolve_the_three_refinement_surfaces(self) -> None:
        """Transfer, source, and projection sections resolve independently."""

        controls = resolve_adaptive_controls(
            {
                "adaptive_transfer": {
                    "minimum_nodes": 8,
                    "maximum_nodes": 24,
                    "relative_tolerance": 0.1,
                },
                "adaptive_source": {
                    "minimum_nodes": 12,
                    "maximum_nodes": 48,
                },
                "adaptive_projection": {
                    "relative_tolerance": 0.2,
                },
                "phase_points_per_cycle": 6,
            },
            base_k_nodes=8,
            base_eta_nodes=12,
        )

        self.assertTrue(controls.transfer_enabled)
        self.assertTrue(controls.source_enabled)
        self.assertTrue(controls.projection_enabled)
        self.assertEqual(controls.transfer_maximum_nodes, 24)
        self.assertEqual(controls.source_maximum_nodes, 48)
        self.assertEqual(controls.phase_points_per_cycle, 6.0)

    def test_controls_resolve_scalar_evolution_bounds(self) -> None:
        """Scalar evolution refinement keeps explicit node bounds."""

        controls = resolve_adaptive_controls(
            {
                "adaptive_evolution": {
                    "minimum_nodes": 64,
                    "maximum_nodes": 256,
                    "relative_tolerance": 1.0e-2,
                }
            },
            base_k_nodes=8,
            base_eta_nodes=128,
            base_evolution_nodes=128,
        )
        self.assertTrue(controls.evolution_enabled)
        self.assertEqual(controls.evolution_minimum_nodes, 64)
        self.assertEqual(controls.evolution_maximum_nodes, 256)
        self.assertEqual(controls.evolution_validation_mode_count, 3)
        self.assertAlmostEqual(controls.evolution_relative_tolerance, 1.0e-2)

    def test_los_phase_controls_resolve_explicit_bounded_grid(self) -> None:
        """LOS phase controls preserve explicit minimum and maximum nodes."""

        controls = resolve_los_quadrature_controls(
            {
                "los_phase_quadrature": {
                    "minimum_nodes": 512,
                    "maximum_nodes": 2048,
                    "phase_points_per_cycle": 4,
                }
            },
            base_eta_nodes=192,
        )

        self.assertIsInstance(controls, LOSQuadratureControls)
        self.assertTrue(controls.enabled)
        self.assertEqual(controls.minimum_nodes, 512)
        self.assertEqual(controls.maximum_nodes, 2048)
        self.assertEqual(controls.phase_points_per_cycle, 4.0)

    def test_los_phase_controls_are_disabled_without_declaration(self) -> None:
        """Low-resolution contracts do not inherit a hidden LOS multiplier."""

        controls = resolve_los_quadrature_controls({}, base_eta_nodes=192)

        self.assertFalse(controls.enabled)
        self.assertEqual(controls.minimum_nodes, 0)
        self.assertEqual(controls.maximum_nodes, 0)

    def test_los_phase_cap_preserves_configured_history_bound(self) -> None:
        """A configured phase cap remains authoritative for dense histories."""

        controls = resolve_los_quadrature_controls(
            {
                "los_phase_quadrature": {
                    "minimum_nodes": 512,
                    "maximum_nodes": 2048,
                    "phase_points_per_cycle": 4,
                }
            },
            base_eta_nodes=3000,
        )

        self.assertEqual(controls.configured_maximum_nodes, 2048)
        self.assertEqual(controls.maximum_nodes, 2048)

    def test_phase_aware_k_grid_tracks_acoustic_and_radial_phase(self) -> None:
        """The transfer grid adds physical phase nodes within its bounds."""

        grid = phase_aware_k_grid(
            0.01,
            0.25,
            minimum_nodes=8,
            maximum_nodes=40,
            phase_points_per_cycle=8.0,
            eta_distance=14000.0,
            sound_horizon=140.0,
            anchors=(0.05, 0.1),
        )

        self.assertGreaterEqual(grid.size, 8)
        self.assertLessEqual(grid.size, 40)
        self.assertTrue(numpy.all(numpy.diff(grid) > 0.0))
        self.assertAlmostEqual(float(grid[0]), 0.01)
        self.assertAlmostEqual(float(grid[-1]), 0.25)
        self.assertTrue(numpy.any(numpy.isclose(grid, 0.05)))
        self.assertTrue(numpy.any(numpy.isclose(grid, 0.1)))

    def test_phase_aware_k_grid_fills_duplicate_optional_nodes(self) -> None:
        """Duplicate optional nodes cannot violate the minimum budget."""

        grid = phase_aware_k_grid(
            1.0e-5,
            0.30,
            minimum_nodes=1024,
            maximum_nodes=1024,
            phase_points_per_cycle=8.0,
            eta_distance=14000.0,
            sound_horizon=140.0,
        )

        self.assertEqual(grid.size, 1024)
        self.assertTrue(numpy.all(numpy.isfinite(grid)))
        self.assertTrue(numpy.all(numpy.diff(grid) > 0.0))
        self.assertAlmostEqual(float(grid[0]), 1.0e-5)
        self.assertAlmostEqual(float(grid[-1]), 0.30)

    def test_nested_phase_grid_preserves_base_nodes(self) -> None:
        """Projection refinement must reuse every evolved base mode."""

        base = numpy.asarray((0.01, 0.05, 0.10, 0.25), dtype=float)
        refined = nested_phase_aware_k_grid(
            base,
            maximum_nodes=12,
            phase_points_per_cycle=8.0,
            eta_distance=5.0,
            sound_horizon=2.5,
            require_phase_resolution=True,
        )

        self.assertGreater(refined.size, base.size)
        self.assertLessEqual(refined.size, 12)
        self.assertTrue(numpy.all(numpy.diff(refined) > 0.0))
        for value in base:
            self.assertTrue(numpy.any(numpy.isclose(refined, value)))

    def test_nested_phase_grid_refines_measured_spacing_after_count_floor(
        self,
    ) -> None:
        """A clustered base ladder must refine beyond its count estimate."""

        base = numpy.concatenate(
            (numpy.linspace(0.1, 0.2, 255), numpy.asarray((1.0,)))
        )
        refined = nested_phase_aware_k_grid(
            base,
            maximum_nodes=1024,
            phase_points_per_cycle=8.0,
            eta_distance=100.0,
            sound_horizon=1.0,
            require_phase_resolution=True,
        )

        self.assertGreater(refined.size, base.size)
        self.assertLessEqual(refined.size, 1024)
        self.assertTrue(numpy.all(numpy.isin(base, refined)))
        status = phase_aware_k_grid_status(
            refined,
            phase_points_per_cycle=8.0,
            eta_distance=100.0,
            sound_horizon=1.0,
        )
        self.assertTrue(status["spacing_resolved"])
        self.assertTrue(status["resolved"])

    def test_nested_phase_grid_rejects_an_impossible_cap(self) -> None:
        """A physical phase requirement must not be silently truncated."""

        base = numpy.asarray((0.01, 0.10, 0.25), dtype=float)
        with self.assertRaisesRegex(ValueError, "node cap"):
            nested_phase_aware_k_grid(
                base,
                maximum_nodes=5,
                phase_points_per_cycle=8.0,
                eta_distance=10.0,
                sound_horizon=5.0,
                require_phase_resolution=True,
            )

    def test_phase_requirements_report_uncapped_physical_resolution(
        self,
    ) -> None:
        """Runtime evidence exposes the phase ladder's physical node need."""

        requirements = phase_aware_k_grid_requirements(
            0.01,
            0.25,
            phase_points_per_cycle=8.0,
            eta_distance=14000.0,
            sound_horizon=140.0,
        )

        self.assertGreater(
            requirements["radial_required_nodes"],
            requirements["acoustic_required_nodes"],
        )
        self.assertEqual(
            requirements["required_nodes"],
            requirements["radial_required_nodes"],
        )
        self.assertGreater(requirements["phase_step"], 0.0)

    def test_phase_status_exposes_capped_grid_as_under_resolved(
        self,
    ) -> None:
        """A bounded ladder reports its physical phase-resolution status."""

        status = phase_aware_k_grid_status(
            numpy.geomspace(0.01, 0.25, 8),
            phase_points_per_cycle=8.0,
            eta_distance=14000.0,
            sound_horizon=140.0,
        )

        self.assertFalse(bool(status["resolved"]))
        self.assertFalse(bool(status["spacing_resolved"]))
        self.assertGreater(float(status["maximum_radial_phase_step"]), 0.0)
        self.assertGreater(
            int(status["required_nodes"]),
            int(status["actual_nodes"]),
        )

    def test_phase_grid_can_reject_an_under_resolved_budget(self) -> None:
        """Production callers may reject a capped phase ladder explicitly."""

        with self.assertRaisesRegex(ValueError, "under-resolved"):
            phase_aware_k_grid(
                0.01,
                0.25,
                minimum_nodes=8,
                maximum_nodes=16,
                phase_points_per_cycle=8.0,
                eta_distance=14000.0,
                sound_horizon=140.0,
                require_phase_resolution=True,
            )

    def test_phase_aware_eta_grid_refines_visibility_and_oscillations(
        self,
    ) -> None:
        """Visibility peaks and rapid Fourier phase receive extra nodes."""

        eta = numpy.linspace(0.0, 10.0, 9)
        visibility = numpy.exp(-0.5 * numpy.square((eta - 5.0) / 0.5))
        refined = phase_aware_eta_grid(
            eta,
            visibility=visibility,
            k_max=3.0,
            minimum_nodes=9,
            maximum_nodes=48,
            phase_points_per_cycle=8.0,
        )

        self.assertGreater(refined.size, eta.size)
        self.assertLessEqual(refined.size, 48)
        self.assertTrue(numpy.all(numpy.diff(refined) > 0.0))
        self.assertTrue(numpy.any(numpy.isclose(refined, 5.0)))
        self.assertLess(
            float(numpy.max(numpy.diff(refined))),
            float(numpy.max(numpy.diff(eta))),
        )

    def test_dense_background_leaves_budget_for_phase_refinement(self) -> None:
        """A dense background cannot consume the LOS refinement budget."""

        eta = numpy.linspace(0.0, 20.0, 1001)
        visibility = numpy.exp(-0.5 * numpy.square((eta - 7.0) / 0.05))
        refined = phase_aware_eta_grid(
            eta,
            visibility=visibility,
            k_max=2.0,
            minimum_nodes=32,
            maximum_nodes=128,
            phase_points_per_cycle=8.0,
        )

        self.assertEqual(refined.size, 128)
        self.assertEqual(float(refined[0]), float(eta[0]))
        self.assertEqual(float(refined[-1]), float(eta[-1]))
        self.assertTrue(numpy.any(numpy.isclose(refined, 7.0)))
        visibility_region = refined[(refined >= 6.8) & (refined <= 7.2)]
        self.assertGreater(visibility_region.size, 3)
        self.assertLess(
            float(numpy.max(numpy.diff(visibility_region))),
            20.0 / 127.0,
        )

    def test_convergence_estimate_rejects_underresolved_result(self) -> None:
        """A strict tolerance raises a named under-resolution error."""

        estimate = estimate_convergence(
            numpy.asarray((1.0, 2.0)),
            numpy.asarray((1.0, 2.5)),
            relative_tolerance=0.01,
            absolute_tolerance=1.0e-12,
        )
        self.assertFalse(estimate.converged)
        self.assertGreater(estimate.relative_error, 0.01)
        with self.assertRaisesRegex(ValueError, "transfer refinement"):
            require_convergence(
                estimate,
                label="transfer",
                fail_on_nonconvergence=True,
            )

    def test_convergence_estimate_accepts_absolute_floor(self) -> None:
        """Tiny physical signals may pass through the absolute tolerance."""

        estimate = estimate_convergence(
            numpy.asarray((0.0, 1.0e-14)),
            numpy.asarray((0.0, 2.0e-14)),
            relative_tolerance=1.0e-6,
            absolute_tolerance=1.0e-12,
        )
        self.assertTrue(estimate.converged)

    def test_history_convergence_checks_physical_anchor_regions(self) -> None:
        """State histories compare independently at all declared anchors."""

        coarse_eta = numpy.asarray((0.0, 0.5, 1.0))
        fine_eta = numpy.linspace(0.0, 1.0, 9)
        coarse = {"theta": numpy.square(coarse_eta)}
        fine = {"theta": numpy.square(fine_eta) + 2.0e-2}
        estimate = estimate_history_convergence(
            coarse_eta,
            coarse,
            fine_eta,
            fine,
            relative_tolerance=1.0e-2,
            absolute_tolerance=1.0e-12,
        )
        self.assertEqual(
            set(estimate.anchor_relative_errors),
            {"early", "recombination", "late"},
        )
        self.assertFalse(estimate.converged)
        self.assertGreater(estimate.sample_count, fine_eta.size)
        with self.assertRaisesRegex(ValueError, "history refinement"):
            require_convergence(
                ConvergenceEstimate(
                    absolute_error=estimate.absolute_error,
                    relative_error=estimate.relative_error,
                    converged=estimate.converged,
                ),
                label="history refinement",
                fail_on_nonconvergence=True,
            )

    def test_history_convergence_rejects_spikes_between_named_anchors(
        self,
    ) -> None:
        """A localized fine-grid source spike cannot hide between anchors."""

        coarse_eta = numpy.asarray((0.0, 0.5, 1.0))
        fine_eta = numpy.linspace(0.0, 1.0, 9)
        coarse = {"source": numpy.zeros(coarse_eta.size)}
        fine_values = numpy.zeros(fine_eta.size)
        fine_values[2] = 1.0
        fine = {"source": fine_values}

        estimate = estimate_history_convergence(
            coarse_eta,
            coarse,
            fine_eta,
            fine,
            relative_tolerance=1.0e-2,
            absolute_tolerance=1.0e-12,
            feature_eta={"start": 0.0, "peak": 0.5, "end": 1.0},
        )

        self.assertFalse(estimate.converged)
        self.assertGreater(estimate.relative_error, 0.9)

    def test_history_convergence_rejects_resolved_sign_reversal(self) -> None:
        """A physical sign reversal near a zero receives a finite error."""

        eta = numpy.linspace(0.0, 1.0, 17)
        coarse = {"source": eta - 0.5}
        fine = {"source": 0.5 - eta}

        estimate = estimate_history_convergence(
            eta,
            coarse,
            eta,
            fine,
            relative_tolerance=1.0e-2,
            absolute_tolerance=1.0e-12,
        )

        self.assertFalse(estimate.converged)
        self.assertTrue(numpy.isfinite(estimate.relative_error))

    def test_history_convergence_accepts_a_resolved_dense_control(
        self,
    ) -> None:
        """Independent dense histories pass when their full surfaces agree."""

        coarse_eta = numpy.linspace(0.0, 1.0, 33)
        fine_eta = numpy.linspace(0.0, 1.0, 65)
        coarse = {"source": numpy.sin(2.0 * numpy.pi * coarse_eta)}
        fine = {"source": numpy.sin(2.0 * numpy.pi * fine_eta)}

        estimate = estimate_history_convergence(
            coarse_eta,
            coarse,
            fine_eta,
            fine,
            relative_tolerance=1.0e-2,
            absolute_tolerance=1.0e-12,
        )

        self.assertTrue(estimate.converged)
        self.assertLess(estimate.relative_error, 1.0e-2)

    def test_physical_features_and_nested_coarse_grid_are_distinct(
        self,
    ) -> None:
        """Feature sampling preserves endpoints without an identical grid."""

        eta = numpy.linspace(0.0, 10.0, 33)
        visibility = numpy.exp(-numpy.square((eta - 4.0) / 0.5))
        interaction = numpy.exp(8.0 - eta)
        anchors = physical_history_anchors(
            eta,
            visibility=visibility,
            interaction_rate=interaction,
        )
        indices = nested_coarse_indices(eta, feature_eta=anchors)

        self.assertEqual(anchors["integration_start"], 0.0)
        self.assertEqual(anchors["integration_end"], 10.0)
        self.assertLess(indices.size, eta.size)
        self.assertEqual(int(indices[0]), 0)
        self.assertEqual(int(indices[-1]), eta.size - 1)

    def test_informative_k_modes_cover_endpoints_and_features(self) -> None:
        """Validation modes include the physical k surface, not fractions."""

        k_values = numpy.geomspace(1.0e-4, 0.4, 100)
        indices = informative_k_indices(
            k_values,
            count=7,
            feature_k=(0.01, 0.1),
        )

        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 99)
        self.assertEqual(len(indices), 7)

    def test_nonconvergence_error_retains_failed_products(self) -> None:
        """Adaptive failures expose typed machine-readable product context."""

        estimate = ConvergenceEstimate(1.0, 1.0, False)
        with self.assertRaises(AdaptiveNonConvergenceError) as raised:
            require_convergence(
                estimate,
                label="source-history",
                fail_on_nonconvergence=True,
            )

        self.assertEqual(raised.exception.label, "source-history")
        self.assertEqual(
            raised.exception.failed_products,
            ("source-history",),
        )
        diagnostic = classify_exception(raised.exception).diagnostic()
        self.assertEqual(diagnostic["category"], "convergence_failure")
        self.assertEqual(
            diagnostic["context"]["failed_products"],
            ("source-history",),
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
