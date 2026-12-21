"""Focused tests for the declared CMB evolution module."""

import ast
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.linalg import expm

from copernican.lib.likelihoods.cmb.runtime import (
    adaptive,
    background,
    cache,
    evolution,
)
from copernican.lib.perturbation_contract import compile_perturbation_contract
from tests.copernican.lib.test_perturbation_contract import (
    _scalar_metadata_only_contract,
)


def _compiled_graph_fixture():
    """Return one small declared graph with compiled expression entries."""

    contract = {
        "contract_version": 2,
        "gauge": "conformal_newtonian",
        "variables": {
            "delta_x": {"kind": "density_contrast"},
            "theta_x": {"kind": "velocity_divergence"},
            "phi_aux": {"kind": "metric_potential_phi"},
            "psi_aux": {"kind": "metric_potential_psi"},
        },
        "derived": {
            "density_drive": {"expression": "delta_x + phi_aux"},
        },
        "equations": {
            "continuity_x": {
                "lhs": {
                    "kind": "derivative",
                    "variable": "delta_x",
                    "wrt": "tau",
                    "order": 1,
                },
                "rhs": "-theta_x + phi_aux",
                "role": "continuity",
            },
            "euler_x": {
                "lhs": {
                    "kind": "derivative",
                    "variable": "theta_x",
                    "wrt": "tau",
                    "order": 1,
                },
                "rhs": "-Hconf * theta_x + k * psi_aux",
                "role": "euler",
            },
        },
        "constraints": {
            "poisson_phi": {
                "target": "phi_aux",
                "expression": "0.25 * delta_x",
                "role": "constraint",
            }
        },
        "closures": {
            "psi_equals_phi": {
                "target": "psi_aux",
                "expression": "phi_aux",
                "role": "closure",
            }
        },
        "sources": {
            "monopole_source": {
                "expression": "visibility * density_drive",
                "role": "monopole",
            }
        },
        "observables": {
            "temperature": {
                "kind": "transfer_component",
                "projection": "line_of_sight_temperature",
                "source_terms": {"monopole": "monopole_source"},
            },
            "TT": {
                "kind": "angular_power_spectrum",
                "primary": "temperature",
                "secondary": "temperature",
            },
        },
        "initial_conditions": {
            "delta_seed": {
                "target": {
                    "variable": "delta_x",
                    "wrt": "tau",
                    "order": 0,
                },
                "expression": "seed",
            },
            "theta_seed": {
                "target": {
                    "variable": "theta_x",
                    "wrt": "tau",
                    "order": 0,
                },
                "expression": "0.1 * seed",
            },
        },
        "boundary_conditions": {},
        "numerics": {},
        "validity": {"regimes": ["linear"]},
    }
    return compile_perturbation_contract(
        contract,
        model_name="TemplateModel",
        parameter_names=("seed",),
        latex_names=("seed",),
        background_reference_names=("Hconf", "k", "seed", "visibility"),
    )


class EvolutionModuleTestCase(unittest.TestCase):
    """Exercise declared evolution helpers directly."""

    def test_nonuniform_gradient_preserves_scalar_stencil(self):
        """Every vectorized interior derivative matches scalar arithmetic."""

        rng = numpy.random.default_rng(154)
        for size in (2, 3, 17, 7017):
            with self.subTest(size=size):
                grid = numpy.cumsum(rng.uniform(0.01, 0.9, size))
                samples = numpy.sin(grid * 0.031) + rng.normal(
                    0.0, 0.001, size
                )
                actual = evolution._nonuniform_gradient(samples, grid)
                steps = numpy.diff(grid)
                if size == 2:
                    slope = (samples[1] - samples[0]) / steps[0]
                    numpy.testing.assert_array_equal(actual, [slope, slope])
                    continue
                expected = []
                for index in range(1, size - 1):
                    left = float(steps[index - 1])
                    right = float(steps[index])
                    span = left + right
                    expected.append(
                        -right * samples[index - 1] / (left * span)
                        + (right - left) * samples[index] / (left * right)
                        + left * samples[index + 1] / (right * span)
                    )
                numpy.testing.assert_array_equal(actual[1:-1], expected)

    def test_rk_records_the_next_interval_activation_at_boundaries(self):
        """Retain the new active mask when a fast manifold switches."""

        eta = numpy.arange(4.0)
        initial = numpy.zeros((2, 1))
        required = numpy.array([[1, 4, 1], [4, 1, 4]])
        active = numpy.array([[True, False, True], [False, True, False]])
        expected_masks = numpy.array(
            [[True, False], [False, True], [True, False], [True, False]]
        )
        expected_history = numpy.array(
            [[[1.0], [1.0], [2.0], [3.0]], [[0.0], [1.0], [1.0], [1.0]]]
        )

        def rhs(states, *, step_index, blend, active):
            del step_index, blend, active
            return numpy.zeros_like(states)

        for split_ratio in (None, 1.0):
            with self.subTest(split_interval_ratio=split_ratio):
                seen = []

                def record(states, *, step_index, blend, active):
                    del step_index, blend
                    seen.append(active.copy())
                    return states + active[:, numpy.newaxis]

                histories, final, _ = evolution._integrate_batched_rk4(
                    initial,
                    eta,
                    required_substeps=required,
                    active_intervals=active,
                    rhs=rhs,
                    record_step=record,
                    split_interval_ratio=split_ratio,
                )
                numpy.testing.assert_array_equal(seen, expected_masks)
                numpy.testing.assert_array_equal(histories, expected_history)
                numpy.testing.assert_array_equal(
                    final, expected_history[:, -1]
                )

    def test_projected_rk_needs_independently_spaced_reference(self):
        """Detect cumulative drift and aliased forcing on a third grid."""

        def integrate(intervals, oscillatory):
            eta = numpy.linspace(0.0, 2.0, intervals + 1)

            def rhs(states, *, step_index, blend, active):
                del active
                time = eta[step_index] + blend * (
                    eta[step_index + 1] - eta[step_index]
                )
                derivative = (
                    numpy.cos(160 * numpy.pi * time)
                    if oscillatory
                    else -2 * states[0, 0]
                )
                return numpy.array([[derivative, 0.0]])

            def project(states, *, active, **kwargs):
                del kwargs
                result = states.copy()
                result[active] = states[active].mean(axis=1)[:, None]
                return result

            histories, _, _ = evolution._integrate_batched_rk4(
                numpy.zeros((1, 2)) if oscillatory else numpy.ones((1, 2)),
                eta,
                required_substeps=numpy.ones((1, intervals), dtype=int),
                active_intervals=numpy.ones((1, intervals), dtype=bool),
                rhs=rhs,
                post_step=project,
                record_step=project,
            )
            return eta, histories[0, :, 0]

        for oscillatory in (False, True):
            with self.subTest(oscillatory=oscillatory):
                eta, candidate = integrate(20, oscillatory)
                reference_eta, reference = integrate(60, oscillatory)
                exact = (
                    numpy.sin(160 * numpy.pi * eta) / (320 * numpy.pi)
                    if oscillatory
                    else numpy.exp(-eta)
                )
                self.assertGreater(numpy.max(abs(candidate - exact)), 0.01)
                comparison = adaptive.estimate_history_convergence(
                    eta,
                    {"signal": candidate},
                    reference_eta,
                    {"signal": reference},
                    relative_tolerance=0.01,
                    absolute_tolerance=1.0e-12,
                    relative_scale="history_amplitude",
                )
                self.assertFalse(comparison.converged)

    def test_rk_checkpoint_restores_split_history_and_work(self):
        """An interrupted split schedule resumes with identical raw work."""

        import inspect
        import tempfile

        from copernican.lib.likelihoods.cmb.durable_history import (
            DurableHistories,
            RKCheckpoint,
        )

        eta = numpy.linspace(0.0, 1.0, 9)
        initial = numpy.array([[1.0, 0.2], [0.7, -0.1]])
        required = numpy.ones((2, 8), dtype=int)
        required[:, 2] = (1, 4)
        required[:, 5] = (8, 1)
        active = numpy.ones((2, 8), dtype=bool)
        calls = []
        checkpoint_callers = []

        def rate(states, *, step_index, blend, active):
            del states, active
            return numpy.array([2.0, 4.0]) * (1 + 0.1 * (step_index + blend))

        def rhs(states, *, step_index, blend, active):
            damping = rate(
                states, step_index=step_index, blend=blend, active=active
            )
            del active
            calls.append(step_index)
            return numpy.column_stack(
                (
                    states[:, 1],
                    -states[:, 0] * (1 + step_index + blend)
                    - damping * states[:, 1],
                )
            )

        def collision(states, *, step_index, blend, dt, active):
            del step_index, blend
            result = states.copy()
            result[:, 0] *= numpy.where(active, numpy.exp(-0.1 * dt), 1.0)
            return result

        def record(states, *, step_index, blend, active):
            del step_index, blend, active
            return states.copy()

        options = {
            "required_substeps": required,
            "active_intervals": active,
            "rhs": rhs,
            "pre_step": collision,
            "post_step": collision,
            "record_step": record,
            "relaxation_slot": 1,
            "relaxation_rate": rate,
            "split_interval_ratio": 1.0,
        }
        uninterrupted = evolution._integrate_batched_rk4(
            initial, eta, **options
        )
        calls.clear()
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with tempfile.TemporaryDirectory() as directory:
            durable = DurableHistories(directory, identity, "cases/first")
            first = RKCheckpoint(durable, ("two-modes",), interval_seconds=0)
            original = first.record

            def interrupt(histories, interval, stats):
                original(histories, interval, stats)
                if interval == 3:
                    checkpoint_callers.extend(
                        frame.function for frame in inspect.stack()
                    )
                    raise InterruptedError("checkpoint published")

            first.record = interrupt
            with self.assertRaisesRegex(InterruptedError, "published"):
                evolution._integrate_batched_rk4(
                    initial, eta, checkpoint=first, **options
                )
            self.assertEqual(first.saved_nodes, 4)
            self.assertIn("retain_interval", checkpoint_callers)
            calls.clear()
            resumed = RKCheckpoint(
                DurableHistories(directory, identity, "cases/resume"),
                ("two-modes",),
                interval_seconds=0,
            )
            actual = evolution._integrate_batched_rk4(
                initial, eta, checkpoint=resumed, **options
            )
            numpy.testing.assert_array_equal(actual[0], uninterrupted[0])
            numpy.testing.assert_array_equal(actual[1], uninterrupted[1])
            self.assertEqual(actual[2], uninterrupted[2])
            self.assertTrue(calls)
            self.assertGreaterEqual(min(calls), 3)

    def test_blocked_mirror_resumes_multimode_rk_and_interpolates(self):
        """A partial checkpoint and retained blocks preserve actual states."""

        from copernican.lib.likelihoods.cmb import durable_history
        from copernican.lib.likelihoods.cmb.runtime import history_store

        eta = numpy.linspace(0.0, 1.0, 9)
        initial = numpy.array([[1.0, 0.2, -0.1], [0.7, -0.1, 0.3]])
        required = numpy.ones((2, 8), dtype=int)
        required[:, 2] = (1, 4)
        required[:, 5] = (4, 1)
        options = {
            "required_substeps": required,
            "active_intervals": numpy.ones((2, 8), dtype=bool),
            "rhs": lambda states, **kwargs: -states,
            "split_interval_ratio": 1.0,
        }
        baseline = evolution._integrate_batched_rk4(initial, eta, **options)
        identity = {"physical": "a" * 64, "numerical": "b" * 64}

        @history_store.with_native_history_storage
        def interrupted(directory):
            with (
                durable_history.retain_durable_histories(
                    directory, identity, "cases/first"
                ) as durable,
                history_store.retain_source_histories(max_bytes=0),
            ):
                checkpoint = durable_history.RKCheckpoint(
                    durable, ("two-modes",), interval_seconds=0
                )
                original_record = checkpoint.record

                def stop_at_partial_block(histories, interval, stats):
                    original_record(histories, interval, stats)
                    if interval == 2:
                        mirror = history_store._native_history_mirror(
                            histories
                        )
                        self.assertEqual(mirror.filled, 1)
                        raise InterruptedError("partial block checkpoint")

                checkpoint.record = stop_at_partial_block
                with self.assertRaisesRegex(InterruptedError, "partial block"):
                    evolution._integrate_batched_rk4(
                        initial, eta, checkpoint=checkpoint, **options
                    )

        @history_store.with_native_history_storage
        def resume(directory):
            with (
                durable_history.retain_durable_histories(
                    directory, identity, "cases/resume"
                ) as durable,
                history_store.retain_source_histories(max_bytes=0) as store,
            ):
                checkpoint = durable_history.RKCheckpoint(
                    durable, ("two-modes",), interval_seconds=0
                )
                actual = evolution._integrate_batched_rk4(
                    initial, eta, checkpoint=checkpoint, **options
                )
                histories = actual[0]
                mirror = history_store._native_history_mirror(histories)
                self.assertTrue(mirror.finished)
                self.assertEqual(checkpoint.restored_intervals, 2)
                numpy.testing.assert_array_equal(histories, baseline[0])
                numpy.testing.assert_array_equal(actual[1], baseline[1])
                self.assertEqual(actual[2], baseline[2])
                target = numpy.linspace(0.0, 1.0, 15)
                with (
                    mock.patch.object(
                        evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 12
                    ),
                    mock.patch.object(
                        durable_history,
                        "_write_mapped_histories",
                        wraps=durable_history._write_mapped_histories,
                    ) as writer,
                ):
                    for mode in range(2):
                        states = {
                            f"s{column}": histories[mode, :, column]
                            for column in range(3)
                        }
                        sampled = evolution._interpolate_declared_histories(
                            eta,
                            states,
                            target,
                            native_rows=histories[mode],
                            native_columns=(0, 1, 2),
                        )
                        reference = evolution._interpolate_declared_histories(
                            eta, states, target
                        )
                        for name in states:
                            numpy.testing.assert_array_equal(
                                sampled[name], reference[name]
                            )
                        views = {
                            "eta": eta,
                            **{
                                f"state:{name}": value
                                for name, value in states.items()
                            },
                        }
                        store.set(("mode", mode), views)
                        loaded = store.get(("mode", mode))
                        for name in views:
                            self.assertEqual(
                                loaded[name].tobytes(), views[name].tobytes()
                            )
                    self.assertEqual(writer.call_count, 2)
                    self.assertTrue(
                        all(
                            call.kwargs["mirror"]
                            for call in writer.call_args_list
                        )
                    )

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "_MIRROR_BLOCK_CELLS", 12),
        ):
            interrupted(directory)
            resume(directory)

    def test_split_rejoins_independent_collision_and_relaxation_histories(
        self,
    ):
        """Four modes retain independent full states across split intervals."""

        eta = numpy.linspace(0.0, 0.6, 7)
        initial = numpy.array([[1.0, 0.1], [0.8, 0.2], [1.2, 0.3], [0.7, 0.4]])
        schedules = numpy.ones((4, 6), dtype=int)
        schedules[:, 2] = (1, 4, 16, 4)
        schedules[:, 4] = (8, 1, 4, 8)
        active = numpy.array(
            [
                [True, True, False, False, True, True],
                [True, False, False, True, True, False],
                [False, True, True, False, False, True],
                [True, True, False, True, False, False],
            ]
        )
        strengths = numpy.array([2.0, 3.0, 4.0, 5.0])
        work = []

        def callbacks(indices):
            """Build the same row-local dynamics for independent modes."""

            rates = strengths[indices]

            def rate(states, *, step_index, blend, active):
                del states, active
                return rates * (1 + 0.1 * (step_index + blend))

            def rhs(states, *, step_index, blend, active):
                damping = rate(
                    states, step_index=step_index, blend=blend, active=active
                )
                return numpy.column_stack(
                    (
                        -0.2 * states[:, 0] + states[:, 1],
                        states[:, 0] - damping * states[:, 1],
                    )
                )

            def collision(states, *, step_index, blend, dt, active):
                del step_index, blend
                states[:, 0] *= numpy.where(active, 1.0, numpy.exp(-dt))
                return states

            return rate, rhs, collision

        rate, rhs, collision = callbacks(numpy.arange(4))
        histories, _, stats = evolution._integrate_batched_rk4(
            initial,
            eta,
            required_substeps=schedules,
            active_intervals=active,
            rhs=rhs,
            pre_step=collision,
            post_step=collision,
            relaxation_slot=1,
            relaxation_rate=rate,
            split_interval_ratio=2,
            progress=lambda done, total, **unused: work.append((done, total)),
        )
        self.assertEqual(stats.split_interval_count, 2)
        self.assertEqual(stats.split_group_count, 6)
        # split_progress counts full-width evaluations without losing work.
        self.assertEqual(work[-1][0], work[-1][1])
        expected_work = 4 * sum(
            int(numpy.sum(numpy.unique(schedules[:, index])))
            for index in range(schedules.shape[1])
        )
        self.assertEqual(work[-1][1], expected_work)
        self.assertEqual(stats.rk_stage_count, expected_work)
        self.assertTrue(
            all(
                earlier[0] <= later[0]
                for earlier, later in zip(work, work[1:])
            ),
            "split_progress stays monotonic",
        )
        for index in range(4):
            rate, rhs, collision = callbacks(numpy.array([index]))
            reference = evolution._integrate_batched_rk4(
                initial[index : index + 1],
                eta,
                required_substeps=schedules[index : index + 1],
                active_intervals=active[index : index + 1],
                rhs=rhs,
                pre_step=collision,
                post_step=collision,
                relaxation_slot=1,
                relaxation_rate=rate,
            )[0]
            # selected_rhs, selected_rate, selected_step and apply must
            # preserve the independently integrated complete state history.
            self.assertTrue(
                numpy.allclose(
                    histories[index], reference[0], rtol=1e-13, atol=1e-14
                ),
                "selected_rhs, selected_rate, selected_step and apply "
                "must preserve independently evolved states",
            )

    def test_exponential_rk4_resolves_coupled_variable_stiffness(self):
        """Compare both mode rows with independently integrated stiff ODEs."""
        from scipy.integrate import solve_ivp

        eta = numpy.linspace(0.0, 2.0, 81)
        strengths = numpy.asarray((100.0, 1e6))
        initial = numpy.asarray(((1.0, 0.0), (1.0, 0.0)))

        def rate(states, *, step_index, blend, active):
            del states, active
            time = eta[step_index] + blend * (
                eta[step_index + 1] - eta[step_index]
            )
            return strengths * (1.0 + 0.8 * numpy.sin(time))

        def rhs(states, *, step_index, blend, active):
            stiffness = rate(
                states, step_index=step_index, blend=blend, active=active
            )
            return numpy.column_stack(
                (
                    -states[:, 0] + states[:, 1],
                    -stiffness * states[:, 1] + states[:, 0],
                )
            )

        _, actual, _ = evolution._integrate_batched_rk4(
            initial,
            eta,
            required_substeps=1,
            active_intervals=numpy.ones((2, len(eta) - 1), dtype=bool),
            rhs=rhs,
            relaxation_slot=1,
            relaxation_rate=rate,
        )
        for index, strength in enumerate(strengths):
            expected = solve_ivp(
                lambda time, values: (
                    -values[0] + values[1],
                    -strength * (1 + 0.8 * numpy.sin(time)) * values[1]
                    + values[0],
                ),
                (eta[0], eta[-1]),
                initial[index],
                method="Radau",
                rtol=1e-11,
                atol=1e-14,
            ).y[:, -1]
            with self.subTest(strength=strength):
                numpy.testing.assert_allclose(
                    actual[index], expected, rtol=1e-5
                )

        def zero_rate(states, **unused):
            return numpy.zeros(len(states))

        def plain_rhs(states, **unused):
            return numpy.column_stack((states[:, 1], -states[:, 0]))

        options = {
            "required_substeps": 1,
            "active_intervals": numpy.ones((2, len(eta) - 1), dtype=bool),
            "rhs": plain_rhs,
        }
        ordinary = evolution._integrate_batched_rk4(initial, eta, **options)[0]
        zero = evolution._integrate_batched_rk4(
            initial,
            eta,
            relaxation_slot=1,
            relaxation_rate=zero_rate,
            **options,
        )[0]
        numpy.testing.assert_allclose(zero, ordinary, rtol=1e-13, atol=1e-14)

    def test_relativistic_kinetic_density_has_smooth_mass_limit(self):
        """Independent moments fix normalization at every mass and epoch."""
        family = SimpleNamespace(
            momentum_grid="species_q",
            physical_role="generic",
            phase_space={
                "distribution": "maxwell_boltzmann",
                "mass_parameter": "mass",
                "temperature_ratio": "ratio",
                "relativistic_density": "early_density",
            },
        )
        perturbation_data = SimpleNamespace(
            hierarchy_families={"unrelated_species": family},
            numerics={
                "momentum_grids": {
                    "species_q": {"count": 256, "q_min": 0.0001, "q_max": 40.0}
                }
            },
            accuracy_controls={},
        )
        physical = SimpleNamespace(hubble_ratio=0.7, Omega_nu0=0.0, Tcmb_K=2.7)
        parameters = {"mass": 0.0, "ratio": 0.5, "early_density": 1e-5}
        epochs = numpy.asarray((0.001, 0.1, 1.0))
        results = []
        for mass in (0.0, 1e-10, 0.01):
            parameters["mass"] = mass
            result = evolution._declared_momentum_grid_context(
                perturbation_data,
                model_parameters=parameters,
                physical_params=physical,
                scale_factor=epochs,
            )
            density = result["momentum_grid_species_q_density_fraction"]
            temperature = 0.5 * 2.7 * 8.617333262145e-5
            expected = numpy.asarray(
                [
                    1e-5
                    * epoch**-4
                    / 6.0
                    * quad(
                        lambda momentum: momentum**2
                        * numpy.hypot(momentum, epoch * mass / temperature)
                        * numpy.exp(-momentum),
                        0.0,
                        numpy.inf,
                    )[0]
                    for epoch in epochs
                ]
            )
            numpy.testing.assert_allclose(density, expected, rtol=2e-4)
            results.append(density)
        numpy.testing.assert_allclose(results[0], results[1], rtol=1e-10)
        parameters["mass"] = 0.0
        parameters["early_density"] = 2e-5
        doubled = evolution._declared_momentum_grid_context(
            perturbation_data,
            model_parameters=parameters,
            physical_params=physical,
            scale_factor=epochs,
        )["momentum_grid_species_q_density_fraction"]
        numpy.testing.assert_allclose(doubled, 2 * results[0], rtol=1e-12)
        parameters["early_density"] = -1.0
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            evolution._declared_momentum_grid_context(
                perturbation_data,
                model_parameters=parameters,
                physical_params=physical,
                scale_factor=epochs,
            )

    def test_background_q_context_matches_full_neutrino_density_moments(self):
        """Background-only q moments preserve exact massive closure values."""
        family = SimpleNamespace(
            momentum_grid="massive_q",
            physical_role="massive_neutrino",
            phase_space={
                "distribution": "fermi_dirac",
                "mass_parameter": "mass",
                "multiplicity_parameter": "count",
                "temperature_ratio": "ratio",
                "relativistic_density": "early_density",
            },
        )
        perturbation_data = SimpleNamespace(
            hierarchy_families={"massive_species": family},
            numerics={
                "momentum_grids": {
                    "massive_q": {
                        "count": 128,
                        "q_min": 0.0001,
                        "q_max": 40.0,
                    }
                }
            },
            accuracy_controls={},
        )
        physical = SimpleNamespace(
            hubble_ratio=0.7,
            Omega_nu0=1e-3,
            Neff=3.0,
            Tcmb_K=2.7,
        )
        parameters = {
            "mass": 0.06,
            "count": 1.0,
            "num_massive_neutrinos": 1.0,
            "ratio": (4.0 / 11.0) ** (1.0 / 3.0),
            "early_density": 1e-5,
        }
        for scale in (
            0.5,
            numpy.asarray((1e-4, 1e-3, 0.01, 0.1, 0.5, 1.0)),
        ):
            with self.subTest(scale_shape=numpy.asarray(scale).shape):
                full = evolution._declared_momentum_grid_context(
                    perturbation_data,
                    model_parameters=parameters,
                    physical_params=physical,
                    scale_factor=scale,
                )
                background = evolution._declared_momentum_grid_context(
                    perturbation_data,
                    model_parameters=parameters,
                    physical_params=physical,
                    scale_factor=scale,
                    background_only=True,
                )
                for name in (
                    "massive_neutrino_density_fraction",
                    "massive_neutrino_density_today",
                    "massive_neutrino_rest_density_today",
                ):
                    numpy.testing.assert_array_equal(
                        background[name], full[name]
                    )

    def test_kinetic_law_rebinding_invalidates_only_bound_distribution(self):
        law = {
            "distribution": "maxwell_boltzmann",
            "mass_parameter": "mass",
            "temperature_ratio": "ratio",
            "density_parameter": "density",
        }
        family = SimpleNamespace(
            momentum_grid="physical_q",
            physical_role="generic",
            phase_space=law,
        )
        perturbation_data = SimpleNamespace(
            hierarchy_families={"arbitrary_label": family},
            numerics={
                "momentum_grids": {
                    "physical_q": {"count": 16, "q_min": 0.02, "q_max": 24.0}
                }
            },
            accuracy_controls={},
        )
        physical = SimpleNamespace(hubble_ratio=0.7, Omega_nu0=0.0, Tcmb_K=2.7)
        parameters = {"mass": 0.1, "ratio": 0.5, "density": 0.01}
        cache.clear_cmb_caches()
        self.addCleanup(cache.clear_cmb_caches)

        def resolve():
            return evolution._resolve_declared_momentum_grid_runtimes(
                perturbation_data,
                model_parameters=parameters,
                physical_params=physical,
            )

        first = resolve()[0]
        self.assertIs(resolve()[0], first)
        parameters["unrelated_amplitude"] = 2e-9
        self.assertIs(resolve()[0], first)
        family.phase_space = {**law, "distribution": "fermi_dirac"}
        changed = resolve()[0]
        self.assertIsNot(changed, first)
        self.assertIs(changed.points, first.points)
        q_values = first.points
        numpy.testing.assert_allclose(first.occupation, numpy.exp(-q_values))
        numpy.testing.assert_allclose(
            changed.occupation, 1 / (1 + numpy.exp(q_values))
        )
        parameters["ratio"] = 0.75
        warmer = resolve()[0]
        self.assertAlmostEqual(
            warmer.temperature_eV / changed.temperature_eV, 1.5
        )

    def test_interpolate_declared_histories_retains_normalized_values(self):
        """Interpolate moments before restoring their tiny scales."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        grid = numpy.array([0.0, 1.0, 2.0])
        target = numpy.array([0.5, 1.5])
        state = numpy.array([0.25, 0.5, 0.75])
        tiny = numpy.nextafter(0.0, 1.0)
        histories = NormalizedHistories({"x": state}, [tiny])
        actual = evolution._interpolate_declared_histories(
            grid, histories, target
        )
        expected = evolution._interpolate_declared_histories(
            grid, {"x": state}, target
        )
        self.assertIsInstance(actual, NormalizedHistories)
        numpy.testing.assert_array_equal(actual.normalized["x"], expected["x"])
        self.assertGreater(float((actual["x"] * 1.0e300).as_float()[0]), 0.0)

    def test_interpolate_normalized_histories_bounds_and_releases_storage(
        self,
    ):
        """Mapped source windows preserve every spline and close on release."""

        import gc as garbage_collector

        from copernican.lib.likelihoods.cmb.durable_history import (
            retain_durable_histories,
        )
        from copernican.lib.likelihoods.cmb.runtime import history_store
        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        grid = numpy.linspace(0.0, 3.0, 73) ** 1.2
        target = numpy.concatenate(
            (grid, numpy.linspace(grid[0], grid[-1], 181), grid[5:8])
        )[::-1]
        values = {
            "oscillating": numpy.sin(4 * grid),
            "decay": numpy.exp(-grid),
            "zero": numpy.zeros_like(grid),
        }
        tiny = numpy.nextafter(0.0, 1.0)
        histories = NormalizedHistories(values, [1.0, tiny, 0.75])
        reference = evolution._interpolate_declared_histories(
            grid, values, target
        )
        temporary_file = tempfile.TemporaryFile
        spline_factory = evolution.CubicHermiteSpline
        streams = []
        sample_sizes = []

        def open_stream(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            streams.append(stream)
            return stream

        def bounded_spline(*args, **kwargs):
            spline = spline_factory(*args, **kwargs)
            columns = args[1].shape[1]

            def sample(coordinates):
                sample_sizes.append(coordinates.size * columns)
                return spline(coordinates)

            return sample

        with (
            tempfile.TemporaryDirectory() as directory,
            retain_durable_histories(
                directory,
                {"physical": "a" * 64, "numerical": "b" * 64},
                "cases/interpolate",
            ),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 512
            ),
            mock.patch.object(
                evolution, "CubicHermiteSpline", side_effect=bounded_spline
            ),
        ):
            actual = evolution._interpolate_declared_histories(
                grid, histories, target
            )
        self.assertIsInstance(
            history_store._mapped_history_root(actual.normalized["decay"]),
            numpy.memmap,
        )
        self.assertTrue(streams and not streams[0].closed)
        self.assertTrue(sample_sizes)
        self.assertLessEqual(max(sample_sizes), 512)
        for name in values:
            numpy.testing.assert_array_equal(
                actual.normalized[name], reference[name]
            )
        self.assertGreater(float((actual["decay"] * 1e300).as_float()[0]), 0)
        last_view = actual.normalized["oscillating"]
        del actual
        garbage_collector.collect()
        self.assertFalse(streams[0].closed)
        del last_view
        garbage_collector.collect()
        self.assertTrue(streams[0].closed)

        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
            self.assertRaisesRegex(ValueError, "supported coordinates"),
        ):
            evolution._interpolate_declared_histories(
                grid, histories, [grid[0], grid[-1] + 1.0]
            )
        self.assertTrue(streams[-1].closed)

    def test_normalized_interpolation_bounds_long_native_windows(self):
        """Bound input and target windows without changing native splines."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        grid = numpy.linspace(0.0, 3.0, 73) ** 1.2
        target = numpy.concatenate((grid, numpy.linspace(0, grid[-1], 191)))[
            ::-1
        ]
        values = {"sine": numpy.sin(grid), "cosine": numpy.cos(grid)}
        reference = evolution._interpolate_declared_histories(
            grid, values, target
        )
        sample_spline = evolution._sample_history_splines
        sizes = []

        def observe(grid, samples, target, amplitudes, **kwargs):
            sizes.append((samples.size, target.size * samples.shape[1]))
            return sample_spline(grid, samples, target, amplitudes, **kwargs)

        with (
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 24
            ),
            mock.patch.object(
                evolution, "_sample_history_splines", side_effect=observe
            ),
        ):
            actual = evolution._interpolate_declared_histories(
                grid, NormalizedHistories(values, [1.0, 2.0]), target
            )
        self.assertTrue(sizes)
        self.assertLessEqual(max(size for size, _ in sizes), 24)
        self.assertLessEqual(max(size for _, size in sizes), 24)
        for name in values:
            numpy.testing.assert_array_equal(
                actual.normalized[name], reference[name]
            )

        invalid_grid = numpy.concatenate(
            ([0.0, 1e-320], numpy.arange(1.0, 21.0))
        )
        invalid = numpy.ones_like(invalid_grid)
        invalid[0] = 0.0
        with (
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 8
            ),
            numpy.errstate(over="ignore", invalid="ignore"),
            self.assertRaises(ValueError),
        ):
            evolution._interpolate_declared_histories(
                invalid_grid,
                NormalizedHistories({"invalid": invalid}, [1.0]),
                [invalid_grid[-1]],
            )

    def test_select_normalized_histories_keeps_exact_rows_and_cleanup(self):
        """Indexed source windows have one owned, temporary backing store."""

        import gc as garbage_collector

        from copernican.lib.likelihoods.cmb.runtime import history_store
        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            NormalizedHistories,
        )

        values = {"x": numpy.arange(9.0), "y": numpy.arange(9.0) ** 2}
        histories = NormalizedHistories(values, [1.0, 2.0])
        indices = numpy.array([8, 0, 3, 3, -1, 1])
        temporary_file = tempfile.TemporaryFile
        streams = []

        def open_stream(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            streams.append(stream)
            return stream

        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 2
            ),
        ):
            actual = evolution._select_normalized_histories(histories, indices)
            self.assertIsInstance(
                history_store._mapped_history_root(actual.normalized["x"]),
                numpy.memmap,
            )
            for name in values:
                numpy.testing.assert_array_equal(
                    actual.normalized[name], values[name][indices]
                )
            with self.assertRaises(IndexError):
                evolution._select_normalized_histories(histories, [0, 9])
            self.assertTrue(streams[-1].closed)
        del actual
        garbage_collector.collect()
        self.assertTrue(streams[0].closed)

    def test_interpolate_raw_histories_bounds_and_releases_storage(self):
        """Raw source rows retain the exact spline and release their map."""

        import gc as garbage_collector

        from copernican.lib.likelihoods.cmb.durable_history import (
            retain_durable_histories,
        )
        from copernican.lib.likelihoods.cmb.runtime import history_store

        grid = numpy.linspace(0.0, 3.0, 73) ** 1.2
        target = numpy.concatenate(
            (grid, numpy.linspace(0.0, grid[-1], 181), grid[5:8])
        )[::-1]
        rows = numpy.stack(
            (numpy.sin(4 * grid), numpy.exp(-grid), numpy.zeros_like(grid)),
            axis=1,
        )
        histories = {
            name: rows[:, index]
            for index, name in enumerate(("oscillating", "decay", "zero"))
        }
        reference = evolution._interpolate_declared_histories(
            grid, histories, target
        )
        temporary_file = tempfile.TemporaryFile
        streams = []

        def open_stream(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            streams.append(stream)
            return stream

        with (
            tempfile.TemporaryDirectory() as directory,
            retain_durable_histories(
                directory,
                {"physical": "a" * 64, "numerical": "b" * 64},
                "cases/interpolate",
            ),
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 48
            ),
        ):
            for native_options in (
                {},
                {"native_rows": rows, "native_columns": (0, 1, 2)},
            ):
                with self.subTest(native=bool(native_options)):
                    actual = evolution._interpolate_declared_histories(
                        grid, histories, target, **native_options
                    )
                    self.assertIsInstance(
                        history_store._mapped_history_root(actual["decay"]),
                        numpy.memmap,
                    )
                    self.assertFalse(streams[-1].closed)
                    for name in histories:
                        numpy.testing.assert_array_equal(
                            actual[name], reference[name]
                        )
                    old_native = float(rows[0, 0])
                    actual["oscillating"][0] += 1.0
                    self.assertEqual(rows[0, 0], old_native)
                    last_view = actual["decay"]
                    del actual
                    garbage_collector.collect()
                    self.assertFalse(streams[-1].closed)
                    del last_view
                    garbage_collector.collect()
                    self.assertTrue(streams[-1].closed)
            invalid = dict(histories)
            invalid["decay"] = histories["decay"].copy()
            invalid["decay"][-1] = numpy.nan
            with self.assertRaisesRegex(ValueError, "finite matching vectors"):
                evolution._interpolate_declared_histories(
                    grid, invalid, target[:1]
                )
            self.assertTrue(streams[-1].closed)

    def test_copy_raw_source_histories_is_independent_and_released(self):
        """Sink copies and indexed windows must not alias their inputs."""

        import gc as garbage_collector

        from copernican.lib.likelihoods.cmb.runtime import history_store

        histories = {"x": numpy.arange(9.0), "y": numpy.arange(9.0) ** 2}
        original = {name: values.copy() for name, values in histories.items()}
        indices = numpy.array([8, 0, 3, 3, -1, 1])
        temporary_file = tempfile.TemporaryFile
        streams = []

        def open_stream(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            streams.append(stream)
            return stream

        with (
            mock.patch.object(history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1),
            mock.patch.object(history_store, "TemporaryFile", open_stream),
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 2
            ),
        ):
            copied = evolution._copy_declared_source_histories(histories)
            selected = evolution._copy_declared_source_histories(
                histories, indices=indices
            )
            for name in histories:
                self.assertIsInstance(
                    history_store._mapped_history_root(copied[name]),
                    numpy.memmap,
                )
                numpy.testing.assert_array_equal(copied[name], original[name])
                numpy.testing.assert_array_equal(
                    selected[name], original[name][indices]
                )
            histories["x"][0] = -12.0
            selected["y"][0] = -10.0
            self.assertEqual(copied["x"][0], original["x"][0])
            self.assertEqual(copied["y"][-1], original["y"][-1])
            with self.assertRaises(IndexError):
                evolution._copy_declared_source_histories(histories, [0, 9])
            self.assertTrue(streams[-1].closed)
        del copied, selected
        garbage_collector.collect()
        self.assertTrue(all(stream.closed for stream in streams))

        heterogeneous = {"x": numpy.arange(5.0), "matrix": numpy.ones((5, 2))}
        with mock.patch.object(
            history_store, "NATIVE_HISTORY_MEMORY_CELLS", 1
        ):
            copied = evolution._copy_declared_source_histories(heterogeneous)
            selected = evolution._copy_declared_source_histories(
                heterogeneous, [4, 0]
            )
        for name, values in heterogeneous.items():
            numpy.testing.assert_array_equal(copied[name], values)
            numpy.testing.assert_array_equal(selected[name], values[[4, 0]])
            self.assertFalse(numpy.shares_memory(copied[name], values))
            self.assertFalse(numpy.shares_memory(selected[name], values))

    def test_resolve_scaled_graph_context_retains_derivative_and_source(self):
        """Resolve an amplified subnormal history and its derivative."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        grid = numpy.array([0.0, 0.5, 1.0])
        tiny = numpy.nextafter(0.0, 1.0)
        context = ScaledContext({})
        context["x"] = ScaledArray(grid + 0.25) * ScaledArray(tiny)
        derivative = SimpleNamespace(
            output_name="x_eta",
            variable="x",
            slot_name="x",
            wrt="eta",
            order=1,
        )
        source = SimpleNamespace(
            output_name="source",
            dependencies=("x_eta",),
            compiled_expression=SimpleNamespace(expression="1e300*x_eta"),
        )
        plan = SimpleNamespace(
            derivative_steps=(derivative,),
            value_steps=(source,),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        result = evolution._resolve_scaled_graph_context(
            context, plan, eta_grid=grid
        )
        numpy.testing.assert_allclose(
            result["source"].as_float(), tiny * 1e300, rtol=1e-14, atol=0.0
        )

    def test_bounded_raw_graph_recomputes_fanout_and_derivatives(self):
        """Evicted raw graph rows must match eager values and derivatives."""

        grid = numpy.linspace(0.0, 1.0, 128)
        names = [f"value_{index}" for index in range(16)]
        values = tuple(
            SimpleNamespace(
                output_name=name,
                dependencies=("seed",),
                compiled_expression=SimpleNamespace(
                    expression=f"seed*{index + 1}"
                ),
            )
            for index, name in enumerate(names)
        )
        values += (
            SimpleNamespace(
                output_name="total",
                dependencies=tuple(names),
                compiled_expression=SimpleNamespace(
                    expression="+".join(names)
                ),
            ),
            SimpleNamespace(
                output_name="clock",
                dependencies=("eta",),
                compiled_expression=SimpleNamespace(expression="2*eta+1"),
            ),
        )
        derivatives = (
            SimpleNamespace(
                output_name="seed_clock",
                variable="seed",
                slot_name="seed",
                wrt="clock",
                order=1,
            ),
        )
        plan = SimpleNamespace(
            value_steps=values,
            derivative_steps=derivatives,
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        base = {"seed": grid * grid, "eta": grid}
        eager = evolution._resolve_declared_graph_context(
            dict(base), None, eta_grid=grid, execution_plan=plan
        )
        bounded = evolution._BoundedRawGraphContext(
            base, plan, grid, cache_bytes=2048
        )
        evolution._resolve_declared_graph_context(
            bounded, None, eta_grid=grid, execution_plan=plan
        )
        self.assertEqual(set(bounded), set(eager))
        for name in eager:
            numpy.testing.assert_array_equal(bounded[name], eager[name])
        self.assertLessEqual(bounded.cached_bytes, 2048)

    def test_bounded_raw_graph_recomputes_deep_chain(self):
        """An evicted dependency chain does not use Python recursion."""

        grid = numpy.array([0.0, 1.0])
        steps = []
        previous = "seed"
        for index in range(1100):
            name = f"value_{index}"
            steps.append(
                SimpleNamespace(
                    output_name=name,
                    dependencies=(previous,),
                    compiled_expression=SimpleNamespace(
                        expression=f"{previous}+1"
                    ),
                )
            )
            previous = name
        plan = SimpleNamespace(
            value_steps=tuple(steps),
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        context = evolution._BoundedRawGraphContext(
            {"seed": 1.0}, plan, grid, cache_bytes=0
        )
        for step in steps:
            context.bind_graph_step(step, 0.0, derivative=False)
        self.assertEqual(context[previous], 1101.0)
        self.assertEqual(context.cached_bytes, 0)

    def test_bounded_raw_overlay_keeps_eager_graph_values(self):
        """A source override must not rewrite earlier derived graph rows."""

        grid = numpy.array([0.0, 0.5, 1.0])
        steps = tuple(
            SimpleNamespace(
                output_name=name,
                dependencies=(dependency,),
                compiled_expression=SimpleNamespace(expression=expression),
            )
            for name, dependency, expression in (
                ("x", "seed", "seed*2"),
                ("y", "x", "x+1"),
            )
        )
        plan = SimpleNamespace(
            value_steps=steps,
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        inner = evolution._BoundedRawGraphContext(
            {"seed": grid}, plan, grid, cache_bytes=0
        )
        evolution._resolve_declared_graph_context(
            inner, None, eta_grid=grid, execution_plan=plan
        )
        overlay = evolution._BoundedRawGraphContext(
            inner, plan, grid, cache_bytes=0
        )
        overlay["x"] = numpy.full_like(grid, 99.0)
        evolution._resolve_declared_graph_context(
            overlay,
            None,
            allow_partial=True,
            eta_grid=grid,
            execution_plan=plan,
        )
        numpy.testing.assert_array_equal(overlay["x"], 99.0)
        numpy.testing.assert_array_equal(overlay["y"], grid * 2 + 1)

    def test_bounded_scaled_graph_recomputes_evicted_fanout(self):
        """Keep a high-fan-out graph within its retained-memory budget."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        grid = numpy.linspace(0.0, 1.0, 128)
        tiny = numpy.nextafter(0.0, 1.0)
        names = [f"value_{index}" for index in range(16)]
        steps = tuple(
            SimpleNamespace(
                output_name=name,
                dependencies=("seed",),
                compiled_expression=SimpleNamespace(expression="seed*1e300"),
            )
            for name in names
        )
        total = SimpleNamespace(
            output_name="total",
            dependencies=tuple(names),
            compiled_expression=SimpleNamespace(expression="+".join(names)),
        )
        plan = SimpleNamespace(
            value_steps=steps + (total,),
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        base = {"seed": ScaledArray(grid + 0.25) * tiny}
        full = evolution._resolve_scaled_graph_context(
            ScaledContext(base, cache_base=False), plan, eta_grid=grid
        )
        bounded = evolution._BoundedScaledGraphContext(
            base, plan, grid, cache_bytes=4096
        )
        evolution._resolve_scaled_graph_context(
            bounded,
            plan,
            eta_grid=grid,
            retained_names=set(names) | {"total"},
        )
        numpy.testing.assert_array_equal(
            bounded["total"].as_float(), full["total"].as_float()
        )
        numpy.testing.assert_array_equal(
            bounded[names[0]].as_float(), full[names[0]].as_float()
        )
        self.assertLessEqual(bounded.cached_bytes, 4096)
        self.assertLess(len(bounded), len(full))

    def test_bind_graph_step_recovers_an_evicted_value(self):
        """An evicted graph value remains available from its declaration."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        grid = numpy.array([0.0, 1.0])
        step = SimpleNamespace(
            output_name="doubled",
            dependencies=("seed",),
            compiled_expression=SimpleNamespace(expression="2*seed"),
        )
        plan = SimpleNamespace(
            value_steps=(step,),
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        bounded = evolution._BoundedScaledGraphContext(
            {"seed": 2.0}, plan, grid, cache_bytes=64
        )
        bounded.bind_graph_step(step, ScaledArray(4.0), derivative=False)
        self.assertEqual(bounded["doubled"].as_float(), 4.0)
        bounded.pop("doubled")
        self.assertIn("doubled", bounded)
        self.assertEqual(bounded["doubled"].as_float(), 4.0)
        self.assertLessEqual(
            bounded.cached_bytes,
            64,
            "_BoundedScaledGraphContext exceeded its retained-byte limit",
        )

    def test_bind_graph_step_accounts_for_large_object_exponents(self):
        """Large Python integer exponents count toward retained memory."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        grid = numpy.array([0.0, 0.5, 1.0])
        value = ScaledArray(
            numpy.full(3, 0.5), numpy.array([-(10**100)] * 3, dtype=object)
        )
        step = SimpleNamespace(
            output_name="result",
            dependencies=("seed",),
            compiled_expression=SimpleNamespace(expression="seed"),
        )
        plan = SimpleNamespace(
            value_steps=(step,),
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        bounded = evolution._BoundedScaledGraphContext(
            {"seed": value}, plan, grid, cache_bytes=128
        )
        bounded.bind_graph_step(step, value, derivative=False)
        self.assertEqual(bounded.cached_bytes, 0)
        numpy.testing.assert_array_equal(
            bounded["result"].exponent, value.exponent
        )
        self.assertEqual(bounded.cached_bytes, 0)

    def test_bounded_scaled_graph_handles_deep_evicted_chain(self):
        """Recompute a deep declared chain without recursive Python calls."""

        grid = numpy.array([0.0, 1.0])
        steps = []
        previous = "seed"
        for index in range(256):
            name = f"value_{index}"
            steps.append(
                SimpleNamespace(
                    output_name=name,
                    dependencies=(previous,),
                    compiled_expression=SimpleNamespace(
                        expression=f"{previous}+1"
                    ),
                )
            )
            previous = name
        plan = SimpleNamespace(
            value_steps=tuple(steps),
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        context = evolution._BoundedScaledGraphContext(
            {"seed": 1.0}, plan, grid, cache_bytes=0
        )
        evolution._resolve_scaled_graph_context(
            context, plan, eta_grid=grid, retained_names={previous}
        )
        self.assertEqual(context[previous].as_float(), 257.0)
        self.assertEqual(context.cached_bytes, 0)

    def test_bounded_scaled_graph_recomputes_evicted_derivatives(self):
        """Rebuild derivative and coordinate values with no row cache."""

        grid = numpy.array([0.0, 0.3, 0.7, 1.0])
        coordinate = SimpleNamespace(
            output_name="clock",
            dependencies=("eta",),
            compiled_expression=SimpleNamespace(expression="2*eta+1"),
        )
        first = SimpleNamespace(
            output_name="x_clock",
            variable="x",
            slot_name="x",
            wrt="clock",
            order=1,
        )
        second = SimpleNamespace(
            output_name="x_clock_eta",
            variable="x_clock",
            slot_name="x_clock",
            wrt="eta",
            order=1,
        )
        plan = SimpleNamespace(
            value_steps=(coordinate,),
            derivative_steps=(first, second),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        context = evolution._BoundedScaledGraphContext(
            {"eta": grid, "x": grid * grid}, plan, grid, cache_bytes=0
        )
        evolution._resolve_scaled_graph_context(
            context,
            plan,
            eta_grid=grid,
            retained_names={"x_clock", "x_clock_eta"},
        )
        numpy.testing.assert_allclose(
            context["x_clock"].as_float(), grid, rtol=0.0, atol=1e-14
        )
        numpy.testing.assert_allclose(
            context["x_clock_eta"].as_float(), 1.0, rtol=0.0, atol=1e-14
        )
        self.assertEqual(context.cached_bytes, 0)

    def test_native_scaled_context_exposes_outputs_without_eager_copies(self):
        """Native diagnostics retain tiny values until each output is read."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
        )

        grid = numpy.array([0.0, 0.5, 1.0])
        tiny = numpy.nextafter(0.0, 1.0)
        step = SimpleNamespace(
            output_name="amplified",
            dependencies=("tiny",),
            compiled_expression=SimpleNamespace(expression="1e300*tiny"),
        )
        plan = SimpleNamespace(
            value_steps=(step,),
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        context = evolution._BoundedScaledGraphContext(
            {"tiny": ScaledArray(grid + 0.25) * tiny, "scalar": 1.0},
            plan,
            grid,
            cache_bytes=0,
        )
        evolution._resolve_scaled_graph_context(context, plan, eta_grid=grid)
        native = evolution._NativeScaledContext(
            context, ("tiny", "amplified", "scalar", "missing"), grid.shape
        )
        self.assertEqual(set(native), {"tiny", "amplified"})
        self.assertEqual(len(native), 2)
        self.assertGreater(float(native["amplified"][0]), 0.0)
        copied = native["amplified"]
        copied[:] = 0.0
        self.assertGreater(float(native["amplified"][0]), 0.0)
        with self.assertRaises(KeyError):
            native["scalar"]
        with self.assertRaises(KeyError):
            native["missing"]
        self.assertEqual(context.cached_bytes, 0)

    def test_native_scaled_context_inventory_does_not_round_histories(self):
        """Membership and enumeration need shapes, not physical arrays."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        class UnroundedHistory(ScaledArray):
            def as_float(self):
                raise AssertionError("native history was rounded")

        context = ScaledContext({"history": UnroundedHistory([0.25, 0.5])})
        native = evolution._NativeScaledContext(context, ("history",), (2,))
        self.assertIn("history", native)
        self.assertEqual(list(native), ["history"])

    def test_native_scaled_context_propagates_dependency_failures(self):
        """An invalid declared dependency must not disappear during capture."""

        class BrokenContext(dict):
            def __contains__(self, name):
                return name == "history"

            def __getitem__(self, name):
                raise KeyError("missing_dependency")

        native = evolution._NativeScaledContext(
            BrokenContext(), ("history",), (3,)
        )
        with self.assertRaisesRegex(KeyError, "missing_dependency"):
            list(native)
        with self.assertRaisesRegex(KeyError, "missing_dependency"):
            "history" in native

    def test_scaled_graph_complete_step_releases_only_live_outputs(self):
        """Keep selected sources and derivatives without losing tiny states."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        def value(name, expression, dependencies):
            return SimpleNamespace(
                output_name=name,
                dependencies=dependencies,
                compiled_expression=SimpleNamespace(expression=expression),
            )

        grid = numpy.array([0.0, 0.5, 1.0])
        tiny = numpy.nextafter(0.0, 1.0)
        context = ScaledContext({"x": ScaledArray(grid + 0.25) * tiny})
        derivative = SimpleNamespace(
            output_name="twice_eta",
            variable="twice",
            slot_name="twice",
            wrt="eta",
            order=1,
        )
        plan = SimpleNamespace(
            derivative_steps=(derivative,),
            value_steps=(
                value("unused", "gain*3", ("gain",)),
                value("result", "twice+gain", ("twice", "gain")),
                value("gain", "1e300*x", ("x",)),
                value("twice", "gain*2", ("gain",)),
            ),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        result = evolution._resolve_scaled_graph_context(
            context,
            plan,
            eta_grid=grid,
            retained_names={"result", "twice_eta"},
        )
        numpy.testing.assert_allclose(
            result["result"].as_float(),
            3.0 * (grid + 0.25) * (tiny * 1.0e300),
            rtol=2e-15,
            atol=0.0,
        )
        numpy.testing.assert_allclose(
            result["twice_eta"].as_float(),
            2.0 * tiny * 1.0e300,
            rtol=2e-15,
            atol=0.0,
        )
        self.assertNotIn(
            "unused", result, "complete_step retained an unused value"
        )
        self.assertNotIn("gain", result)
        self.assertNotIn("twice", result)

    def test_scaled_graph_derivative_dependencies_remain_live(self):
        """Retain a computed coordinate until its derivative consumes it."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledContext,
        )

        grid = numpy.array([0.0, 0.5, 1.0])
        derivative = SimpleNamespace(
            output_name="x_clock",
            variable="x",
            slot_name="x",
            wrt="clock",
            order=1,
        )
        coordinate = SimpleNamespace(
            output_name="clock",
            dependencies=("eta",),
            compiled_expression=SimpleNamespace(expression="2*eta+1"),
        )
        plan = SimpleNamespace(
            derivative_steps=(derivative,),
            value_steps=(coordinate,),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        result = evolution._resolve_scaled_graph_context(
            ScaledContext({"eta": grid, "x": grid * grid}),
            plan,
            eta_grid=grid,
            retained_names={"x_clock"},
        )
        numpy.testing.assert_allclose(
            result["x_clock"].as_float(), grid, rtol=0.0, atol=1e-14
        )
        self.assertNotIn(
            "clock", result, "derivative_dependencies kept a consumed input"
        )

    def test_scaled_graph_checks_unretained_unresolved_values(self):
        """Discarded outputs must not hide an invalid declared graph."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledContext,
        )

        missing = SimpleNamespace(
            output_name="unused",
            dependencies=("missing",),
            compiled_expression=SimpleNamespace(expression="missing*2"),
        )
        plan = SimpleNamespace(
            derivative_steps=(),
            value_steps=(missing,),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )
        with self.assertRaisesRegex(ValueError, "unused"):
            evolution._resolve_scaled_graph_context(
                ScaledContext({}),
                plan,
                eta_grid=numpy.array([0.0, 1.0]),
                retained_names=set(),
            )

    def test_native_history_interpolation_is_smooth_and_shape_preserving(self):
        """Native states retain signs, tiny scales and smooth derivatives."""

        native = numpy.linspace(0.0, 2.0, 65)
        query = numpy.linspace(0.0, 2.0, 2001)
        histories = {
            "potential": numpy.exp(-native),
            "tiny": 1e-310 * numpy.exp(-native),
            "zero": numpy.zeros(native.size),
        }
        with numpy.errstate(over="raise", invalid="raise", divide="raise"):
            sampled = evolution._interpolate_declared_histories(
                native,
                histories,
                query,
            )
        self.assertTrue(numpy.all(numpy.diff(sampled["potential"]) <= 0))
        numpy.testing.assert_allclose(
            sampled["potential"],
            numpy.exp(-query),
            rtol=1e-5,
        )
        numpy.testing.assert_allclose(
            sampled["tiny"] / 1e-310,
            sampled["potential"],
            rtol=1e-12,
        )
        self.assertTrue(numpy.all(sampled["zero"] == 0))
        slope = numpy.gradient(sampled["potential"], query)
        self.assertLess(numpy.max(abs(slope + numpy.exp(-query))), 0.001)
        with self.assertRaises(ValueError):
            evolution._interpolate_declared_histories(
                native, histories, [-1.0]
            )

    def test_native_history_interpolation_bounds_state_blocks(self):
        """Bound large mapped-state work without changing any spline."""

        native = numpy.linspace(0.0, 3.0, 257) ** 1.2
        query = numpy.linspace(native[0], native[-1], 1201)
        histories = {
            f"state_{index}": numpy.sin(native * (index + 1)) / (index + 1)
            for index in range(7)
        }
        histories["tiny"] = numpy.exp(-native) * 1e-310
        histories["zero"] = numpy.zeros_like(native)
        with mock.patch.object(
            evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 1_000_000
        ):
            reference = evolution._interpolate_declared_histories(
                native, histories, query
            )
        original = evolution.CubicHermiteSpline
        widths = []

        def track(grid, values, derivatives, **kwargs):
            widths.append(values.shape[1])
            return original(grid, values, derivatives, **kwargs)

        with (
            mock.patch.object(
                evolution,
                "_HISTORY_INTERPOLATION_CELL_BUDGET",
                native.size * 2,
            ),
            mock.patch.object(
                evolution, "CubicHermiteSpline", side_effect=track
            ),
        ):
            sampled = evolution._interpolate_declared_histories(
                native, histories, query
            )
        self.assertGreater(len(widths), 1)
        self.assertLessEqual(max(widths), 2)
        for name in histories:
            numpy.testing.assert_array_equal(sampled[name], reference[name])
        invalid = {**histories, "invalid": numpy.full(native.size, numpy.nan)}
        with (
            mock.patch.object(
                evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", native.size
            ),
            self.assertRaises(ValueError),
        ):
            evolution._interpolate_declared_histories(native, invalid, query)

    def test_mapped_history_interpolation_matches_full_splines(self):
        """Stream interleaved mapped rows with exact full-spline values."""

        native = numpy.linspace(0.0, 3.0, 73) ** 1.2
        query = numpy.concatenate(
            (native, numpy.linspace(native[0], native[-1], 191), native[5:8])
        )[::-1]
        with tempfile.TemporaryFile() as stream:
            rows = numpy.memmap(stream, dtype=float, mode="w+", shape=(73, 6))
            rows[:, 0] = numpy.sin(4 * native)
            rows[:, 1] = 1e-310 * numpy.exp(-native)
            rows[:, 2] = 0
            rows[:, 3] = numpy.exp(-native)
            rows[:, 4] = numpy.cos(7 * native)
            rows[:, 5] = -(native**2)
            try:
                contiguous_rows = evolution._select_native_history_rows(
                    rows, 3, 8, slice(1, 5)
                )
                numpy.testing.assert_array_equal(
                    contiguous_rows, rows[3:8, 1:5]
                )
                self.assertTrue(numpy.shares_memory(contiguous_rows, rows))
                gathered_rows = evolution._select_native_history_rows(
                    rows, 3, 8, (3, 0, 5, 2)
                )
                numpy.testing.assert_array_equal(
                    gathered_rows, rows[3:8, (3, 0, 5, 2)]
                )
                self.assertFalse(numpy.shares_memory(gathered_rows, rows))
                for columns in ((1, 2, 3, 4), (3, 0, 5, 2)):
                    histories = {
                        f"state_{index}": numpy.asarray(rows[:, index])
                        for index in columns
                    }
                    with (
                        mock.patch.object(
                            evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 80
                        ),
                        numpy.errstate(over="raise", invalid="raise"),
                    ):
                        reference = evolution._interpolate_declared_histories(
                            native, histories, query
                        )
                        with mock.patch.object(
                            evolution,
                            "_interpolate_native_history_rows",
                            wraps=evolution._interpolate_native_history_rows,
                        ) as streamed:
                            actual = evolution._interpolate_declared_histories(
                                native,
                                histories,
                                query,
                                native_rows=rows,
                                native_columns=columns,
                            )
                        streamed.assert_called_once()
                    for index, name in zip(columns, histories):
                        numpy.testing.assert_array_equal(
                            actual[name], reference[name]
                        )
                        if index != 1:
                            independent = PchipInterpolator(
                                native, rows[:, index], extrapolate=False
                            )(query)
                            numpy.testing.assert_allclose(
                                actual[name],
                                independent,
                                rtol=2e-13,
                                atol=1e-14,
                            )
                        self.assertEqual(actual[name].strides, (8,))
            finally:
                rows._mmap.close()

    def test_mapped_history_interpolation_rejects_invalid_bindings(self):
        """Mapped columns must name the exact validated native vectors."""

        native = numpy.linspace(0.0, 1.0, 20)
        with tempfile.TemporaryFile() as stream:
            rows = numpy.memmap(stream, dtype=float, mode="w+", shape=(20, 3))
            rows[:] = native[:, None]
            histories = {"first": rows[:, 0], "second": rows[:, 1]}
            try:
                with mock.patch.object(
                    evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 8
                ):
                    for invalid_columns in ((1, 0), (0, 3), (0, True)):
                        with self.subTest(columns=invalid_columns):
                            with self.assertRaises(ValueError):
                                evolution._interpolate_declared_histories(
                                    native,
                                    histories,
                                    [0.5],
                                    native_rows=rows,
                                    native_columns=invalid_columns,
                                )
                    with self.assertRaises(ValueError):
                        evolution._interpolate_declared_histories(
                            native, histories, [0.5], native_rows=rows
                        )
                    rows[-1, 1] = numpy.nan
                    with self.assertRaises(ValueError):
                        evolution._interpolate_declared_histories(
                            native,
                            histories,
                            [native[0]],
                            native_rows=rows,
                            native_columns=(0, 1),
                        )
                    # A nonselected derivative slot is outside this mapping.
                    rows[-1, 1] = native[-1]
                    rows[-1, 2] = numpy.nan
                    evolution._interpolate_declared_histories(
                        native,
                        histories,
                        [native[0]],
                        native_rows=rows,
                        native_columns=(0, 1),
                    )
            finally:
                rows._mmap.close()

    def test_mapped_history_checks_unqueried_spline_intervals(self):
        """Overflow in an unqueried interval remains a rejected history."""

        native = numpy.concatenate(([0.0, 1e-320], numpy.arange(1.0, 21.0)))
        with tempfile.TemporaryFile() as stream:
            rows = numpy.memmap(stream, dtype=float, mode="w+", shape=(22, 2))
            rows[:] = 1.0
            rows[0] = 0.0
            histories = {"first": rows[:, 0], "second": rows[:, 1]}
            try:
                with (
                    mock.patch.object(
                        evolution, "_HISTORY_INTERPOLATION_CELL_BUDGET", 8
                    ),
                    numpy.errstate(over="ignore", invalid="ignore"),
                ):
                    with self.assertRaises(ValueError):
                        evolution._interpolate_declared_histories(
                            native, histories, [native[-1]]
                        )
                    with self.assertRaises(ValueError):
                        evolution._interpolate_declared_histories(
                            native,
                            histories,
                            [native[-1]],
                            native_rows=rows,
                            native_columns=(0, 1),
                        )
            finally:
                rows._mmap.close()

    def test_inactive_split_resolves_driven_collision_equilibrium(self):
        """Stable exact damping alone misses the analytic forced solution."""

        rate = 10.0
        duration = 2.0
        expected = (1.0 - numpy.exp(-rate * duration)) / rate

        def rhs(states, **kwargs):
            return numpy.ones_like(states)

        def damp(states, *, dt, **kwargs):
            return states * numpy.exp(-rate * dt)

        errors = []
        for active in (True, False):
            scale = float(
                evolution._split_collision_phase_scale(
                    0.02,
                    0.01,
                    rate,
                    active,
                )
            )
            _, final, _ = evolution._integrate_batched_rk4(
                numpy.zeros((1, 1)),
                numpy.asarray((0.0, duration)),
                required_substeps=int(numpy.ceil(duration * scale / 0.1)),
                active_intervals=numpy.zeros((1, 1), dtype=bool),
                rhs=rhs,
                pre_step=damp,
                post_step=damp,
            )
            errors.append(abs(float(final[0, 0]) - expected) / expected)
        self.assertGreater(errors[0], 0.9)
        self.assertLess(errors[1], 0.001)
        with self.assertRaises(ValueError):
            evolution._split_collision_phase_scale(
                0.02, 0.01, numpy.inf, False
            )

    def test_collision_midpoint_preserves_same_schedule_features(self):
        """An oscillatory drive missed by coarse probes remains resolved."""

        rate = 10.0
        count = 128
        state = numpy.zeros(1)

        def rhs(epoch, values):
            return numpy.asarray((numpy.sin(60 * numpy.pi * epoch) ** 2,))

        def operator(epoch):
            return numpy.asarray(((-rate,),)), numpy.empty(0)

        for index in range(count):
            state = evolution._forced_collision_midpoint_step(
                state,
                dt=1.0 / count,
                left=index / count,
                right=(index + 1) / count,
                target_indices=numpy.asarray((0,)),
                damping_indices=numpy.asarray((), dtype=int),
                rhs=rhs,
                operator=operator,
            )
        expected = quad(
            lambda epoch: numpy.exp(-rate * (1 - epoch))
            * numpy.sin(60 * numpy.pi * epoch) ** 2,
            0.0,
            1.0,
            epsabs=1e-12,
        )[0]
        self.assertLess(abs(float(state[0]) - expected) / expected, 0.001)

    def test_collision_midpoint_revalidates_mutated_indices(self):
        """Reusing an index plan must not accept changed invalid indices."""

        targets = numpy.asarray((0,))
        damping = numpy.asarray((1,))
        options = {
            "dt": 0.1,
            "left": 0.0,
            "right": 1.0,
            "target_indices": targets,
            "damping_indices": damping,
            "rhs": lambda blend, values: numpy.zeros_like(values),
            "operator": lambda blend: (
                numpy.asarray(((-1.0,),)),
                numpy.asarray((-1.0,)),
            ),
        }
        state = numpy.asarray((1.0, 0.5))
        midpoint_indices = evolution._collision_midpoint_indices_valid
        midpoint_indices.cache_clear()
        first = evolution._forced_collision_midpoint_step(state, **options)
        second = evolution._forced_collision_midpoint_step(state, **options)
        numpy.testing.assert_array_equal(first, second)
        self.assertEqual(
            evolution._collision_midpoint_indices_valid.cache_info().misses, 1
        )
        self.assertEqual(midpoint_indices.cache_info().hits, 1)
        targets[0] = 1
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(state, **options)
        targets[0] = -1
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(state, **options)
        targets[0] = 2
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(state, **options)
        targets[0] = 0
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(state[:1], **options)
        options["target_indices"] = numpy.asarray((0, 0))
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(state, **options)
        options["target_indices"] = targets
        options["damping_indices"] = numpy.asarray((1, 1))
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(state, **options)
        options["target_indices"] = numpy.arange(2050)
        options["damping_indices"] = numpy.asarray((2050,))
        size_before = midpoint_indices.cache_info().currsize
        with self.assertRaisesRegex(ValueError, "indices or interval"):
            evolution._forced_collision_midpoint_step(
                numpy.zeros(2050), **options
            )
        self.assertEqual(midpoint_indices.cache_info().currsize, size_before)

    def test_collision_midpoint_refines_time_varying_coupled_block(self):
        """Compare changing forcing with independent stiff integration."""

        from scipy.integrate import solve_ivp

        targets = numpy.asarray((0, 1))
        damping = numpy.asarray((2,))
        initial = numpy.asarray((0.7, 0.1, 0.2, 0.3))

        def operator(epoch):
            factor = 1.0 + 0.4 * numpy.sin(epoch)
            return (
                1000.0 * factor * numpy.asarray(((-1.0, 1.0), (0.05, -0.05))),
                numpy.asarray((-20.0 * factor,)),
            )

        def forcing(epoch, state):
            return numpy.asarray(
                (
                    0.1 * state[1] + numpy.cos(epoch),
                    -0.2 * state[0] + numpy.sin(epoch),
                    0.5 * state[1],
                    state[2] - 0.3 * state[3],
                )
            )

        def full_rhs(epoch, state):
            block, diagonal = operator(epoch)
            derivative = forcing(epoch, state)
            derivative[targets] += block @ state[targets]
            derivative[damping] += diagonal * state[damping]
            return derivative

        reference = solve_ivp(
            full_rhs,
            (0.0, 1.0),
            initial,
            method="Radau",
            rtol=1e-11,
            atol=1e-13,
        )
        self.assertTrue(reference.success)
        errors = []
        for count in (80, 160, 320):
            state = initial.copy()
            for index in range(count):
                state = evolution._forced_collision_midpoint_step(
                    state,
                    dt=1.0 / count,
                    left=index / count,
                    right=(index + 1) / count,
                    target_indices=targets,
                    damping_indices=damping,
                    rhs=forcing,
                    operator=operator,
                )
            errors.append(
                float(numpy.max(numpy.abs(state - reference.y[:, -1])))
            )
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[-1], 1e-4)

    def test_collision_matrix_phi_matches_singular_and_nonnormal_blocks(self):
        """Keep singular, repeated and nonnormal matrix functions accurate."""

        matrices = (
            numpy.asarray(((0.0, 2.0), (0.0, 0.0))),
            numpy.asarray(((-100.0, 100.0), (5.0, -5.0))),
            numpy.asarray(((-1.0, -2.0), (2.0, -1.0))),
            numpy.asarray(((-1.0, 1e-12), (0.0, -1.0 - 1e-12))),
        )
        for matrix in matrices:
            augmented = numpy.zeros((4, 4))
            augmented[:2, :2] = matrix
            augmented[:2, 2:] = numpy.eye(2)
            expected = expm(augmented)
            exponential, phi = evolution._matrix_exponential_phi_one(matrix)
            numpy.testing.assert_allclose(
                exponential, expected[:2, :2], rtol=1e-12, atol=1e-14
            )
            numpy.testing.assert_allclose(
                phi, expected[:2, 2:], rtol=1e-12, atol=1e-14
            )
        with self.assertRaises(ValueError):
            evolution._matrix_exponential_phi_one(numpy.ones((2, 3)))
        blocks = numpy.zeros((4, 4))
        blocks[:2, :2], blocks[2:, 2:] = matrices[1], matrices[2]
        augmented = numpy.zeros((8, 8))
        augmented[:4, :4], augmented[:4, 4:] = blocks, numpy.eye(4)
        expected = expm(augmented)
        exponential, phi = evolution._matrix_exponential_phi_one(blocks)
        numpy.testing.assert_allclose(
            exponential, expected[:4, :4], rtol=1e-12, atol=1e-14
        )
        numpy.testing.assert_allclose(
            phi, expected[:4, 4:], rtol=1e-12, atol=1e-14
        )

    def test_collision_midpoint_coefficients_sample_both_stages(self):
        """Use left and midpoint collision values for time-varying blocks."""

        coefficients = []

        def operator(blend):
            coefficients.append(blend)
            return numpy.array([[-2.0 - blend]]), numpy.empty(0)

        result = evolution._forced_collision_midpoint_step(
            numpy.array([1.0]),
            dt=0.1,
            left=0.25,
            right=0.75,
            target_indices=numpy.array([0]),
            damping_indices=numpy.array([], dtype=int),
            rhs=lambda blend, state: numpy.zeros_like(state),
            operator=operator,
        )
        self.assertEqual(coefficients, [0.5, 0.25])
        self.assertTrue(numpy.isfinite(result[0]))
        _, scalar_phi = evolution._matrix_exponential_phi_one(
            numpy.array([[0.0]])
        )
        self.assertEqual(scalar_phi[0, 0], 1.0)

    def test_collision_midpoint_keeps_schedule_and_fallback_work(self):
        """Use the ordinary split where a candidate is not eligible."""

        seen = []
        progress = []
        rate = 10.0

        def rhs(states, **unused):
            return numpy.ones_like(states)

        def damp(states, *, dt, **unused):
            return states * numpy.exp(-rate * dt)

        def midpoint(states, *, step_index, left, right, dt, active):
            seen.append(bool(active[0]))
            if active[0]:
                return None, 0
            result = evolution._forced_collision_midpoint_step(
                states[0],
                dt=dt,
                left=left,
                right=right,
                target_indices=numpy.asarray((0,)),
                damping_indices=numpy.asarray((), dtype=int),
                rhs=lambda blend, values: numpy.ones_like(values),
                operator=lambda blend: (
                    numpy.asarray(((-rate,),)),
                    numpy.empty(0),
                ),
            )
            return result[numpy.newaxis, :], 2

        histories, _, stats = evolution._integrate_batched_rk4(
            numpy.zeros((1, 1)),
            numpy.asarray((0.0, 0.1, 0.2)),
            required_substeps=4,
            active_intervals=numpy.asarray(((False, True),)),
            rhs=rhs,
            pre_step=damp,
            post_step=damp,
            collision_midpoint=midpoint,
            progress=lambda completed, total, **unused: progress.append(
                (completed, total)
            ),
        )
        self.assertEqual(seen, [False] * 4 + [True] * 4)
        self.assertEqual(stats.substep_count, 8)
        self.assertEqual(stats.rk_stage_count, 24)
        self.assertEqual(progress[-1], (8, 8))
        self.assertAlmostEqual(histories[0, 1, 0], (1 - numpy.exp(-1)) / 10)

    def test_collision_midpoint_checkpoint_resumes_identically(self):
        """Resume mixed midpoint and split intervals without changing work."""

        import tempfile

        from copernican.lib.likelihoods.cmb.durable_history import (
            DurableHistories,
            RKCheckpoint,
        )

        eta = numpy.linspace(0.0, 0.6, 7)
        initial = numpy.array([[0.2]])
        active = numpy.array([[False, True, False, True, False, True]])

        def rhs(states, *, step_index, blend, active):
            del active
            return numpy.full_like(states, 1.0 + eta[step_index] + 0.1 * blend)

        def damp(states, *, dt, **unused):
            return states * numpy.exp(-10.0 * dt)

        def midpoint(states, *, step_index, left, right, dt, active):
            if active[0]:
                return None, 0
            result = evolution._forced_collision_midpoint_step(
                states[0],
                dt=dt,
                left=left,
                right=right,
                target_indices=numpy.array([0]),
                damping_indices=numpy.array([], dtype=int),
                rhs=lambda blend, values: numpy.full_like(
                    values, 1.0 + eta[step_index] + 0.1 * blend
                ),
                operator=lambda blend: (
                    numpy.array([[-10.0]]),
                    numpy.empty(0),
                ),
            )
            return result[numpy.newaxis, :], 2

        options = {
            "required_substeps": 4,
            "active_intervals": active,
            "rhs": rhs,
            "pre_step": damp,
            "post_step": damp,
            "collision_midpoint": midpoint,
        }
        expected = evolution._integrate_batched_rk4(initial, eta, **options)
        identity = {"physical": "a" * 64, "numerical": "b" * 64}
        with tempfile.TemporaryDirectory() as directory:
            durable = DurableHistories(directory, identity, "cases/first")
            first = RKCheckpoint(durable, ("midpoint",), interval_seconds=0)
            record = first.record

            def interrupt(histories, interval, stats):
                record(histories, interval, stats)
                if interval == 3:
                    raise InterruptedError("midpoint checkpoint saved")

            first.record = interrupt
            with self.assertRaisesRegex(InterruptedError, "checkpoint saved"):
                evolution._integrate_batched_rk4(
                    initial, eta, checkpoint=first, **options
                )
            resumed = RKCheckpoint(
                DurableHistories(directory, identity, "cases/resume"),
                ("midpoint",),
                interval_seconds=0,
            )
            actual = evolution._integrate_batched_rk4(
                initial, eta, checkpoint=resumed, **options
            )
        numpy.testing.assert_array_equal(actual[0], expected[0])
        numpy.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[2], expected[2])

    def test_progress_uses_actual_rounded_schedule_and_preserves_states(self):
        """Nonuniform interval costs are counted once for each mode row."""

        observed = []

        def progress(completed, total, **details):
            observed.append((completed, total, details))

        def rhs(states, **kwargs):
            return -states

        arguments = {
            "initial_states": numpy.ones((2, 1)),
            "eta_grid": numpy.asarray((0.0, 0.1, 0.2)),
            "required_substeps": numpy.asarray(((1, 129), (3, 65))),
            "active_intervals": numpy.zeros((2, 2), dtype=bool),
            "rhs": rhs,
        }
        authority = evolution._integrate_batched_rk4(**arguments)
        measured = evolution._integrate_batched_rk4(
            **arguments, progress=progress
        )
        numpy.testing.assert_array_equal(authority[0], measured[0])
        numpy.testing.assert_array_equal(authority[1], measured[1])
        self.assertEqual(authority[2], measured[2])
        self.assertEqual(observed[0][:2], (0, 520))
        self.assertEqual(observed[-1][:2], (520, 520))
        self.assertEqual(observed[-1][2]["interval"], 2)
        self.assertTrue(all(total == 520 for _, total, _ in observed))
        self.assertEqual(
            [value[0] for value in observed],
            sorted(set(value[0] for value in observed)),
        )
        self.assertGreater(len(observed), 4)

    def test_generated_scalar_seeds_resolve_without_provisional_states(self):
        """All scalar families resolve before any state values exist."""

        from tests.copernican.lib.likelihoods.cmb import test_cmb

        gauges = ("conformal_newtonian", "synchronous", "gauge_invariant")
        modes = (
            "adiabatic_scalar",
            "baryon_isocurvature",
            "cdm_isocurvature",
            "neutrino_density_isocurvature",
            "neutrino_velocity_isocurvature",
        )
        for gauge, massive, mode in product(gauges, (False, True), modes):
            with self.subTest(gauge=gauge, massive=massive, mode=mode):
                contract = test_cmb._prepare_declared_contract(
                    test_cmb._declared_scalar_hierarchy_contract(
                        gauge=gauge,
                        initial_mode=mode,
                        include_massive_neutrino=massive,
                    )
                )
                perturbation_data = contract["perturbation_data"]
                plan = evolution._compile_declared_graph_execution_plan(
                    perturbation_data
                )
                physical = background._resolve_custom_cmb_physical_parameters(
                    contract
                )
                numerics = background._resolve_custom_cmb_numerics(contract)
                context = evolution._build_declared_base_context(
                    perturbation_data=perturbation_data,
                    model_parameters=contract["param_map"],
                    physical_params=physical,
                    numerics=numerics,
                    k_value=1.0e-4,
                    eta_value=1.0,
                    background_scalars={
                        "a": 1.0e-5,
                        "eta": 1.0,
                        "Hconf": 1.0,
                        "Hconf_tau": -1.0,
                        "collision_rate": 100.0,
                        "sound_horizon": 1.0,
                        "sound_speed_sq": 1.0 / 3.0,
                        "free_streaming": 1.0,
                    },
                )
                state_names = {
                    slot.variable for slot in plan.runtime_spec.state_slots
                }
                self.assertFalse(state_names.intersection(context))
                state, targets = evolution._evaluate_declared_initial_state(
                    perturbation_data=perturbation_data,
                    execution_plan=plan,
                    base_context=context,
                )
                self.assertTrue(numpy.all(numpy.isfinite(state)))
                self.assertEqual(
                    set(targets),
                    set(plan.runtime_spec.state_index_by_key),
                )

    def test_split_collisions_refine_against_the_coupled_solution(self):
        """Exact damping alone cannot certify a split oscillator's accuracy."""

        streaming = numpy.asarray(((0.0, -1.0), (1.0, 0.0)))
        collision = numpy.diag((0.0, -1.0))
        initial = numpy.asarray(((1.0, 0.0),))
        expected = expm(4 * (streaming + collision)) @ initial[0]
        errors = []
        for count in (9, 41, 81):

            def rhs(states, **kwargs):
                return states @ streaming.T

            def damp(states, *, dt, **kwargs):
                return states * numpy.exp(numpy.diag(collision) * dt)

            _, final, _ = evolution._integrate_batched_rk4(
                initial,
                numpy.linspace(0, 4, count),
                required_substeps=1,
                active_intervals=numpy.zeros((1, count - 1), dtype=bool),
                rhs=rhs,
                pre_step=damp,
                post_step=damp,
            )
            errors.append(float(numpy.max(numpy.abs(final[0] - expected))))
        self.assertGreater(errors[0], 1e-3)
        self.assertLess(errors[1], 5e-4)
        self.assertGreater(errors[1] / errors[2], 3.5)

    def test_manufactured_entropy_evolution_detects_a_wrong_metric_sign(self):
        """Integrated continuity must match a prescribed changing metric.

        Set Phi=eta^2/10, Theta_1=sin(eta), k=0.2 and theta_b=3kTheta_1.
        Independently integrating continuity gives Theta_0=Phi+k cos(eta)
        and delta_b=3Theta_0+0.7. A flipped metric drive breaks both.
        """

        compiled = compile_perturbation_contract(
            _scalar_metadata_only_contract(),
            model_name="ManufacturedEntropy",
            parameter_names=("H0",),
            latex_names=("H_0",),
            background_reference_names=("H0",),
        )
        eta = numpy.linspace(0.0, 2.0, 65)
        expected_photon = eta**2 / 10 + 0.2 * numpy.cos(eta)
        expected = numpy.stack(
            (expected_photon, 3 * expected_photon + 0.7), axis=-1
        )
        for metric_sign in (1, -1):

            def rhs(states, *, step_index, blend, active):
                time = eta[step_index] + blend * (
                    eta[step_index + 1] - eta[step_index]
                )
                context = {
                    "acoustic_k": 0.2,
                    "theta_gamma1": numpy.sin(time),
                    "theta_b": 0.6 * numpy.sin(time),
                    "Phi_tau": time / 5,
                }
                photon = evolution._evaluate_compiled_expression_noerr(
                    compiled.equations["evolve_theta_gamma0"].compiled_rhs,
                    context,
                )
                baryon = evolution._evaluate_compiled_expression_noerr(
                    compiled.equations["evolve_delta_b"].compiled_rhs, context
                )
                if metric_sign < 0:
                    photon -= 2 * context["Phi_tau"]
                return numpy.broadcast_to((photon, baryon), states.shape)

            histories, _, stats = evolution._integrate_batched_rk4(
                expected[:1],
                eta,
                required_substeps=1,
                active_intervals=numpy.zeros((1, eta.size - 1), dtype=bool),
                rhs=rhs,
            )
            error = float(numpy.max(numpy.abs(histories[0] - expected)))
            if metric_sign > 0:
                self.assertLess(error, 1.0e-8)
                numpy.testing.assert_allclose(
                    histories[0, :, 1] - 3 * histories[0, :, 0],
                    0.7,
                    rtol=0.0,
                    atol=1.0e-12,
                )
            else:
                self.assertGreater(error, 0.5)
            self.assertEqual(stats.rk_stage_count, 4 * (eta.size - 1))

    def test_acoustic_oscillator_refines_against_an_independent_solution(self):
        """Actual RK evolution must converge without a phase/amplitude fit."""

        frequencies = numpy.asarray((0.5, 1.5))[:, numpy.newaxis]
        errors = []
        for count in (33, 65):
            eta = numpy.linspace(0.0, 4.0, count)

            def rhs(states, **kwargs):
                return frequencies * numpy.stack(
                    (states[:, 1], -states[:, 0]), axis=-1
                )

            histories, _, _ = evolution._integrate_batched_rk4(
                numpy.asarray(((1.0, 0.0), (1.0, 0.0))),
                eta,
                required_substeps=1,
                active_intervals=numpy.zeros((2, count - 1), dtype=bool),
                rhs=rhs,
            )
            phase = frequencies * eta[numpy.newaxis, :]
            expected = numpy.stack(
                (numpy.cos(phase), -numpy.sin(phase)), axis=-1
            )
            errors.append(float(numpy.max(numpy.abs(histories - expected))))
        self.assertLess(errors[-1], 5.0e-6)
        self.assertGreater(errors[0] / errors[1], 12.0)
        for corrupted in (-histories, numpy.roll(histories, 4, axis=1)):
            self.assertGreater(
                float(numpy.max(numpy.abs(corrupted - expected))), 0.1
            )

    def test_context_name_rewriter_maps_runtime_names(self):
        """The generated context program must rewrite declared names."""

        rewriter = evolution._ContextNameRewriter()
        runtime_name = rewriter.visit_Name(
            ast.Name(id="delta_x", ctx=ast.Load())
        )
        allowed_function = rewriter.visit_Name(
            ast.Name(id="sqrt", ctx=ast.Load())
        )

        self.assertEqual(rewriter.visit_Name.__name__, "visit_Name")
        self.assertEqual(ast.unparse(runtime_name), "context['delta_x']")
        self.assertEqual(ast.unparse(allowed_function), "sqrt")

    def test_precompiled_perturbation_payload_is_reused(self):
        """Existing compiled perturbation data should bypass recompilation."""

        payload = object()
        contract = {"perturbation_data": payload}

        with mock.patch(
            "copernican.lib.perturbation_contract."
            "compile_perturbation_contract",
            side_effect=AssertionError("recompilation should not run"),
        ):
            compiled = evolution._compile_declared_perturbation_contract(
                contract
            )

        self.assertIs(compiled, payload)

    def test_missing_precompiled_payload_fails_loudly(self):
        """Declared execution should reject raw contracts without payloads."""

        with self.assertRaisesRegex(
            ValueError,
            "precompiled perturbation_data",
        ):
            evolution._compile_declared_perturbation_contract({})

    def test_declared_graph_context_uses_compiled_expression_plans(self):
        """Declared graph resolution should avoid AST re-interpretation."""

        perturbation_data = _compiled_graph_fixture()
        execution_plan = evolution._compile_declared_graph_execution_plan(
            perturbation_data
        )
        context = {"delta_x": 2.0}

        with mock.patch.object(
            background,
            "_evaluate_safe_expression",
            side_effect=AssertionError("compiled graph plan should run"),
        ):
            resolved = evolution._resolve_declared_graph_context(
                context,
                perturbation_data,
                allow_partial=False,
                eta_grid=None,
                execution_plan=execution_plan,
            )

        self.assertAlmostEqual(resolved["phi_aux"], 0.5)
        self.assertAlmostEqual(resolved["psi_aux"], 0.5)
        self.assertAlmostEqual(resolved["density_drive"], 2.5)

    def test_runtime_assets_compile_once_per_process_signature(self):
        """Repeated worker preparation should reuse one structural bundle."""

        cache.clear_cmb_caches()
        perturbation_data = _compiled_graph_fixture()
        compiler = evolution._compile_declared_graph_execution_plan
        with mock.patch.object(
            evolution,
            "_compile_declared_graph_execution_plan",
            wraps=compiler,
        ) as compile_plan:
            first = evolution.prepare_runtime_assets(
                "runtime:test",
                perturbation_data,
            )
            second = evolution.prepare_runtime_assets(
                "runtime:test",
                perturbation_data,
            )

        self.assertIs(first, second)
        compile_plan.assert_called_once_with(perturbation_data)
        third = evolution.prepare_runtime_assets(
            "runtime:test", perturbation_data
        )
        self.assertIs(third, first)
        self.assertGreater(first.owner_pid, 0)
        stats = cache.cmb_cache_stats()["runtime_assets"]
        self.assertEqual(stats["entries"], 1)
        self.assertEqual(stats["hits"], 2)

    def test_execution_schedule_identity_ignores_model_label(self):
        """Renamed declarations share one compiled execution schedule."""

        first = _compiled_graph_fixture()
        second = replace(first, model_name="UnrelatedTheory")

        self.assertEqual(
            evolution._declared_graph_execution_plan_cache_token(first),
            evolution._declared_graph_execution_plan_cache_token(second),
        )

    def test_execution_schedule_descriptor_is_structural_and_deterministic(
        self,
    ):
        """Expose stable structural evidence for the compiled schedule."""

        perturbation_data = _compiled_graph_fixture()
        self.assertTrue(
            callable(evolution.describe_declared_execution_schedule)
        )
        execution_plan = evolution._compile_declared_graph_execution_plan(
            perturbation_data
        )
        first = evolution.describe_declared_execution_schedule(
            perturbation_data,
            execution_plan,
        )
        second = evolution.describe_declared_execution_schedule(
            perturbation_data,
            execution_plan,
        )

        self.assertEqual(first, second)
        self.assertEqual(first["evolution_variable"], "eta")
        self.assertIsInstance(first["mode_partitions"], dict)
        self.assertGreaterEqual(first["state_slot_count"], 2)
        self.assertTrue(first["signature"])

    def test_runtime_assets_are_isolated_by_process_owner(self):
        """A process identity change must materialize a distinct bundle."""

        cache.clear_cmb_caches()
        perturbation_data = _compiled_graph_fixture()
        with mock.patch.object(evolution.os, "getpid", return_value=101):
            first = evolution.prepare_runtime_assets(
                "runtime:test",
                perturbation_data,
            )
        with mock.patch.object(evolution.os, "getpid", return_value=202):
            second = evolution.prepare_runtime_assets(
                "runtime:test",
                perturbation_data,
            )

        self.assertIsNot(first, second)
        self.assertEqual(first.owner_pid, 101)
        self.assertEqual(second.owner_pid, 202)

    def test_evolution_source_does_not_import_camb(self):
        """The declared evolution module should remain CAMB-free."""

        source_text = Path(evolution.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import camb", source_text)

    def test_batched_rk4_uses_one_shared_schedule(self):
        """Batched rows share stages and retain deterministic histories."""

        eta_grid = numpy.asarray((0.0, 0.25, 0.5), dtype=float)
        initial = numpy.asarray(((1.0,), (2.0,)), dtype=float)
        required_substeps = numpy.asarray(((1, 2), (4, 1)), dtype=int)
        active = numpy.zeros((2, 2), dtype=bool)
        calls = []

        def rhs(state, *, step_index, blend, active):
            """Return a row-independent test derivative."""

            calls.append((int(step_index), float(blend), state.shape))
            return state

        first = evolution._integrate_batched_rk4(
            initial,
            eta_grid,
            required_substeps=required_substeps,
            active_intervals=active,
            rhs=rhs,
        )
        second = evolution._integrate_batched_rk4(
            initial,
            eta_grid,
            required_substeps=required_substeps,
            active_intervals=active,
            rhs=lambda state, **kwargs: state,
        )

        histories, final_states, stats = first
        self.assertIsInstance(
            stats,
            evolution.BatchedEvolutionStats,
        )
        self.assertEqual(stats.mode_count, 2)
        self.assertEqual(stats.interval_count, 2)
        self.assertEqual(stats.maximum_substeps, 4)
        self.assertEqual(stats.rk_stage_count, 4 * (4 + 2))
        self.assertEqual(len(calls), stats.rk_stage_count)
        numpy.testing.assert_allclose(histories, second[0])
        numpy.testing.assert_allclose(final_states, second[1])

    def test_tight_coupling_requires_fast_relaxation_relative_to_expansion(
        self,
    ):
        """Small k cannot keep slow collisions in equilibrium."""

        for k in (1e-4, 1e-8):
            with self.subTest(k=k):
                self.assertFalse(
                    evolution._tight_coupling_is_active(
                        active=True,
                        collision_rate=0.03,
                        k_value=k,
                        expansion_rate=0.01,
                        tight_coupling_ratio=50.0,
                    )
                )
                self.assertTrue(
                    evolution._tight_coupling_is_active(
                        active=False,
                        collision_rate=1.0,
                        k_value=k,
                        expansion_rate=0.01,
                        tight_coupling_ratio=50.0,
                    )
                )
        self.assertTrue(
            evolution._tight_coupling_is_active(
                active=True,
                collision_rate=0.03,
                k_value=1e-4,
                expansion_rate=0.0,
                tight_coupling_ratio=50.0,
            )
        )
        with self.assertRaisesRegex(ValueError, "scales must be finite"):
            evolution._tight_coupling_is_active(
                active=True,
                collision_rate=0.03,
                k_value=1e-4,
                expansion_rate=numpy.nan,
                tight_coupling_ratio=50.0,
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
