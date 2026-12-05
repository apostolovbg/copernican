"""Direct tests for declared collision operators."""

import unittest
import warnings
from types import SimpleNamespace

import numpy

from copernican.lib.likelihoods.cmb.runtime import collisions
from copernican.lib.perturbation_contract import (
    _compile_expression_plan,
    evaluate_compiled_expression,
)
from tests.copernican.lib import test_perturbation_contract as contract_tests


class CollisionOperatorTestCase(unittest.TestCase):
    """Exercise stiff collision handling separately from mode evolution."""

    def test_declared_collision_phase_rates_ignore_coordinate_rescaling(self):
        def operator(scale, fast=False):
            return SimpleNamespace(
                rate_expression=_compile_expression_plan("rate"),
                matrix=tuple(
                    tuple(
                        _compile_expression_plan(str(value)) for value in row
                    )
                    for row in (
                        (-1.0, 1.0 / scale),
                        (2.0 * scale, -2.0),
                    )
                ),
                damping_coefficient=None,
                fast_manifold=fast,
                activation_strategy="always",
            )

        active = numpy.array((False, True))
        rates = numpy.array((10.0, 20.0))
        first = collisions.declared_collision_phase_rates(
            (operator(1.0),),
            {"rate": rates},
            active,
        )
        second = collisions.declared_collision_phase_rates(
            (operator(1e8),),
            {"rate": rates},
            active,
        )
        numpy.testing.assert_allclose(first, (30.0, 60.0))
        numpy.testing.assert_allclose(second, first, rtol=1e-14)
        fast = collisions.declared_collision_phase_rates(
            (operator(1.0, fast=True),),
            {"rate": rates},
            active,
        )
        numpy.testing.assert_allclose(fast, (30.0, 0.0))

    def test_scalar_thomson_action_conserves_momentum_and_damps_slip(self):
        """Use total momentum and exponential slip, independently of expm."""

        compiled = contract_tests.PerturbationContractTestCase()._compile(
            contract_tests._scalar_metadata_only_contract()
        )
        form = compiled.collision_operators["thomson_drag"].exact_form
        k_value, loading = 0.2, 2.25
        context = {
            "acoustic_k": k_value,
            "photon_baryon_momentum_ratio": loading,
        }
        matrix = numpy.asarray(
            [
                [evaluate_compiled_expression(entry, context) for entry in row]
                for row in form.compiled_matrix
            ]
        )
        initial = numpy.asarray((2.0, -0.5, 0.0, 0.0))
        photon_velocity = 3 * k_value * initial[0]
        momentum = loading * photon_velocity + initial[1]
        equilibrium = momentum / (1 + loading)
        for depth in (0.0, 0.5, 1e6):
            with self.subTest(depth=depth):
                result = collisions._exact_linear_collision_step(
                    operator_matrix=matrix, dt=depth, target_state=initial
                )
                expected_velocity = equilibrium + (
                    photon_velocity - equilibrium
                ) * numpy.exp(-(1 + loading) * depth)
                numpy.testing.assert_allclose(
                    result,
                    (
                        expected_velocity / (3 * k_value),
                        momentum - loading * expected_velocity,
                        0,
                        0,
                    ),
                    rtol=1e-12,
                    atol=1e-12,
                )
        for eigenmode, decay in (((1.0, 1.0), 0.3), ((-6.0, 1.0), 1.0)):
            initial = numpy.asarray((0.0, 0.0, *eigenmode))
            result = collisions._exact_linear_collision_step(
                operator_matrix=matrix, dt=0.5, target_state=initial
            )
            expected = initial * numpy.exp(-decay * 0.5)
            numpy.testing.assert_allclose(result, expected, rtol=1e-12)
            wrong_sign = collisions._exact_linear_collision_step(
                operator_matrix=-matrix, dt=0.5, target_state=initial
            )
            self.assertGreater(
                float(numpy.max(abs(wrong_sign - expected))), 0.1
            )

    def test_fast_projection_preserves_momentum_and_forced_slip(self):
        """An asymmetric drag block has a nonzero slow forcing component."""

        matrix = numpy.array(((-1.0, 1.0), (4.0, -4.0)))
        forcing = numpy.array((2.0, -1.0))
        current = numpy.array((0.25, -0.25))
        result = collisions._solve_declared_fast_collision_target(
            matrix, forcing, current, 10.0
        )
        # Momentum is 4 * photon + baryon = 0.75, and the frozen slip is
        # (2 - (-1)) / (10 * (1 + 4)) = 0.06.
        numpy.testing.assert_allclose(
            result, (0.162, 0.102), rtol=1e-12, atol=1e-14
        )
        self.assertAlmostEqual(4.0 * result[0] + result[1], 0.75, places=14)
        self.assertAlmostEqual(result[0] - result[1], 0.06, places=14)

    def test_batched_fast_projection_respects_state_scaling(self):
        """Asymmetric, rescaled, full-rank and zero blocks share a batch."""

        matrices = numpy.array(
            (
                ((-1.0, 1.0), (4.0, -4.0)),
                ((-1.0, 1000.0), (0.004, -4.0)),
                ((-1.0, 0.001), (4000.0, -4.0)),
                ((-2.0, 0.0), (0.0, -4.0)),
                ((0.0, 0.0), (0.0, 0.0)),
            )
        )
        forcing = numpy.array(
            (
                (2.0, -1.0),
                (2000.0, -1.0),
                (0.002, -1.0),
                (3.0, -5.0),
                (1.0, 2.0),
            )
        )
        current = numpy.array(
            (
                (0.25, -0.25),
                (250.0, -0.25),
                (0.00025, -0.25),
                (0.1, 0.2),
                (0.5, -0.4),
            )
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = collisions._solve_batched_small_declared_collision_target(
                matrices,
                forcing,
                current,
                numpy.array((10.0, 10.0, 10.0, 2.0, 5.0)),
            )
        self.assertIsNotNone(result)
        numpy.testing.assert_allclose(
            result,
            (
                (0.162, 0.102),
                (162.0, 0.102),
                (0.000162, 0.102),
                (0.75, -0.625),
                (0.5, -0.4),
            ),
            rtol=1e-11,
            atol=1e-13,
        )

    def test_fast_projection_handles_multiple_conserved_modes(self):
        """The general path retains each invariant and its slow forcing."""

        cases = (
            (
                ((-2.0, 1.0, 1.0), (4.0, -2.0, -2.0), (0.0, 0.0, 0.0)),
                (0.2, -0.4, 0.1),
                3.0,
                (271.0 / 480.0, -7.0 / 240.0, 1.1),
                ((2.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            ),
            (
                ((-1.0, 2.0, 0.0), (1.0, -3.0, 1.0), (0.0, 1.0, -1.0)),
                (2.0, -1.0, 0.5),
                10.0,
                (0.80625, 0.340625, 0.353125),
                ((1.0, 1.0, 1.0),),
            ),
        )
        current = numpy.array((0.7, -0.3, 1.1))
        for matrix, forcing, rate, expected, invariants in cases:
            with self.subTest(matrix=matrix):
                result = collisions._solve_declared_fast_collision_target(
                    numpy.array(matrix), numpy.array(forcing), current, rate
                )
                numpy.testing.assert_allclose(
                    result, expected, rtol=1e-12, atol=1e-13
                )
                numpy.testing.assert_allclose(
                    numpy.array(invariants) @ result,
                    numpy.array(invariants) @ current,
                    rtol=1e-12,
                    atol=1e-13,
                )

    def test_fast_projection_rejects_nonsemisimple_collision_zero(self):
        """A defective zero mode cannot preserve a finite slow manifold."""

        for matrix in (
            ((0.0, 1.0), (0.0, 0.0)),
            ((2.0, -1.0), (4.0, -2.0)),
        ):
            with self.subTest(matrix=matrix):
                with self.assertRaisesRegex(ValueError, "conserved"):
                    collisions._solve_declared_fast_collision_target(
                        numpy.array(matrix),
                        numpy.array((1.0, 1.0)),
                        numpy.array((0.2, 0.3)),
                        5.0,
                    )

    def test_fast_projection_keeps_resolved_slow_collision_eigenvalues(self):
        """Unequal nonzero collision scales remain in the general solve."""

        matrix = numpy.diag((0.0, -1.0e10, -1.0))
        result = collisions._solve_declared_fast_collision_target(
            matrix,
            numpy.array((1.0, 1.0e10, 1.0)),
            numpy.array((2.0, 3.0, 4.0)),
            1.0,
        )
        numpy.testing.assert_allclose(
            result, (2.0, 1.0, 1.0), rtol=1e-12, atol=1e-13
        )

    def test_block_diagonal_fast_projection_keeps_full_rank_block(self):
        """The conserved drag block does not change independent damping."""

        matrix = numpy.array(
            (
                (-1.0, 1.0, 0.0, 0.0),
                (4.0, -4.0, 0.0, 0.0),
                (0.0, 0.0, -2.0, 0.0),
                (0.0, 0.0, 0.0, -4.0),
            )
        )
        forcing = numpy.array((2.0, -1.0, 15.0, -25.0))
        current = numpy.array((0.25, -0.25, 0.3, -0.1))
        expected = (0.162, 0.102, 0.75, -0.625)
        scalar = collisions._solve_declared_fast_collision_target(
            matrix, forcing, current, 10.0
        )
        batch = collisions._solve_batched_small_declared_collision_target(
            matrix[numpy.newaxis],
            forcing[numpy.newaxis],
            current[numpy.newaxis],
            numpy.array((10.0,)),
        )
        self.assertIsNotNone(batch)
        numpy.testing.assert_allclose(scalar, expected, rtol=1e-12, atol=1e-13)
        numpy.testing.assert_allclose(
            batch[0], expected, rtol=1e-12, atol=1e-13
        )

    def test_batched_collision_overflow_is_handled_without_runtime_warnings(
        self,
    ):
        """Rejected stiff collision rows must not flood worker stderr."""

        blocks = numpy.asarray(
            [[[1.0e3, 0.0], [0.0, -1.0e3]]],
            dtype=float,
        )
        states = numpy.asarray([[1.0, 1.0]], dtype=float)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", RuntimeWarning)
            result = collisions._exact_batched_two_state_blocks(
                blocks,
                states,
            )

        self.assertIsNone(result)
        self.assertFalse(
            any(item.category is RuntimeWarning for item in captured)
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
