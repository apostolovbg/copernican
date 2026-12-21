"""Check reproducible scalar Radau integration against independent results."""

import unittest

import numpy
from scipy.integrate import solve_ivp

from copernican.lib.likelihoods.cmb.runtime.scalar_radau import (
    ScalarRadau,
    _scalar_complex_product,
)


class ScalarRadauTestCase(unittest.TestCase):
    """Keep the original Radau controls while fixing scalar arithmetic."""

    def test_scalar_complex_product_preserves_inputs_across_allocations(self):
        """The problematic complex product must not depend on alignment."""

        multiplier = numpy.frombuffer(
            bytes.fromhex("b16accf890e8e74055482814bd33ebc0"),
            dtype=numpy.complex128,
        )[0]
        entries = numpy.frombuffer(
            bytes.fromhex("1630a8cec564e33ea4fe1cd24b7af73e"),
            dtype=numpy.float64,
        )
        expected = complex(multiplier) * complex(*entries)
        for offset in range(8):
            storage = numpy.empty(24)
            storage[offset : offset + 2] = entries
            real = storage[offset : offset + 1]
            imaginary = storage[offset + 1 : offset + 2]
            actual = _scalar_complex_product(multiplier, real, imaginary)
            numpy.testing.assert_array_equal(actual, [expected])

    def test_scalar_radau_matches_original_and_independent_solution(self):
        """Retain stiff Radau accuracy and repeat the same sampled states."""

        epochs = numpy.linspace(0.0, 2.0, 151)

        def rhs(epoch, state):
            exact = numpy.exp(-epoch)
            return -(30.0 + 500.0 * epoch) * (state - exact) - exact

        options = dict(t_eval=epochs, rtol=1e-8, atol=1e-11)
        original = solve_ivp(rhs, (0.0, 2.0), [1.0], method="Radau", **options)
        self.assertTrue(original.success)
        first = solve_ivp(
            rhs, (0.0, 2.0), [1.0], method=ScalarRadau, **options
        )
        self.assertTrue(first.success)
        numpy.testing.assert_allclose(
            first.y[0], numpy.exp(-epochs), rtol=2e-8
        )
        numpy.testing.assert_allclose(
            first.y, original.y, rtol=1e-11, atol=1e-13
        )
        for _ in range(4):
            repeated = solve_ivp(
                rhs, (0.0, 2.0), [1.0], method=ScalarRadau, **options
            )
            self.assertTrue(repeated.success)
            numpy.testing.assert_array_equal(repeated.y, first.y)

    def test_scalar_radau_rejects_multiple_states(self):
        """The stable product applies only to the scalar background ODE."""

        with self.assertRaisesRegex(ValueError, "one state"):
            solve_ivp(
                lambda epoch, state: -state,
                (0.0, 1.0),
                [1.0, 2.0],
                method=ScalarRadau,
            )


if __name__ == "__main__":
    unittest.main()
