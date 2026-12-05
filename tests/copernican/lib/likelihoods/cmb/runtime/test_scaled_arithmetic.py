"""Check retained-exponent arithmetic against independent numerical values."""

import ast
import math
import unittest
import weakref

import mpmath
import numpy

from copernican.lib.likelihoods.cmb.runtime.equation_kernel import (
    compile_grouped_equation_program,
)
from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
    NormalizedHistories,
    ScaledArray,
    ScaledContext,
    _assign_scaled_rows,
    _ScaledContextRewriter,
    compile_scaled_context,
    compile_scaled_expression,
    evaluate_scaled_equations,
    physical_array,
    scaled_gradient,
)


class ScaledArrayTestCase(unittest.TestCase):
    """Exercise underflow, ordinary arithmetic and exceptional operands."""

    def test_scaled_helpers_preserve_values_and_compile_bindings(self):
        """Retain operand identity, lazy values, and large exponents."""

        value = ScaledArray.from_value(0.25)
        self.assertIs(ScaledArray.from_value(value), value)
        self.assertEqual(float(physical_array(value)), 0.25)
        context = ScaledContext({"x": 0.25})
        self.assertEqual(context.get("x").as_float(), 0.25)
        self.assertEqual(context.get("missing", 7), 7)
        rewriter = _ScaledContextRewriter()
        self.assertIsInstance(
            rewriter.visit_Name(ast.Name(id="x", ctx=ast.Load())),
            ast.Subscript,
        )
        self.assertIsInstance(
            rewriter.visit_Constant(ast.Constant(2)), ast.Subscript
        )
        self.assertEqual(rewriter.constants[0].as_float(), 2.0)
        rows = ScaledArray(numpy.zeros((1, 1)))
        very_small = numpy.exp(ScaledArray(-1.0e308))
        _assign_scaled_rows(rows, 0, very_small, (1,))
        self.assertEqual((rows[0, 0] / very_small).as_float(), 1.0)

    def test_amplified_subnormal_survives_intermediate_operations(self):
        """Keep a value below binary64 until a later physical amplification."""

        smallest = numpy.nextafter(0.0, 1.0)
        value = ScaledArray(smallest) * 0.25
        self.assertEqual(value.as_float(), 0.0)
        actual = (value * 1.0e300).as_float()
        with mpmath.workdps(80):
            expected = float(
                mpmath.mpf(float(smallest))
                * mpmath.mpf(0.25)
                * mpmath.mpf(1.0e300)
            )
        self.assertAlmostEqual(actual / expected, 1.0, places=14)

    def test_vector_arithmetic_matches_scalar_and_keeps_signs(self):
        """Compare broadcasting and scalars, including signed zero."""

        left = numpy.array([0.75, -0.25, 0.0, -0.0])
        right = numpy.array([-0.5, 0.25, -0.0, -0.0])
        for operation in (numpy.add, numpy.subtract, numpy.multiply):
            vector = operation(
                ScaledArray(left), ScaledArray(right)
            ).as_float()
            scalar = numpy.array(
                [
                    operation(ScaledArray(lhs), ScaledArray(rhs)).as_float()
                    for lhs, rhs in zip(left, right)
                ]
            )
            numpy.testing.assert_array_equal(vector, scalar)
            numpy.testing.assert_array_equal(
                numpy.signbit(vector), numpy.signbit(scalar)
            )

    def test_domain_errors_overflow_and_zero_signs_remain_visible(self):
        """Reject a negative unrepresentable input and retain overflow."""

        smallest = numpy.nextafter(0.0, 1.0)
        self.assertTrue(
            math.isnan(numpy.sqrt(ScaledArray(-smallest) * 0.25).as_float())
        )
        self.assertTrue(
            math.isinf(((ScaledArray(1.0e308) * 1.0e308) / 1.0e308).as_float())
        )
        angle = numpy.arctan2(ScaledArray(-0.0), ScaledArray(-1.0)).as_float()
        self.assertEqual(angle, -math.pi)

    def test_large_negative_exponents_remain_recoverable(self):
        """Keep exponents beyond machine integers until cancellation."""

        tiny = numpy.exp(ScaledArray(-1.0e308))
        self.assertEqual(tiny.as_float(), 0.0)
        self.assertEqual((tiny / tiny).as_float(), 1.0)
        vector = numpy.exp(ScaledArray(numpy.array([-1.0e308, -1.0e308])))
        numpy.testing.assert_array_equal(
            (vector / vector).as_float(), [1.0, 1.0]
        )

    def test_compile_scaled_context_preserves_order_and_suppression(self):
        """Keep underflowed literal products and declared value ordering."""

        program = compile_scaled_context(
            (("small", "1e-300*1e-300"), ("result", "small*gain")),
            ("small", "result"),
        )
        context = {"gain": ScaledArray(1.0e300)}
        program(context, {})
        self.assertAlmostEqual(context["result"].as_float() / 1.0e-300, 1.0)
        suppressed = {"small": ScaledArray(2.0)}
        context.update(suppressed)
        program(context, suppressed)
        self.assertEqual(context["result"].as_float(), 2.0e300)
        self.assertIs(
            program,
            compile_scaled_context(
                (("small", "1e-300*1e-300"), ("result", "small*gain")),
                ("small", "result"),
            ),
        )

    def test_scaled_context_can_release_base_history_conversions(self):
        """Transient state reads retain exponents without caching full rows."""

        tiny = numpy.nextafter(0.0, 1.0)
        histories = NormalizedHistories({"x": [0.25, 0.5]}, [tiny])
        transient = ScaledContext(histories, cache_base=False)
        value = transient["x"]
        held = weakref.ref(value.mantissa)
        self.assertEqual(len(transient), 0)
        del value
        self.assertIsNone(held())
        self.assertGreater(float((transient["x"] * 1e300).as_float()[0]), 0.0)
        transient["derived"] = transient["x"] * 1e300
        self.assertIn("derived", dict(transient))
        self.assertGreater(float(transient["derived"].as_float()[0]), 0.0)

        cached = ScaledContext(histories)
        value = cached["x"]
        held = weakref.ref(value.mantissa)
        del value
        self.assertIsNotNone(held())
        self.assertIn("x", dict(cached))

    def test_compile_scaled_expression_retains_small_intermediates(self):
        """Evaluate literal and lazy background products before rounding."""

        context = ScaledContext({"gain": 1.0e300})
        expression = compile_scaled_expression("1e-300*1e-300*gain")
        self.assertAlmostEqual(expression(context).as_float() / 1.0e-300, 1.0)
        self.assertIn("gain", context)
        self.assertNotIn("absent", context)

    def test_evaluate_scaled_equations_preserves_modes_and_promotions(self):
        """Apply grouped equations and coordinate rates to multiple modes."""

        smallest = numpy.nextafter(0.0, 1.0)
        states = ScaledArray(
            numpy.array([[0.25, 0.5], [2.0, 3.0], [0.0, 0.0]])
        )
        states = states * ScaledArray(numpy.array([[smallest], [1.0], [1.0]]))
        program = compile_grouped_equation_program(
            (
                (0, "eta", "1e300*x", None),
                (1, "tau", "-y", None),
                (2, "eta", None, 1),
            ),
            (("x", 0), ("y", 1), ("z", 2)),
        )
        context = {"x": states[0], "y": states[1], "z": states[2]}
        derivative = evaluate_scaled_equations(
            program, context, states, {"eta": 1.0, "tau": 2.0}
        ).as_float()
        with self.assertRaisesRegex(ValueError, "two dimensions"):
            evaluate_scaled_equations(
                program, context, states[0], {"eta": 1.0}
            )
        with mpmath.workdps(80):
            expected = float(
                mpmath.mpf(float(smallest))
                * mpmath.mpf(0.25)
                * mpmath.mpf(1.0e300)
            )
        self.assertAlmostEqual(derivative[0, 0] / expected, 1.0)
        numpy.testing.assert_array_equal(derivative[1], [-4.0, -6.0])
        numpy.testing.assert_array_equal(derivative[2], [2.0, 3.0])

    def test_scaled_gradient_preserves_subnormal_source_derivative(self):
        """Differentiate a retained moment before an amplifying source."""

        grid = numpy.array([0.0, 0.5, 1.5, 2.0])
        tiny = numpy.nextafter(0.0, 1.0)
        samples = ScaledArray(grid + 0.25) * ScaledArray(tiny)
        derivative = scaled_gradient(samples, grid)
        self.assertEqual(float(derivative.as_float()[0]), tiny)
        amplified = (derivative * 1.0e300).as_float()
        expected = float(tiny * 1.0e300)
        numpy.testing.assert_allclose(
            amplified, expected, rtol=1e-14, atol=0.0
        )


class NormalizedHistoriesTestCase(unittest.TestCase):
    """Retain one normalized state history and its per-state scales."""

    def test_normalized_histories_keep_underflow_and_column_order(self):
        """Recover amplified state samples without duplicating their arrays."""

        tiny = numpy.nextafter(0.0, 1.0)
        raw = numpy.array([0.25, 0.5])
        histories = NormalizedHistories(
            {"x": raw, "y": [2.0, 3.0]}, [tiny, 1.0]
        )
        self.assertIs(histories.normalized["x"], raw)
        self.assertEqual(list(histories), ["x", "y"])
        amplified = (histories["x"] * 1.0e300).as_float()
        self.assertGreater(float(amplified[0]), 0.0)
        numpy.testing.assert_array_equal(histories["y"].as_float(), [2.0, 3.0])

    def test_with_scaled_history_preserves_amplified_subnormal_samples(self):
        """Replace a state without rounding before later amplification."""

        tiny = numpy.nextafter(0.0, 1.0)
        histories = NormalizedHistories(
            {"x": [1.0, 2.0], "y": [3.0, 4.0]}, [1.0, 1.0]
        )
        values = ScaledArray(numpy.array([0.25, 0.5])) * tiny
        replaced = histories.with_scaled_history("x", values)
        numpy.testing.assert_array_equal(
            (replaced["x"] * 1.0e300).as_float(),
            (values * 1.0e300).as_float(),
        )
        self.assertGreater(float((replaced["x"] * 1.0e300).as_float()[0]), 0)
        numpy.testing.assert_array_equal(histories["x"].as_float(), [1.0, 2.0])
        self.assertIs(replaced.normalized["y"], histories.normalized["y"])
        too_wide = ScaledArray(numpy.array([0.5, 0.5]), [-2200, 1000])
        with self.assertRaisesRegex(ValueError, "normalized range"):
            histories.with_scaled_history("x", too_wide)
        with self.assertRaisesRegex(ValueError, "incompatible shape"):
            histories.with_scaled_history("x", ScaledArray([1.0]))

    def test_normalized_histories_reject_invalid_scales_and_columns(self):
        """Reject nonpositive scales and inconsistent history grids."""

        for histories, scales in (
            ({"x": [1.0]}, [0.0]),
            ({"x": [1.0]}, [numpy.nan]),
            ({"x": [1.0], "y": [2.0, 3.0]}, [1.0, 1.0]),
        ):
            with self.subTest(scales=scales):
                with self.assertRaises(ValueError):
                    NormalizedHistories(histories, scales)


if __name__ == "__main__":
    unittest.main()
