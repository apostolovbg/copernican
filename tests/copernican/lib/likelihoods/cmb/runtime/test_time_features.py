"""Exercise expression-based time planning without trusting sample aliases."""

import ast
import math
import unittest
from types import SimpleNamespace

import numpy
from mpmath.ctx_iv import MPIntervalContext
from mpmath.ctx_mp import MPContext

from copernican.lib.likelihoods.cmb.runtime.time_features import (
    DeclaredTimeFeatures,
    _interval_magnitude,
    _Jet,
    _SubstituteAliases,
    compile_declared_time_features,
    refine_declared_time_grid,
    resolve_declared_time_features,
    shadowed_time_parameters,
)


def _expression(text, dependencies):
    return SimpleNamespace(expression=text, dependencies=dependencies)


def _plan(rhs, *, values=(), sources=()):
    return SimpleNamespace(
        value_steps=values,
        derivative_steps=(),
        source_steps=sources,
        equation_slot_plans=(SimpleNamespace(compiled_rhs=rhs),),
    )


class DeclaredTimeFeatureTestCase(unittest.TestCase):
    """Check local planning, aliases and unbounded dependencies."""

    def test_interval_derivatives_and_alias_substitution(self):
        """Bound the elementary expressions and substitute their aliases."""

        interval = MPIntervalContext()
        interval.dps = 30
        number = MPContext()
        number.dps = 40
        jet = _Jet(interval, 2.0, 1.0)
        self.assertAlmostEqual(float(jet.cos().value.a), math.cos(2.0))
        self.assertAlmostEqual(
            float(jet.sqrt().first.a), 1 / (2 * math.sqrt(2))
        )
        self.assertAlmostEqual(float(jet.integer_power(3).second.a), 12.0)
        self.assertEqual(_interval_magnitude(interval.mpf([-2, 1]), number), 2)
        aliased = _SubstituteAliases(
            {"shifted": ast.parse("eta + 1").body[0].value}
        )
        symbol = ast.Name(id="shifted", ctx=ast.Load())
        replacement = aliased.visit_Name(symbol)
        self.assertEqual(ast.unparse(replacement), "eta + 1")
        visited = aliased.visit(ast.parse("2 * shifted", mode="eval"))
        self.assertEqual(ast.unparse(visited), "2 * (eta + 1)")
        features = DeclaredTimeFeatures(("sin(k * eta)",), ())
        self.assertTrue(features.depends_on_k)

    def test_narrow_derived_feature_is_not_hidden_between_samples(self):
        """A coupled equation resolves a narrow, parameterized carrier."""

        carrier = _expression(
            "exp(-((eta-center)/width)**2)", ("eta", "center", "width")
        )
        step = SimpleNamespace(
            output_name="carrier",
            compiled_expression=carrier,
            dependencies=carrier.dependencies,
        )
        rhs = _expression("carrier * state", ("carrier", "state"))
        plan = _plan(rhs, values=(step,))
        parameters = {"center": 0.391234, "width": 1e-5}
        features = compile_declared_time_features(plan, parameters)
        nodes, unresolved = resolve_declared_time_features(
            features, 0.0, 1.0, parameters, 0.00125
        )
        self.assertFalse(unresolved)
        self.assertLess(nodes.size, 300)
        self.assertLess(numpy.min(abs(nodes - parameters["center"])), 1e-6)
        dense = numpy.linspace(0.39118, 0.39129, 10001)
        exact = numpy.exp(-(((dense - parameters["center"]) / 1e-5) ** 2))
        sampled = numpy.exp(-(((nodes - parameters["center"]) / 1e-5) ** 2))
        error = numpy.max(abs(numpy.interp(dense, nodes, sampled) - exact))
        self.assertLess(error, 0.00125)

    def test_oscillation_is_resolved_when_coarse_nodes_alias(self):
        """Do not accept an oscillation merely because seed nodes match."""

        rhs = _expression("sin(64*pi*eta)**2", ("eta",))
        features = compile_declared_time_features(_plan(rhs), {})
        nodes, unresolved = resolve_declared_time_features(
            features, 0.0, 1.0, {}, 0.002
        )
        self.assertFalse(unresolved)
        dense = numpy.linspace(0.0, 1.0, 8193)
        exact = numpy.sin(64 * math.pi * dense) ** 2
        sampled = numpy.sin(64 * math.pi * nodes) ** 2
        error = numpy.max(abs(numpy.interp(dense, nodes, sampled) - exact))
        self.assertLess(error, 0.002)

    def test_shadowed_and_unsupported_dependencies_remain_unresolved(self):
        """A dynamic parameter or unknown function is never certified."""

        rhs = _expression(
            "exp(-((eta-center)/width)**2) + cosh(eta)",
            ("eta", "center", "width"),
        )
        features = compile_declared_time_features(
            _plan(rhs), {"center": 0.5, "width": 0.1}, shadowed={"center"}
        )
        self.assertTrue(any("center" in item for item in features.unsupported))
        self.assertTrue(any("cosh" in item for item in features.unsupported))
        _, unresolved = resolve_declared_time_features(
            features, 0.0, 1.0, {"center": 0.5, "width": 0.1}, 0.01
        )
        self.assertEqual(unresolved, features.unsupported)

    def test_fourier_parameter_is_bound_per_mode(self):
        """A shifted time feature follows the actual wave, not a cohort."""

        rhs = _expression("exp(-((eta-k)/width)**2)", ("eta", "k", "width"))
        features = compile_declared_time_features(_plan(rhs), {"width": 1e-4})
        self.assertTrue(features.depends_on_k)
        for wave in (0.25, 0.75):
            nodes, unresolved = resolve_declared_time_features(
                features, 0.0, 1.0, {"width": 1e-4, "k": wave}, 0.002
            )
            self.assertFalse(unresolved)
            self.assertLess(numpy.min(abs(nodes - wave)), 1e-5)

    def test_existing_sufficient_grid_is_preserved(self):
        """Local control does not alter a grid that already resolves it."""

        rhs = _expression("exp(-((eta-0.371)/0.005)**2)", ("eta",))
        features = compile_declared_time_features(_plan(rhs), {})
        nodes, _ = resolve_declared_time_features(
            features, 0.0, 1.0, {}, 0.002
        )
        dense = numpy.linspace(0.0, 1.0, 4097)
        actual, unresolved = refine_declared_time_grid(
            features, dense, {}, 0.002, nodes[1:-1]
        )
        self.assertFalse(unresolved)
        numpy.testing.assert_array_equal(actual, dense)
        coarse = numpy.linspace(0.0, 1.0, 9)
        actual, unresolved = refine_declared_time_grid(
            features, coarse, {}, 0.002, nodes[1:-1]
        )
        self.assertFalse(unresolved)
        self.assertGreater(actual.size, coarse.size)
        exact = numpy.exp(-(((dense - 0.371) / 0.005) ** 2))
        sampled = numpy.exp(-(((actual - 0.371) / 0.005) ** 2))
        error = numpy.max(abs(numpy.interp(dense, actual, sampled) - exact))
        self.assertLess(error, 0.002)

    def test_background_declarations_cannot_shadow_constant_parameters(self):
        """Only a parameter that survives background binding is constant."""

        runtime = SimpleNamespace(derived_plan=(("literal", "changing", 1),))
        contract = {
            "background_runtime": runtime,
            "model_parameters": {"fixed": 1, "changing": 2},
        }
        shadowed = shadowed_time_parameters(
            contract,
            {"fixed": 1, "changing": 2},
            {"eta": ()},
            {"fixed": (), "changing": ()},
            {"fixed": (), "changing": ()},
            (),
        )
        self.assertNotIn("fixed", shadowed)
        self.assertIn("changing", shadowed)
        contract["model_parameters"]["eta"] = 2
        shadowed = shadowed_time_parameters(contract, {}, {}, {}, {}, ())
        self.assertIn("__time_coordinate_shadowed__", shadowed)


if __name__ == "__main__":
    unittest.main()
