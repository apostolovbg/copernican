"""Direct tests for declared constraint-history validation."""

import unittest
import weakref
from types import SimpleNamespace

import numpy

from copernican.lib.likelihoods.cmb.runtime import constraint_validation


class ConstraintValidationTestCase(unittest.TestCase):
    """Exercise constraint evidence independently from mode execution."""

    def test_validate_declared_conservation_rules_keeps_tiny_inputs(self):
        """A later amplification must still trigger the declared tolerance."""

        from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
            ScaledArray,
            ScaledContext,
        )

        tiny = numpy.nextafter(0.0, 1.0)
        context = ScaledContext({"gain": 1.0e300})
        context["x"] = ScaledArray(tiny) * 0.25
        expression = SimpleNamespace(expression="gain*x")
        rule = SimpleNamespace(
            kind="absolute_max",
            dependencies=("gain", "x"),
            compiled_expression=expression,
            tolerance=tiny * 1.0e300 / 8.0,
        )
        perturbations = SimpleNamespace(conservation_rules={"tiny": rule})
        with self.assertRaisesRegex(ValueError, "exceeded tolerance"):
            constraint_validation._validate_declared_conservation_rules(
                perturbation_data=perturbations, context=context, k_value=1.0
            )

    def test_conservation_rules_release_bounded_graph_inputs(self):
        """Independent rules must not retain every evaluated graph row."""

        from copernican.lib.likelihoods.cmb.runtime import evolution

        grid = numpy.linspace(0.0, 1.0, 1024)
        names = [f"value_{index}" for index in range(64)]
        steps = tuple(
            SimpleNamespace(
                output_name=name,
                dependencies=("seed",),
                compiled_expression=SimpleNamespace(expression="seed*0.1"),
            )
            for name in names
        )
        plan = SimpleNamespace(
            value_steps=steps,
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )

        class TrackingGraph(evolution._BoundedScaledGraphContext):
            def __init__(self):
                super().__init__({"seed": grid}, plan, grid, cache_bytes=16384)
                self.references = []
                self.peak_live = 0

            def __getitem__(self, name):
                value = super().__getitem__(name)
                if name in names:
                    self.references.append(weakref.ref(value.mantissa))
                    self.peak_live = max(
                        self.peak_live,
                        sum(
                            reference() is not None
                            for reference in self.references
                        ),
                    )
                return value

        context = TrackingGraph()
        evolution._resolve_scaled_graph_context(
            context, plan, eta_grid=grid, retained_names=set(names)
        )
        context.references.clear()
        context.peak_live = 0
        rules = {
            name: SimpleNamespace(
                kind="absolute_max",
                dependencies=(name,),
                compiled_expression=SimpleNamespace(expression=name),
                tolerance=1.0,
            )
            for name in names
        }
        constraint_validation._validate_declared_conservation_rules(
            perturbation_data=SimpleNamespace(conservation_rules=rules),
            context=context,
            k_value=1.0,
        )
        self.assertLessEqual(context.peak_live, 4)
        self.assertLessEqual(context.cached_bytes, context.cache_limit)

    def test_conservation_rules_keep_raw_graph_rows_bounded(self):
        """Rule evaluation must not materialize evicted raw graph rows."""

        from copernican.lib.likelihoods.cmb.runtime import evolution

        grid = numpy.linspace(0.0, 1.0, 1024)
        names = [f"value_{index}" for index in range(64)]
        steps = tuple(
            SimpleNamespace(
                output_name=name,
                dependencies=("seed",),
                compiled_expression=SimpleNamespace(expression="seed*0.1"),
            )
            for name in names
        )
        plan = SimpleNamespace(
            value_steps=steps,
            derivative_steps=(),
            runtime_spec=SimpleNamespace(evolution_variable="eta"),
        )

        class TrackingGraph(evolution._BoundedRawGraphContext):
            def __init__(self):
                super().__init__({"seed": grid}, plan, grid, cache_bytes=16384)
                self.references = []
                self.peak_live = 0

            def __getitem__(self, name):
                value = super().__getitem__(name)
                if name in names:
                    self.references.append(weakref.ref(value))
                    self.peak_live = max(
                        self.peak_live,
                        sum(ref() is not None for ref in self.references),
                    )
                return value

        context = TrackingGraph()
        evolution._resolve_declared_graph_context(
            context, None, eta_grid=grid, execution_plan=plan
        )
        context.references.clear()
        context.peak_live = 0
        rules = {
            name: SimpleNamespace(
                kind="absolute_max",
                dependencies=(name,),
                compiled_expression=SimpleNamespace(expression=name),
                tolerance=1.0,
            )
            for name in names
        }
        perturbations = SimpleNamespace(conservation_rules=rules)
        constraint_validation._validate_declared_conservation_rules(
            perturbation_data=perturbations, context=context, k_value=1.0
        )
        self.assertLessEqual(context.peak_live, 4)
        self.assertLessEqual(context.cached_bytes, context.cache_limit)
        rules[names[-1]].tolerance = 0.01
        with self.assertRaisesRegex(ValueError, "exceeded tolerance"):
            constraint_validation._validate_declared_conservation_rules(
                perturbation_data=perturbations, context=context, k_value=1.0
            )

    def test_scalar_constraint_acceptance_is_resolution_aware(
        self,
    ) -> None:
        """Reference tolerances apply only to sufficiently resolved grids."""

        context = {
            "einstein_energy_residual": numpy.full(8, 5.0e-3),
        }
        controls = {
            "scalar_constraint_reference_eta_samples": 16,
            "scalar_constraint_tolerances": {
                "einstein_energy_residual": 1.0e-3,
            },
        }
        diagnostics = (
            constraint_validation._validate_scalar_constraint_histories(
                perturbation_data=SimpleNamespace(conservation_rules={}),
                context=context,
                eta_grid=numpy.arange(8, dtype=float),
                accuracy_controls=controls,
                k_value=0.1,
            )
        )

        self.assertFalse(diagnostics["einstein_energy_residual"]["enforced"])
        self.assertFalse(
            diagnostics["einstein_energy_residual"]["reference_resolution_met"]
        )
        self.assertEqual(
            diagnostics["einstein_energy_residual"]["resolution_status"],
            "under_resolved",
        )
        self.assertEqual(
            diagnostics["einstein_energy_residual"]["physical_judgement"],
            "deferred",
        )
        self.assertEqual(
            diagnostics["einstein_energy_residual"]["normalization_source"],
            "residual_magnitude_fallback",
        )
        self.assertEqual(
            diagnostics["einstein_energy_residual"]["tolerance_kind"],
            "normalized",
        )
        self.assertGreater(
            float(diagnostics["einstein_energy_residual"]["maximum_absolute"]),
            float(diagnostics["einstein_energy_residual"]["tolerance"]),
        )

        controls["scalar_constraint_reference_eta_samples"] = 8
        with self.assertRaisesRegex(
            ValueError,
            "Scalar Einstein constraint exceeded tolerance",
        ):
            constraint_validation._validate_scalar_constraint_histories(
                perturbation_data=SimpleNamespace(conservation_rules={}),
                context=context,
                eta_grid=numpy.arange(8, dtype=float),
                accuracy_controls=controls,
                k_value=0.1,
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
