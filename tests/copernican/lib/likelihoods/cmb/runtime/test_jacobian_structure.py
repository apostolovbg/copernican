"""Conservative grouping and fallback tests for declared Jacobians."""

import unittest
from types import SimpleNamespace
from unittest import mock

import mpmath
import numpy

from copernican.lib.likelihoods.cmb.runtime import jacobian_structure
from copernican.lib.likelihoods.cmb.runtime.scaled_arithmetic import (
    ScaledArray,
)
from copernican.lib.perturbation_contract import _compile_expression_plan


def _graph_fixture():
    """Build a sparse graph with a derivative alias and collision block."""

    slots = tuple(
        SimpleNamespace(variable=f"x{index}", order=0, wrt="eta", index=index)
        for index in range(16)
    )
    values = (
        SimpleNamespace(
            output_name="cancel",
            compiled_expression=_compile_expression_plan("x0-x0"),
        ),
    )
    derivatives = (SimpleNamespace(output_name="x1prime", slot_name="x1"),)
    equations = tuple(
        SimpleNamespace(
            state_index=index,
            wrt="eta",
            compiled_rhs=_compile_expression_plan(
                "cancel+gain*x1prime+time*x2" if index == 0 else f"-x{index}"
            ),
            promote_from_index=None,
        )
        for index in range(16)
    )
    operator = SimpleNamespace(
        rate_expression=_compile_expression_plan("time"),
        matrix=(
            (_compile_expression_plan("0"), _compile_expression_plan("1")),
            (_compile_expression_plan("1"), _compile_expression_plan("0")),
        ),
        damping_coefficient=_compile_expression_plan("1"),
        target_slot_indices=(4, 5),
        damping_slot_indices=(6,),
    )
    return {
        "state_slots": slots,
        "value_steps": values,
        "derivative_steps": derivatives,
        "equation_steps": equations,
        "collision_runtimes": (operator,),
        "base_names": {"time", "gain"},
        "suppressed_names": (),
        "affine_system": True,
    }


class DeclaredJacobianStructureTestCase(unittest.TestCase):
    """Test declared support, grouped probes and unsupported fallback."""

    def test_declared_dependencies_rejects_missing_or_inaccurate_metadata(
        self,
    ):
        """Compare declared inputs against the expression syntax itself."""

        expression = _compile_expression_plan("sin(time)+x0*pi")
        self.assertEqual(
            set(jacobian_structure._declared_dependencies(expression)),
            {"time", "x0"},
        )
        wrong = SimpleNamespace(expression="x0+x1", dependencies=("x0",))
        self.assertIsNone(jacobian_structure._declared_dependencies(wrong))
        self.assertIsNone(jacobian_structure._declared_dependencies(None))
        self.assertIsNone(
            jacobian_structure._declared_dependencies(
                SimpleNamespace(expression="x0+", dependencies=("x0",))
            )
        )
        self.assertEqual(
            jacobian_structure._expression_dependency_mask(
                expression, {"time": 0, "x0": 8}
            ),
            8,
        )
        self.assertIsNone(
            jacobian_structure._expression_dependency_mask(
                expression, {"time": 0}
            )
        )

    def test_compile_declared_jacobian_structure_retains_possible_edges(self):
        """Keep cancelling and time-varying collision dependencies."""

        graph = _graph_fixture()
        structure = jacobian_structure.compile_declared_jacobian_structure(
            **graph
        )
        self.assertIsInstance(
            structure, jacobian_structure.DeclaredJacobianStructure
        )
        support = set(zip(structure.rows, structure.columns))
        for edge in ((0, 0), (0, 1), (0, 2), (4, 5), (5, 4), (6, 6)):
            self.assertIn(edge, support)
        self.assertLess(structure.group_count, structure.state_count)
        self.assertFalse(structure.rows.flags.writeable)
        self.assertFalse(structure.columns.flags.writeable)
        self.assertFalse(structure.groups.flags.writeable)
        for row in range(structure.state_count):
            columns = structure.columns[structure.rows == row]
            colors = structure.groups[columns]
            self.assertEqual(len(set(colors)), len(colors))

        # State-vector indices, rather than tuple order, own each dependency.
        slots = list(graph["state_slots"])
        slots[0] = SimpleNamespace(variable="x0", order=0, wrt="eta", index=1)
        slots[1] = SimpleNamespace(variable="x1", order=0, wrt="eta", index=0)
        graph["state_slots"] = tuple(slots)
        permuted = jacobian_structure.compile_declared_jacobian_structure(
            **graph
        )
        self.assertIn((0, 1), set(zip(permuted.rows, permuted.columns)))
        self.assertIn((0, 0), set(zip(permuted.rows, permuted.columns)))

    def test_compile_declared_jacobian_structure_falls_back_conservatively(
        self,
    ):
        """Unknown or unsupported graphs must retain full unit probes."""

        graph = _graph_fixture()
        variants = []
        variants.append({**graph, "affine_system": False})
        slots = list(graph["state_slots"])
        slots[0] = SimpleNamespace(variable="x0", order=0, wrt="a", index=0)
        variants.append({**graph, "state_slots": slots})
        slots = list(graph["state_slots"])
        slots[0] = SimpleNamespace(variable="x0", order=0, wrt="eta", index=1)
        variants.append({**graph, "state_slots": slots})
        bad = SimpleNamespace(expression="x0+x1", dependencies=("x0",))
        variants.append(
            {
                **graph,
                "value_steps": (
                    SimpleNamespace(
                        output_name="cancel", compiled_expression=bad
                    ),
                ),
            }
        )
        unknown = _compile_expression_plan("unclassified")
        variants.append(
            {
                **graph,
                "value_steps": (
                    SimpleNamespace(
                        output_name="cancel", compiled_expression=unknown
                    ),
                ),
            }
        )
        operator = SimpleNamespace(**vars(graph["collision_runtimes"][0]))
        operator.rate_expression = _compile_expression_plan("x0")
        variants.append({**graph, "collision_runtimes": (operator,)})
        dense_expression = _compile_expression_plan(
            "+".join(f"x{index}" for index in range(16))
        )
        dense = tuple(
            SimpleNamespace(
                state_index=index,
                wrt="eta",
                compiled_rhs=dense_expression,
                promote_from_index=None,
            )
            for index in range(16)
        )
        variants.append({**graph, "equation_steps": dense})
        for index, variant in enumerate(variants):
            with self.subTest(variant=index):
                self.assertIsNone(
                    jacobian_structure.compile_declared_jacobian_structure(
                        **variant
                    )
                )
        with mock.patch.object(
            jacobian_structure, "_MAX_DECLARED_JACOBIAN_ENTRIES", 1
        ):
            self.assertIsNone(
                jacobian_structure.compile_declared_jacobian_structure(**graph)
            )

    def test_compile_declared_jacobian_structure_tracks_promoted_states(self):
        """Higher-order slots and suppressed outputs retain their meaning."""

        graph = _graph_fixture()
        slots = list(graph["state_slots"])
        slots[1] = SimpleNamespace(variable="x0", order=1, wrt="eta", index=1)
        equations = list(graph["equation_steps"])
        equations[0] = SimpleNamespace(
            state_index=0,
            wrt="eta",
            compiled_rhs=None,
            promote_from_index=1,
        )
        equations[1] = SimpleNamespace(
            state_index=1,
            wrt="eta",
            compiled_rhs=_compile_expression_plan("-x0+suppressed"),
            promote_from_index=None,
        )
        graph.update(
            state_slots=slots,
            value_steps=(),
            derivative_steps=(),
            equation_steps=equations,
            suppressed_names=("suppressed",),
        )
        structure = jacobian_structure.compile_declared_jacobian_structure(
            **graph
        )
        support = set(zip(structure.rows, structure.columns))
        self.assertIn((0, 1), support)
        self.assertIn((1, 0), support)
        graph["suppressed_names"] = ()
        self.assertIsNone(
            jacobian_structure.compile_declared_jacobian_structure(**graph)
        )

    def test_evaluate_colored_jacobian_preserves_tiny_and_later_values(self):
        """Compare grouped probes with individual probes and an mp oracle."""

        structure = jacobian_structure.compile_declared_jacobian_structure(
            **_graph_fixture()
        )
        tiny = numpy.nextafter(0.0, 1.0)
        scales = numpy.ones(16)
        scales[1] = tiny

        def rhs(time, state):
            scalar = state.ndim == 1
            state_columns = state[:, None] if scalar else state
            physical = ScaledArray(state_columns) * ScaledArray(
                scales[:, None]
            )
            output = [-physical[index] for index in range(16)]
            output[0] = (
                physical[0]
                - physical[0]
                + physical[1] * 1e300
                + time * physical[2]
            )
            output[4] = output[4] + time * physical[5]
            output[5] = output[5] + time * physical[4]
            output[6] = output[6] + time * physical[6]
            result = numpy.stack(
                [
                    (value / ScaledArray(scales[index])).as_float()
                    for index, value in enumerate(output)
                ]
            )
            return result[:, 0] if scalar else result

        with mpmath.workdps(100):
            amplified = float(mpmath.mpf(tiny) * mpmath.mpf(1e300))
            retained = (ScaledArray(tiny) * 0.25 * 1e300).as_float()
            reference = float(
                mpmath.mpf(tiny) * mpmath.mpf(0.25) * mpmath.mpf(1e300)
            )
        self.assertEqual(tiny * 0.25, 0.0)
        self.assertAlmostEqual(retained / reference, 1.0, places=14)
        for time in (0.0, 3.0):
            with self.subTest(time=time):
                baseline = (
                    rhs(time, numpy.eye(16))
                    - rhs(time, numpy.zeros(16))[:, None]
                )
                self.assertEqual(
                    jacobian_structure.evaluate_colored_jacobian(
                        rhs, time, structure
                    ).shape,
                    (16, 16),
                )
                grouped_matrix = jacobian_structure.evaluate_colored_jacobian(
                    rhs, time, structure
                )
                grouped = grouped_matrix.toarray()
                numpy.testing.assert_array_equal(grouped, baseline)
                self.assertAlmostEqual(grouped[0, 1] / amplified, 1.0)
                self.assertEqual(grouped[0, 2], time)
                self.assertEqual(grouped[4, 5], time)
                self.assertEqual(grouped[5, 4], time)


if __name__ == "__main__":
    unittest.main()
