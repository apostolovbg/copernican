"""Focused tests for declared CMB cross-sector numerical convergence."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

import numpy

from copernican.lib.likelihoods.cmb.runtime.convergence import (
    FINAL_HIERARCHY_RELATIVE_TOLERANCE,
    FINAL_Q_GRID_RELATIVE_TOLERANCE,
    FINAL_SPECTRUM_RELATIVE_TOLERANCES,
    ConvergenceReport,
    NumericalEnvelope,
    ProductionScalarConvergenceControls,
    RefinementMetric,
    evaluate_control_refinement,
    evaluate_hierarchy_truncation_bounds,
    evaluate_momentum_grid_refinement_bounds,
    evaluate_spectrum_refinement,
    require_convergence,
    resolve_declared_numerical_envelope,
    resolve_production_scalar_convergence,
    tighter_continuous_tolerances,
)


def _final_tier_contract() -> dict[str, object]:
    """Return a compact all-sector contract at the final numerical floor."""

    numerics = {
        "ell_min": 2,
        "ell_max": 2000,
        "k_min": 1.0e-4,
        "k_max": 0.3,
        "k_sample_count": 18,
        "eta_sample_count": 192,
        "evolution_eta_sample_count": 128,
        "evolution_phase_step": 2.0,
        "ode_rtol": 1.0e-5,
        "ode_atol": 1.0e-8,
        "tight_coupling_ratio": 1600.0,
        "tight_coupling_exit_ratio": 0.1,
        "a_min": 1.0e-6,
        "source_grid_multiplier": 2,
        "initial_redshift": 2.0e4,
        "lensing_sampling_factor": 1.4,
        "photon_hierarchy_l_max": 12,
        "photon_polarization_hierarchy_l_max": 12,
        "neutrino_hierarchy_l_max": 9,
        "massive_neutrino_hierarchy_l_max": 7,
        "momentum_grids": {
            "massive_neutrino_default": {
                "count": 16,
                "q_min": 0.05,
                "q_max": 15.0,
                "quadrature_order": 2,
            }
        },
    }
    hierarchy_families = {
        "photon_temperature": SimpleNamespace(
            physical_role="photon_temperature",
            species=("photon",),
            default_l_max=8,
        ),
        "photon_polarization_e": SimpleNamespace(
            physical_role="photon_polarization",
            species=("photon",),
            default_l_max=8,
        ),
        "massless_neutrino": SimpleNamespace(
            physical_role="massless_neutrino",
            species=("massless_neutrino",),
            default_l_max=5,
        ),
        "massive_neutrino": SimpleNamespace(
            physical_role="massive_neutrino",
            species=("massive_neutrino",),
            default_l_max=5,
        ),
    }
    perturbation_data = SimpleNamespace(
        accuracy_controls={
            "accuracy_tier": "final",
            "runtime_envelope": "bounded",
        },
        hierarchy_families=hierarchy_families,
        numerics=numerics,
        sectors={"scalar": {}, "tensor": {}, "vector": {}},
    )
    return {
        "numerical": copy.deepcopy(numerics),
        "perturbation_data": perturbation_data,
    }


class ConvergenceTestCase(unittest.TestCase):
    """Validate final accuracy tiers and physical refinement reports."""

    def test_continuous_tolerance_refinement_respects_float_limits(self):
        """Reject references that SciPy would clamp or that underflow."""

        refined = tighter_continuous_tolerances(1.0e-5, 1.0e-8)
        self.assertAlmostEqual(refined[0], 1.0e-6)
        self.assertAlmostEqual(refined[1], 1.0e-9)
        self.assertIsNone(
            tighter_continuous_tolerances(
                100.0 * numpy.finfo(float).eps, 1.0e-9
            )
        )
        self.assertIsNone(
            tighter_continuous_tolerances(1.0e-5, numpy.nextafter(0.0, 1.0))
        )
        for rtol, atol in ((0.0, 1.0), (1.0, -1.0), (numpy.nan, 1.0)):
            with (
                self.subTest(rtol=rtol, atol=atol),
                self.assertRaises(ValueError),
            ):
                tighter_continuous_tolerances(rtol, atol)

    def test_public_symbols_expose_final_thresholds(self) -> None:
        """The convergence module exposes the roadmap acceptance surface."""

        self.assertEqual(FINAL_SPECTRUM_RELATIVE_TOLERANCES["TT"], 0.01)
        self.assertEqual(FINAL_SPECTRUM_RELATIVE_TOLERANCES["EE"], 0.01)
        self.assertEqual(FINAL_SPECTRUM_RELATIVE_TOLERANCES["TE"], 0.02)
        self.assertEqual(FINAL_SPECTRUM_RELATIVE_TOLERANCES["PP"], 0.03)
        self.assertEqual(FINAL_SPECTRUM_RELATIVE_TOLERANCES["lensed_BB"], 0.05)
        self.assertEqual(FINAL_Q_GRID_RELATIVE_TOLERANCE, 0.02)
        self.assertEqual(FINAL_HIERARCHY_RELATIVE_TOLERANCE, 0.01)
        self.assertEqual(NumericalEnvelope.__name__, "NumericalEnvelope")
        self.assertEqual(ConvergenceReport.__name__, "ConvergenceReport")
        self.assertEqual(RefinementMetric.__name__, "RefinementMetric")
        self.assertEqual(
            ProductionScalarConvergenceControls.__name__,
            "ProductionScalarConvergenceControls",
        )
        self.assertEqual(
            evaluate_control_refinement.__name__,
            "evaluate_control_refinement",
        )
        self.assertTrue(callable(evaluate_hierarchy_truncation_bounds))
        self.assertTrue(callable(evaluate_momentum_grid_refinement_bounds))

    def test_production_scalar_rule_resolves_declared_doubled_grid(
        self,
    ) -> None:
        """Production scalar controls retain factor, surfaces, and bounds."""

        contract = _final_tier_contract()
        contract["perturbation_data"].accuracy_controls[
            "production_scalar_convergence"
        ] = {
            "enabled": True,
            "k_refinement_factor": 2,
            "required_spectra": ["TT", "TE", "EE"],
            "relative_tolerances": {"TT": 0.01, "TE": 0.02, "EE": 0.01},
            "fail_on_nonconvergence": True,
        }
        controls = resolve_production_scalar_convergence(contract)

        self.assertTrue(controls.enabled)
        self.assertEqual(controls.k_refinement_factor, 2)
        self.assertEqual(controls.required_spectra, ("TT", "TE", "EE"))
        self.assertTrue(controls.fail_on_nonconvergence)

    def test_production_scalar_rule_rejects_invalid_factor(self) -> None:
        """A production rule cannot silently skip the doubled-grid check."""

        contract = _final_tier_contract()
        contract["perturbation_data"].accuracy_controls[
            "production_scalar_convergence"
        ] = {"enabled": True, "k_refinement_factor": 1}
        with self.assertRaisesRegex(ValueError, "at least 2"):
            resolve_production_scalar_convergence(contract)

    def test_final_tier_records_every_physical_control_family(self) -> None:
        """The final envelope records grids, sectors, hierarchies, and q."""

        envelope = resolve_declared_numerical_envelope(_final_tier_contract())
        payload = envelope.to_dict()

        self.assertEqual(payload["accuracy_tier"], "final")
        self.assertTrue(payload["bounded"])
        self.assertEqual(payload["sectors"], ["scalar", "tensor", "vector"])
        self.assertEqual(
            set(payload["hierarchy_controls"]),
            {
                "massive_neutrino",
                "massless_neutrino",
                "photon_polarization",
                "photon_temperature",
            },
        )
        self.assertEqual(
            payload["momentum_grid_controls"]["massive_neutrino_default"][
                "count"
            ],
            16,
        )
        self.assertEqual(
            payload["numerical_controls"]["lensing_sampling_factor"],
            1.4,
        )
        self.assertEqual(payload["runtime_limits"], {})

    def test_envelope_infers_sector_from_compiled_graph_metadata(self) -> None:
        """Explicit graphs without sector blocks retain their graph sector."""

        contract = {
            "perturbation_data": SimpleNamespace(
                accuracy_controls={},
                hierarchy_families={},
                numerics={},
                sectors={},
                variables={
                    "signal": SimpleNamespace(
                        sector=None,
                        tensor_character="scalar_like",
                    )
                },
                observables={
                    "TT": SimpleNamespace(
                        sector="scalar",
                        tensor_character="scalar_like",
                    )
                },
            )
        }

        envelope = resolve_declared_numerical_envelope(contract)

        self.assertEqual(envelope.sectors, ("scalar",))

    def test_final_tier_rejects_each_underresolved_control_family(
        self,
    ) -> None:
        """Final requests fail before work when any control family is short."""

        cases = {
            "background": ("eta_sample_count", 191),
            "evolution": ("evolution_eta_sample_count", 127),
            "transfer": ("k_sample_count", 17),
            "source": ("source_grid_multiplier", 1),
            "lensing": ("lensing_sampling_factor", 1.3),
            "photon hierarchy": ("photon_hierarchy_l_max", 11),
            "neutrino hierarchy": ("neutrino_hierarchy_l_max", 8),
        }
        for label, (control_name, value) in cases.items():
            with self.subTest(label=label):
                contract = _final_tier_contract()
                contract["numerical"][control_name] = value
                contract["perturbation_data"].numerics[control_name] = value
                with self.assertRaisesRegex(ValueError, "under-resolved"):
                    resolve_declared_numerical_envelope(contract)

        contract = _final_tier_contract()
        contract["perturbation_data"].numerics["momentum_grids"][
            "massive_neutrino_default"
        ]["count"] = 15
        with self.assertRaisesRegex(ValueError, "momentum_grids"):
            resolve_declared_numerical_envelope(contract)

    def test_final_tier_requires_a_bounded_runtime_envelope(self) -> None:
        """A named final tier cannot silently omit bounded work limits."""

        contract = _final_tier_contract()
        contract["perturbation_data"].accuracy_controls = {
            "accuracy_tier": "final"
        }
        with self.assertRaisesRegex(ValueError, "runtime_envelope"):
            resolve_declared_numerical_envelope(contract)

    def test_unknown_accuracy_tier_fails_loudly(self) -> None:
        """Unknown tiers cannot downgrade the final physical envelope."""

        contract = _final_tier_contract()
        accuracy_controls = contract["perturbation_data"].accuracy_controls
        accuracy_controls["accuracy_tier"] = "fast"
        with self.assertRaisesRegex(ValueError, "must be 'final'"):
            resolve_declared_numerical_envelope(contract)

    def test_spectrum_report_uses_normalized_te_and_final_thresholds(
        self,
    ) -> None:
        """Final spectrum metrics apply the required per-surface bounds."""

        fine = {
            "TT": numpy.asarray((10.0, 20.0)),
            "EE": numpy.asarray((2.0, 4.0)),
            "TE": numpy.asarray((1.0, 2.0)),
            "PP": numpy.asarray((0.4, 0.8)),
            "lensed_BB": numpy.asarray((0.2, 0.3)),
        }
        coarse = {
            name: values * factor
            for name, values, factor in (
                ("TT", fine["TT"], 1.005),
                ("EE", fine["EE"], 1.005),
                ("TE", fine["TE"], 1.01),
                ("PP", fine["PP"], 1.02),
                ("lensed_BB", fine["lensed_BB"], 1.04),
            )
        }

        report = evaluate_spectrum_refinement(coarse, fine)

        self.assertTrue(report.converged)
        self.assertEqual(set(report.metrics), set(fine))
        self.assertLess(report.metrics["TE"].relative_error, 0.02)
        require_convergence(report)

    def test_control_report_rejects_q_and_hierarchy_drift(self) -> None:
        """Q-grid and hierarchy refinements retain their named thresholds."""

        q_metric = evaluate_control_refinement(
            numpy.asarray((1.0, 0.8)),
            numpy.asarray((1.0, 1.0)),
            name="massive-neutrino q grid",
            tolerance=FINAL_Q_GRID_RELATIVE_TOLERANCE,
        )
        hierarchy_metric = evaluate_control_refinement(
            numpy.asarray((1.0, 0.98)),
            numpy.asarray((1.0, 1.0)),
            name="tensor hierarchy",
            tolerance=FINAL_HIERARCHY_RELATIVE_TOLERANCE,
        )

        self.assertFalse(q_metric.converged)
        self.assertFalse(hierarchy_metric.converged)
        with self.assertRaisesRegex(ValueError, "q grid"):
            require_convergence(q_metric)
        with self.assertRaisesRegex(ValueError, "tensor hierarchy"):
            require_convergence(hierarchy_metric)

    def test_refinement_metric_remains_finite_at_spectrum_zeroes(self) -> None:
        """Relative L-infinity refinement must tolerate physical zeroes."""

        metric = evaluate_control_refinement(
            numpy.asarray((-1.0, 0.0, 1.0)),
            numpy.asarray((-1.0, 0.0, 1.01)),
            name="cross-zero surface",
            tolerance=0.02,
        )

        self.assertTrue(metric.converged)
        self.assertTrue(numpy.isfinite(metric.relative_error))

    def test_lensing_cross_refinement_uses_matching_auto_spectra(self) -> None:
        """TP and EP cannot pass by ignoring changes in their covariance."""
        coarse = {
            "TT": numpy.asarray((1.0, 1.0)),
            "EE": numpy.asarray((1.0, 1.0)),
            "PP": numpy.asarray((1.0, 1.0)),
            "BB": numpy.zeros(2),
            "TP": numpy.asarray((0.1, -0.1)),
            "EP": numpy.asarray((0.1, -0.1)),
        }
        fine = {name: values.copy() for name, values in coarse.items()}
        required = ("BB", "TP", "EP")
        self.assertTrue(
            evaluate_spectrum_refinement(
                coarse, fine, required_spectra=required
            ).converged
        )
        fine["TT"] *= 0.25
        fine["EE"] *= 0.25
        report = evaluate_spectrum_refinement(
            coarse, fine, required_spectra=required
        )
        self.assertTrue(report.metrics["BB"].converged)
        self.assertFalse(report.metrics["TP"].converged)
        self.assertFalse(report.metrics["EP"].converged)
        sector_coarse = {
            f"scalar_{name}": coarse[name] for name in ("TT", "PP", "TP")
        }
        sector_fine = {
            f"scalar_{name}": fine[name] for name in ("TT", "PP", "TP")
        }
        sector_report = evaluate_spectrum_refinement(
            sector_coarse, sector_fine, required_spectra=("scalar_TP",)
        )
        self.assertFalse(sector_report.metrics["scalar_TP"].converged)

    def test_q_bound_measures_count_and_both_thermal_tails(self) -> None:
        """A resolved q surface passes an independent support refinement."""

        evidence = evaluate_momentum_grid_refinement_bounds(
            {
                "massive_neutrino_default": {
                    "count": 32,
                    "q_min": 0.02,
                    "q_max": 24.0,
                    "quadrature_order": 2,
                }
            },
            mass_ratio_max=400.0,
        )["massive_neutrino_default"]

        self.assertTrue(evidence["converged"])
        self.assertGreater(
            evidence["refined"]["count"],
            evidence["coarse"]["count"],
        )
        self.assertLess(
            evidence["refined"]["q_min"],
            evidence["coarse"]["q_min"],
        )
        self.assertGreater(
            evidence["refined"]["q_max"],
            evidence["coarse"]["q_max"],
        )

    def test_q_bound_rejects_insufficient_support(self) -> None:
        """A short sparse q grid cannot claim a configured validated bound."""

        evidence = evaluate_momentum_grid_refinement_bounds(
            {
                "truncated": {
                    "count": 8,
                    "q_min": 0.1,
                    "q_max": 8.0,
                    "quadrature_order": 2,
                }
            },
            mass_ratio_max=400.0,
        )["truncated"]

        self.assertFalse(evidence["converged"])
        self.assertGreater(evidence["relative_error"], 0.02)

    def test_hierarchy_bound_requires_assumptions_domain_and_error(
        self,
    ) -> None:
        """Hierarchy status follows the bound, not the configured depth."""

        valid = evaluate_hierarchy_truncation_bounds(
            {
                "photons": {
                    "closure": "free_streaming_scalar",
                    "phase_domain": (0.0, 8.0),
                    "terminal_multipole": 28,
                    "relative_bound": 1.0e-4,
                    "assumptions": ("free streaming",),
                    "validated": True,
                }
            }
        )["photons"]
        invalid = evaluate_hierarchy_truncation_bounds(
            {
                "photons": {
                    "closure": "free_streaming_scalar",
                    "phase_domain": (0.0, 8.0),
                    "terminal_multipole": 28,
                    "relative_bound": 0.1,
                    "assumptions": (),
                    "validated": True,
                }
            }
        )["photons"]

        self.assertTrue(valid["converged"])
        self.assertFalse(invalid["converged"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
