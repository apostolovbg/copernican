"""Tests for fixed-parameter CCMBS diagnostics and model discovery."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy
import yaml

from copernican.lib import model_adapter, model_coder, model_spec_validator
from copernican.lib.likelihoods.cmb import cmb as cmb_api
from copernican.lib.likelihoods.cmb import diagnostics
from copernican.lib.likelihoods.cmb.contracts import CMBResult
from copernican.lib.likelihoods.cmb.contracts_audit import (
    assert_bundled_cmb_contracts,
    audit_bundled_cmb_contracts,
)
from copernican.lib.likelihoods.cmb.diagnostics import (
    BUNDLED_CMB_MODEL_FILENAMES,
    CAMB_COMPARABLE_CMB_MODEL_FILENAMES,
    CMB_CERTIFICATION_TIER,
    CMB_CORPUS_BASELINE_REQUEST,
    CMB_PARITY_CERTIFICATION_TIER,
    CMB_USMF2_BASELINE_TIERS,
    CMBCorpusBaselineRow,
    CMBModelDiagnostic,
    CMBModelDiscoveryRecord,
    _jsonable,
    _run_scalar_batch_cache_check,
    assess_acoustic_structure,
    assess_cmb_cache_request_sequence,
    assess_physical_spectrum_shape,
    assess_scalar_batch_cache_evidence,
    audit_cmb_repository_integrity,
    audit_source_history_residuals,
    build_bundled_cmb_full_matrix_report,
    build_bundled_cmb_matrix_report,
    build_cmb_certification_report,
    build_cmb_corpus_baseline_report,
    build_cmb_parity_matrix_report,
    build_cmb_parity_report,
    build_final_cmb_certification_report,
    compare_cmb_spectra_to_reference,
    compare_full_cmb_observable_parity,
    declared_cmb_spectrum_names,
    discover_cmb_model_records,
    discover_cmb_plugins,
    read_cmb_parity_matrix_report,
    read_final_cmb_certification_report,
    resolve_source_residual_audit_controls,
    run_bundled_cmb_corpus_baseline,
    run_cmb_model_diagnostic,
    run_cmb_parity_matrix,
    run_final_cmb_certification,
    run_fixed_lcdm_cmb_parity,
    write_bundled_cmb_full_matrix_report,
    write_cmb_certification_report,
    write_cmb_corpus_baseline_report,
    write_cmb_parity_matrix_report,
    write_final_cmb_certification_report,
)
from copernican.lib.likelihoods.cmb.results import CMBBatchResult
from copernican.lib.likelihoods.cmb.runtime import cache
from tests.project.lib import scientific_acceptance


class CCMBSDiagnosticTestCase(unittest.TestCase):
    """Verify raw fixed-point evidence is captured before plotting."""

    def test_unresolved_explicit_time_feature_blocks_parity_evidence(self):
        """A missed time-expression bound cannot certify a parity row."""

        payload = {
            "runtime_evidence": {
                "unresolved_explicit_time_features": ["cosh(eta)"]
            }
        }
        issues = diagnostics._parity_runtime_evidence_issues(payload)
        self.assertIn("explicit time-feature resolution is unresolved", issues)

    @staticmethod
    def _declaration_without_solver_controls(model_data):
        """Keep legacy test controls out of source-validated YAML."""

        declaration = copy.deepcopy(model_data)
        cmb_contract = declaration.get("cmb", {})
        cmb_contract.pop("numerical", None)
        perturbations = cmb_contract.get("perturbations", {}) or {}
        perturbations.pop("numerics", None)
        perturbations.pop("accuracy_controls", None)
        return declaration

    @staticmethod
    def _build_legacy_diagnostic_plugin(source_path, model_data):
        """Apply reduced-grid controls only after clean YAML validation."""

        with tempfile.TemporaryDirectory() as cache_dir:
            cache_path = model_spec_validator.validate_and_cache_model(
                source_path,
                cache_dir,
            )
            functions, parsed = model_coder.generate_callables(cache_path)
        parsed["cmb"] = copy.deepcopy(model_data["cmb"])
        plugin = model_adapter.build_plugin(parsed, functions)
        plugin.MODEL_FILENAME = source_path.name
        return plugin

    def test_request_overrides_update_prepared_engine_plan(self):
        """Diagnostic grids override the immutable plan at the request edge."""

        contract = {
            "numerical": {"k_sample_count": 8},
            "_engine_numerical_plan": {"k_sample_count": 8},
        }

        bound = diagnostics._bound_contract(
            contract,
            {"k_sample_count": 64},
        )

        self.assertEqual(bound["numerical"]["k_sample_count"], 64)
        self.assertEqual(
            bound["_engine_numerical_plan"]["k_sample_count"],
            64,
        )
        self.assertEqual(
            bound["_numerical_overrides"],
            {"k_sample_count": 64},
        )

    def test_request_shape_replans_prepared_diagnostic_contract(self):
        """Diagnostic binding follows the requested ell range."""

        contract = {
            "numerical": {
                "ell_min": 2,
                "ell_max": 2500,
                "k_max": 1.0,
            },
            "_engine_numerical_plan": {
                "ell_min": 2,
                "ell_max": 2500,
                "k_max": 1.0,
            },
        }

        bound = diagnostics._bound_contract(
            contract,
            {"k_sample_count": 256},
            ells=(2, 20, 100, 300),
        )

        self.assertEqual(bound["numerical"]["ell_max"], 300)
        self.assertLess(bound["numerical"]["k_max"], 1.0)
        self.assertEqual(bound["numerical"]["k_sample_count"], 256)
        self.assertEqual(
            bound["_engine_numerical_plan"]["ell_max"],
            300,
        )

    def test_full_parity_helpers_build_and_compare_raw_rows(self):
        """Full parity helpers preserve strict raw-row acceptance."""

        ell_values = (2, 20)
        c_values = numpy.asarray([1.0, 2.0])
        d_values = (
            c_values
            * (numpy.asarray(ell_values) * (numpy.asarray(ell_values) + 1.0))
            / (2.0 * numpy.pi)
        )
        reference = {
            "ell_values": ell_values,
            "spectra": {
                "TT": {"C_ell": c_values, "D_ell": d_values},
            },
        }
        actual = {"ell_values": ell_values, "TT": d_values}
        kwargs = {
            "refinement": {"converged": True},
            "fixture_digest": "b" * 64,
            "require_fixture_digest": True,
        }
        self.assertTrue(
            compare_full_cmb_observable_parity(actual, reference, **kwargs)[
                "accepted"
            ]
        )
        report = build_cmb_parity_report(actual, reference, **kwargs)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["row_count"], 1)

    def test_jsonable_normalizes_extended_precision_arrays(self):
        """Canonical reports must encode NumPy extended scalars."""

        payload = _jsonable(
            {
                "array": numpy.asarray(
                    [numpy.longdouble("1.25"), numpy.longdouble("2.5")]
                ),
                "scalar": numpy.longdouble("3.75"),
            }
        )

        self.assertEqual(payload, {"array": [1.25, 2.5], "scalar": 3.75})

    @staticmethod
    def _low_resolution_plugin():
        """Build a small USMF2 graph suitable for a bounded unit test."""

        source_path = (
            Path(__file__).resolve().parents[5]
            / "copernican"
            / "models"
            / "model_usmf2.yml"
        )
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        cmb_data = model_data["cmb"]
        # Solver controls are engine-owned; fixtures may add explicit
        # diagnostic overrides without requiring them in model declarations.
        cmb_data.setdefault("numerical", {})
        cmb_data.setdefault("perturbations", {})
        cmb_data["perturbations"].setdefault("numerics", {})
        cmb_data["perturbations"].setdefault("accuracy_controls", {})
        for controls in (
            cmb_data["numerical"],
            cmb_data["perturbations"]["numerics"],
        ):
            controls.update(
                {
                    "ell_min": 2,
                    "ell_max": 20,
                    "k_min": 1.0e-4,
                    "k_max": 2.0e-2,
                    "k_sample_count": 8,
                    "eta_sample_count": 32,
                    "source_grid_multiplier": 1,
                    "a_min": 1.0e-2,
                    "initial_redshift": 99.0,
                }
            )
        accuracy_controls = cmb_data["perturbations"]["accuracy_controls"]
        accuracy_controls["scalar_reference_ells"] = [2, 20]
        accuracy_controls["minimum_k_sample_count"] = 1
        return CCMBSDiagnosticTestCase._build_legacy_diagnostic_plugin(
            source_path,
            model_data,
        )

    @staticmethod
    def _universal_recombination_fixture(model_name: str):
        """Return a bounded valid theory with a non-standard opacity law."""

        source_path = (
            Path(__file__).resolve().parents[5]
            / "copernican"
            / "models"
            / "model_lcdm.yml"
        )
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        model_data["model_name"] = model_name
        cmb_data = model_data["cmb"]
        cmb_data.setdefault("numerical", {})
        cmb_data.setdefault("perturbations", {})
        cmb_data["perturbations"].setdefault("numerics", {})
        cmb_data["perturbations"].setdefault("accuracy_controls", {})
        model_data["cmb"]["background"]["recombination"] = {
            "quantities": {
                "hydrogen_temperature_K": "2.2 * (1.0 + z)",
                "hydrogen_alpha_B": (
                    "1.7e-19 * " "((hydrogen_temperature_K / 3000.0) ** -0.4)"
                ),
                "beta_continuum": (
                    "8.0e-20 * " "((hydrogen_temperature_K / 3000.0) ** 0.3)"
                ),
                "peebles_c": "0.63",
            }
        }
        for controls in (
            cmb_data["numerical"],
            cmb_data["perturbations"]["numerics"],
        ):
            controls.update(
                {
                    "ell_min": 2,
                    "ell_max": 20,
                    "k_min": 1.0e-4,
                    "k_max": 1.0e-2,
                    "k_sample_count": 1,
                    "eta_sample_count": 16,
                    "source_grid_multiplier": 1,
                }
            )
        accuracy_controls = cmb_data["perturbations"]["accuracy_controls"]
        accuracy_controls["scalar_reference_ells"] = [2, 20]
        accuracy_controls["minimum_k_sample_count"] = 1
        return model_data

    @staticmethod
    def _bounded_bundled_fixture(filename: str, model_name: str):
        """Return one bounded renamed declaration from the model corpus."""

        source_path = (
            Path(__file__).resolve().parents[5]
            / "copernican"
            / "models"
            / filename
        )
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        model_data["model_name"] = model_name
        cmb_data = model_data["cmb"]
        cmb_data.setdefault("numerical", {})
        cmb_data.setdefault("perturbations", {})
        cmb_data["perturbations"].setdefault("numerics", {})
        cmb_data["perturbations"].setdefault("accuracy_controls", {})
        for controls in (
            cmb_data["numerical"],
            cmb_data["perturbations"]["numerics"],
        ):
            controls.update(
                {
                    "ell_min": 2,
                    "ell_max": 20,
                    "k_min": 1.0e-4,
                    "k_max": 2.0e-2,
                    "k_sample_count": 1,
                    "eta_sample_count": 16,
                    "source_grid_multiplier": 1,
                }
            )
        accuracy_controls = cmb_data["perturbations"]["accuracy_controls"]
        accuracy_controls["scalar_reference_ells"] = [2, 20]
        accuracy_controls["minimum_k_sample_count"] = 1
        return model_data

    @staticmethod
    def _corpus_fixture_report(
        filename: str,
        *,
        decision: str = "rejected",
    ) -> CMBModelDiagnostic:
        """Build complete raw evidence without invoking the costly runtime."""

        raw_spectra = {
            "TT": numpy.asarray([1.0, 2.0, 3.0]),
            "TE": numpy.asarray([-0.2, 0.0, 0.2]),
            "EE": numpy.asarray([0.1, 0.3, 0.5]),
        }
        failure = None
        availability = "measured"
        if decision == "rejected":
            availability = "rejected"
            failure = {
                "error_type": "FixtureRejection",
                "category": "rejected",
                "message": "The fixture preserves a pre-repair rejection.",
            }
        return CMBModelDiagnostic(
            model_filename=filename,
            model_name=filename.removeprefix("model_").removesuffix(".yml"),
            parameter_names=("H_0",),
            parameter_values=(70.0,),
            requested_ells=tuple(CMB_CORPUS_BASELINE_REQUEST["ells"]),
            requested_spectra=("TT", "TE", "EE"),
            spectra=raw_spectra,
            raw_spectra=raw_spectra,
            raw_transfer_components={
                "temperature_source": numpy.asarray([0.1, 0.2, 0.3]),
            },
            runtime_envelope={
                "configured_numerical_controls": {
                    "k_sample_count": 1024,
                    "eta_sample_count": 192,
                },
                "effective_numerical_controls": {
                    "k_sample_count": 1024,
                    "eta_sample_count": 192,
                },
                "k_grid_actual_count": 1024,
                "source_history_residual_sample_schema": 1,
                "source_history_residual_samples_by_k": {
                    "0.100000": {
                        "sample_count": 1,
                        "samples": ({"eta": 1.0, "Theta_0": 0.2},),
                    },
                },
            },
            refinement={
                "axis": "k_sample_count",
                "base_count": 1024,
                "refined_count": 2048,
                "converged": False,
            },
            shape={"finite": True},
            acoustic_structure={"available": True},
            source_residual_audit={
                "available": True,
                "converged": False,
                "residual_vectors": {"metric": [0.0, 0.0]},
            },
            contract_identity={"sha256": f"contract-{filename}"},
            cache_identity={
                "base": {"available": True, "sha256": f"base-{filename}"},
                "refined": {
                    "available": True,
                    "sha256": f"refined-{filename}",
                },
            },
            availability=availability,
            failure=failure,
        )

    @classmethod
    def _corpus_fixture_row(
        cls,
        filename: str,
        *,
        decision: str = "rejected",
    ) -> CMBCorpusBaselineRow:
        """Wrap one fixed raw diagnostic in a complete baseline row."""

        report = cls._corpus_fixture_report(filename, decision=decision)
        incomplete = decision == "unclassified"
        return CMBCorpusBaselineRow(
            model_filename=filename,
            model_name=report.model_name,
            decision=decision,
            diagnostic=report,
            contract_audit={"valid": True},
            source_graph_audit={"valid": True},
            request_identity={
                "baseline_request_sha256": "fixture-request",
                "parameter_source": "model_initial_guesses",
            },
            projection_metadata={
                "configured_numerical_controls": {
                    "k_sample_count": 1024,
                    "eta_sample_count": 192,
                },
                "effective_numerical_controls": {
                    "k_sample_count": 1024,
                    "eta_sample_count": 192,
                },
                "k_grid_actual_count": 1024,
            },
            source_history_metadata={
                "available": True,
                "raw_data_path": (
                    "diagnostic.runtime_envelope."
                    "source_history_residual_samples_by_k"
                ),
                "sample_schema": 1,
                "mode_count": 1,
                "sample_count": 1,
            },
            work_estimate={
                "unit": "grid_product_lower_bound",
                "not_a_wall_clock_estimate": True,
            },
            completion_state="incomplete" if incomplete else "completed",
            decision_context=(
                {"remaining_tiers": ({"id": "final"},)} if incomplete else {}
            ),
        )

    def test_corpus_baseline_request_is_explicit_and_versioned(self):
        """Every corpus record must derive from one direct fixed request."""

        request = CMB_CORPUS_BASELINE_REQUEST

        self.assertEqual(request["schema_version"], 1)
        self.assertEqual(request["id"], "ccmbs-corpus-baseline-v1")
        self.assertEqual(request["parameter_source"], "model_initial_guesses")
        self.assertEqual(request["ells"][0], 2)
        self.assertEqual(request["ells"][-1], 300)
        self.assertEqual(request["spectra"], ("TT", "TE", "EE"))
        self.assertEqual(
            request["numerical_overrides"],
            {"k_sample_count": 1024, "eta_sample_count": 192},
        )
        self.assertEqual(
            request["source_anchor_policy"],
            "quartiles-plus-visibility-peak-v1",
        )
        self.assertEqual(
            request["refinement"],
            {"axis": "k_sample_count", "factor": 2, "required": True},
        )

    def test_corpus_baseline_serializes_each_frozen_row_once(self):
        """The pre-repair record remains complete and deterministic."""

        rows = [
            self._corpus_fixture_row(
                filename,
                decision=(
                    "unclassified"
                    if filename == "model_usmf2.yml"
                    else "rejected"
                ),
            )
            for filename in BUNDLED_CMB_MODEL_FILENAMES
        ]

        first = build_cmb_corpus_baseline_report(reversed(rows))
        second = build_cmb_corpus_baseline_report(rows)

        self.assertTrue(first["complete"])
        self.assertTrue(first["evidence_complete"])
        self.assertFalse(first["decision_complete"])
        self.assertEqual(first["record_sha256"], second["record_sha256"])
        self.assertEqual(len(first["rows"]), 10)
        self.assertEqual(first["outcome_counts"]["rejected"], 9)
        self.assertEqual(first["unclassified_models"], ["model_usmf2.yml"])
        self.assertEqual(
            first["rows"][0]["diagnostic"]["raw_spectra"],
            {
                "EE": [0.1, 0.3, 0.5],
                "TE": [-0.2, 0.0, 0.2],
                "TT": [1.0, 2.0, 3.0],
            },
        )
        self.assertTrue(
            first["rows"][0]["source_history_metadata"]["available"]
        )

        with tempfile.TemporaryDirectory() as output_directory:
            destination = Path(output_directory) / "corpus-baseline.json"
            written = write_cmb_corpus_baseline_report(rows, destination)
            self.assertEqual(written["record_sha256"], first["record_sha256"])
            self.assertIn(
                "record_sha256",
                destination.read_text(encoding="utf-8"),
            )

    def test_corpus_baseline_keeps_usmf2_incomplete_until_final_tier(self):
        """Partial USMF2 work remains unclassified rather than unavailable."""

        class Plugin:
            """Provide the frozen filename and direct parameters to a mock."""

            valid_for_cmb = True
            PARAMETER_NAMES = ("H_0",)
            INITIAL_GUESSES = (70.0,)

            def __init__(self, filename: str) -> None:
                self.MODEL_FILENAME = filename
                self.MODEL_NAME = filename.removeprefix("model_").removesuffix(
                    ".yml"
                )

        class Audit:
            """Supply the immutable audit shape needed by a baseline row."""

            def __init__(self, filename: str) -> None:
                self.model_filename = filename

            def to_dict(self) -> dict[str, object]:
                return {"model_filename": self.model_filename, "valid": True}

        plugins = tuple(
            Plugin(filename) for filename in BUNDLED_CMB_MODEL_FILENAMES
        )
        discovery_records = tuple(
            CMBModelDiscoveryRecord(
                model_filename=plugin.MODEL_FILENAME,
                model_name=plugin.MODEL_NAME,
                status="ready",
                plugin=plugin,
            )
            for plugin in plugins
        )
        audits = tuple(
            Audit(filename) for filename in BUNDLED_CMB_MODEL_FILENAMES
        )

        def fixture_run(plugin, **_kwargs):
            """Return raw fixed-point evidence without executing CCMBS."""

            return self._corpus_fixture_report(plugin.MODEL_FILENAME)

        with (
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "discover_cmb_plugins",
                return_value=plugins,
            ),
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "discover_cmb_model_records",
                return_value=discovery_records,
            ),
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "audit_bundled_cmb_contracts",
                return_value=audits,
            ),
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "audit_bundled_cmb_source_graphs",
                return_value=audits,
            ),
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "run_cmb_model_diagnostic",
                side_effect=fixture_run,
            ) as runner,
        ):
            partial = run_bundled_cmb_corpus_baseline(
                usmf2_progression=CMB_USMF2_BASELINE_TIERS[:1]
            )
            complete = run_bundled_cmb_corpus_baseline()

        partial_row = next(
            row
            for row in partial["rows"]
            if row["model_filename"] == "model_usmf2.yml"
        )
        complete_row = next(
            row
            for row in complete["rows"]
            if row["model_filename"] == "model_usmf2.yml"
        )
        self.assertTrue(partial["complete"])
        self.assertFalse(partial["decision_complete"])
        self.assertEqual(partial_row["decision"], "unclassified")
        self.assertEqual(partial_row["completion_state"], "incomplete")
        self.assertEqual(
            len(partial_row["decision_context"]["remaining_tiers"]),
            2,
        )
        self.assertNotIn("timeout", str(partial_row).lower())
        self.assertTrue(complete["complete"])
        self.assertTrue(complete["decision_complete"])
        self.assertEqual(complete_row["decision"], "rejected")
        self.assertEqual(complete_row["completion_state"], "completed")
        self.assertEqual(len(complete_row["progression"]), 3)
        self.assertEqual(runner.call_count, 22)

    def test_discovery_covers_every_bundled_cmb_model(self) -> None:
        """The harness must enumerate the complete bundled CMB corpus."""

        plugins = discover_cmb_plugins()
        self.assertEqual(len(plugins), 10)
        self.assertEqual(
            {plugin.MODEL_FILENAME for plugin in plugins},
            {
                "model_lcdm.yml",
                "model_lcdm_mnu.yml",
                "model_qauc.yml",
                "model_qrsf.yml",
                "model_ref_planck2018.yml",
                "model_tog.yml",
                "model_torg.yml",
                "model_usmf2.yml",
                "model_w0wa.yml",
                "model_wcdm.yml",
            },
        )

    def test_discovery_records_disabled_and_invalid_future_models(
        self,
    ) -> None:
        """Discovery retains disabled and malformed future files."""

        source_path = (
            Path(__file__).resolve().parents[5]
            / "copernican"
            / "models"
            / "model_lcdm.yml"
        )
        with tempfile.TemporaryDirectory() as directory:
            models_path = Path(directory)
            disabled = yaml.safe_load(source_path.read_text(encoding="utf-8"))
            disabled["valid_for_cmb"] = False
            (models_path / "model_disabled.yml").write_text(
                yaml.safe_dump(disabled, sort_keys=False),
                encoding="utf-8",
            )
            (models_path / "model_invalid.yml").write_text(
                "valid_for_cmb: true\n",
                encoding="utf-8",
            )
            records = discover_cmb_model_records(models_path)

        self.assertEqual(
            [record.model_filename for record in records],
            ["model_disabled.yml", "model_invalid.yml"],
        )
        self.assertEqual(records[0].status, "unavailable")
        self.assertEqual(records[1].status, "rejected")
        self.assertFalse(records[1].ready)
        self.assertEqual(
            records[1].failure["category"],
            "declaration_invalidity",
        )
        self.assertEqual(
            CMBModelDiscoveryRecord(
                model_filename="model_fixture.yml",
                model_name="fixture",
                status="ready",
                plugin=object(),
            ).to_dict()["status"],
            "ready",
        )

    def test_discovery_compiles_valid_future_model_fixture(self) -> None:
        """A valid declarative future filename follows the CCMBS route."""

        source_path = (
            Path(__file__).resolve().parents[5]
            / "copernican"
            / "models"
            / "model_lcdm.yml"
        )
        with tempfile.TemporaryDirectory() as directory:
            fixture_path = Path(directory) / "model_future_lcdm.yml"
            fixture_path.write_text(
                source_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            records = discover_cmb_model_records(directory)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].status, "ready")
        self.assertIsNotNone(records[0].plugin)
        self.assertEqual(
            records[0].plugin.MODEL_FILENAME,
            "model_future_lcdm.yml",
        )

    def test_universal_discovery_executes_nonstandard_recombination(self):
        """Novel names and recombination laws use one theory-neutral route."""

        spectra = ("BB", "EE", "EP", "PP", "TE", "TP", "TT")
        cache.clear_cmb_caches()
        with tempfile.TemporaryDirectory() as directory:
            models_path = Path(directory)
            first_data = self._universal_recombination_fixture("Fairy Dust")
            second_data = self._universal_recombination_fixture(
                "Unrelated Model Name"
            )
            first_path = models_path / "model_fairy_dust.yaml"
            second_path = models_path / "model_unrelated_name.yml"
            first_path.write_text(
                yaml.safe_dump(
                    self._declaration_without_solver_controls(first_data),
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            second_path.write_text(
                yaml.safe_dump(
                    self._declaration_without_solver_controls(second_data),
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            records = discover_cmb_model_records(models_path)
            self.assertEqual(
                tuple(record.status for record in records),
                ("ready", "ready"),
            )
            self.assertEqual(
                records[0].plugin.CMB_DECLARED_RUNTIME.runtime_signature,
                records[1].plugin.CMB_DECLARED_RUNTIME.runtime_signature,
            )
            plugins = (
                self._build_legacy_diagnostic_plugin(first_path, first_data),
                self._build_legacy_diagnostic_plugin(second_path, second_data),
            )
            results = []
            for plugin in plugins:
                results.append(
                    cmb_api.compute_cmb_spectrum_cached(
                        plugin,
                        plugin.INITIAL_GUESSES,
                        (2,),
                        spectra=spectra,
                    )
                )

        for result in results:
            self.assertEqual(set(result), set(spectra))
            for values in result.values():
                self.assertTrue(numpy.all(numpy.isfinite(values)))
        for spectrum in spectra:
            numpy.testing.assert_allclose(
                results[0][spectrum],
                results[1][spectrum],
                rtol=1.0e-12,
                atol=1.0e-30,
            )
        performance = cache.cmb_performance_stats()
        self.assertEqual(int(performance["requests"]), 2)
        self.assertEqual(int(performance["cache_hits"]), 1)
        self.assertEqual(
            cache.latest_cmb_performance_record()["cache_state"],
            "exact_cache_hit",
        )

    def test_non_peebles_recombination_roles_execute_all_surfaces(self):
        """Role-declared opacity and visibility bypass Peebles assumptions."""

        model_data = self._universal_recombination_fixture("Role Graph")
        model_data["cmb"]["background"]["recombination"] = {
            "quantities": {
                "ionization_state": ("1.0 / (1.0 + exp((z - 900.0) / 80.0))"),
                "free_electron_fraction": ("0.01 + 0.8 * ionization_state"),
                "opacity_kernel": (
                    "1.0e-2 + 1.0e-4 * " "exp(-((z - 1100.0) / 180.0) ** 2)"
                ),
                "visibility_kernel": ("exp(-((z - 1100.0) / 120.0) ** 2)"),
                "thermal_state": "2.2 * (1.0 + z)",
            },
            "roles": {
                "state": "ionization_state",
                "rate": "opacity_kernel",
                "electron_fraction": "free_electron_fraction",
                "opacity": "opacity_kernel",
                "visibility": "visibility_kernel",
                "matter_temperature": "thermal_state",
            },
        }
        spectra = ("BB", "EE", "EP", "PP", "TE", "TP", "TT")
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model_role_graph.yaml"
            model_path.write_text(
                yaml.safe_dump(
                    self._declaration_without_solver_controls(model_data),
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            record = discover_cmb_model_records(Path(directory))[0]
            self.assertEqual(record.status, "ready")
            plugin = self._build_legacy_diagnostic_plugin(
                model_path,
                model_data,
            )
            runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
            roles = dict(runtime["background_runtime"].recombination_roles)
            self.assertEqual(
                roles["electron_fraction"], "free_electron_fraction"
            )
            result = cmb_api.compute_cmb_spectrum_cached(
                plugin,
                plugin.INITIAL_GUESSES,
                (2,),
                spectra=spectra,
            )

        self.assertEqual(set(result), set(spectra))
        for values in result.values():
            self.assertTrue(numpy.all(numpy.isfinite(values)))

    def test_partial_recombination_is_a_declaration_error(self) -> None:
        """Underdetermined opacity mathematics names every missing hook."""

        model_data = self._universal_recombination_fixture("Incomplete Law")
        model_data["cmb"]["background"]["recombination"]["quantities"] = {
            "peebles_c": "0.5",
        }
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model_incomplete.yaml"
            model_path.write_text(
                yaml.safe_dump(
                    self._declaration_without_solver_controls(model_data),
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            record = discover_cmb_model_records(directory)[0]

        self.assertEqual(record.status, "rejected")
        self.assertEqual(
            record.failure["category"],
            "declaration_invalidity",
        )
        self.assertIn("hydrogen_alpha_B", record.failure["message"])
        self.assertIn("hydrogen_temperature_K", record.failure["message"])

    def test_future_multisector_interaction_declaration_executes(self):
        """Novel interaction metadata remains executable after discovery."""

        model_data = self._bounded_bundled_fixture(
            "model_usmf2.yml",
            "Future Coupled Sectors",
        )
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model_future_interaction.yaml"
            model_path.write_text(
                yaml.safe_dump(
                    self._declaration_without_solver_controls(model_data),
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            record = discover_cmb_model_records(directory)[0]
            self.assertEqual(record.status, "ready")
            perturbations = record.plugin.CMB_PERTURBATION_DATA
            self.assertIn("shrink_baryon_response", perturbations.interactions)
            self.assertIn(
                "temperature_monopole_source",
                perturbations.sources,
            )
            plugin = self._build_legacy_diagnostic_plugin(
                model_path,
                model_data,
            )
            contract = dict(
                plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
            )
            contract["_defer_production_scalar_convergence"] = True
            result = cmb_api.compute_cmb_spectrum_from_contract(
                contract,
                (2,),
                spectra=("TT",),
            )

        self.assertTrue(numpy.all(numpy.isfinite(result)))

    def test_declared_spectrum_inventory_includes_full_angular_contract(self):
        """The corpus request is derived from each model's own graph."""

        plugins = discover_cmb_plugins()
        inventories = {
            plugin.MODEL_FILENAME: declared_cmb_spectrum_names(plugin)
            for plugin in plugins
        }
        self.assertEqual(len(inventories), 10)
        self.assertTrue(
            all(
                inventory == ("BB", "EE", "EP", "PP", "TE", "TP", "TT")
                for inventory in inventories.values()
            )
        )

    def test_full_matrix_requires_exact_declared_observable_request(self):
        """A dropped declared surface is rejected, never silently omitted."""

        names = ("BB", "EE", "EP", "PP", "TE", "TP", "TT")
        row = CMBModelDiagnostic(
            model_filename="model_fixture.yml",
            model_name="Fixture",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2,),
            requested_spectra=names[:-1],
            spectra={name: numpy.ones(1) for name in names[:-1]},
            raw_spectra={name: numpy.ones(1) for name in names[:-1]},
            availability="unavailable",
            contract_identity={"sha256": "fixture"},
            failure={
                "error_type": "UnsupportedCapabilityError",
                "category": "unavailable",
                "message": "TT was not returned",
            },
        )
        audit = {"valid": True, "decision": "ready"}
        matrix = build_bundled_cmb_full_matrix_report(
            (row,),
            required_model_filenames=(row.model_filename,),
            declared_spectra_by_model={row.model_filename: names},
            contract_audits={row.model_filename: audit},
            source_graph_audits={row.model_filename: audit},
            declaration_audits={row.model_filename: audit},
        )
        self.assertTrue(matrix["decision_complete"])
        self.assertEqual(
            matrix["classifications"][row.model_filename], "rejected"
        )
        self.assertIn(
            "does not exactly match",
            " ".join(matrix["rejected_models"][row.model_filename]),
        )

    def test_full_matrix_separates_engine_failure_from_rejection(self):
        """Valid theory blocked by CCMBS remains explicit engine work."""

        names = ("TT",)
        row = CMBModelDiagnostic(
            model_filename="model_novel.yml",
            model_name="Novel Physics",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2,),
            requested_spectra=names,
            availability="execution_failure",
            contract_identity={"sha256": "novel"},
            failure={
                "error_type": "EngineCapabilityError",
                "category": "engine_capability_gap",
                "message": "Declared operator is not implemented",
            },
        )
        audit = {"valid": True, "decision": "ready"}
        matrix = build_bundled_cmb_full_matrix_report(
            (row,),
            required_model_filenames=(row.model_filename,),
            declared_spectra_by_model={row.model_filename: names},
            contract_audits={row.model_filename: audit},
            source_graph_audits={row.model_filename: audit},
            declaration_audits={row.model_filename: audit},
        )

        self.assertTrue(matrix["decision_complete"])
        self.assertFalse(matrix["success"])
        self.assertEqual(
            matrix["classifications"][row.model_filename],
            "execution_failure",
        )
        self.assertNotIn(row.model_filename, matrix["rejected_models"])
        self.assertIn(
            row.model_filename,
            matrix["execution_failure_models"],
        )

    def test_full_matrix_requires_reference_for_comparable_rows(self):
        """Comparable rows cannot pass without independent parity evidence."""

        filename = CAMB_COMPARABLE_CMB_MODEL_FILENAMES[0]
        names = ("BB", "EE", "EP", "PP", "TE", "TP", "TT")
        values = {name: numpy.ones(2) for name in names}
        row = CMBModelDiagnostic(
            model_filename=filename,
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=names,
            spectra=values,
            raw_spectra=values,
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
            },
            refinement={"converged": True},
            source_residual_audit={
                "available": True,
                "converged": True,
            },
            availability="measured",
            contract_identity={"sha256": "contract"},
            scalar_batch_evidence={
                "available": True,
                "converged": True,
            },
            cache_isolation_evidence={
                "available": True,
                "isolated": True,
            },
        )
        audit = {filename: {"valid": True, "decision": "ready"}}
        matrix = build_bundled_cmb_full_matrix_report(
            (row,),
            required_model_filenames=(filename,),
            declared_spectra_by_model={filename: names},
            reference_required_models=(filename,),
            contract_audits=audit,
            source_graph_audits=audit,
            declaration_audits=audit,
        )
        self.assertFalse(matrix["success"])
        self.assertEqual(matrix["classifications"][filename], "rejected")
        self.assertIn(
            "reference comparison is unavailable",
            " ".join(matrix["rejected_models"][filename]),
        )

    def test_full_matrix_accepts_comparable_row_with_reference_evidence(self):
        """A comparable row passes after all seven parity rows converge."""

        filename = CAMB_COMPARABLE_CMB_MODEL_FILENAMES[0]
        names = ("BB", "EE", "EP", "PP", "TE", "TP", "TT")
        values = {name: numpy.ones(2) for name in names}
        row = CMBModelDiagnostic(
            model_filename=filename,
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=names,
            spectra=values,
            raw_spectra=values,
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
            },
            refinement={"converged": True},
            source_residual_audit={
                "available": True,
                "converged": True,
            },
            reference_comparison={
                "available": True,
                "converged": True,
            },
            availability="measured",
            contract_identity={"sha256": "contract"},
            scalar_batch_evidence={
                "available": True,
                "converged": True,
            },
            cache_isolation_evidence={
                "available": True,
                "isolated": True,
            },
        )
        audit = {filename: {"valid": True, "decision": "ready"}}
        matrix = build_bundled_cmb_full_matrix_report(
            (row,),
            required_model_filenames=(filename,),
            declared_spectra_by_model={filename: names},
            reference_required_models=(filename,),
            contract_audits=audit,
            source_graph_audits=audit,
            declaration_audits=audit,
        )
        self.assertTrue(matrix["success"])
        self.assertEqual(matrix["accepted_models"], [filename])

    def test_full_matrix_accepts_truthful_unavailable_declaration(self):
        """Explicitly non-CMB declarations receive a typed unavailable row."""

        row = CMBModelDiagnostic(
            model_filename="model_fixture.yml",
            model_name="Fixture",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2,),
            requested_spectra=(),
            availability="unavailable",
            contract_identity={"sha256": "fixture"},
            failure={
                "error_type": "CMBCapabilityUnavailable",
                "category": "unavailable",
                "message": "CMB disabled by declaration",
            },
        )
        audit = {"valid": True, "decision": "unavailable"}
        matrix = build_bundled_cmb_full_matrix_report(
            (row,),
            required_model_filenames=(row.model_filename,),
            declared_spectra_by_model={row.model_filename: ()},
            contract_audits={row.model_filename: audit},
            source_graph_audits={row.model_filename: audit},
            declaration_audits={row.model_filename: audit},
        )
        self.assertTrue(matrix["success"])
        self.assertEqual(
            matrix["classifications"][row.model_filename], "unavailable"
        )

    def test_full_matrix_writer_preserves_digest(self):
        """The full corpus writer emits the same canonical matrix digest."""

        row = CMBModelDiagnostic(
            model_filename="model_fixture.yml",
            model_name="Fixture",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2,),
            requested_spectra=(),
            availability="unavailable",
            contract_identity={"sha256": "fixture"},
            failure={
                "error_type": "CMBCapabilityUnavailable",
                "category": "unavailable",
                "message": "CMB disabled by declaration",
            },
        )
        audit = {"valid": True, "decision": "unavailable"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full-matrix.json"
            record = write_bundled_cmb_full_matrix_report(
                (row,),
                path,
                required_model_filenames=(row.model_filename,),
                declared_spectra_by_model={row.model_filename: ()},
                contract_audits={row.model_filename: audit},
                source_graph_audits={row.model_filename: audit},
                declaration_audits={row.model_filename: audit},
            )
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["record_sha256"], record["record_sha256"])

    def test_fixed_point_report_contains_raw_spectra_and_refinement(self):
        """A report retains raw products, metadata, and grid evidence."""

        report = run_cmb_model_diagnostic(
            self._low_resolution_plugin(),
            ells=(2, 8, 20),
            spectra=("TT", "TE", "EE"),
        )

        self.assertFalse(report.success)
        self.assertEqual(report.failure["category"], "convergence_failure")
        self.assertEqual(set(report.spectra), {"TT", "TE", "EE"})
        self.assertEqual(set(report.raw_spectra), {"TT", "TE", "EE"})
        self.assertTrue(report.raw_transfer_components)
        self.assertIn("k_sample_count", report.runtime_envelope)
        self.assertIn(
            "source_history_residual_samples_by_k",
            report.runtime_envelope,
        )
        self.assertEqual(report.refinement["base_count"], 8)
        self.assertEqual(report.refinement["refined_count"], 16)
        self.assertEqual(report.refinement["declared_base_count"], 8)
        self.assertEqual(report.refinement["declared_refined_count"], 16)
        self.assertIn("metrics", report.refinement)
        serialized = report.to_dict()
        self.assertTrue(serialized["raw_transfer_components"])
        self.assertTrue(serialized["cache_identity"]["base"]["available"])
        self.assertTrue(serialized["cache_identity"]["refined"]["available"])
        self.assertEqual(serialized["success"], False)
        restored = CMBModelDiagnostic.from_dict(serialized)
        self.assertEqual(restored.model_filename, report.model_filename)
        numpy.testing.assert_allclose(
            restored.raw_spectra["TT"], report.raw_spectra["TT"]
        )

    def test_bundled_contract_audit_is_complete_and_consistent(self) -> None:
        """Every CMB-enabled bundle passes the declaration-level inventory."""

        audits = audit_bundled_cmb_contracts()

        self.assertEqual(len(audits), 10)
        self.assertTrue(all(audit.valid for audit in audits))
        self.assertTrue(all(audit.contract_version == 2 for audit in audits))
        self.assertTrue(all("scalar" in audit.sectors for audit in audits))
        self.assertTrue(
            all(audit.numerical["k_sample_count"] >= 64 for audit in audits)
        )
        assert_bundled_cmb_contracts(audits)

    def test_shape_audit_rejects_quadrature_spikes(self) -> None:
        """Raw spectra with alternating aliases fail before plotting."""

        report = assess_physical_spectrum_shape(
            range(2, 22),
            {"TT": [100.0 if index % 2 else 1.0 for index in range(20)]},
        )
        self.assertFalse(report["smooth"])
        self.assertIn("unresolved", " ".join(report["issues"]))

    def test_acoustic_structure_records_peak_phase_and_damping_evidence(
        self,
    ) -> None:
        """The raw shape audit records features before any plot is made."""

        ells = numpy.arange(2, 42, dtype=int)
        phase = numpy.linspace(0.0, 7.0 * numpy.pi, ells.size)
        tt_spectrum = (
            120.0
            * numpy.exp(-0.012 * ells)
            * (1.0 + 0.7 * numpy.sin(phase) ** 2)
        )
        te_spectrum = 20.0 * numpy.exp(-0.015 * ells) * numpy.sin(phase)
        ee_spectrum = (
            18.0
            * numpy.exp(-0.014 * ells)
            * (1.0 + 0.6 * numpy.sin(phase + 0.4) ** 2)
        )
        evidence = assess_acoustic_structure(
            ells,
            {
                "TT": tt_spectrum,
                "TE": te_spectrum,
                "EE": ee_spectrum,
            },
        )

        self.assertTrue(evidence["available"])
        self.assertTrue(evidence["peak_ordered"])
        self.assertGreaterEqual(evidence["tt"]["peak_count"], 3)
        self.assertGreater(evidence["te"]["sign_change_count"], 2)
        self.assertGreater(evidence["ee"]["peak_count"], 0)
        self.assertLess(float(evidence["damping_ratio"]), 1.0)

    def test_reference_comparison_reports_auto_and_cross_metrics(self) -> None:
        """Independent reference data receives explicit scientific metrics."""

        comparison = compare_cmb_spectra_to_reference(
            {
                "TT": [1.0, 2.0, 3.0],
                "TE": [-1.0, 0.0, 1.0],
            },
            {
                "TT": [1.0, 2.0, 3.0],
                "TE": [-1.0, 0.0, 1.0],
            },
        )

        self.assertTrue(comparison["converged"])
        self.assertTrue(callable(assess_physical_spectrum_shape))
        self.assertTrue(callable(assess_acoustic_structure))
        self.assertTrue(callable(compare_cmb_spectra_to_reference))
        self.assertTrue(callable(write_cmb_certification_report))
        self.assertTrue(callable(build_final_cmb_certification_report))
        self.assertTrue(callable(write_final_cmb_certification_report))
        self.assertTrue(callable(audit_cmb_repository_integrity))
        self.assertEqual(comparison["metrics"]["TT"]["kind"], "auto")
        self.assertEqual(comparison["metrics"]["TE"]["kind"], "cross")

    def test_reference_comparison_rejects_spectrum_mismatch(self) -> None:
        """Reference acceptance fails when an auto spectrum is inaccurate."""

        comparison = compare_cmb_spectra_to_reference(
            {"TT": [2.0, 4.0, 6.0]},
            {"TT": [1.0, 2.0, 3.0]},
        )

        self.assertFalse(comparison["converged"])
        self.assertFalse(comparison["metrics"]["TT"]["converged"])

    def test_bounded_parity_matrix_is_exact_and_fail_closed(self) -> None:
        """The bounded parity matrix retains every model and surface row."""

        tier = CMB_PARITY_CERTIFICATION_TIER
        ell_values = tuple(tier["ells"])
        spectra = tuple(tier["spectra"])
        models = (
            "model_lcdm.yml",
            "model_lcdm_mnu.yml",
            "model_ref_planck2018.yml",
            "model_wcdm.yml",
            "model_w0wa.yml",
        )

        def _payload() -> dict[str, object]:
            ell = numpy.asarray(ell_values, dtype=float)
            surfaces: dict[str, object] = {}
            for index, name in enumerate(spectra, start=1):
                base_name = name.removeprefix("lensed_")
                if base_name in {"TT", "EE", "BB", "PP"}:
                    c_values = numpy.asarray(
                        numpy.linspace(
                            1.0 + index,
                            3.0 + index,
                            len(ell_values),
                        ),
                        dtype=float,
                    )
                else:
                    c_values = numpy.asarray(
                        numpy.linspace(-1.0, 1.0, len(ell_values)) * index,
                        dtype=float,
                    )
                ell_product = ell * (ell + 1.0)
                if base_name == "PP":
                    factor = ell_product**2 / (2.0 * numpy.pi)
                elif base_name in {"TP", "EP"}:
                    factor = ell_product**1.5 / (2.0 * numpy.pi)
                else:
                    factor = ell_product / (2.0 * numpy.pi)
                surfaces[name] = {
                    "C_ell": c_values.tolist(),
                    "D_ell": (c_values * factor).tolist(),
                }
            runtime_evidence = {
                "production_scalar_k_convergence": {
                    "converged": True,
                },
                "resolution_axis_evidence": {
                    "evolution": {"status": "measured"},
                    "source": {"status": "measured"},
                },
                "scalar_evolution_convergence": {"converged": True},
                "source_history_refinement": {"independently_evolved": True},
                "declared_source_history_convergence": {"finite": True},
                "source_history_residual_samples_by_k": {
                    "0.1": {"finite": True}
                },
                "independent_source_residual_audit": {"converged": True},
                "source_history_bundle_digest": {"sha256": "b" * 64},
            }
            return {
                "sector": "scalar",
                "ell_values": ell_values,
                "resolved_parameters": {"H0": 75.0, "num_nu_massive": 0},
                "spectra": surfaces,
                "fixture_sha256": "a" * 64,
                "runtime_evidence": runtime_evidence,
            }

        actual = {name: _payload() for name in models}
        reference = copy.deepcopy(actual)
        expected_spectra = {name: spectra for name in models}
        tolerances = {
            name: dict(tier["relative_tolerances"]) for name in models
        }
        refinement = {
            name: {"converged": True, "relative_error": 0.0} for name in models
        }
        digests = {name: "a" * 64 for name in models}

        report = build_cmb_parity_matrix_report(
            actual,
            reference,
            required_models=models,
            ell_values=ell_values,
            spectra_by_model=expected_spectra,
            relative_tolerances_by_model=tolerances,
            refinement_by_model=refinement,
            fixture_digests_by_model=digests,
            require_runtime_evidence=True,
        )

        self.assertEqual(
            tuple(report["ell_values"]),
            (2, 20, 100, 200, 500, 800, 1200, 1500, 2000, 2500),
        )
        self.assertTrue(report["complete"])
        self.assertTrue(report["decision_complete"])
        self.assertTrue(report["accepted"])
        self.assertTrue(report["runtime_evidence_required"])
        self.assertEqual(set(report["accepted_models"]), set(models))
        self.assertTrue(callable(build_cmb_parity_matrix_report))
        self.assertTrue(callable(run_cmb_parity_matrix))
        self.assertTrue(callable(run_fixed_lcdm_cmb_parity))
        self.assertTrue(callable(write_cmb_parity_matrix_report))
        self.assertEqual(
            set(report["reports"]),
            set(models),
        )
        missing_runtime = copy.deepcopy(actual)
        missing_runtime["model_lcdm.yml"].pop("runtime_evidence")
        rejected_runtime = build_cmb_parity_matrix_report(
            missing_runtime,
            reference,
            required_models=models,
            ell_values=ell_values,
            spectra_by_model=expected_spectra,
            relative_tolerances_by_model=tolerances,
            refinement_by_model=refinement,
            fixture_digests_by_model=digests,
            require_runtime_evidence=True,
        )
        self.assertFalse(rejected_runtime["accepted"])
        self.assertIn(
            "ordinary result omitted raw runtime evidence",
            rejected_runtime["rejected_models"]["model_lcdm.yml"],
        )
        self.assertTrue(
            all(
                len(row["raw_evidence_sha256"]) == 64
                for row in report["reports"].values()
            )
        )

        changed = copy.deepcopy(actual)
        changed["model_lcdm.yml"]["spectra"]["TT"]["D_ell"][1] *= 1.5
        rejected = build_cmb_parity_matrix_report(
            changed,
            reference,
            required_models=models,
            ell_values=ell_values,
            spectra_by_model=expected_spectra,
            relative_tolerances_by_model=tolerances,
            refinement_by_model=refinement,
            fixture_digests_by_model=digests,
        )
        self.assertFalse(rejected["accepted"])
        self.assertIn("model_lcdm.yml", rejected["rejected_models"])
        self.assertIn(
            "one or more parity rows were rejected",
            rejected["rejected_models"]["model_lcdm.yml"],
        )

        missing = dict(actual)
        missing.pop("model_w0wa.yml")
        incomplete = build_cmb_parity_matrix_report(
            missing,
            reference,
            required_models=models,
            ell_values=ell_values,
            spectra_by_model=expected_spectra,
            relative_tolerances_by_model=tolerances,
            refinement_by_model=refinement,
            fixture_digests_by_model=digests,
        )
        self.assertFalse(incomplete["complete"])
        self.assertFalse(incomplete["accepted"])
        self.assertIn("model_w0wa.yml", incomplete["rejected_models"])

        with tempfile.TemporaryDirectory() as model_directory:
            execution = run_cmb_parity_matrix(
                {},
                required_models=("model_missing.yml",),
                model_directory=model_directory,
            )
        self.assertFalse(execution["accepted"])
        self.assertIn("model_missing.yml", execution["execution_failures"])
        self.assertEqual(
            execution["reports"]["model_missing.yml"]["status"],
            "execution_failure",
        )

        model_name = "model_lcdm.yml"
        ell_values = tuple(tier["ells"])
        tt_values = numpy.linspace(1.0, 2.0, len(ell_values))
        tt_d_values = (
            tt_values
            * numpy.asarray(ell_values, dtype=float)
            * (numpy.asarray(ell_values, dtype=float) + 1.0)
            / (2.0 * numpy.pi)
        )
        payload = {
            "sector": "scalar",
            "ell_values": ell_values,
            "resolved_parameters": {"H0": 75.0, "num_nu_massive": 0},
            "spectra": {
                "TT": {
                    "C_ell": tt_values.tolist(),
                    "D_ell": tt_d_values.tolist(),
                }
            },
            "fixture_sha256": "b" * 64,
        }
        shifted_payload = copy.deepcopy(payload)
        shifted_payload["fixture_sha256"] = "c" * 64

        class Plugin:
            """Provide only the ordinary declared-runtime seam."""

            INITIAL_GUESSES = (75.0,)

            @staticmethod
            def get_cmb_declared_runtime(_params):
                """Return a minimal contract for the public-route probe."""

                return {"param_map": {"H_0": 75.0}}

        result = mock.Mock()
        result.success = True
        result.requested_ells = ell_values
        result.raw_spectra = {"TT": tt_values}
        result.spectra = {"TT": tt_d_values}
        result.solver_id = "ccmbs"
        result.solver_label = "CCMBS"
        result.diagnostics = {
            "performance_record": {
                "context": {
                    "runtime": {
                        "production_scalar_k_convergence": {
                            "converged": True,
                            "relative_error": 0.0,
                        }
                    }
                }
            }
        }
        record = CMBModelDiscoveryRecord(
            model_filename=model_name,
            model_name="lcdm",
            status="ready",
            plugin=Plugin(),
        )

        def ordinary_route(*_args, **_kwargs):
            """Publish the fake result through the ordinary result seam."""

            cmb_api._LAST_CMB_RESULT.set(result)
            return result.spectra

        with (
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "discover_cmb_model_records",
                return_value=(record,),
            ),
            mock.patch(
                "copernican.lib.likelihoods.cmb.diagnostics."
                "declared_cmb_spectrum_names",
                return_value=("TT",),
            ),
            mock.patch.object(
                cmb_api,
                "compute_cmb_spectrum_from_contract",
                side_effect=ordinary_route,
            ) as public_request,
        ):
            executed = run_cmb_parity_matrix(
                {
                    model_name: {
                        "initial": payload,
                        "shifted_amplitude": shifted_payload,
                    }
                },
                required_models=(model_name,),
                contract_by_model={
                    model_name: {
                        "initial": {"param_map": {}},
                        "shifted_amplitude": {"param_map": {"As": 2.2e-9}},
                    }
                },
                spectra_by_model={model_name: ("TT",)},
            )

        self.assertEqual(public_request.call_count, 2)
        self.assertTrue(executed["accepted"], executed)
        self.assertEqual(executed["reports"][model_name]["status"], "accepted")
        self.assertEqual(
            executed["reports"][model_name]["comparison"][
                "parameter_point_count"
            ],
            2,
        )
        with tempfile.TemporaryDirectory() as output_directory:
            destination = Path(output_directory) / "parity.json"
            persisted = write_cmb_parity_matrix_report(
                executed,
                destination,
            )
            self.assertEqual(
                json.loads(destination.read_text(encoding="utf-8")),
                persisted,
            )
            self.assertEqual(
                read_cmb_parity_matrix_report(destination),
                persisted,
            )
        self.assertEqual(persisted["report_sha256"], executed["report_sha256"])

    def test_fixed_lcdm_parity_rejects_mismatched_physical_inputs(self):
        """The first parity row cannot compare different cosmologies."""

        reference_param_map = {
            "H0": 75.0,
            "ombh2": 0.0309375,
            "omch2": 0.18,
            "tau": 0.054,
            "As": 2.1e-9,
            "ns": 0.965,
            "Neff": 3.0,
            "YHe": 0.245,
            "mnu": 0.0,
            "num_massive_neutrinos": 0,
        }
        reference = {
            "contract": {"param_map": reference_param_map},
            "resolved_parameters": {
                name: 0.0
                for name in (
                    "H0",
                    "ombh2",
                    "omch2",
                    "omk",
                    "YHe",
                    "tau",
                    "As",
                    "ns",
                    "num_nu_massless",
                    "num_nu_massive",
                    "omnuh2",
                )
            },
        }
        declared = {
            "param_map": {**reference_param_map, "H0": 76.0},
        }
        with self.assertRaisesRegex(ValueError, "H0"):
            run_fixed_lcdm_cmb_parity(reference, declared)

    def test_fixed_lcdm_parity_rejects_massive_camb_defaults(self):
        """The fixed LCDM row cannot inherit a massive CAMB default."""

        reference_param_map = {
            "H0": 75.0,
            "ombh2": 0.0309375,
            "omch2": 0.18,
            "tau": 0.054,
            "As": 2.1e-9,
            "ns": 0.965,
            "Neff": 3.0,
            "YHe": 0.245,
            "mnu": 0.0,
            "num_massive_neutrinos": 0,
        }
        resolved = {
            name: 0.0
            for name in (
                "H0",
                "ombh2",
                "omch2",
                "omk",
                "YHe",
                "tau",
                "As",
                "ns",
                "num_nu_massless",
                "num_nu_massive",
                "omnuh2",
            )
        }
        resolved["num_nu_massive"] = 1
        reference = {
            "reference_identity": "camb:test",
            "contract": {"param_map": reference_param_map},
            "resolved_parameters": resolved,
        }
        declared = {"param_map": dict(reference_param_map)}
        with self.assertRaisesRegex(ValueError, "massless neutrinos"):
            run_fixed_lcdm_cmb_parity(reference, declared)

    def test_fixed_lcdm_parity_runs_public_route_and_reloads_report(self):
        """The bounded fixed-row command retains its durable route evidence."""

        model_name = "model_lcdm.yml"
        ell_values = tuple(CMB_PARITY_CERTIFICATION_TIER["ells"])
        spectra = ("TT", "TE", "EE")
        parameter_map = {
            "H0": 75.0,
            "ombh2": 0.0309375,
            "omch2": 0.18,
            "tau": 0.054,
            "As": 2.1e-9,
            "ns": 0.965,
            "Neff": 3.0,
            "YHe": 0.245,
            "mnu": 0.0,
            "num_massive_neutrinos": 0,
        }
        resolved = {
            "H0": 75.0,
            "ombh2": 0.0309375,
            "omch2": 0.18,
            "omk": 0.0,
            "YHe": 0.245,
            "tau": 0.054,
            "As": 2.1e-9,
            "ns": 0.965,
            "num_nu_massless": 3.0,
            "num_nu_massive": 0,
            "omnuh2": 0.0,
        }
        ell = numpy.asarray(ell_values, dtype=float)
        conversion = ell * (ell + 1.0) / (2.0 * numpy.pi)
        c_values = {
            "TT": numpy.linspace(2.0, 4.0, ell.size),
            "TE": numpy.linspace(-1.0, 1.0, ell.size),
            "EE": numpy.linspace(1.0, 2.0, ell.size),
        }
        raw_spectra = {
            name: values.tolist() for name, values in c_values.items()
        }
        public_spectra = {
            name: (values * conversion).tolist()
            for name, values in c_values.items()
        }
        runtime_evidence = {
            "production_scalar_k_convergence": {"converged": True},
            "resolution_axis_evidence": {
                "evolution": {"status": "measured"},
                "source": {"status": "measured"},
            },
            "scalar_evolution_convergence": {"converged": True},
            "source_history_refinement": {"independently_evolved": True},
            "declared_source_history_convergence": {"finite": True},
            "source_history_residual_samples_by_k": {"0.1": {"finite": True}},
            "independent_source_residual_audit": {"converged": True},
            "source_history_bundle_digest": {"sha256": "b" * 64},
        }
        result = CMBResult(
            spectra=public_spectra,
            raw_spectra=raw_spectra,
            requested_ells=ell_values,
            requested_spectra=spectra,
            diagnostics={
                "ccmbs_backend": {"selected_backend": "cpu"},
                "performance_record": {
                    "context": {
                        "runtime": {
                            "production_scalar_k_convergence": {
                                "converged": True,
                                "relative_error": 0.0,
                            }
                        }
                    }
                },
            },
            solver_id="ccmbs",
            solver_label="CCMBS",
        )
        reference = {
            "reference_identity": "camb:test",
            "contract": {"param_map": parameter_map},
            "resolved_parameters": resolved,
            "ell_values": ell_values,
            "declared_observables": spectra,
            "spectra": {
                name: {
                    "C_ell": raw_spectra[name],
                    "D_ell": public_spectra[name],
                }
                for name in spectra
            },
            "fixture_sha256": "a" * 64,
            "tolerances": {name: 0.01 for name in spectra},
        }
        record = CMBModelDiscoveryRecord(
            model_filename=model_name,
            model_name="LambdaCDM",
            status="ready",
            plugin=SimpleNamespace(),
        )

        def ordinary_route(*args, **kwargs):
            """Place the mocked ordinary-route result in the public slot."""

            cmb_api._LAST_CMB_RESULT.set(result)

        with tempfile.TemporaryDirectory() as output_directory:
            destination = Path(output_directory) / "fixed-lcdm-parity.json"
            with (
                mock.patch.object(
                    diagnostics,
                    "discover_cmb_model_records",
                    return_value=(record,),
                ),
                mock.patch.object(
                    cmb_api,
                    "compute_cmb_spectrum_from_contract",
                    side_effect=ordinary_route,
                ) as public_request,
                mock.patch(
                    "copernican.lib.likelihoods.cmb.orchestrators.ccmbs."
                    "last_declared_runtime_evidence",
                    return_value=runtime_evidence,
                ),
                mock.patch.object(
                    diagnostics,
                    "_cache_identity_payload",
                    return_value={
                        "available": True,
                        "identity_schema": (
                            "ccmbs-runtime-cache-identity-sha256-v1"
                        ),
                        "contract_static_sha256": "a" * 64,
                        "model_static_sha256": "b" * 64,
                        "request_specific_sha256": "c" * 64,
                        "execution_solver": "ccmbs",
                        "sha256": "d" * 64,
                    },
                ),
            ):
                report = run_fixed_lcdm_cmb_parity(
                    reference,
                    {"param_map": dict(parameter_map)},
                    output_path=destination,
                )
            restored = read_cmb_parity_matrix_report(destination)

        self.assertTrue(report["accepted"], report)
        self.assertEqual(
            report["quantitative_decision"]["status"],
            "accepted",
        )
        self.assertEqual(public_request.call_count, 1)
        row = report["reports"][model_name]
        self.assertEqual(row["solver_provenance"]["solver_id"], "ccmbs")
        self.assertEqual(
            row["solver_provenance"]["runtime_diagnostics"]["ccmbs_backend"][
                "selected_backend"
            ],
            "cpu",
        )
        self.assertEqual(
            {item["row"] for item in row["comparison"]["rows"]},
            {f"scalar:{name}" for name in spectra},
        )
        self.assertEqual(
            restored["report_sha256"],
            report["report_sha256"],
        )

    def test_source_history_audit_recomputes_all_declared_closures(
        self,
    ) -> None:
        """Raw source samples independently satisfy every scalar closure."""

        acoustic_k = 0.2
        acoustic_k_sq = acoustic_k**2
        phi = 0.5
        psi = 0.1
        hconf = 0.3
        phi_tau = 0.2
        psi_tau = 0.1
        gravity = 2.0
        total_density = -(
            acoustic_k_sq * phi + 3.0 * hconf * (phi_tau + hconf * psi)
        ) / (1.5 * gravity)
        total_momentum = (
            acoustic_k_sq * (phi_tau + hconf * psi) / (1.5 * gravity)
        )
        metric_shear = 0.25
        total_shear = acoustic_k_sq * metric_shear / (3.0 * gravity)
        visibility = 0.2
        theta_gamma0 = 0.3
        theta_b = 0.4
        polarization_moment = 0.05
        tau = 0.7
        sample = {
            "eta": 1.0,
            "Phi": phi,
            "Psi": psi,
            "Phi_tau": phi_tau,
            "Psi_tau": psi_tau,
            "Phi_history_tau": 0.4,
            "Hconf": hconf,
            "acoustic_k": acoustic_k,
            "acoustic_k_sq": acoustic_k_sq,
            "einstein_gravity_strength": gravity,
            "metric_shear_correction": metric_shear,
            "total_density_source": total_density,
            "total_momentum_source": total_momentum,
            "total_shear_source": total_shear,
            "visibility": visibility,
            "tau": tau,
            "observable_theta_gamma0": theta_gamma0,
            "observable_theta_b": theta_b,
            "polarization_moment": polarization_moment,
            "temperature_monopole": visibility * (theta_gamma0 + psi),
            "temperature_quadrupole": (
                0.25 * visibility * polarization_moment
            ),
            "temperature_quadrupole_derivative": (
                0.75 * visibility * polarization_moment
            ),
            "temperature_doppler": visibility * theta_b / acoustic_k,
            "temperature_isw": numpy.exp(-tau) * (0.4 + psi_tau),
            "polarization_source": 0.75 * visibility * polarization_moment,
        }
        audit = audit_source_history_residuals(
            {
                "source_history_residual_samples_by_k": {
                    "0.2": {
                        "k": acoustic_k,
                        "samples": (sample,),
                    }
                }
            }
        )

        self.assertTrue(audit["available"])
        self.assertTrue(audit["independent_recomputation"])
        self.assertTrue(audit["converged"], audit["issues"])
        self.assertTrue(callable(audit_source_history_residuals))
        self.assertTrue(callable(resolve_source_residual_audit_controls))
        self.assertTrue(
            all(metric["available"] for metric in audit["metrics"].values())
        )
        small_error = dict(sample)
        small_error["total_density_source"] += 5.0e-4
        absolute_audit = audit_source_history_residuals(
            {
                "source_residual_audit_controls": (
                    resolve_source_residual_audit_controls()
                ),
                "source_history_residual_samples_by_k": {
                    "0.2": {"k": acoustic_k, "samples": (small_error,)}
                },
            }
        )
        self.assertTrue(absolute_audit["converged"])
        self.assertEqual(
            absolute_audit["metrics"]["einstein_energy"]["convergence_basis"],
            "absolute",
        )

    def test_source_history_audit_records_explicit_absolute_fallback(self):
        """Small absolute residuals pass with their declared provenance."""

        controls = resolve_source_residual_audit_controls(
            {
                "source_residual_audit": {
                    "relative_tolerances": {"einstein_energy": 1.0e-8},
                    "absolute_tolerances": {
                        "einstein_energy": 1.0e-3,
                    },
                }
            }
        )
        self.assertEqual(
            controls["provenance"],
            "accuracy_controls.source_residual_audit",
        )
        self.assertEqual(controls["criterion"], "relative_or_absolute")

    def test_certification_rejects_missing_independent_reference(self):
        """A finite solver report is not final without reference evidence."""

        report = CMBModelDiagnostic(
            model_filename="model_lcdm.yml",
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=("TT", "TE", "EE"),
            spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            raw_spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            refinement={"converged": True},
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
                "smooth": True,
            },
            source_residual_audit={
                "available": True,
                "converged": True,
            },
            reference_comparison={
                "available": False,
                "converged": False,
            },
        )

        certification = build_cmb_certification_report((report,))

        self.assertFalse(certification["success"])
        self.assertIn("model_lcdm.yml", certification["rejected_models"])
        self.assertIn(
            "independent reference comparison is unavailable",
            certification["rejected_models"]["model_lcdm.yml"],
        )

    def test_certification_serialization_retains_raw_arrays(self):
        """Final reports retain raw arrays and a deterministic digest."""

        report = CMBModelDiagnostic(
            model_filename="model_lcdm.yml",
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=("TT",),
            spectra={"TT": numpy.array([1.0, 2.0])},
            raw_spectra={"TT": numpy.array([1.0, 2.0])},
            refinement={"converged": True},
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
                "smooth": True,
            },
            source_residual_audit={
                "available": True,
                "converged": True,
            },
            reference_comparison={
                "available": True,
                "converged": True,
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "certification.json"
            certification = write_cmb_certification_report(
                (report,),
                path,
                required_spectra=("TT",),
            )
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))

        self.assertTrue(certification["success"])
        self.assertEqual(
            loaded["record_sha256"], certification["record_sha256"]
        )
        self.assertEqual(
            loaded["reports"][0]["report"]["raw_spectra"]["TT"],
            [1.0, 2.0],
        )

    def test_matrix_corpus_is_frozen_and_rejects_duplicate_rows(self):
        """The matrix must contain one row for every frozen model filename."""

        self.assertEqual(len(BUNDLED_CMB_MODEL_FILENAMES), 10)
        self.assertEqual(
            tuple(sorted(BUNDLED_CMB_MODEL_FILENAMES)),
            BUNDLED_CMB_MODEL_FILENAMES,
        )
        row = CMBModelDiagnostic(
            model_filename=BUNDLED_CMB_MODEL_FILENAMES[0],
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2,),
            requested_spectra=("TT",),
            spectra={"TT": numpy.array([1.0])},
            raw_spectra={"TT": numpy.array([1.0])},
            shape={"finite": True, "auto_spectra_nonnegative": True},
            refinement={"converged": True},
            source_residual_audit={"available": True, "converged": True},
            availability="measured",
            contract_identity={"sha256": "fixture"},
            scalar_batch_evidence={"available": True, "converged": True},
            cache_isolation_evidence={"available": True, "isolated": True},
        )
        audits = {
            row.model_filename: {"valid": True},
        }
        matrix = build_bundled_cmb_matrix_report(
            (row, row),
            required_model_filenames=(row.model_filename,),
            required_spectra=("TT",),
            contract_audits=audits,
            source_graph_audits=audits,
        )
        self.assertFalse(matrix["complete"])
        self.assertIn(row.model_filename, matrix["rejected_models"])
        self.assertIn(
            "appears more than once",
            " ".join(matrix["rejected_models"][row.model_filename]),
        )

    def test_matrix_report_records_tier_and_explicit_unavailability(self):
        """An unmeasured row is retained with a typed, non-passing reason."""

        filename = BUNDLED_CMB_MODEL_FILENAMES[0]
        row = CMBModelDiagnostic(
            model_filename=filename,
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=tuple(CMB_CERTIFICATION_TIER["ells"]),
            requested_spectra=("TT", "TE", "EE"),
            availability="unavailable",
            contract_identity={"sha256": "fixture"},
            failure={
                "error_type": "diagnostic_execution_unavailable",
                "category": "unavailable",
                "message": "fixture did not run",
            },
        )
        audits = {filename: {"valid": True}}
        matrix = build_bundled_cmb_matrix_report(
            (row,),
            required_model_filenames=(filename,),
            contract_audits=audits,
            source_graph_audits=audits,
        )
        self.assertFalse(matrix["success"])
        self.assertTrue(matrix["decision_complete"])
        self.assertEqual(
            matrix["certification_tier"]["id"],
            CMB_CERTIFICATION_TIER["id"],
        )
        self.assertIn(filename, matrix["rejected_models"])
        self.assertIn(
            "not measured", " ".join(matrix["rejected_models"][filename])
        )

    def test_final_certification_requires_integrity_and_bao_evidence(self):
        """Synthetic wiring evidence cannot certify physical engine output."""

        filename = "model_lcdm.yml"
        report = CMBModelDiagnostic(
            model_filename=filename,
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=("TT", "TE", "EE"),
            spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            raw_spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            refinement={"converged": True},
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
                "smooth": True,
            },
            source_residual_audit={"available": True, "converged": True},
            reference_comparison={"available": True, "converged": True},
            contract_identity={"sha256": "contract"},
            scalar_batch_evidence={"available": True, "converged": True},
            cache_isolation_evidence={"available": True, "isolated": True},
        )
        audits = {filename: {"valid": True}}
        record = build_final_cmb_certification_report(
            (report,),
            required_model_filenames=(filename,),
            reference_required_models=(filename,),
            contract_audits=audits,
            source_graph_audits=audits,
            declaration_audits=audits,
            solver_identity="ccmbs",
            dataset_identities={"cmb": "fixture"},
            fixture_hashes={"lcdm": "fixture"},
            integrity_checks={
                key: True
                for key in (
                    "no_camb_fallback",
                    "no_surrogate_spectra",
                    "no_delayed_acceptance",
                    "no_hidden_aliases",
                    "no_arbitrary_timeout",
                    "no_unchecked_declaration_bridge",
                    "no_machine_local_paths",
                    "raw_evidence_used",
                )
            },
            bao_isolation={"available": True, "converged": True},
        )
        self.assertFalse(record["success"])
        self.assertFalse(record["completion"]["accepted"])
        self.assertEqual(record["final_certification"]["status"], "rejected")
        self.assertEqual(
            record["provenance"]["raw_evidence_digests"][filename],
            record["reports"][0]["raw_evidence_sha256"],
        )

    def test_repository_integrity_audit_is_deterministic_and_clean(self):
        """Production source and bundled declarations pass the final audit."""

        first = audit_cmb_repository_integrity()
        second = audit_cmb_repository_integrity()
        self.assertTrue(first["valid"], first["violations"])
        self.assertEqual(first, second)
        self.assertTrue(first["checks"]["no_camb_fallback"])
        self.assertTrue(first["checks"]["no_taichi_dependency"])
        self.assertTrue(first["checks"]["no_omitted_spectra"])
        self.assertGreater(len(first["file_digests"]), 0)

    def test_final_certification_derives_bao_isolation_and_tracks_matrix(self):
        """Wiring records BAO and matrix evidence without engine acceptance."""

        filename = "model_lcdm.yml"
        report = CMBModelDiagnostic(
            model_filename=filename,
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=("TT", "TE", "EE"),
            spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            raw_spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            refinement={"converged": True},
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
                "smooth": True,
            },
            source_residual_audit={"available": True, "converged": True},
            reference_comparison={"available": True, "converged": True},
            contract_identity={"sha256": "contract"},
            scalar_batch_evidence={"available": True, "converged": True},
            cache_isolation_evidence={"available": True, "isolated": True},
        )
        checks = {
            key: True
            for key in diagnostics._FINAL_CERTIFICATION_INTEGRITY_KEYS
        }
        record = build_final_cmb_certification_report(
            (report,),
            required_model_filenames=(filename,),
            reference_required_models=(filename,),
            contract_audits={filename: {"valid": True}},
            source_graph_audits={filename: {"valid": True}},
            declaration_audits={filename: {"valid": True}},
            solver_identity="ccmbs",
            dataset_identities={"cmb": "fixture"},
            fixture_hashes={"lcdm": "fixture"},
            integrity_checks=checks,
            bao_baseline={"chi2": 4.0, "covariance": "full"},
            bao_isolated={"chi2": 4.0, "covariance": "full"},
            full_matrix={"success": True, "record_sha256": "matrix"},
        )
        self.assertFalse(record["success"])
        self.assertFalse(record["completion"]["accepted"])
        self.assertTrue(
            record["final_certification"]["bao_isolation"]["converged"]
        )
        self.assertEqual(
            record["final_certification"]["full_matrix"]["record_sha256"],
            "matrix",
        )

    def test_final_certification_keeps_failed_decisions_explicit(self):
        """Incomplete final evidence is rejected, never relabelled as pass."""

        filename = "model_lcdm.yml"
        report = self._corpus_fixture_report(filename)
        record = build_final_cmb_certification_report(
            (report,),
            required_model_filenames=(filename,),
            reference_required_models=(),
            contract_audits={filename: {"valid": True}},
            source_graph_audits={filename: {"valid": True}},
            declaration_audits={filename: {"valid": True}},
        )
        self.assertFalse(record["success"])
        self.assertEqual(record["final_certification"]["status"], "rejected")
        self.assertTrue(record["final_certification"]["issues"])

    def test_final_runner_rehydrates_matrix_rows_without_rerunning(self):
        """Mocked orchestration preserves rows but cannot certify physics."""

        filename = "model_lcdm.yml"
        report = CMBModelDiagnostic(
            model_filename=filename,
            model_name="LambdaCDM",
            parameter_names=(),
            parameter_values=(),
            requested_ells=(2, 20),
            requested_spectra=("TT", "TE", "EE"),
            spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            raw_spectra={
                "TT": numpy.array([1.0, 2.0]),
                "TE": numpy.array([0.1, -0.1]),
                "EE": numpy.array([0.2, 0.3]),
            },
            refinement={"converged": True},
            shape={
                "finite": True,
                "auto_spectra_nonnegative": True,
                "smooth": True,
            },
            acoustic_structure={"available": True},
            source_residual_audit={"available": True, "converged": True},
            contract_identity={"sha256": "contract"},
            scalar_batch_evidence={"available": True, "converged": True},
            cache_isolation_evidence={"available": True, "isolated": True},
        )
        matrix = {
            "required_models": [filename],
            "certification_tier": {"id": "fixture"},
            "success": True,
            "reports": [
                {
                    "model_filename": filename,
                    "contract_audit": {"valid": True},
                    "source_graph_audit": {"valid": True},
                    "declaration_audit": {"valid": True},
                    "report": report.to_dict(),
                }
            ],
        }
        integrity = {
            "valid": True,
            "checks": {
                key: True
                for key in diagnostics._FINAL_CERTIFICATION_INTEGRITY_KEYS
            },
        }
        with (
            mock.patch.object(
                diagnostics, "run_bundled_cmb_full_matrix", return_value=matrix
            ),
            mock.patch.object(
                diagnostics,
                "audit_cmb_repository_integrity",
                return_value=integrity,
            ),
        ):
            record = run_final_cmb_certification(
                reference_required_models=(),
                solver_identity="ccmbs",
                dataset_identities={"cmb": "fixture"},
                fixture_hashes={"fixture": "hash"},
                bao_isolation={"available": True, "converged": True},
            )
        self.assertFalse(record["success"])
        self.assertFalse(record["completion"]["accepted"])
        self.assertEqual(record["full_matrix"]["required_models"], [filename])
        self.assertEqual(
            record["provenance"]["raw_evidence_digests"][filename],
            diagnostics._canonical_sha256(report.to_dict()),
        )

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "final-certification.json"
            persisted = write_final_cmb_certification_report(
                (report,),
                destination,
                required_model_filenames=(filename,),
                reference_required_models=(),
                contract_audits={filename: {"valid": True}},
                source_graph_audits={filename: {"valid": True}},
                declaration_audits={filename: {"valid": True}},
                solver_identity="ccmbs",
                dataset_identities={"cmb": "fixture"},
                fixture_hashes={"fixture": "hash"},
                integrity_checks=integrity["checks"],
                bao_isolation={"available": True, "converged": True},
                full_matrix=matrix,
            )
            restored = read_final_cmb_certification_report(destination)
            self.assertEqual(
                restored["record_sha256"], persisted["record_sha256"]
            )
            tampered = json.loads(destination.read_text(encoding="utf-8"))
            tampered["success"] = True
            destination.write_text(
                json.dumps(tampered),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "digest is invalid"):
                read_final_cmb_certification_report(destination)

    def test_scalar_batch_cache_audit_requires_order_and_unique_identities(
        self,
    ):
        """Batch equality is accepted only with ordered isolated identities."""

        class Result:
            def __init__(self, index, identity):
                self.index = index
                self.spectrum = {"TT": numpy.array([1.0, 2.0])}
                self.failure = None
                self.cache_provenance = {"cache_identity": identity}

        evidence = assess_scalar_batch_cache_evidence(
            {"TT": numpy.array([1.0, 2.0])},
            (Result(0, "zero"), Result(1, "one")),
        )
        self.assertTrue(evidence["available"])
        self.assertTrue(evidence["converged"])
        self.assertTrue(evidence["ordering_preserved"])
        self.assertTrue(evidence["cache_isolated"])

    def test_scalar_batch_cache_audit_accepts_per_point_scalar_payloads(self):
        """Each batch point must equal its own scalar reference spectrum."""

        class Result:
            def __init__(self, index, values, identity):
                self.index = index
                self.spectrum = {"TT": numpy.asarray(values)}
                self.failure = None
                self.cache_provenance = {"cache_identity": identity}

        evidence = assess_scalar_batch_cache_evidence(
            (
                {"TT": numpy.array([1.0, 2.0])},
                {"TT": numpy.array([2.0, 3.0])},
            ),
            (
                Result(0, [1.0, 2.0], "zero"),
                Result(1, [2.0, 3.0], "one"),
            ),
        )

        self.assertTrue(evidence["available"])
        self.assertEqual(evidence["scalar_count"], 2)
        self.assertEqual(evidence["identity_count"], 2)

    def test_scalar_batch_audit_checks_raw_arrays_and_request_metadata(self):
        """Rich parity payloads compare raw arrays and request metadata."""

        class Result:
            index = 0
            spectrum = {"TT": numpy.array([1.0, 2.0])}
            raw_spectra = {"TT": numpy.array([0.1, 0.2])}
            requested_ells = (2, 3)
            requested_spectra = ("TT",)
            solver_id = "ccmbs"
            solver_label = "CCMBS NumPy"
            diagnostics = {"work_units": 2}
            phase_timings = {"projection": 0.1}
            failure = None
            cache_provenance = {"cache_identity": "zero"}

        scalar = {
            "spectrum": {"TT": numpy.array([1.0, 2.0])},
            "raw_spectra": {"TT": numpy.array([0.1, 0.2])},
            "requested_ells": (2, 3),
            "requested_spectra": ("TT",),
            "solver_id": "ccmbs",
            "solver_label": "CCMBS NumPy",
            "diagnostics": {"work_units": 2},
            "phase_timings": {"projection": 0.1},
        }
        evidence = assess_scalar_batch_cache_evidence(
            scalar,
            (Result(),),
            expected_requested_ells=(2, 3),
            expected_requested_spectra=("TT",),
        )

        self.assertTrue(evidence["available"])
        self.assertTrue(evidence["raw_spectra_equal"])
        self.assertTrue(evidence["metadata_equal"])

    def test_scalar_batch_cache_check_records_ordered_runtime_evidence(self):
        """The opt-in matrix check records ordered cache evidence."""

        class Plugin:
            INITIAL_GUESSES = (1.0,)
            PARAMETER_BOUNDS = ((0.0, 2.0),)

            @staticmethod
            def get_cmb_declared_runtime(parameters):
                return {"parameters": tuple(parameters)}

        report = CMBModelDiagnostic(
            model_filename="model_fixture.yml",
            model_name="Fixture",
            parameter_names=("x",),
            parameter_values=(1.0,),
            requested_ells=(2, 3),
            requested_spectra=("TT",),
            spectra={"TT": numpy.array([1.0, 2.0])},
            availability="measured",
        )
        batch_results = (
            CMBBatchResult(
                index=0,
                spectrum={"TT": numpy.array([1.0, 2.0])},
                cache_provenance={"cache_identity": "zero"},
            ),
            CMBBatchResult(
                index=1,
                spectrum={"TT": numpy.array([2.0, 3.0])},
                cache_provenance={"cache_identity": "one"},
            ),
        )
        with (
            mock.patch(
                "copernican.lib.likelihoods.cmb.cmb."
                "compute_cmb_spectrum_cached",
                return_value={"TT": numpy.array([2.0, 3.0])},
            ) as scalar,
            mock.patch(
                "copernican.lib.likelihoods.cmb.cmb."
                "compute_cmb_spectrum_batch",
                return_value=batch_results,
            ) as batch,
        ):
            evidence, cache_evidence = _run_scalar_batch_cache_check(
                Plugin(),
                report,
                ells=(2, 3),
                spectra=("TT",),
            )

        scalar.assert_called_once()
        batch.assert_called_once()
        self.assertTrue(evidence["available"])
        self.assertEqual(evidence["status"], "passed")
        self.assertTrue(cache_evidence["isolated"])

    def test_cache_sequence_evidence_requires_all_runtime_request_states(self):
        """Cache evidence distinguishes cold, warm, repeat, and cross hits."""

        records = (
            {
                "request_key": "base",
                "request_identity": "base",
                "cache_state": "cold",
                "spectra": {"TT": [1.0, 2.0]},
            },
            {
                "request_key": "base",
                "request_identity": "base",
                "cache_state": "warm",
                "spectra": {"TT": [1.0, 2.0]},
            },
            {
                "request_key": "base",
                "request_identity": "base",
                "cache_state": "exact_cache_hit",
                "spectra": {"TT": [1.0, 2.0]},
            },
            {
                "request_key": "shifted",
                "request_identity": "shifted",
                "cache_state": "warm",
                "spectra": {"TT": [2.0, 3.0]},
            },
        )

        evidence = assess_cmb_cache_request_sequence(records)

        self.assertTrue(evidence["converged"])
        self.assertTrue(evidence["cold"])
        self.assertTrue(evidence["warm"])
        self.assertTrue(evidence["exact_repeat"])
        self.assertTrue(evidence["cross_request"])
        self.assertTrue(evidence["spectra_equal"])


class CompletionContractTestCase(unittest.TestCase):
    """Adversarial contract tests; synthetic arrays never certify an engine."""

    def test_frozen_case_inventory_includes_physical_response_points(self):
        from copernican.lib.likelihoods.cmb import diagnostics as d

        self.assertEqual(len(d.CMB_COMPLETION_POINTS), 10)
        self.assertEqual(
            d.CMB_COMPLETION_POINTS["model_lcdm_mnu.yml"],
            ("initial", "mass_zero", "mass_006", "mass_050"),
        )
        self.assertEqual(len(d.CMB_COMPLETION_AUXILIARY_CASES), 6)
        report = d.assess_cmb_completion_evidence(None, {}, evidence_root=None)
        self.assertFalse(report["accepted"])

    def test_completion_rejects_synthetic_missing_stale_and_unresolved_rows(
        self,
    ):
        from copernican.lib.likelihoods.cmb import diagnostics as d

        identity = d.cmb_completion_source_identity()
        cases = {
            f"{name}:{point}": {}
            for name, points in d.CMB_COMPLETION_POINTS.items()
            for point in points
        }
        cases.update({name: {} for name in d.CMB_COMPLETION_AUXILIARY_CASES})
        contract = {
            "cases": cases,
            "source_identity": identity,
            "metrics": d.CMB_COMPLETION_METRICS,
        }
        contract["contract_sha256"] = d._canonical_sha256(contract)
        rows = {
            name: {
                "status": "accepted",
                "execution_kind": "mock",
                "source_sha256": "obsolete",
            }
            for name in cases
        }
        with tempfile.TemporaryDirectory() as directory:
            result = d.assess_cmb_completion_evidence(
                contract, rows, evidence_root=directory
            )
        self.assertFalse(result["accepted"])
        issues = result["rows"]["model_lcdm.yml:initial"]["issues"]
        for fragment in (
            "real ordinary",
            "source identity",
            "artifact is missing",
            "background:",
            "momentum_q:",
            "hierarchy_depth:",
        ):
            self.assertTrue(any(fragment in issue for issue in issues), issues)
        contract["source_identity"] = {}
        result = d.assess_cmb_completion_evidence(
            contract, {}, evidence_root=None
        )
        self.assertIn("completion source identity is stale", result["issues"])
        self.assertIn(
            "completion contract digest is invalid", result["issues"]
        )

    def test_surface_metric_rejects_sign_spikes_and_bad_conversion(self):
        import copy
        import math

        from copernican.lib.likelihoods.cmb import diagnostics as d

        ell = [2, 3, 4]
        requirement = {"ells": ell, "surfaces": ["TT", "TE", "EE", "BB"]}
        reference = {"ell_values": ell, "spectra": {}}
        for name, values in {
            "TT": [10, 12, 11],
            "EE": [1, 2, 1],
            "TE": [0.1, 0, -0.1],
            "BB": [0, 0, 0],
        }.items():
            reference["spectra"][name] = {
                "C_ell": values,
                "D_ell": [
                    value * multipole * (multipole + 1) / (2 * math.pi)
                    for multipole, value in zip(ell, values)
                ],
            }
        # This checks only the mathematical comparator, never certification.
        self.assertTrue(
            d.compare_cmb_completion_spectra(
                reference, reference, requirement
            )["accepted"]
        )
        dimensionless = copy.deepcopy(reference)
        dimensionless["raw_units"] = "dimensionless"
        requirement["temperature_K"] = 2.7255
        for surface in dimensionless["spectra"].values():
            surface["C_ell"] = [
                value / (2.7255e6) ** 2 for value in surface["C_ell"]
            ]
        self.assertTrue(
            d.compare_cmb_completion_spectra(
                dimensionless, reference, requirement
            )["accepted"]
        )
        for surface, index, multiplier in (
            ("TE", 0, -1),
            ("EE", 1, 10),
            ("TT", 2, 2),
        ):
            corrupted = copy.deepcopy(reference)
            corrupted["spectra"][surface]["D_ell"][index] *= multiplier
            self.assertFalse(
                d.compare_cmb_completion_spectra(
                    corrupted, reference, requirement
                )["accepted"]
            )
        corrupted = copy.deepcopy(reference)
        corrupted["spectra"]["BB"]["C_ell"][0] = 1e-100
        self.assertFalse(
            d.compare_cmb_completion_spectra(
                corrupted, reference, requirement
            )["accepted"]
        )
        del corrupted["spectra"]["EE"]
        self.assertFalse(
            d.compare_cmb_completion_spectra(
                corrupted, reference, requirement
            )["accepted"]
        )

    def test_raw_units_convert_potential_and_mixed_correlations(self):
        """Potential uses no temperature factor; TP and EP use only one."""

        import copy
        import math

        requirement = {
            "ells": [2],
            "surfaces": ["TT", "EE", "PP", "TP", "EP"],
            "temperature_K": 2.7255,
        }
        reference = {"ell_values": [2], "spectra": {}}
        ell_powers = {"TT": 1, "EE": 1, "PP": 2, "TP": 1.5, "EP": 1.5}
        unit_factors = {
            "TT": 2.7255e6**2,
            "EE": 2.7255e6**2,
            "PP": 1.0,
            "TP": 2.7255e6,
            "EP": 2.7255e6,
        }
        for name in requirement["surfaces"]:
            reference["spectra"][name] = {
                "C_ell": [1.0],
                "D_ell": [6.0 ** ell_powers[name] / (2 * math.pi)],
            }
        actual = copy.deepcopy(reference)
        actual["raw_units"] = "dimensionless"
        for name in requirement["surfaces"]:
            actual["spectra"][name]["C_ell"] = [1.0 / unit_factors[name]]
        self.assertTrue(
            diagnostics.compare_cmb_completion_spectra(
                actual, reference, requirement
            )["accepted"]
        )
        actual["spectra"]["TP"]["C_ell"] = [1.0 / 2.7255e6**2]
        self.assertFalse(
            diagnostics.compare_cmb_completion_spectra(
                actual, reference, requirement
            )["accepted"]
        )

    def test_experimental_reference_refinement_consumes_error_allowance(self):
        """Reference error remains part of the parity decision."""
        from math import pi as circle_constant

        requirement = {"ells": [2], "surfaces": ["TT"]}
        reference = {
            "reference_identity": "camb:experimental:test",
            "ell_values": [2],
            "spectra": {
                "TT": {"C_ell": [100.0], "D_ell": [300.0 / circle_constant]}
            },
        }
        actual = copy.deepcopy(reference)
        self.assertFalse(
            diagnostics.compare_cmb_completion_spectra(
                actual, reference, requirement
            )["accepted"]
        )
        coarse = {
            "ell_values": [2],
            "spectra": {
                "TT": {"C_ell": [98.0], "D_ell": [294.0 / circle_constant]}
            },
        }
        reference["reference_refinement"] = coarse
        actual["spectra"]["TT"]["C_ell"] = [100.5]
        actual["spectra"]["TT"]["D_ell"] = [301.5 / circle_constant]
        result = diagnostics.compare_cmb_completion_spectra(
            actual, reference, requirement
        )
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(
            result["metrics"]["TT:C_ell"]["reference_refinement_error"][0],
            2.0,
        )
        coarse["spectra"]["TT"]["C_ell"] = [99.5]
        coarse["spectra"]["TT"]["D_ell"] = [298.5 / circle_constant]
        self.assertTrue(
            diagnostics.compare_cmb_completion_spectra(
                actual, reference, requirement
            )["accepted"]
        )

    def test_reference_support_and_input_errors_cannot_cancel(self):
        """Independent reference errors both consume the numerical budget."""
        from math import pi as circle_constant

        requirement = {"ells": [2], "surfaces": ["TT"]}

        def payload(value):
            """Build one physical spectrum with its independent units."""
            return {
                "ell_values": [2],
                "spectra": {
                    "TT": {
                        "C_ell": [value],
                        "D_ell": [3.0 * value / circle_constant],
                    }
                },
            }

        actual = payload(100.0)
        reference = payload(100.0)
        reference["reference_refinement"] = payload(99.7)
        reference["reference_support_refinement"] = payload(100.3)
        result = diagnostics.compare_cmb_completion_spectra(
            actual, reference, requirement
        )
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(
            result["metrics"]["TT:C_ell"]["reference_refinement_error"][0],
            0.6,
        )
        reference["reference_support_refinement"] = payload(100.1)
        result = diagnostics.compare_cmb_completion_spectra(
            actual, reference, requirement
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(
            set(result["metrics"]["TT:C_ell"]["reference_refinement_errors"]),
            {"input_sampling", "k_support"},
        )
        reference["reference_support_refinement"]["ell_values"] = [3]
        self.assertIn(
            "reference support refinement coverage differs from the contract",
            diagnostics.compare_cmb_completion_spectra(
                actual, reference, requirement
            )["issues"],
        )

    def test_retained_artifacts_reject_tampering_missing_and_escape(self):
        from copernican.lib.likelihoods.cmb import diagnostics as d

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = scientific_acceptance._retain(
                root / "raw.json", {"raw": [1]}
            )
            self.assertEqual(d._completion_artifact(root, entry), {"raw": [1]})
            (root / "raw.json").write_text('{"raw": [2]}')
            with self.assertRaisesRegex(ValueError, "digest"):
                d._completion_artifact(root, entry)
            (root / "raw.json").unlink()
            with self.assertRaises(OSError):
                d._completion_artifact(root, entry)
            with self.assertRaisesRegex(ValueError, "relative"):
                d._completion_artifact(root, {"path": "../raw.json"})

    def test_stale_reference_and_metadata_only_axes_are_rejected(self):
        from copernican.lib.likelihoods.cmb import diagnostics as d

        identity = d.cmb_completion_source_identity()
        requirement = {
            "reference_kind": "camb",
            "reference_sha256": "old",
            "reference_identity": "independent:expected",
            "ells": [2],
            "surfaces": ["BB"],
            "physical_inputs": {"mass": 0},
        }
        reference = {
            "ell_values": [2],
            "spectra": {"BB": {"C_ell": [0.0], "D_ell": [0.0]}},
            "reference_identity": "independent:changed",
        }
        reference["fixture_sha256"] = d._canonical_sha256(reference)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = {
                "reference": scientific_acceptance._retain(
                    root / "ref.json", reference
                ),
                "execution": scientific_acceptance._retain(
                    root / "exec.json", reference
                ),
                "raw_products": scientific_acceptance._retain(
                    root / "raw.json", {}
                ),
                "refinements": scientific_acceptance._retain(
                    root / "axes.json",
                    {
                        "axes": {
                            name: {
                                "status": "validated_bound",
                                "error": 0,
                                "limit": 0.0001,
                                "validation": {
                                    "domain": "claimed",
                                    "assumptions": ["claimed"],
                                    "artifact": scientific_acceptance._retain(
                                        root / "bound.json", {}
                                    ),
                                },
                            }
                            for name in d.CMB_COMPLETION_AXES
                        }
                    },
                ),
            }
            contract = {
                "cases": {"model_lcdm.yml:initial": requirement},
                "metrics": d.CMB_COMPLETION_METRICS,
                "source_identity": identity,
            }
            contract["contract_sha256"] = d._canonical_sha256(contract)
            row = {
                "status": "accepted",
                "execution_kind": "ordinary_ccmbs",
                "source_sha256": identity["sha256"],
                "requirement_sha256": d._canonical_sha256(requirement),
                "artifacts": artifacts,
            }
            result = d.assess_cmb_completion_evidence(
                contract, {"model_lcdm.yml:initial": row}, evidence_root=root
            )
        issues = result["rows"]["model_lcdm.yml:initial"]["issues"]
        self.assertIn("independent reference identity is stale", issues)
        self.assertIn("independent reference version differs", issues)
        self.assertTrue(any("momentum_q:" in issue for issue in issues))
        self.assertTrue(
            any(
                "validated bound has no supported verifier" in issue
                for issue in issues
            )
        )
        self.assertFalse(result["accepted"])


class CompletionPersistenceTestCase(unittest.TestCase):
    """Final readback must revalidate artifacts and current source identity."""

    def test_final_reader_rejects_forged_accepted_report_with_valid_digest(
        self,
    ):
        import json

        from copernican.lib.likelihoods.cmb import diagnostics as d

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "final.json"
            report = {
                "success": True,
                "completion_contract": {},
                "completion_rows": {},
            }
            report["record_sha256"] = d._canonical_sha256(report)
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "stale or incomplete"):
                d.read_final_cmb_certification_report(path)

    def test_changed_acceptance_source_invalidates_content_identity(self):
        from copernican.lib.likelihoods.cmb import diagnostics as d

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tests/project/lib/scientific_acceptance.py"
            path.parent.mkdir(parents=True)
            path.write_text("value = 1\n")
            original = d.cmb_completion_source_identity(root)
            path.write_text("value = 2\n")
            self.assertNotEqual(
                original, d.cmb_completion_source_identity(root)
            )


class CompletionDependencyTestCase(unittest.TestCase):
    """Product reuse follows numerical dependencies, not rendering code."""

    def test_completion_identity_tracks_superseded_support_archive(self):
        """Historical reference integrity participates in source identity."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = (
                root
                / "tests/project/fixtures/ccmbs_superseded_support.json.gz"
            )
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"original reference")
            original = diagnostics.cmb_completion_source_identity(root)
            archive.write_bytes(b"changed reference")
            changed = diagnostics.cmb_completion_source_identity(root)
            self.assertNotEqual(original["sha256"], changed["sha256"])
            self.assertIn(
                "tests/project/fixtures/ccmbs_superseded_support.json.gz",
                original["files"],
            )

    def test_measured_completion_axis_requires_actual_refinement_arrays(self):
        """Rehashed metadata cannot replace observed calculations."""

        from copernican.lib.likelihoods.cmb import evidence_assets
        from copernican.lib.likelihoods.cmb.runtime.evidence import (
            _projection_array_digest,
        )

        with tempfile.TemporaryDirectory() as directory:

            def record(name, grid, spectra, ell=(2, 3)):
                grid = numpy.asarray(grid, dtype=float)
                artifact = evidence_assets.write_array_products(
                    directory,
                    name,
                    {
                        "effective_grid": grid,
                        "ell": numpy.asarray(ell),
                        "spectra": spectra,
                    },
                )
                return {
                    "artifact": artifact,
                    "effective_grid": _projection_array_digest(grid),
                }

            base = record(
                "base",
                [1, 2],
                {
                    "TT": numpy.array([2.0, 4.0]),
                    "TE": numpy.zeros(2),
                },
            )
            fine = record(
                "fine",
                [1, 1.5, 2],
                {
                    "TT": numpy.array([2.0, 4.004]),
                    "TE": numpy.zeros(2),
                },
            )
            axis = {"base": base, "refined": fine, "error": 0.001}
            measured = diagnostics._validate_measured_completion_axis(
                directory, axis, ("TT", "TE"), (2, 3)
            )
            self.assertGreater(measured, 0)
            self.assertLess(measured, 0.001)
            with self.assertRaisesRegex(ValueError, "understates"):
                diagnostics._validate_measured_completion_axis(
                    directory, {**axis, "error": 0.0}, ("TT", "TE"), (2, 3)
                )
            with self.assertRaisesRegex(ValueError, "surfaces"):
                diagnostics._validate_measured_completion_axis(
                    directory, axis, ("TT", "TE", "EE"), (2, 3)
                )
            with self.assertRaisesRegex(ValueError, "multipoles"):
                diagnostics._validate_measured_completion_axis(
                    directory, axis, ("TT", "TE"), (2, 4)
                )
            with self.assertRaisesRegex(ValueError, "effective grid"):
                diagnostics._validate_measured_completion_axis(
                    directory, {**axis, "refined": base}, ("TT", "TE"), (2, 3)
                )
            forged = {**fine, "effective_grid": base["effective_grid"]}
            with self.assertRaisesRegex(
                ValueError, "grid is missing or stale"
            ):
                diagnostics._validate_measured_completion_axis(
                    directory,
                    {**axis, "refined": forged},
                    ("TT", "TE"),
                    (2, 3),
                )
            tiny_cross = record(
                "tiny-cross",
                [1, 1.5, 2],
                {
                    "TT": numpy.array([2.0, 4.0]),
                    "TE": numpy.array([1e-300, 0.0]),
                },
            )
            with self.assertRaisesRegex(ValueError, "understates"):
                diagnostics._validate_measured_completion_axis(
                    directory,
                    {**axis, "refined": tiny_cross},
                    ("TT", "TE"),
                    (2, 3),
                )

    def test_retained_quadratures_recompute_rule_and_integral(self):
        """Rehashed storage claims cannot replace the actual operator."""

        from copernican.lib.likelihoods.cmb import evidence_assets as assets
        from copernican.lib.likelihoods.cmb.runtime import spectrum_projection

        waves = numpy.asarray((0.01, 0.02, 0.03))
        observed = []
        values = spectrum_projection._integrate_power_spectrum(
            primordial_grid=numpy.ones(3),
            log_k_values=numpy.log(waves),
            primary=numpy.asarray((1.0, -2.0, 3.0)),
            secondary=numpy.asarray((2.0, 1.0, -1.0)),
            product_observer=lambda kind, products: observed.append(products),
            product_identity={
                "observable": "TT",
                "primary_component": "t",
                "secondary_component": "u",
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            source = assets.write_array_products(
                directory,
                "source",
                {
                    "k": waves,
                    "eta": numpy.arange(3.0),
                    "eta_weights": numpy.ones(3),
                    "sources_by_k": {
                        str(float(k)): {"s": numpy.ones(3)} for k in waves
                    },
                },
            )
            projection = assets.write_array_products(
                directory,
                "projection",
                {
                    "k": waves,
                    "ell": numpy.asarray((2,)),
                    "eta": numpy.arange(3.0),
                    "eta_weights": spectrum_projection._simpson_weights(
                        numpy.arange(3.0)
                    ),
                    "chi": numpy.asarray((2.0, 1.0, 0.0)),
                    "source_chi": 2.0,
                    "transfers": {
                        "t": numpy.asarray(((1.0, -2.0, 3.0),)),
                        "u": numpy.asarray(((2.0, 1.0, -1.0),)),
                    },
                    "spectra": {"TT": values},
                },
            )

            def chain(payload, projected=projection):
                quadrature = assets.write_array_products(
                    directory, "quadrature", payload
                )
                return assets.write_json_artifact(
                    directory,
                    "chain.json",
                    {
                        "schema_version": 3,
                        "source": source,
                        "projection": projected,
                        "quadratures": {
                            "TT": {
                                "artifact": quadrature,
                                "primary_component": "t",
                                "secondary_component": "u",
                            }
                        },
                    },
                )

            loaded = diagnostics.read_cmb_completion_products(
                directory, chain(observed[0])
            )
            diagnostics.validate_cmb_completion_products(loaded)
            numpy.testing.assert_array_equal(
                loaded["projection_grid"], numpy.arange(3.0)
            )
            with self.assertRaisesRegex(ValueError, "match its projection"):
                diagnostics.read_cmb_completion_products(
                    directory,
                    chain(
                        {
                            **observed[0],
                            "C_ell": values + 1,
                        }
                    ),
                )
            with self.assertRaisesRegex(ValueError, "auto fallback"):
                diagnostics.read_cmb_completion_products(
                    directory,
                    chain(
                        {
                            **observed[0],
                            "positive_fallback_rows": numpy.array([True]),
                        }
                    ),
                )
            changed_projection = assets.write_array_products(
                directory,
                "changed-projection",
                {
                    "k": waves,
                    "ell": numpy.asarray((2,)),
                    "eta": numpy.arange(3.0),
                    "eta_weights": spectrum_projection._simpson_weights(
                        numpy.arange(3.0)
                    ),
                    "chi": numpy.asarray((2.0, 1.0, 0.0)),
                    "source_chi": 2.0,
                    "transfers": {
                        "t": numpy.asarray(((1.0, -2.0, 3.0),)),
                        "u": numpy.asarray(((2.0, 1.0, -1.0),)),
                    },
                    "spectra": {"TT": values + 1},
                },
            )
            with self.assertRaisesRegex(ValueError, "reproduce"):
                diagnostics.read_cmb_completion_products(
                    directory,
                    chain(
                        {**observed[0], "C_ell": values + 1},
                        changed_projection,
                    ),
                )
            wrong_radial = assets.write_array_products(
                directory,
                "wrong-radial",
                {
                    "k": waves,
                    "ell": numpy.asarray((2,)),
                    "eta": numpy.arange(3.0),
                    "eta_weights": numpy.ones(3),
                    "chi": numpy.asarray((2.0, 1.0, 0.0)),
                    "source_chi": 2.0,
                    "transfers": {
                        "t": numpy.asarray(((1.0, -2.0, 3.0),)),
                        "u": numpy.asarray(((2.0, 1.0, -1.0),)),
                    },
                    "spectra": {"TT": values},
                },
            )
            with self.assertRaisesRegex(ValueError, "radial projection"):
                diagnostics.read_cmb_completion_products(
                    directory, chain(observed[0], wrong_radial)
                )
            with self.assertRaisesRegex(ValueError, "operator"):
                diagnostics.read_cmb_completion_products(
                    directory,
                    chain(
                        {
                            **observed[0],
                            "weights": 2 * observed[0]["weights"],
                        }
                    ),
                )
            wrong_transfer = dict(observed[0])
            wrong_transfer["weighted_transfer_products"] = numpy.zeros((1, 3))
            with self.assertRaisesRegex(ValueError, "weighted transfers"):
                diagnostics.read_cmb_completion_products(
                    directory, chain(wrong_transfer)
                )
            for changed in (
                {"log_k": observed[0]["log_k"] + 0.01},
                {"observable": "EE"},
                {"auto_spectrum": True},
            ):
                with self.subTest(changed=tuple(changed)):
                    with self.assertRaisesRegex(
                        ValueError, "match its projection"
                    ):
                        diagnostics.read_cmb_completion_products(
                            directory, chain({**observed[0], **changed})
                        )

    def test_completion_products_require_archive_arrays_with_matching_grids(
        self,
    ):
        from copernican.lib.likelihoods.cmb import diagnostics as d
        from copernican.lib.likelihoods.cmb import evidence_assets as products

        arrays = {
            "grids": {
                "k": numpy.arange(2.0),
                "eta": numpy.arange(4.0),
                "ell": numpy.arange(3),
            },
            "weights": {"k": numpy.ones(2), "eta": numpy.ones(4)},
            "sources": {"temperature": numpy.ones((2, 4))},
            "transfers": {"temperature": numpy.ones((3, 2))},
        }
        with tempfile.TemporaryDirectory() as directory:
            entry = products.write_array_products(directory, "raw", arrays)
            metadata = products.read_array_products(directory, entry)
            self.assertIsNone(d.validate_cmb_completion_products(metadata))
            arrays["transfers"]["temperature"] = numpy.ones((2, 3))
            entry = products.write_array_products(directory, "bad", arrays)
            with self.assertRaisesRegex(ValueError, "grid dimensions"):
                d.validate_cmb_completion_products(
                    products.read_array_products(directory, entry)
                )
            with self.assertRaisesRegex(ValueError, "not an array"):
                d.validate_cmb_completion_products(
                    {"grids": {"k": {"shape": [2]}}}
                )

    def test_frozen_requirements_remain_distinct_from_materialized_case_hashes(
        self,
    ):
        from copernican.lib.likelihoods.cmb import diagnostics as d

        repository = Path(__file__).resolve().parents[5]
        frozen_path = (
            repository
            / "tests/project/fixtures/ccmbs_completion_contract.json"
        )
        frozen = json.loads(frozen_path.read_text())
        selected = "model_lcdm.yml:initial"
        self.assertNotEqual(
            d._canonical_sha256(frozen["cases"][selected]),
            frozen["case_sha256"][selected],
        )
        contract = {
            "schema_version": 2,
            "cases": frozen["cases"],
            "bindings": {},
            "frozen_fixture_sha256": hashlib.sha256(
                frozen_path.read_bytes()
            ).hexdigest(),
            "frozen_materialization_sha256": frozen["case_sha256"],
            "metrics": d._jsonable(d.CMB_COMPLETION_METRICS),
            "source_identity": d.cmb_completion_source_identity(),
        }
        contract["contract_sha256"] = d._canonical_sha256(contract)
        with tempfile.TemporaryDirectory() as directory:
            result = d.assess_cmb_completion_evidence(
                contract,
                {selected: {}},
                evidence_root=directory,
                required_case_ids=[selected],
            )
            self.assertEqual(result["issues"], [])
            self.assertFalse(result["accepted"])
            self.assertIn(
                "real ordinary CCMBS execution is missing",
                result["rows"][selected]["issues"],
            )
            contract["frozen_materialization_sha256"] = {}
            result = d.assess_cmb_completion_evidence(
                contract,
                {},
                evidence_root=directory,
                required_case_ids=[selected],
            )
            self.assertIn(
                "historical materialization identities were changed",
                result["issues"],
            )

    def test_dependencies_distinguish_forward_reference_and_rendering(self):
        from copernican.lib.likelihoods.cmb import diagnostics

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {
                "copernican/lib/physics.py": "rate = 1\n",
                "copernican/lib/plotter.py": "color = 'blue'\n",
                "copernican/lib/likelihoods/cmb/diagnostics.py": "limit = 1\n",
                "tests/project/lib/camb_reference.py": "version = 1\n",
            }
            for name, contents in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents)

            arguments = {
                "physical_inputs": {"mass": 0},
                "request": {"ells": [2, 20]},
                "numerical_plan": {"nodes": 32},
                "reference": {"sha256": "reference"},
                "requirement": {"surfaces": ["TT"]},
                "repository_root": root,
            }

            def identify(**updates):
                return diagnostics.cmb_completion_dependency_identity(
                    **{**arguments, **updates}
                )

            original = identify()
            (root / "copernican/lib/physics.py").write_text(
                "# format only\nrate=1\n"
            )
            self.assertEqual(identify()["physical"], original["physical"])
            (root / "copernican/lib/plotter.py").write_text("color = 'red'\n")
            self.assertEqual(identify(), original)
            changed = identify(physical_inputs={"mass": 0.06})
            self.assertNotEqual(
                original["physical"],
                diagnostics.cmb_completion_dependency_identity(
                    **{**arguments, "physical_inputs": {"mass": 0.06}}
                )["physical"],
            )
            self.assertEqual(changed["reference"], original["reference"])
            changed = identify(numerical_plan={"nodes": 64})
            self.assertNotEqual(changed["numerical"], original["numerical"])
            self.assertEqual(changed["physical"], original["physical"])
            changed = identify(reference={"sha256": "new reference"})
            self.assertNotEqual(changed["reference"], original["reference"])
            self.assertEqual(changed["physical"], original["physical"])
            path = root / "copernican/lib/likelihoods/cmb/diagnostics.py"
            path.write_text("limit = 2\n")
            changed = identify()
            self.assertNotEqual(changed["assessment"], original["assessment"])
            self.assertEqual(changed["physical"], original["physical"])
            (root / "copernican/lib/physics.py").write_text("rate = 2\n")
            self.assertNotEqual(identify()["physical"], original["physical"])


if __name__ == "__main__":
    unittest.main()
