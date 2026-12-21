"""Explicit, user-invoked fixed-LCDM scientific handoff."""

from __future__ import annotations

import argparse
import contextlib
import copy
import gzip
import hashlib
import io
import json
import logging
import os
import platform
import shutil
import subprocess  # nosec B404 - reviewed read-only Git provenance queries.
import sys
import time
import unittest
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy

from copernican.lib.likelihoods.cmb import diagnostics, evidence_assets
from copernican.lib.likelihoods.cmb.contracts import _jsonable
from copernican.lib.likelihoods.cmb.diagnostics import (
    discover_cmb_model_records,
    read_cmb_parity_matrix_report,
    run_fixed_lcdm_cmb_parity,
)
from copernican.lib.likelihoods.cmb.errors import ContractError
from copernican.lib.likelihoods.cmb.runtime import background, cache
from copernican.workflow import _output_root
from tests.project.lib import camb_reference
from tests.project.lib.ccmbs_production_graph import _read_source_revision

_MODEL_FILENAME = "model_lcdm.yml"
_CMB_BEHAVIOR_OWNER = (
    "tests.copernican.lib.likelihoods.cmb.test_cmb."
    "CMBCustomRuntimeBehaviorTestCase."
)

# These are explicit unittest selections, not replacement acceptance claims.
DEVELOPMENT_WORKLOADS = {
    "focused": (
        "tests.copernican.lib.test_perturbation_contract",
        "tests.copernican.lib.likelihoods.cmb.runtime.test_collisions",
        "tests.copernican.lib.likelihoods.cmb.runtime.test_evolution",
        "tests.copernican.lib.likelihoods.cmb.runtime."
        "test_spectrum_projection",
        "tests.copernican.lib.likelihoods.cmb.runtime.test_cache",
        "tests.copernican.lib.likelihoods.cmb.runtime.test_adaptive",
        "tests.copernican.lib.likelihoods.cmb.runtime.test_convergence",
        "tests.copernican.lib.likelihoods.cmb.test_diagnostics."
        "CompletionContractTestCase",
        "tests.copernican.lib.likelihoods.cmb.test_diagnostics."
        "CompletionPersistenceTestCase",
        "tests.copernican.lib.likelihoods.cmb.test_diagnostics."
        "CCMBSDiagnosticTestCase."
        "test_source_history_audit_recomputes_all_declared_closures",
        "tests.copernican.lib.likelihoods.cmb.test_diagnostics."
        "CCMBSDiagnosticTestCase."
        "test_fixed_lcdm_parity_rejects_mismatched_physical_inputs",
        "tests.copernican.lib.likelihoods.cmb.test_diagnostics."
        "CCMBSDiagnosticTestCase."
        "test_fixed_lcdm_parity_rejects_massive_camb_defaults",
        _CMB_BEHAVIOR_OWNER
        + "test_declared_scalar_hierarchy_materializes_generated_hierarchy",
        "tests.copernican.lib.test_cmb_output",
        "tests.copernican.lib.test_run_pipeline",
        "tests.copernican.lib.test_run_executor",
        "tests.copernican.lib.likelihoods.test_likelihoods",
        "tests.copernican.samplers.test_sampler_mcmc",
        "tests.project.lib.test_camb_reference",
        "tests.project.lib.test_scientific_acceptance",
    ),
    "bounded": (
        "tests.copernican.lib.likelihoods.cmb.runtime.test_mode_evolution",
        _CMB_BEHAVIOR_OWNER
        + "test_generated_scalar_superhorizon_metric_seed_stays_regular",
        _CMB_BEHAVIOR_OWNER
        + "test_declared_scalar_hierarchy_synchronous_matches_newtonian",
        _CMB_BEHAVIOR_OWNER
        + "test_declared_scalar_hierarchy_depth_converges_at_anchor_surface",
        _CMB_BEHAVIOR_OWNER
        + "test_declared_vector_spectra_remain_stable_under_phase_refinement",
        _CMB_BEHAVIOR_OWNER
        + "test_declared_spectrum_cache_identity_covers_runtime_inputs",
        _CMB_BEHAVIOR_OWNER
        + "test_runtime_cache_state_requires_matching_request_shape",
        _CMB_BEHAVIOR_OWNER
        + "test_batched_declared_evolution_matches_scalar_modes",
    ),
}
DEVELOPMENT_COST_TARGETS = {"focused": 60.0, "bounded": 300.0}


class _TimedDevelopmentResult(unittest.TextTestResult):
    """Record each real unittest outcome and observed parent-process work."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []
        self.requests = []

    def startTest(self, test):
        self.started = time.perf_counter()
        self.request_start = len(self.requests)
        self.current_outcome = "passed"
        super().startTest(test)

    def addFailure(self, test, error):
        self.current_outcome = "failed"
        super().addFailure(test, error)

    def addError(self, test, error):
        self.current_outcome = "failed"
        super().addError(test, error)

    def addSubTest(self, test, subtest, error):
        if error is not None:
            self.current_outcome = "failed"
        super().addSubTest(test, subtest, error)

    def addSkip(self, test, reason):
        self.current_outcome = "skipped"
        super().addSkip(test, reason)

    def addExpectedFailure(self, test, error):
        self.current_outcome = "expected_failure"
        super().addExpectedFailure(test, error)

    def addUnexpectedSuccess(self, test):
        self.current_outcome = "unexpected_success"
        super().addUnexpectedSuccess(test)

    def stopTest(self, test):
        self.rows.append(
            {
                "test": test.id(),
                "seconds": time.perf_counter() - self.started,
                "outcome": self.current_outcome,
                "ccmbs_requests": self.requests[self.request_start :],
            }
        )
        super().stopTest(test)


def run_development_checks(workload: str, output_path: str | Path) -> dict:
    """Measure selected development tests without starting scientific runs.

    Cost overruns are development blockers, not physical theory rejections.
    Spawned-worker work remains covered by its owning tests; telemetry here
    records parent-process requests, including cold/warm states and phases.
    """

    import numpy
    import scipy

    if workload not in DEVELOPMENT_WORKLOADS:
        raise ValueError(f"Unknown development workload: {workload}")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    log_path = destination.with_suffix(".log")
    result_holder = []

    def make_result(*args, **kwargs):
        result = _TimedDevelopmentResult(*args, **kwargs)
        result_holder.append(result)
        return result

    original_record = cache.record_cmb_performance

    def observe_request(*args, **kwargs):
        record = original_record(*args, **kwargs)
        if result_holder:
            result_holder[-1].requests.append(
                {
                    key: record[key]
                    for key in (
                        "workload",
                        "cache_state",
                        "phase_seconds",
                        "work_units",
                        "outcome",
                        "context",
                    )
                }
            )
        return record

    cache.clear_cmb_caches()
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as stream:
        with (
            contextlib.ExitStack() as handlers,
            contextlib.redirect_stdout(stream),
            contextlib.redirect_stderr(stream),
        ):
            suite = unittest.defaultTestLoader.loadTestsFromNames(
                DEVELOPMENT_WORKLOADS[workload]
            )
            # Existing console handlers retain their original stream across
            # redirect_stderr. Keep their output in the same retained log
            # without disabling logging or interfering with assertLogs.
            loggers = [logging.getLogger()] + [
                logger
                for logger in logging.Logger.manager.loggerDict.values()
                if isinstance(logger, logging.Logger)
            ]
            for logger in loggers:
                for handler in logger.handlers:
                    if isinstance(handler, logging.StreamHandler) and (
                        handler.stream is sys.__stderr__
                        or handler.stream is sys.__stdout__
                    ):
                        previous_stream = handler.stream
                        handler.setStream(stream)
                        handlers.callback(handler.setStream, previous_stream)
            cache.record_cmb_performance = observe_request
            try:
                result = unittest.TextTestRunner(
                    stream=stream, verbosity=2, resultclass=make_result
                ).run(suite)
            finally:
                cache.record_cmb_performance = original_record
    elapsed = time.perf_counter() - started
    try:
        import resource
    except ImportError:
        peak_rss_bytes = None
    else:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_bytes = int(
            peak_rss if sys.platform == "darwin" else peak_rss * 1024
        )
    reference_fixture = camb_reference.load_lcdm_history_reference_fixture()
    report = {
        "schema_version": 1,
        "kind": "ccmbs_development_checks",
        "workload": workload,
        "selections": list(DEVELOPMENT_WORKLOADS[workload]),
        "scientific_acceptance": False,
        "source_revision": _read_source_revision(),
        "source_identity": diagnostics.cmb_completion_source_identity(),
        "reference_fixture_sha256": reference_fixture["fixture_sha256"],
        "environment": {
            "system": platform.system(),
            "machine": platform.machine(),
            "cpu": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "camb": camb_reference.camb.__version__,
            "threads": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "initial_ccmbs_cache_state": "cleared",
        "telemetry_scope": (
            "observed parent-process requests; tests may clear caches"
        ),
        "phase_timing_scope": (
            "raw executor counters; use elapsed_seconds for wall costs"
        ),
        "elapsed_seconds": elapsed,
        "peak_process_rss_bytes": peak_rss_bytes,
        "cost_target_seconds": DEVELOPMENT_COST_TARGETS[workload],
        "within_cost_target": elapsed <= DEVELOPMENT_COST_TARGETS[workload],
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "expected_failures": len(result.expectedFailures),
        "unexpected_successes": len(result.unexpectedSuccesses),
        "passed": result.wasSuccessful()
        and result.testsRun > 0
        and not result.skipped
        and not result.expectedFailures,
        "tests": result.rows,
        "test_log": log_path.name,
    }
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def run_fixed_lcdm_scientific_acceptance(
    output_path: str | Path,
    *,
    model_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Run and reload one durable fixed-LCDM acceptance handoff.

    The CAMB reference is built by the test-owned independent surface.  The
    resulting report is written to ``output_path`` and immediately reloaded
    through the production digest verifier.  A separate process can verify
    the retained artifact with this module's ``--verify`` mode.
    """

    records = discover_cmb_model_records(model_directory)
    record = next(
        (
            candidate
            for candidate in records
            if candidate.model_filename == _MODEL_FILENAME
        ),
        None,
    )
    if record is None:
        raise RuntimeError(
            f"Required model was not discovered: {_MODEL_FILENAME}"
        )
    if not record.ready or record.plugin is None:
        raise RuntimeError(
            f"Required model is not ready: {record.failure or record.status}"
        )
    plugin = record.plugin
    declared_contract = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
    reference_row = camb_reference.build_fixed_lcdm_camb_parity_row()
    report = run_fixed_lcdm_cmb_parity(
        reference_row,
        declared_contract,
        model_directory=model_directory,
        output_path=output_path,
    )
    reloaded = read_cmb_parity_matrix_report(output_path)
    if reloaded != report:
        raise ValueError(
            "Reloaded fixed-LCDM scientific report differs from its writer "
            "output"
        )
    return reloaded


def completion_point_contract(plugin: Any, point: str) -> dict[str, Any]:
    """Resolve each frozen physical point through its declaration compiler."""

    values = list(plugin.INITIAL_GUESSES)
    updates = {
        "mass_zero": {"sum_mnu": 0.0},
        "mass_006": {"sum_mnu": 0.06},
        "mass_050": {"sum_mnu": 0.5},
        "w_minus_09": {"w_de": -0.9},
        "w0_minus_09": {"w0": -0.9},
        "wa_plus_02": {"wa": 0.2},
    }.get(point, {})
    names = list(plugin.PARAMETER_NAMES)
    for name, value in updates.items():
        values[names.index(name)] = value
    contract = copy.deepcopy(plugin.get_cmb_declared_runtime(values))
    if point == "amplitude_up":
        contract["param_map"]["As"] *= 1.1
    return contract


def completion_reference_contract(
    contract: dict[str, Any], *, canonical_defaults: bool = False
) -> dict:
    """Declare all CAMB physical inputs, including massless and DE limits."""

    params = dict(contract["param_map"])
    mass = float(params.get("sum_mnu", params.get("mnu", 0.0)))
    if mass == 0.0:
        params.update(mnu=0.0, num_massive_neutrinos=0)
    physical = background._resolve_custom_cmb_physical_parameters(contract)
    params["TCMB"] = physical.Tcmb_K
    if canonical_defaults and params["TCMB"] == float(
        camb_reference.camb.CAMBparams().TCMB
    ):
        # The frozen references serialize this resolved library default by
        # omission. Its physical value is checked against the frozen case;
        # retaining that canonical spelling preserves the original hashes.
        params.pop("TCMB")
    model = contract.get("model_parameters", {})
    calls = [
        {
            "method": "set_dark_energy",
            "kwargs": {
                "w": float(model.get("w_de", model.get("w0", -1.0))),
                "wa": float(model.get("wa", 0.0)),
                "cs2": 1.0,
            },
        }
    ]
    return {
        "backend": "camb",
        "param_map": params,
        "calls": calls,
        "grids": {},
        "values": {},
    }


def completion_physical_inputs(runtime):
    """Retain declaration mathematics without serializing compiled handles.

    Background/perturbation runtime objects and compile diagnostics are
    derived cache assets. Their declaration inputs and compiler source
    identity, rather than machine-local object representations, identify
    the physical calculation. Numerical planning has its separate identity.
    """

    return diagnostics._jsonable(
        {
            key: runtime.get(key, {})
            for key in (
                "model_name",
                "model_parameters",
                "param_map",
                "background",
                "grids",
                "values",
                "calls",
                "perturbations",
            )
        }
    )


def checkout_provenance(repository_root):
    """Record a commit and every uncommitted change, including new files."""

    root = Path(repository_root)
    git_executable = shutil.which("git")
    if git_executable is None:
        raise FileNotFoundError(
            "Git is required to record checkout provenance"
        )

    def git(*arguments):
        """Read checkout identity without modifying its index or branch."""

        # Call sites below contain only fixed read-only Git arguments. The
        # executable is resolved explicitly; no shell expansion is involved.
        return subprocess.check_output(  # nosec B603
            [git_executable, *arguments], cwd=root
        ).decode("utf-8")

    revision = git("rev-parse", "HEAD").strip()
    names = set(git("diff", "--name-only", "-z", "HEAD").split("\0"))
    names.update(
        git("ls-files", "--others", "--exclude-standard", "-z").split("\0")
    )
    changes = {}
    for name in sorted(names - {""}):
        path = root / name
        changes[name] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file()
            else None
        )
    payload = {"source_revision": revision, "uncommitted": changes}
    return {**payload, "sha256": diagnostics._canonical_sha256(payload)}


def _retain(path: Path, payload: dict) -> dict:
    """Persist JSON with a portable relative artifact identity."""

    return evidence_assets.write_json_artifact(
        path.parent, path.name, diagnostics._jsonable(payload)
    )


def _validate_completion_reference(
    reference, digest, contract, case_name, *, expected_identity=None
):
    """Distinguish a damaged reference from changed physical inputs."""
    if not isinstance(reference, dict):
        raise ContractError(
            "Independent reference payload is not an object",
            context={"case_id": case_name},
        )
    body = {
        key: value
        for key, value in reference.items()
        if key != "fixture_sha256"
    }
    identity = expected_identity or camb_reference.CAMB_REFERENCE_IDENTITY
    experimental_prefix = (
        f"camb:experimental:{camb_reference.camb.__version__}:"
    )
    if not (
        identity == camb_reference.CAMB_REFERENCE_IDENTITY
        or identity.startswith(experimental_prefix)
    ):
        raise ContractError(
            "Independent reference identity is unsupported",
            context={"case_id": case_name},
        )
    if (
        reference.get("fixture_sha256") != digest
        or camb_reference.reference_fixture_sha256(body) != digest
        or reference.get("reference_identity") != identity
    ):
        raise ContractError(
            "Independent reference integrity or identity failed",
            context={"case_id": case_name},
        )
    if identity.startswith(experimental_prefix):
        experimental = reference.get("experimental_inputs", {})
        if not isinstance(experimental, dict):
            raise ContractError(
                "Experimental reference inputs are invalid",
                context={"case_id": case_name},
            )
        sources = experimental.get("source_sha256", {})
        scripts = experimental.get("independent_scripts", {})
        if not isinstance(sources, dict) or not isinstance(scripts, dict):
            raise ContractError(
                "Experimental reference source identity is invalid",
                context={"case_id": case_name},
            )
        source_digest = diagnostics._canonical_sha256(sources)
        required_scripts = {
            "ccmbs_experimental_helper.py",
            "ccmbs-recombination-case.py",
            "ccmbs-reionization-case.py",
            "ccmbs-experimental-reference-case.py",
        }
        if (
            not {
                "results.f90",
                "reionization.f90",
                "recfast.f90",
                "cmbmain.f90",
            }
            | required_scripts
            <= set(sources)
            or set(scripts) != required_scripts
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
                for value in sources.values()
            )
            or any(
                not isinstance(text, str)
                or hashlib.sha256(text.encode()).hexdigest() != sources[name]
                for name, text in scripts.items()
            )
            or experimental.get("source_identity_sha256") != source_digest
            or identity
            != camb_reference.experimental_reference_identity(source_digest)
        ):
            raise ContractError(
                "Experimental reference source identity is invalid",
                context={"case_id": case_name},
            )
    previous = reference.get("contract")
    if not isinstance(previous, dict):
        raise ContractError(
            "Independent reference contract is not an object",
            context={"case_id": case_name},
        )
    if previous != contract:
        previous_map = previous.get("param_map", {})
        current_map = contract.get("param_map", {})
        if not isinstance(previous_map, dict) or not isinstance(
            current_map, dict
        ):
            raise ContractError(
                "Independent reference parameter map is not an object",
                context={"case_id": case_name},
            )
        changed = {
            name: {
                "reference": previous_map.get(name),
                "current": current_map.get(name),
            }
            for name in sorted(set(previous_map) | set(current_map))
            if previous_map.get(name) != current_map.get(name)
        }
        raise ContractError(
            "Independent reference physical inputs changed; a matched "
            "reference is required",
            context={
                "case_id": case_name,
                "changed_parameters": changed,
                "reference_contract": previous,
                "current_contract": contract,
            },
        )


def _validate_experimental_refinement(reference, requirement):
    """Check retained independent inputs and their numerical convergence."""
    refinement = reference["reference_refinement"]
    selected = numpy.asarray(reference["ell_values"], dtype=int) - 2
    source_digest = reference["experimental_inputs"].get(
        "source_identity_sha256"
    )
    candidate_identity = (
        f"camb:experimental:{camb_reference.camb.__version__}:{source_digest}"
        if source_digest is not None
        else reference["reference_identity"]
    )
    for label in ("coarse", "fine"):
        candidate = refinement["candidate_payloads"][label]
        body = {
            key: value
            for key, value in candidate.items()
            if key != "fixture_sha256"
        }
        if (
            candidate["fixture_sha256"]
            != refinement[f"{label}_fixture_sha256"]
            or camb_reference.reference_fixture_sha256(body)
            != candidate["fixture_sha256"]
            or candidate["reference_identity"] != candidate_identity
            or candidate["contract"] != reference["contract"]
            or candidate["ell_values"] != list(range(2, 2501))
        ):
            raise ValueError(f"Invalid {label} reference candidate")
        expected = refinement if label == "coarse" else reference
        for name, surface in expected["spectra"].items():
            for representation, values in surface.items():
                full = numpy.asarray(
                    candidate["spectra"][name][representation]
                )
                if not numpy.array_equal(
                    full[selected], numpy.asarray(values)
                ):
                    raise ValueError(
                        f"Changed {label} {name} reference samples"
                    )
    for name, columns in (("recombination", 3), ("reionization", 2)):
        lengths = []
        for label in ("coarse", "fine"):
            table = numpy.asarray(refinement["input_tables"][label][name])
            if (
                table.ndim != 2
                or table.shape[0] < 2
                or table.shape[1] != columns
                or not numpy.all(numpy.isfinite(table))
                or numpy.any(numpy.diff(table[:, 0]) <= 0)
                or numpy.any(table[:, 1:] < 0)
            ):
                raise ValueError(f"Invalid {label} {name} reference table")
            serialized = io.StringIO()
            numpy.savetxt(serialized, table, fmt="%.17e")
            digest = hashlib.sha256(serialized.getvalue().encode()).hexdigest()
            if digest != refinement["table_sha256"][label][name]:
                raise ValueError(f"Changed {label} {name} reference table")
            if (
                digest
                != refinement["candidate_payloads"][label][
                    "experimental_inputs"
                ][f"{name}_table_sha256"]
            ):
                raise ValueError(f"Mismatched {label} {name} candidate table")
            if (
                label == "fine"
                and digest
                != reference["experimental_inputs"][f"{name}_table_sha256"]
            ):
                raise ValueError(f"Mismatched {name} reference table")
            lengths.append(len(table))
        if lengths[1] <= lengths[0]:
            raise ValueError(f"Unrefined {name} reference table")
    comparison = diagnostics.compare_cmb_completion_spectra(
        reference, reference, requirement
    )
    if not comparison["accepted"]:
        raise ValueError(
            "Experimental reference refinement failed: "
            + "; ".join(comparison["issues"])
        )


def _validate_support_generation(archive, frozen, previous_bytes):
    """Verify support candidates and preserve the former frozen contract."""
    generation = archive["support_generation"]
    descriptor = archive["superseded_support_archive"]
    for name in ("assembly_script", "preparation_script"):
        script = generation[name]
        if (
            hashlib.sha256(script["source"].encode()).hexdigest()
            != script["sha256"]
        ):
            raise ValueError(f"Support fixture {name} differs")
    old_digest = hashlib.sha256(previous_bytes).hexdigest()
    if (
        descriptor.get("path")
        != "tests/project/fixtures/ccmbs_superseded_support.json.gz"
        or descriptor.get("sha256") != old_digest
    ):
        raise ValueError("Superseded reference archive differs")
    previous_archive = json.loads(gzip.decompress(previous_bytes))
    previous_text = generation["previous_contract_text"]
    previous_contract = json.loads(previous_text)
    previous_digest = hashlib.sha256(previous_text.encode()).hexdigest()
    if {
        key: value
        for key, value in previous_contract.items()
        if key not in {"cases", "reference_updates"}
    } != {
        key: value
        for key, value in frozen.items()
        if key not in {"cases", "reference_updates"}
    }:
        raise ValueError("Frozen completion requirements changed")
    previous_cases = previous_contract["cases"]
    if previous_cases.keys() != frozen["cases"].keys():
        raise ValueError("Frozen completion case inventory changed")
    references = archive["references"]
    old_references = previous_archive["references"]
    if references.keys() != old_references.keys():
        raise ValueError("Comparable reference inventory changed")
    for case, old_case in previous_cases.items():
        current = copy.deepcopy(frozen["cases"][case])
        if case in references:
            if (
                old_case["reference_sha256"]
                != old_references[case]["fixture_sha256"]
                or current["reference_sha256"]
                != references[case]["fixture_sha256"]
            ):
                raise ValueError(f"{case}: reference history differs")
            current["reference_sha256"] = old_case["reference_sha256"]
        if current != old_case:
            raise ValueError(f"{case}: frozen physical requirements changed")
    old_updates = previous_contract["reference_updates"]
    updates = frozen["reference_updates"]
    if updates[: len(old_updates)] != old_updates:
        raise ValueError("Previous reference update history changed")
    added = updates[len(old_updates) :]
    if len(added) != len(references) or {
        row.get("case_id") for row in added
    } != set(references):
        raise ValueError("Support reference update history is incomplete")
    for row in added:
        case = row["case_id"]
        if (
            row.get("previous_sha256")
            != old_references[case]["fixture_sha256"]
            or row.get("reference_sha256")
            != references[case]["fixture_sha256"]
        ):
            raise ValueError(f"{case}: support update identity differs")

    manifests = generation["manifests"]
    runners = generation["runner_sha256"]
    if not manifests or len(runners) != len(manifests):
        raise ValueError("Support generation identities are incomplete")
    by_digest = {}
    for manifest, runner in zip(manifests, runners):
        if (
            not isinstance(runner, str)
            or len(runner) != 64
            or any(char not in "0123456789abcdef" for char in runner)
        ):
            raise ValueError("Support generation runner identity is invalid")
        digest = manifest["sha256"]
        body = {
            key: value for key, value in manifest.items() if key != "sha256"
        }
        if (
            diagnostics._canonical_sha256(body) != digest
            or digest in by_digest
            or manifest.get("scientific_acceptance") is not False
            or manifest.get("reference_archive_sha256") != old_digest
            or manifest.get("completion_contract_sha256") != previous_digest
        ):
            raise ValueError("Support generation manifest differs")
        checkout = manifest["checkout_provenance"]
        checkout_body = {
            key: value for key, value in checkout.items() if key != "sha256"
        }
        if diagnostics._canonical_sha256(checkout_body) != checkout["sha256"]:
            raise ValueError("Support checkout provenance differs")
        for name, script in manifest["scripts"].items():
            if (
                hashlib.sha256(script["source"].encode()).hexdigest()
                != script["sha256"]
            ):
                raise ValueError(f"Support generator {name} differs")
        by_digest[digest] = manifest

    for case, reference in references.items():
        support = reference["reference_support_refinement"]
        manifest = by_digest.get(support["generation_manifest_sha256"])
        if manifest is None:
            raise ValueError(f"{case}: support generation manifest is missing")
        refinement = reference.get("reference_refinement")
        if refinement is None:
            fine = {
                key: value
                for key, value in reference.items()
                if key
                not in {"reference_support_refinement", "fixture_sha256"}
            }
            fine["fixture_sha256"] = support["fine_fixture_sha256"]
            candidates = (
                ("stock", "native", 16, support["candidate"]),
                ("stock", "native", 32, fine),
            )
        else:
            candidates = (
                ("experimental", "fine", 16, support["candidate"]),
                (
                    "experimental",
                    "coarse",
                    32,
                    refinement["candidate_payloads"]["coarse"],
                ),
                (
                    "experimental",
                    "fine",
                    32,
                    refinement["candidate_payloads"]["fine"],
                ),
            )
        for kind, level, factor, candidate in candidates:
            matching = [
                row
                for row in manifest["candidates"]
                if (row["case"], row["kind"], row["level"], row["factor"])
                == (case, kind, level, factor)
            ]
            if len(matching) != 1:
                raise ValueError(f"{case}: support candidate is missing")
            row = matching[0]
            serialized = json.dumps(
                candidate, sort_keys=True, separators=(",", ":")
            ).encode()
            if (
                row["fixture_sha256"] != candidate["fixture_sha256"]
                or row["file_sha256"] != hashlib.sha256(serialized).hexdigest()
                or row["old_fixture_sha256"]
                != old_references[case]["fixture_sha256"]
            ):
                raise ValueError(f"{case}: support candidate identity differs")


def materialize_completion_contract(root: Path, *, model_records=None) -> dict:
    """Freeze exact points, independent references, and applicability.

    Independent reference generation is explicit, never ordinary discovery.
    Frozen scientific requirements and historical materialization hashes are
    preserved verbatim. Current declarations and artifact locations are
    separate bindings, rather than a new identity pasted onto old payloads.
    """

    repository = Path(__file__).resolve().parents[3]
    frozen_path = (
        repository / "tests/project/fixtures/ccmbs_completion_contract.json"
    )
    frozen = json.loads(frozen_path.read_text())
    reference_archive = json.loads(
        gzip.decompress(
            (
                repository
                / "tests/project/fixtures/ccmbs_comparable_camb.json.gz"
            ).read_bytes()
        )
    )
    previous_archive = (
        repository / "tests/project/fixtures/ccmbs_superseded_support.json.gz"
    ).read_bytes()
    _validate_support_generation(reference_archive, frozen, previous_archive)
    independent_references = reference_archive["references"]
    if frozen["metrics"] != diagnostics._jsonable(
        diagnostics.CMB_COMPLETION_METRICS
    ):
        raise ValueError("Frozen scientific metrics differ from the evaluator")
    records = (
        discover_cmb_model_records()
        if model_records is None
        else model_records
    )
    cases = {}
    for record in records:
        if record.model_filename not in diagnostics.CMB_COMPLETION_POINTS:
            continue
        if not record.ready:
            raise ValueError(f"Required declaration is unavailable: {record}")
        plugin = record.plugin
        for point in diagnostics.CMB_COMPLETION_POINTS[record.model_filename]:
            runtime = completion_point_contract(plugin, point)
            physical = completion_physical_inputs(runtime)
            case = {
                "model_filename": record.model_filename,
                "point": point,
                "physical_inputs": physical,
                "declaration_sha256": hashlib.sha256(
                    (
                        repository
                        / "copernican/models"
                        / record.model_filename
                    ).read_bytes()
                ).hexdigest(),
                "sectors": ["scalar"],
                "surfaces": list(
                    diagnostics.declared_cmb_spectrum_names(plugin)
                ),
                "ells": list(camb_reference.CAMB_PARITY_ELL_VALUES),
                "axis_non_applicability": {},
                "reference_kind": "theory_invariants",
                "required_invariants": [
                    "equation_residuals",
                    "conservation",
                    "initial_constraints",
                    "limiting_case",
                ],
                "graph_required": record.model_filename
                in ("model_lcdm.yml", "model_ref_planck2018.yml")
                and point == "initial",
            }
            if float(runtime["param_map"].get("sum_mnu", 0.0)) == 0.0:
                no_massive_species = (
                    "No massive species in this physical point."
                )
                case["axis_non_applicability"].update(
                    momentum_q=no_massive_species,
                )
            if (
                record.model_filename
                in diagnostics.CAMB_COMPARABLE_CMB_MODEL_FILENAMES
            ):
                reference_contract = completion_reference_contract(
                    runtime, canonical_defaults=True
                )
                requirement = frozen["cases"][
                    f"{record.model_filename}:{point}"
                ]
                reference_digest = requirement["reference_sha256"]
                relative = f"references/{reference_digest}.json"
                path = evidence_assets.contained_path(root, relative)
                reference = None
                if path.exists():
                    reference = json.loads(path.read_text())
                if reference is None:
                    # Reopen the exact independently frozen arrays. Rebuilding
                    # on another compiler/architecture cannot be required to
                    # reproduce floating-point bytes before a solve can run.
                    reference = copy.deepcopy(
                        independent_references[
                            f"{record.model_filename}:{point}"
                        ]
                    )
                _validate_completion_reference(
                    reference,
                    reference_digest,
                    reference_contract,
                    f"{record.model_filename}:{point}",
                    expected_identity=requirement["reference_identity"],
                )
                if "reference_support_refinement" in reference:
                    camb_reference.validate_completion_reference_support(
                        reference, requirement
                    )
                if reference["reference_identity"].startswith(
                    "camb:experimental:"
                ):
                    expected_physics = diagnostics._canonical_sha256(physical)
                    actual_physics = reference["experimental_inputs"].get(
                        "physical_inputs_sha256"
                    )
                    if actual_physics != expected_physics:
                        raise ContractError(
                            "Experimental reference physical declaration "
                            "changed",
                            context={
                                "case_id": f"{record.model_filename}:{point}"
                            },
                        )
                    _validate_experimental_refinement(reference, requirement)
                if reference["fixture_sha256"] != reference_digest:
                    raise ValueError(
                        "Frozen independent reference differs: "
                        f"{record.model_filename}:{point}; "
                        f"expected={reference_digest}; "
                        f"actual={reference['fixture_sha256']}; "
                        "frozen physical inputs="
                        f"{requirement['resolved_reference_inputs']}; "
                        "current physical inputs="
                        f"{reference['resolved_parameters']}"
                    )
                for field, actual in (
                    ("ells", reference["ell_values"]),
                    ("features", reference["features"]),
                    ("damping_windows", reference["damping_windows"]),
                    (
                        "resolved_reference_inputs",
                        reference["resolved_parameters"],
                    ),
                ):
                    if actual != requirement[field]:
                        raise ValueError(f"Frozen reference {field} differs")
                actual_temperature = float(
                    camb_reference._make_camb_params(reference_contract).TCMB
                )
                if actual_temperature != requirement["temperature_K"]:
                    raise ValueError("Frozen reference temperature differs")
                artifact = evidence_assets.write_json_artifact(
                    root, relative, reference
                )
                case.update(
                    reference_kind="camb",
                    temperature_K=float(
                        camb_reference._make_camb_params(
                            reference_contract
                        ).TCMB
                    ),
                    reference_artifact=artifact,
                    reference_sha256=reference["fixture_sha256"],
                    reference_identity=reference["reference_identity"],
                    resolved_reference_inputs=reference["resolved_parameters"],
                    resolved_reference_defaults=reference["resolved_defaults"],
                    surfaces=list(reference["spectra"]),
                    ells=reference["ell_values"],
                    features=reference["features"],
                    damping_windows=reference["damping_windows"],
                    required_physics_matching=[
                        "species_distributions",
                        "primordial",
                        "recombination",
                        "reionization",
                        "gauge_sources",
                        "units",
                        "lensing",
                        "sectors",
                    ],
                )
            theory_checks = {
                "model_qauc.yml": [
                    "qauc_attractor_envelope_A_zero",
                    "qauc_dark_energy_normalization",
                ],
                "model_qrsf.yml": [
                    "qrsf_baryon_locked_density",
                    "qrsf_baryon_locked_momentum",
                    "qrsf_inertial_euler",
                ],
                "model_tog.yml": [
                    "tog_temporal_factor_today_unity",
                    "tog_early_activation_limit",
                ],
                "model_torg.yml": [
                    "torg_baryon_locked_density",
                    "torg_baryon_locked_momentum",
                    "torg_diluted_photon_drag",
                ],
                "model_usmf2.yml": [
                    "shrink_field_equation",
                    "shrink_field_initial_constraints",
                    "scalar_B_parity_zero",
                ],
            }
            case["required_invariants"].extend(
                theory_checks.get(record.model_filename, ())
            )
            cases[f"{record.model_filename}:{point}"] = case
    auxiliary = {
        "novel:renamed_lcdm": (
            "_declared_scalar_hierarchy_contract",
            {},
            {"rename": {"theta_gamma0": "novel_temperature_monopole"}},
        ),
        "novel:recombination_opacity": (
            "_generic_background_custom_contract",
            {},
            {
                "hydrogen_temperature_K": "2.7255*(1+z)",
                "hydrogen_alpha_B": (
                    "1e-19*(hydrogen_temperature_K/3000)**(-0.5)"
                ),
                "beta_continuum": "5e-20*(hydrogen_temperature_K/3000)**0.5",
                "peebles_c": "0.9",
            },
        ),
        "novel:extra_fluid_interaction": ("_split_collision_contract", {}, {}),
        "sector:nonzero_vector": (
            "_declared_vector_hierarchy_contract",
            {},
            {},
        ),
        "sector:nonzero_tensor": (
            "_declared_tensor_hierarchy_contract",
            {},
            {},
        ),
        "sector:nonzero_lensing": (
            "_declared_scalar_hierarchy_contract",
            {"include_lensing": True},
            {},
        ),
    }
    for name, (builder, kwargs, mutation) in auxiliary.items():
        cases[name] = {
            "reference_kind": "theory_invariants",
            "ells": [20, 50, 80, 120],
            "physical_inputs": {
                "module": "tests.copernican.lib.likelihoods.cmb.test_cmb",
                "builder": builder,
                "kwargs": kwargs,
                "mutation": mutation,
            },
            "surfaces": ["TT", "TE", "EE", "BB"],
            "sectors": [
                (
                    name.rsplit("_", 1)[-1]
                    if "vector" in name or "tensor" in name
                    else "scalar"
                )
            ],
            "axis_non_applicability": {
                "momentum_q": "Fixture declares no massive species."
            },
            "required_invariants": [
                "equation_residuals",
                "conservation",
                "initial_constraints",
                "limiting_case",
            ],
            "nonzero_required": name.startswith("sector:"),
            "graph_required": False,
        }
    cases["sector:nonzero_lensing"]["surfaces"] = list(
        camb_reference.CAMB_PARITY_SPECTRA
    )
    if set(cases) != set(frozen["cases"]):
        raise ValueError(
            "Completion declaration inventory differs from the frozen cases"
        )
    for case_id, binding in cases.items():
        requirement = frozen["cases"][case_id]
        binding["request"] = {
            "ells": requirement["ells"],
            "spectra": requirement["surfaces"],
            "workload": "full_spectrum",
            "numerical_overrides": {},
        }
        # This identifies the requested planning policy; the actual selected
        # grids and controls belong to the completed execution artifact.
        binding["numerical_plan"] = {"policy": "ordinary_automatic"}
    contract = {
        "schema_version": 2,
        "cases": frozen["cases"],
        "bindings": cases,
        "frozen_fixture_sha256": hashlib.sha256(
            frozen_path.read_bytes()
        ).hexdigest(),
        "frozen_materialization_sha256": frozen["case_sha256"],
        "checkout_provenance": checkout_provenance(repository),
        "source_identity": diagnostics.cmb_completion_source_identity(),
        "source_revision": _read_source_revision(),
        "metrics": diagnostics.CMB_COMPLETION_METRICS,
        "metric_rationale": {
            "cross_floor": (
                "0.1% of the matching auto covariance scale; "
                "no TT-only floor."
            ),
            "auto_floor": (
                "64 binary64 epsilons of each surface; "
                "exact zero stays zero."
            ),
            "numerical_budget": (
                "Combined 0.5% budget leaves margin "
                "within the strictest 2% parity ceiling."
            ),
            "units": (
                "CAMB native muK C/D for temperature and polarization; "
                "dimensionless potential with native mixed units."
            ),
            "features": (
                "Unit ell spacing, +/-8 windows, location <=2 ell; "
                "no phase or amplitude fits."
            ),
        },
    }
    contract["contract_sha256"] = diagnostics._canonical_sha256(contract)
    evidence_assets.write_json_artifact(
        root, f"contracts/{contract['contract_sha256']}.json", contract
    )
    _retain(root / "completion-contract.json", contract)
    return contract


def run_completion_preflight(root: Path) -> dict:
    """Validate every reference before allowing expensive CCMBS execution.

    This is a prerequisite report, never scientific acceptance. Failed
    attempts remain durable and retain their original checkout provenance.
    """

    root = Path(root)
    repository = Path(__file__).resolve().parents[3]
    started = time.monotonic()
    report = {
        "purpose": "completion_reference_preflight",
        "accepted": False,
        "scientific_acceptance": False,
        "preflight_ready": False,
        "checkout_provenance": checkout_provenance(repository),
        "source_identity": diagnostics.cmb_completion_source_identity(),
    }
    try:
        contract = materialize_completion_contract(root)
        report["contract_artifact"] = {
            "path": f"contracts/{contract['contract_sha256']}.json",
            "sha256": evidence_assets._file_sha256(
                root / "completion-contract.json"
            ),
        }
        report["preflight_ready"] = True
        report["case_count"] = len(contract["cases"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        report["failure"] = diagnostics._diagnostic_failure(error)
    report["elapsed_seconds"] = time.monotonic() - started
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    artifact = evidence_assets.write_json_artifact(
        root, f"preflight/{attempt}.json", report
    )
    evidence_assets.write_json_artifact(
        root, "completion-preflight.json", {**report, "attempt": artifact}
    )
    return report


def _experimental_reference_inputs(reference):
    """Return explicitly labelled experimental inputs, if present."""
    if not isinstance(reference, dict) or not str(
        reference.get("reference_identity", "")
    ).startswith("camb:experimental:"):
        return None
    inputs = reference.get("experimental_inputs")
    if not isinstance(inputs, dict):
        raise ContractError("Experimental reference inputs are missing")
    return inputs


def _screen_completion_photon_density(runtime, reference=None):
    """Compare the declared photon density to the CAMB reference input."""

    physical = background._resolve_custom_cmb_physical_parameters(runtime)
    inputs = _experimental_reference_inputs(reference)
    if inputs is None:
        reference_background = camb_reference.camb.get_background(
            camb_reference._make_camb_params(
                completion_reference_contract(runtime)
            )
        )
        expected = float(reference_background.get_Omega("photon"))
    else:
        expected = float(inputs["photon_density"])
    actual = float(physical.Omega_gamma0)
    if (
        not numpy.isfinite(actual)
        or not numpy.isfinite(expected)
        or expected <= 0
    ):
        raise ValueError("Photon density screen requires finite densities")
    return {
        "declared": actual,
        "reference": expected,
        "relative_difference": abs(actual - expected) / expected,
        "screen_threshold": diagnostics.CMB_COMPLETION_METRICS[
            "numerical_relative_budget"
        ],
        "certifies_physical_matching": False,
    }


def _screen_completion_reionization(runtime, reference=None):
    """Screen independently computed late histories before an expensive solve.

    A passing screen is not physical certification: the sampled interval
    and background discretizations cannot establish agreement everywhere.
    """

    redshift = numpy.linspace(0.0, 25.0, 251)
    physical = background._resolve_custom_cmb_physical_parameters(runtime)
    histories = []
    for count in (1024, 2048):
        actual = background._build_custom_cmb_background_impl(
            runtime,
            physical,
            background._CustomCMBNumerics(eta_sample_count=count),
        )
        eta = actual.eta_of_a(1.0 / (1.0 + redshift))
        histories.append(numpy.asarray(actual.x_e_of_eta(eta)))
    inputs = _experimental_reference_inputs(reference)
    if inputs is None:
        reference_background = camb_reference.camb.get_background(
            camb_reference._make_camb_params(
                completion_reference_contract(runtime)
            )
        )
        expected = numpy.asarray(
            reference_background.get_background_redshift_evolution(
                redshift, vars=("x_e",)
            )["x_e"]
        )
    else:
        samples = inputs["background_samples"]
        sample_redshift = numpy.asarray(samples["redshift"], dtype=float)
        sample_xe = numpy.asarray(samples["x_e"], dtype=float)
        if (
            sample_redshift.ndim != 1
            or sample_redshift.size < 2
            or sample_xe.shape != sample_redshift.shape
            or not numpy.all(numpy.isfinite(sample_redshift))
            or not numpy.all(numpy.isfinite(sample_xe))
            or numpy.any(numpy.diff(sample_redshift) <= 0)
            or sample_redshift[0] > redshift[0]
            or sample_redshift[-1] < redshift[-1]
        ):
            raise ContractError("Experimental ionization samples are invalid")
        expected = numpy.interp(redshift, sample_redshift, sample_xe)
    if any(
        values.shape != redshift.shape or not numpy.all(numpy.isfinite(values))
        for values in (*histories, expected)
    ):
        raise ValueError("Non-finite or malformed reionization screen")
    scale = max(float(numpy.max(numpy.abs(expected))), numpy.finfo(float).tiny)
    discrepancy = numpy.abs(histories[-1] - expected) / scale
    uncertainty = float(numpy.max(numpy.abs(histories[-1] - histories[0])))
    uncertainty /= scale
    index = int(numpy.argmax(discrepancy))
    return {
        "maximum_relative_difference": float(discrepancy[index]),
        "redshift_at_maximum": float(redshift[index]),
        "background_resolution_difference": uncertainty,
        "screen_threshold": diagnostics.CMB_COMPLETION_METRICS[
            "numerical_relative_budget"
        ],
        "redshift": redshift.tolist(),
        "reference_x_e": expected.tolist(),
        "coarse_x_e": histories[0].tolist(),
        "fine_x_e": histories[1].tolist(),
        "certifies_physical_matching": False,
    }


def _screen_experimental_background(runtime, reference):
    """Screen retained independent histories before evolving the hierarchy."""
    from copernican.lib.likelihoods.cmb.runtime import evolution

    inputs = _experimental_reference_inputs(reference)
    if inputs is None:
        return None
    samples = inputs["background_samples"]
    redshift = numpy.asarray(samples["redshift"], dtype=float)
    if (
        redshift.ndim != 1
        or redshift.size < 2
        or not numpy.all(numpy.isfinite(redshift))
        or numpy.any(numpy.diff(redshift) <= 0)
        or redshift[0] != 0.0
        or redshift[-1] < 2500.0
    ):
        raise ContractError("Experimental background redshifts are invalid")
    expected = {}
    for name in ("H", "x_e", "T_b", "neutrino_density"):
        values = numpy.asarray(samples[name], dtype=float)
        if (
            values.shape != redshift.shape
            or not numpy.all(numpy.isfinite(values))
            or numpy.any(values <= 0)
        ):
            raise ContractError(f"Experimental {name} samples are invalid")
        expected[name] = values
    physical = background._resolve_custom_cmb_physical_parameters(runtime)
    scales = 1.0 / (1.0 + redshift)
    resolved = background._resolve_declared_background_context(
        runtime, a_values=scales, z_values=redshift
    )
    native = background._build_custom_cmb_background_impl(
        runtime, physical, background._CustomCMBNumerics(eta_sample_count=4096)
    )
    eta = native.eta_of_a(scales)
    momentum = evolution._declared_momentum_grid_context(
        runtime["perturbation_data"],
        model_parameters=background._momentum_model_parameters(runtime),
        physical_params=physical,
        scale_factor=scales,
    )
    neutrino = (
        numpy.asarray(momentum.get("massive_neutrino_density_fraction", 0.0))
        + float(resolved.get("Omega_nu_massless0", 0.0)) / scales**4
    )
    recombination = redshift >= 25.0
    differences = {
        "H": float(numpy.max(numpy.abs(resolved["H"] / expected["H"] - 1))),
        "x_e_recombination": float(
            numpy.max(
                numpy.abs(
                    native.x_e_of_eta(eta)[recombination]
                    / expected["x_e"][recombination]
                    - 1
                )
            )
        ),
        "T_b": float(
            numpy.max(
                numpy.abs(
                    native.matter_temperature_of_eta(eta) / expected["T_b"] - 1
                )
            )
        ),
        "neutrino_density": float(
            numpy.max(numpy.abs(neutrino / expected["neutrino_density"] - 1))
        ),
    }
    limits = {
        "H": 0.0002,
        "x_e_recombination": 0.001,
        "T_b": 0.005,
        "neutrino_density": 0.001,
    }
    if any(
        not numpy.isfinite(value) or value > limits[name]
        for name, value in differences.items()
    ):
        raise ContractError(
            "Experimental reference background differs from the declaration",
            context={"differences": differences, "limits": limits},
        )
    return {
        "maximum_relative_differences": differences,
        "limits": limits,
        "sample_count": int(redshift.size),
        "certifies_physical_matching": False,
    }


def _match_projection_quadratures(root, projection, candidates):
    """Identify captured operators that produced this exact projection.

    Refined, coarse and earlier calculations can have identical dimensions.
    Match the grid, spectrum and each weighted transfer product rather than
    guessing from event order or matching an aggregate integral alone.
    """

    waves = numpy.asarray(projection["k"])
    expected_log_k = numpy.asarray(numpy.log(waves), dtype=numpy.longdouble)
    transfers = projection["transfers"]
    matches = {}
    for name, spectrum in projection["spectra"].items():
        for candidate in reversed(candidates):
            if (
                candidate["observable"] != name
                or candidate["primary"] not in transfers
                or candidate["secondary"] not in transfers
                or not numpy.array_equal(candidate["log_k"], expected_log_k)
                or not numpy.array_equal(candidate["C_ell"], spectrum)
            ):
                continue
            payload = evidence_assets.read_array_products(
                root,
                candidate["artifact"],
                array_paths=(("weighted_transfer_products",),),
            )
            weighted = payload["weighted_transfer_products"]
            primordial = numpy.asarray(
                candidate["primordial"], dtype=numpy.longdouble
            )
            first = numpy.asarray(transfers[candidate["primary"]])
            second = numpy.asarray(transfers[candidate["secondary"]])
            if first.shape != weighted.shape or second.shape != weighted.shape:
                continue
            if all(
                numpy.array_equal(
                    weighted[index],
                    primordial
                    * (
                        numpy.asarray(first[index], dtype=numpy.longdouble)
                        * numpy.asarray(second[index], dtype=numpy.longdouble)
                    ),
                )
                for index in range(weighted.shape[0])
            ):
                matches[str(name)] = {
                    "artifact": candidate["artifact"],
                    "primary_component": candidate["primary"],
                    "secondary_component": candidate["secondary"],
                }
                break
    return matches


def _native_product_tree(value):
    """Describe the exact typed content of a native refinement product."""

    if isinstance(value, numpy.ndarray):
        array = numpy.asarray(value)
        if array.dtype.kind not in "biufc":
            raise ValueError("retained numerical arrays must be finite")
        return {
            "kind": "array",
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "sha256": _native_array_sha256(array),
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("numerical product mapping keys must be strings")
        return {
            "kind": "mapping",
            "items": {
                key: _native_product_tree(item) for key, item in value.items()
            },
        }
    if isinstance(value, (tuple, list)):
        return {
            "kind": "sequence",
            "items": [_native_product_tree(item) for item in value],
        }
    return {"kind": "scalar", "value": _jsonable(value)}


def _native_array_sha256(array):
    """Validate and hash array bytes in bounded C-order chunks."""

    digest = hashlib.sha256()
    chunks = numpy.nditer(
        array,
        flags=("external_loop", "buffered", "zerosize_ok"),
        op_flags=("readonly",),
        order="C",
        buffersize=1_048_576,
    )
    for chunk in chunks:
        if not numpy.all(numpy.isfinite(chunk)):
            raise ValueError("retained numerical arrays must be finite")
        digest.update(memoryview(numpy.ascontiguousarray(chunk)).cast("B"))
    return digest.hexdigest()


def _native_manifest_tree(manifest):
    """Recover the content identity from an already verified manifest."""

    def visit(node):
        kind = node["kind"]
        if kind == "array":
            return {"kind": kind, **manifest["arrays"][node["key"]]}
        if kind == "mapping":
            return {
                "kind": kind,
                "items": {
                    key: visit(item) for key, item in node["items"].items()
                },
            }
        if kind == "sequence":
            return {"kind": kind, "items": list(map(visit, node["items"]))}
        if kind == "scalar":
            return {"kind": kind, "value": node["value"]}
        raise ValueError("numerical product node has an invalid kind")

    return visit(manifest["products"])


def _native_product_key(identity, tree):
    """Bind reusable content to the physical and numerical dependencies."""

    payload = {
        "schema_version": 1,
        "kind": "native_refinement",
        "physical": identity["physical"],
        "numerical": identity["numerical"],
        "product": tree,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _retain_native_product(root, relative_stem, identity, products):
    """Keep a per-attempt manifest while reusing verified native content."""

    key = _native_product_key(identity, _native_product_tree(products))
    shared_stem = f"shared-native-products/{key}"
    shared_path = evidence_assets.contained_path(root, shared_stem + ".json")
    if shared_path.exists():
        shared = {
            "path": shared_stem + ".json",
            "sha256": evidence_assets._file_sha256(shared_path),
        }
    else:
        shared = evidence_assets.write_array_products(
            root, shared_stem, products
        )
    evidence_assets.read_array_products(root, shared)
    manifest = evidence_assets.read_json_artifact(root, shared)
    if _native_product_key(identity, _native_manifest_tree(manifest)) != key:
        raise ValueError("shared native product content identity differs")
    return evidence_assets.write_json_artifact(
        root, relative_stem + ".json", manifest
    )


def _validate_compact_native_refinement(products):
    """Reject incomplete source evidence without claiming state acceptance."""

    if not isinstance(products, Mapping) or products.get("retention") != (
        "source_histories_only"
    ):
        raise ValueError("Compact native-refinement evidence is missing")
    if products.get("native_state_histories_retained") is not False:
        raise ValueError("Compact native-state availability is invalid")
    names = products.get("state_names")
    if (
        not isinstance(names, (list, tuple))
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Compact native state inventory is invalid")
    comparison = products.get("comparison")
    if (
        not isinstance(comparison, Mapping)
        or comparison.get("relative_scale") != "history_amplitude"
    ):
        raise ValueError("Native source-comparison controls are missing")
    relative = float(comparison["relative_tolerance"])
    absolute = float(comparison["absolute_tolerance"])
    if (
        not numpy.isfinite(relative)
        or relative <= 0
        or not numpy.isfinite(absolute)
        or absolute < 0
        or not isinstance(comparison.get("feature_eta"), Mapping)
    ):
        raise ValueError("Native source-comparison controls are invalid")
    wave = float(products["k"])
    if not numpy.isfinite(wave) or wave <= 0:
        raise ValueError("Native-refinement wave number is invalid")
    source_names = None
    grids = []
    for label in ("coarse", "intermediate", "base"):
        tier = products.get(label)
        if not isinstance(tier, Mapping) or set(tier) != {
            "evolution_eta",
            "source_eta",
            "source_arrays",
        }:
            raise ValueError("Compact native-refinement tier is invalid")
        evolution_eta = numpy.asarray(tier["evolution_eta"], dtype=float)
        source_eta = numpy.asarray(tier["source_eta"], dtype=float)
        for grid in (evolution_eta, source_eta):
            if (
                grid.ndim != 1
                or grid.size < 2
                or not numpy.all(numpy.isfinite(grid))
                or numpy.any(numpy.diff(grid) <= 0)
            ):
                raise ValueError("Compact native-refinement grid is invalid")
        sources = tier["source_arrays"]
        if (
            not isinstance(sources, Mapping)
            or not sources
            or any(
                not isinstance(name, str)
                or numpy.asarray(values).shape != source_eta.shape
                for name, values in sources.items()
            )
        ):
            raise ValueError("Compact source histories differ from their grid")
        if source_names is not None and set(sources) != source_names:
            raise ValueError("Compact source histories have different names")
        source_names = set(sources)
        grids.append(evolution_eta)
    if any(
        numpy.array_equal(left, right) for left, right in zip(grids, grids[1:])
    ):
        raise ValueError("Compact native-refinement grids are not distinct")


def _compact_native_refinement(products):
    """Retain real source comparisons and grids without full state traces."""

    if not isinstance(products, Mapping):
        raise ValueError("Native-refinement product must be a mapping")
    state_names = None
    result = {
        "k": products["k"],
        "retention": "source_histories_only",
        "native_state_histories_retained": False,
        "comparison": dict(products["comparison"]),
    }
    for label in ("coarse", "intermediate", "base"):
        tier = products[label]
        histories = tier["evolution_histories"]
        if not isinstance(histories, Mapping) or not histories:
            raise ValueError("Native state histories are missing")
        names = tuple(sorted(histories))
        if state_names is not None and names != state_names:
            raise ValueError("Native state histories have different names")
        state_names = names
        eta = numpy.asarray(tier["evolution_eta"])
        if any(
            numpy.asarray(values).shape != eta.shape
            for values in histories.values()
        ):
            raise ValueError("Native state histories differ from their grid")
        result[label] = {
            "evolution_eta": tier["evolution_eta"],
            "source_eta": tier["source_eta"],
            "source_arrays": tier["source_arrays"],
        }
    result["state_names"] = state_names
    _validate_compact_native_refinement(result)
    return result


def read_compact_native_refinement(root, entry):
    """Recompute retained source comparisons after producer exit."""

    from copernican.lib.likelihoods.cmb.runtime.adaptive import (
        estimate_history_convergence,
    )

    products = evidence_assets.read_array_products(
        root, entry, materialize=True
    )
    _validate_compact_native_refinement(products)
    controls = products["comparison"]
    comparisons = {}
    for lower, higher in (
        ("coarse", "intermediate"),
        ("intermediate", "base"),
    ):
        first, second = products[lower], products[higher]
        comparisons[f"{lower}_to_{higher}"] = asdict(
            estimate_history_convergence(
                first["source_eta"],
                first["source_arrays"],
                second["source_eta"],
                second["source_arrays"],
                relative_tolerance=controls["relative_tolerance"],
                absolute_tolerance=controls["absolute_tolerance"],
                feature_eta=controls["feature_eta"],
                relative_scale=controls["relative_scale"],
            )
        )
    return {
        "k": products["k"],
        "source_comparisons": comparisons,
        "native_state_readback_available": False,
        "scientific_acceptance": False,
    }


def _observation_array_bytes(value):
    """Count serialized array bytes before creating a retained artifact."""

    if isinstance(value, numpy.ndarray):
        return int(value.nbytes)
    if isinstance(value, Mapping):
        return sum(_observation_array_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_observation_array_bytes(item) for item in value)
    return 0


def _prune_attempt_products(root, prefix, reason):
    """Record unavailable products before removing one attempt's files."""

    ancestor = Path(root).resolve()
    for component in (*Path(prefix).parts, "products"):
        ancestor /= component
        if ancestor.is_symlink():
            raise ValueError("Attempt products contain a symbolic link")
    directory = evidence_assets.contained_path(root, f"{prefix}/products")
    if not directory.exists():
        return
    paths = []
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Attempt products contain a symbolic link")
        if path.is_file():
            paths.append(path.relative_to(Path(root).resolve()).as_posix())
    sidecar = evidence_assets.contained_path(
        root, f"{prefix}/pruned-products.json"
    )
    if sidecar.exists():
        prior = json.loads(sidecar.read_text(encoding="utf-8"))
        paths = sorted(set(paths) | set(prior.get("unavailable_products", [])))
    record = {
        "schema_version": 1,
        "status": "pending",
        "reason": reason,
        "unavailable_products": sorted(paths),
    }
    evidence_assets.write_json_artifact(
        root, f"{prefix}/pruned-products.json", record
    )
    shutil.rmtree(directory)
    record["status"] = "pruned"
    evidence_assets.write_json_artifact(
        root, f"{prefix}/pruned-products.json", record
    )


def _cleanup_abandoned_attempts(root):
    """Finish cleanup after a producer exited without its failure report."""

    from copernican.lib.likelihoods.cmb.durable_history import (
        _exclusive_file_lease,
    )

    root = Path(root).resolve()
    for producer_path in (root / "cases").glob("*/*/producer.json"):
        try:
            producer = json.loads(producer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if producer.get("retention", {}).get("cleanup_on_failure") is not True:
            continue
        prefix = producer_path.parent.relative_to(root).as_posix()
        lock = evidence_assets.contained_path(root, f"{prefix}/.attempt.lock")
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(_exclusive_file_lease(lock))
            except BlockingIOError:
                # A live attempt owns its lease; never delete its products.
                continue
            else:
                report_path = producer_path.parent / "report.json"
                if report_path.exists():
                    try:
                        report = json.loads(
                            report_path.read_text(encoding="utf-8")
                        )
                    except (OSError, ValueError):
                        report = {}
                    if report.get("parity_accepted") is True:
                        continue
                _prune_attempt_products(root, prefix, "abandoned attempt")


def run_completion_point(
    root: Path,
    case_id: str,
    *,
    contract=None,
    model_records=None,
    retain_native_histories=False,
    retain_work_cache=False,
    retain_failed_diagnostics=False,
    max_observation_bytes=1024**3,
) -> dict:
    """Execute one exact frozen point with explicit native-history retention.

    This reports quantitative full-window parity separately from complete
    engine certification. Missing axis/consumer evidence never becomes a
    passing completion decision, even when the angular comparison passes.
    """

    from copernican.lib.likelihoods.cmb import cmb
    from copernican.lib.likelihoods.cmb.durable_history import (
        _exclusive_file_lease,
        retain_durable_histories,
        without_durable_histories,
    )
    from copernican.lib.likelihoods.cmb.runtime import evidence

    if not isinstance(retain_native_histories, bool):
        raise TypeError("Native-history retention must be boolean")
    if not isinstance(retain_work_cache, bool):
        raise TypeError("Work-cache retention must be boolean")
    if not isinstance(retain_failed_diagnostics, bool):
        raise TypeError("Failed-diagnostic retention must be boolean")
    if (
        not isinstance(max_observation_bytes, int)
        or isinstance(max_observation_bytes, bool)
        or max_observation_bytes <= 0
    ):
        raise ValueError("Observation limit must be a positive byte count")
    root = Path(root)
    _cleanup_abandoned_attempts(root)
    records = (
        discover_cmb_model_records()
        if model_records is None
        else model_records
    )
    contract = (
        materialize_completion_contract(root, model_records=records)
        if contract is None
        else contract
    )
    requirement = contract["cases"][case_id]
    if requirement.get("reference_kind") != "camb":
        raise ValueError(
            "This execution requires a frozen comparable physical point"
        )
    binding = contract["bindings"][case_id]
    reference = evidence_assets.read_json_artifact(
        root, binding["reference_artifact"]
    )
    record = next(
        row
        for row in records
        if row.model_filename == binding["model_filename"]
    )
    runtime = completion_point_contract(record.plugin, binding["point"])
    if completion_physical_inputs(runtime) != binding["physical_inputs"]:
        raise ValueError(
            "Current physical declaration differs from its preflight binding"
        )
    request = binding["request"]
    if (
        request["numerical_overrides"]
        or request["ells"] != requirement["ells"]
        or request["spectra"] != requirement["surfaces"]
    ):
        raise ValueError(
            "Completion execution must retain the exact frozen request"
        )
    repository = Path(__file__).resolve().parents[3]
    dependency = diagnostics.cmb_completion_dependency_identity(
        {
            "runtime": binding["physical_inputs"],
            "declaration_sha256": binding["declaration_sha256"],
        },
        request,
        binding["numerical_plan"],
        {
            "reference_identity": requirement["reference_identity"],
            "reference_sha256": requirement["reference_sha256"],
        },
        requirement,
        repository_root=repository,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = f"cases/{diagnostics._canonical_sha256(case_id)}/{stamp}"
    with _exclusive_file_lease(
        evidence_assets.contained_path(root, f"{prefix}/.attempt.lock")
    ):
        report = {
            "purpose": "ordinary_completion_point",
            "case_id": case_id,
            "accepted": False,
            "completion_accepted": False,
            "numerical_accepted": False,
            "production_solve_completed": False,
            "parity_accepted": False,
            "source_identity": diagnostics.cmb_completion_source_identity(),
            "checkout_provenance": checkout_provenance(repository),
            "dependency_identity": dependency,
            "request": request,
            "requirement_sha256": diagnostics._canonical_sha256(requirement),
            "reference_artifact": binding["reference_artifact"],
            "physical_inputs": binding["physical_inputs"],
            "observations": [],
            "retention": {
                "native_refinement": (
                    "full"
                    if retain_native_histories
                    else "source_histories_only"
                ),
                "work_cache": (
                    "persistent" if retain_work_cache else "disabled"
                ),
                "failed_diagnostics": retain_failed_diagnostics,
                "cleanup_on_failure": not retain_failed_diagnostics,
                "observation_limit_bytes": max_observation_bytes,
            },
            "completion_contract_sha256": contract["contract_sha256"],
        }
        evidence_assets.write_json_artifact(
            root, f"{prefix}/producer.json", report
        )
        current_sources = None
        current_quadratures = []
        projection_records = []
        accepted_projection = None
        retained_bytes = 0

        def retain(kind, products):
            """Persist borrowed arrays before their owner exits."""

            nonlocal current_sources, current_quadratures, accepted_projection
            nonlocal retained_bytes
            stem = (
                f"{prefix}/products/{len(report['observations']):05d}-{kind}"
            )
            if kind == "native_refinement" and not retain_native_histories:
                products = _compact_native_refinement(products)
            logical_bytes = _observation_array_bytes(products)
            if retained_bytes + logical_bytes > max_observation_bytes:
                report["observations"].append(
                    {
                        "kind": kind,
                        "retention": "omitted_storage_limit",
                        "logical_array_bytes": logical_bytes,
                    }
                )
                if kind == "sources":
                    current_sources = None
                    current_quadratures = []
                evidence_assets.write_json_artifact(
                    root,
                    f"{prefix}/observations.json",
                    {"products": report["observations"]},
                )
                return
            entry = evidence_assets.write_array_products(root, stem, products)
            retained_bytes += logical_bytes
            report["observations"].append({"kind": kind, "artifact": entry})
            if kind == "sources":
                current_sources = entry
                current_quadratures = []
            elif kind == "spectrum_quadrature" and "observable" in products:
                current_quadratures.append(
                    {
                        "artifact": entry,
                        "observable": products["observable"],
                        "primary": products["primary_component"],
                        "secondary": products["secondary_component"],
                        "log_k": numpy.array(products["log_k"], copy=True),
                        "C_ell": numpy.array(products["C_ell"], copy=True),
                        "primordial": numpy.array(
                            products["primordial"], copy=True
                        ),
                    }
                )
            elif kind == "projection" and current_sources is not None:
                quadratures = _match_projection_quadratures(
                    root, products, current_quadratures
                )
                projection_records.append(
                    {
                        "source": current_sources,
                        "projection": entry,
                        "quadratures": quadratures,
                        "ell": numpy.array(products["ell"], copy=True),
                        "k": numpy.array(products["k"], copy=True),
                        "spectra": {
                            str(name): numpy.array(values, copy=True)
                            for name, values in products["spectra"].items()
                        },
                    }
                )
            elif kind == "accepted_numerical_spectrum":
                accepted_projection = next(
                    (
                        record
                        for record in reversed(projection_records)
                        if numpy.array_equal(record["ell"], products["ell"])
                        and numpy.array_equal(record["k"], products["k"])
                        and all(
                            name in record["spectra"]
                            and numpy.array_equal(
                                record["spectra"][name], values
                            )
                            for name, values in products["spectra"].items()
                        )
                        and set(record["quadratures"])
                        == set(record["spectra"])
                    ),
                    None,
                )
            evidence_assets.write_json_artifact(
                root,
                f"{prefix}/observations.json",
                {"products": report["observations"]},
            )

        def execute_with_retention():
            """Resume exact histories and measure this producer's reuse."""

            identity = {
                name: dependency[name] for name in ("physical", "numerical")
            }
            scope = (
                retain_durable_histories(
                    root, identity, prefix, checkpoint_only=True
                )
                if retain_work_cache
                else without_durable_histories()
            )
            with scope as durable:
                try:
                    with evidence.capture_completed_cmb_products(retain):
                        return cmb.compute_cmb_spectrum_from_contract(
                            runtime,
                            request["ells"],
                            spectra=request["spectra"],
                            workload="full_spectrum",
                            solver="ccmbs",
                        )
                finally:
                    if durable is not None:
                        previous = report.get("durable_histories", {})
                        report["durable_histories"] = {
                            "hits": previous.get("hits", 0) + durable.hits,
                            "writes": previous.get("writes", 0)
                            + durable.writes,
                            "product_hits": previous.get("product_hits", 0)
                            + durable.product_hits,
                            "product_writes": previous.get("product_writes", 0)
                            + durable.product_writes,
                            "restart_pending": durable.restart_pending
                            is not None,
                            "restart_restored": previous.get(
                                "restart_restored", False
                            )
                            or durable.restart_restored,
                            "deferred_checkpoint_writes": previous.get(
                                "deferred_checkpoint_writes", 0
                            )
                            + durable.deferred_checkpoint_writes,
                        }

        started = time.perf_counter()
        try:
            photon_screen = _screen_completion_photon_density(
                runtime, reference
            )
            report["photon_density_screen"] = photon_screen
            if (
                photon_screen["relative_difference"]
                > photon_screen["screen_threshold"]
            ):
                raise ValueError(
                    "Declared and reference photon densities differ beyond "
                    "the physical-matching budget"
                )
            screening = _screen_completion_reionization(runtime, reference)
            report["reionization_screen"] = screening
            if screening["maximum_relative_difference"] > (
                screening["screen_threshold"]
                + screening["background_resolution_difference"]
            ):
                raise ValueError(
                    "Declared and reference reionization histories differ "
                    "beyond the physical-matching budget"
                )
            if _experimental_reference_inputs(reference) is not None:
                report["experimental_background_screen"] = (
                    _screen_experimental_background(runtime, reference)
                )
            # Do not attribute unrelated process-local cache entries to this
            # attempt; validated durable products have their own provenance.
            cache.clear_cmb_caches()
            execute_with_retention()
            result = cmb._LAST_CMB_RESULT.get()
            result.raise_for_failure()
            if result.solver_id != "ccmbs":
                raise ValueError(
                    "An independent reference cannot substitute for CCMBS"
                )
            actual = diagnostics._ordinary_parity_payload(
                result,
                ell_values=request["ells"],
                spectra=request["spectra"],
            )
            actual["raw_units"] = "dimensionless"
            report["actual"] = diagnostics._jsonable(actual)
            report["output_artifact"] = evidence_assets.write_array_products(
                root,
                f"{prefix}/output",
                {
                    "ell": numpy.asarray(request["ells"]),
                    "raw_spectra": {
                        name: numpy.asarray(values["C_ell"])
                        for name, values in actual["spectra"].items()
                    },
                    "public_spectra": dict(result.spectra),
                },
            )
            # A returned production spectrum has not yet established the
            # independent completion axes, including physical-domain support.
            report["production_solve_completed"] = True
            report["comparison"] = diagnostics.compare_cmb_completion_spectra(
                actual,
                reference,
                requirement,
            )
            report["parity_accepted"] = report["comparison"]["accepted"]
            previous_count = sum(
                row["kind"] != "accepted_numerical_spectrum"
                for row in report["observations"]
            )
            repeated = execute_with_retention()
            report["repeat"] = {
                "identical": all(
                    numpy.array_equal(result.spectra[name], repeated[name])
                    for name in request["spectra"]
                ),
                "new_numerical_products": sum(
                    row["kind"] != "accepted_numerical_spectrum"
                    for row in report["observations"]
                )
                - previous_count,
            }
            if (
                not report["repeat"]["identical"]
                or report["repeat"]["new_numerical_products"]
            ):
                report["parity_accepted"] = False
        except (
            Exception,
            KeyboardInterrupt,
        ) as error:  # DEVCOV_ALLOW_BROAD_ONCE
            # Preserve typed failure and incomplete cancellation in the report.
            report["failure"] = diagnostics._diagnostic_failure(error)
            report["cancelled"] = isinstance(error, KeyboardInterrupt)
        prune_failed = not report["parity_accepted"] and not (
            retain_failed_diagnostics
        )
        if prune_failed:
            _prune_attempt_products(root, prefix, "unsuccessful attempt")
            report["observations"] = [
                (
                    {
                        "kind": row["kind"],
                        "retention": "pruned_unsuccessful_attempt",
                        "former_artifact": row["artifact"],
                    }
                    if "artifact" in row
                    else row
                )
                for row in report["observations"]
            ]
            if report["observations"]:
                evidence_assets.write_json_artifact(
                    root,
                    f"{prefix}/observations.json",
                    {"products": report["observations"]},
                )
        if accepted_projection is not None and not prune_failed:
            report["raw_products"] = evidence_assets.write_json_artifact(
                root,
                f"{prefix}/raw-products.json",
                {
                    "schema_version": 3,
                    "source": accepted_projection["source"],
                    "projection": accepted_projection["projection"],
                    "quadratures": accepted_projection["quadratures"],
                },
            )
        report["incomplete_requirements"] = []
        if not report["parity_accepted"]:
            report["incomplete_requirements"].append(
                "accepted ordinary full-window physical comparison"
            )
        if "raw_products" not in report:
            report["incomplete_requirements"].append(
                "accepted projection and quadrature readback"
            )
        if not retain_native_histories or any(
            row["kind"] == "native_refinement" and "artifact" not in row
            for row in report["observations"]
        ):
            report["incomplete_requirements"].append(
                "independent native-state history readback"
            )
        report["incomplete_requirements"].extend(
            (
                "independent physical-domain and numerical-axis verification",
                "durable graph and real-consumer verification",
            )
        )
        report["elapsed_seconds"] = time.perf_counter() - started
        report["retention"]["observed_array_bytes"] = retained_bytes
        report["performance"] = diagnostics._jsonable(
            cache.latest_cmb_performance_record()
        )
        path = root / prefix / "report.json"
        diagnostics.write_cmb_parity_matrix_report(report, path)
        retained = read_cmb_parity_matrix_report(path)
        entry = {
            "path": f"{prefix}/report.json",
            "sha256": evidence_assets._file_sha256(path),
        }
        evidence_assets.write_json_artifact(
            root,
            f"cases/{diagnostics._canonical_sha256(case_id)}/latest.json",
            entry,
        )
        return retained


def run_completion_baseline(root: Path) -> dict:
    """Retain a smallest ordinary LCDM request, including typed rejection."""

    from copernican.lib.likelihoods.cmb import cmb as cmb_api

    contract = materialize_completion_contract(root)
    case = contract["cases"]["model_lcdm.yml:initial"]
    binding = contract["bindings"]["model_lcdm.yml:initial"]
    reference = diagnostics._completion_artifact(
        root, binding["reference_artifact"]
    )
    ells = [2, 20, 100]
    indices = [reference["ell_values"].index(ell) for ell in ells]
    selected = {
        "ell_values": ells,
        "spectra": {
            name: {
                unit: [values[unit][index] for index in indices]
                for unit in ("C_ell", "D_ell")
            }
            for name, values in reference["spectra"].items()
            if name in ("TT", "TE", "EE")
        },
    }
    record = next(
        row
        for row in discover_cmb_model_records()
        if row.model_filename == _MODEL_FILENAME
    )
    runtime = completion_point_contract(record.plugin, "initial")
    started = time.monotonic()
    report = {
        "purpose": "diagnostic_baseline",
        "accepted": False,
        "engine_accepted": False,
        "completion_contract_sha256": contract["contract_sha256"],
        "source_identity": contract["source_identity"],
        "source_revision": contract["source_revision"],
        "reference": selected,
        "physical_inputs": binding["physical_inputs"],
        "physical_matching": (
            "Parameter defaults frozen; history "
            "equivalence must pass Slice Three."
        ),
        "request": {
            "ells": ells,
            "spectra": ["TT", "TE", "EE"],
            "workload": "full_spectrum",
            "numerical_overrides": {},
        },
        "contract_artifact": {
            "path": f"contracts/{contract['contract_sha256']}.json",
            "sha256": hashlib.sha256(
                (root / "completion-contract.json").read_bytes()
            ).hexdigest(),
        },
    }
    try:
        cmb_api.compute_cmb_spectrum_from_contract(
            runtime, ells, spectra=("TT", "TE", "EE"), workload="full_spectrum"
        )
        result = cmb_api._LAST_CMB_RESULT.get()
        if result is None or not result.success:
            raise RuntimeError(
                "Ordinary request did not retain a successful result"
            )
        report["actual"] = diagnostics._ordinary_parity_payload(
            result, ell_values=ells, spectra=("TT", "TE", "EE")
        )
        report["actual"]["raw_units"] = "dimensionless"
        report["comparison"] = diagnostics.compare_cmb_completion_spectra(
            report["actual"],
            selected,
            {
                "ells": ells,
                "surfaces": ["TT", "TE", "EE"],
                "temperature_K": case["temperature_K"],
            },
        )
        report["quantitative_decision"] = {
            "status": (
                "baseline_only"
                if report["comparison"]["accepted"]
                else "baseline_rejected"
            )
        }
    except Exception as error:
        report["failure"] = diagnostics._diagnostic_failure(error)
        report["quantitative_decision"] = {"status": "execution_failed"}
    report["elapsed_seconds"] = time.monotonic() - started
    diagnostics.write_cmb_parity_matrix_report(report, root / "baseline.json")
    return read_completion_baseline(root / "baseline.json")


def read_completion_baseline(path: Path) -> dict:
    """Reopen baseline and every frozen reference after producer exit."""

    report = read_cmb_parity_matrix_report(path)
    contract = diagnostics._completion_artifact(
        path.parent, report["contract_artifact"]
    )
    if (
        contract["source_identity"]
        != diagnostics.cmb_completion_source_identity()
    ):
        raise ValueError("Baseline source identity is stale")
    for case in contract["bindings"].values():
        if case.get("reference_kind") == "camb":
            diagnostics._completion_artifact(
                path.parent, case["reference_artifact"]
            )
    return report


def _summary(report: dict[str, Any], path: str | Path) -> str:
    """Return a compact machine-readable handoff result."""

    decision = report.get("quantitative_decision", {})
    return json.dumps(
        {
            "accepted": bool(report.get("accepted")),
            "decision": decision.get("status", "unknown"),
            "path": str(path),
            "report_sha256": report.get("report_sha256"),
        },
        sort_keys=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Run or independently verify the explicit scientific handoff."""

    parser = argparse.ArgumentParser(
        description="Run or verify the fixed-LCDM CCMBS/CAMB handoff."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--development-checks",
        choices=tuple(DEVELOPMENT_WORKLOADS),
        help="run measured focused or bounded development tests",
    )
    group.add_argument(
        "--freeze-development-reference",
        action="store_true",
        help="explicitly regenerate compact CAMB background/history data",
    )
    group.add_argument(
        "--output",
        type=Path,
        help="write a new fixed-LCDM acceptance report",
    )
    group.add_argument(
        "--verify",
        type=Path,
        help="reload and verify an existing acceptance report",
    )
    group.add_argument(
        "--completion-point",
        help=(
            "execute one exact frozen comparable point "
            "with bounded observation retention"
        ),
    )
    group.add_argument(
        "--completion-preflight",
        action="store_true",
        help="validate frozen case/reference bindings without a CCMBS solve",
    )
    group.add_argument(
        "--baseline",
        action="store_true",
        help="freeze completion references and run a diagnostic baseline",
    )
    group.add_argument(
        "--verify-baseline",
        type=Path,
        help="verify retained baseline and all independent references",
    )
    parser.add_argument(
        "--evidence-root",
        type=Path,
        default=_output_root() / "ccmbs-acceptance" / "completion-evidence",
    )
    parser.add_argument(
        "--retain-native-histories",
        action="store_true",
        help="include full native histories within the observation limit",
    )
    parser.add_argument(
        "--retain-work-cache",
        action="store_true",
        help="persist one identity-bound restart checkpoint",
    )
    parser.add_argument(
        "--retain-failed-diagnostics",
        action="store_true",
        help="keep bounded diagnostic observations from an unsuccessful run",
    )
    parser.add_argument(
        "--observation-limit-mib",
        type=int,
        help="limit retained array payloads in MiB (default: 1024)",
    )
    args = parser.parse_args(argv)
    if (
        args.retain_native_histories
        or args.retain_work_cache
        or args.retain_failed_diagnostics
        or args.observation_limit_mib is not None
    ) and not args.completion_point:
        parser.error("retention options require --completion-point")
    if args.observation_limit_mib is not None and (
        args.observation_limit_mib <= 0
    ):
        parser.error("observation limit must be positive")
    if args.completion_point:
        report = run_completion_point(
            args.evidence_root,
            args.completion_point,
            retain_native_histories=args.retain_native_histories,
            retain_work_cache=args.retain_work_cache,
            retain_failed_diagnostics=args.retain_failed_diagnostics,
            max_observation_bytes=(args.observation_limit_mib or 1024)
            * 1024**2,
        )
        print(
            json.dumps(
                {
                    key: report.get(key)
                    for key in (
                        "case_id",
                        "production_solve_completed",
                        "numerical_accepted",
                        "parity_accepted",
                        "completion_accepted",
                        "elapsed_seconds",
                        "failure",
                    )
                }
            )
        )
        return 0 if report["completion_accepted"] else 1
    if args.completion_preflight:
        report = run_completion_preflight(args.evidence_root)
        print(
            json.dumps(
                {
                    "preflight_ready": report["preflight_ready"],
                    "scientific_acceptance": False,
                    "elapsed_seconds": report["elapsed_seconds"],
                    "failure": report.get("failure"),
                }
            )
        )
        return 0 if report["preflight_ready"] else 1
    if args.freeze_development_reference:
        path = camb_reference.write_lcdm_history_reference_fixture()
        print(path.relative_to(Path.cwd()))
        return 0
    if args.development_checks:
        report = run_development_checks(
            args.development_checks,
            args.evidence_root / f"development-{args.development_checks}.json",
        )
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "workload",
                        "passed",
                        "tests_run",
                        "elapsed_seconds",
                        "within_cost_target",
                    )
                }
            )
        )
        return 0 if report["passed"] else 1
    if args.baseline or args.verify_baseline:
        path = args.verify_baseline or args.evidence_root / "baseline.json"
        report = (
            read_completion_baseline(path)
            if args.verify_baseline
            else run_completion_baseline(args.evidence_root)
        )
        print(_summary(report, path))
        return 0 if args.verify_baseline else 1
    path = args.output or args.verify
    if args.verify is not None:
        report = read_cmb_parity_matrix_report(args.verify)
    else:
        report = run_fixed_lcdm_scientific_acceptance(args.output)
    print(_summary(report, path))
    return 0 if bool(report.get("accepted")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
