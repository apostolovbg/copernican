# Copyright (c) 2025 Copernican Suite developers.
# See LICENSE.md in the repository root for details.

"""Tests for ``copernican.lib.model_adapter`` helpers."""

import copy
import math
import multiprocessing as multiprocessing_module
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy
import yaml

from copernican import validation as validation_module
from copernican.lib import cmb_contract
from copernican.lib import model_adapter as model_plugin_validation
from copernican.lib import model_coder, model_spec_validator, run_manifest
from copernican.lib.cmb_identity import CCMBS_ID
from copernican.lib.likelihoods.cmb import cache, cmb
from copernican.lib.likelihoods.cmb.orchestrators import ccmbs
from copernican.lib.likelihoods.cmb.runtime import background as cmb_background
from copernican.lib.likelihoods.cmb.runtime import evolution, execution
from copernican.lib.model_adapter import PluginValidationError
from copernican.lib.perturbation_contract import PerturbationContractData

# fmt: off
MAKE_POSTERIOR = model_plugin_validation.make_logposterior


def _legacy_numerical_test_blocks(model_data):
    """Create explicit test-only controls for reduced-grid fixtures."""

    cmb_block = model_data["cmb"]
    perturbations = cmb_block["perturbations"]
    numerical = cmb_block.setdefault("numerical", {})
    perturbation_numerics = perturbations.setdefault("numerics", {})
    controls = perturbations.setdefault("accuracy_controls", {})
    return numerical, perturbation_numerics, controls


def _build_legacy_test_plugin(source_path, model_data):
    """Build a legacy reduced-grid fixture without revalidating YAML."""

    with tempfile.TemporaryDirectory() as cache_dir:
        cache_path = model_spec_validator.validate_and_cache_model(
            source_path,
            cache_dir,
        )
        functions, parsed = model_coder.generate_callables(cache_path)
    parsed["cmb"] = copy.deepcopy(model_data["cmb"])
    return model_plugin_validation.build_plugin(parsed, functions)


def _dummy_func(*_args, **_kwargs):
    """Return a placeholder numerical value."""
    return 0.0


def _linear_like(params):
    """Simple log-likelihood used to test pickling."""

    return -sum(params)


def _evaluate_posterior(posterior):
    """Return the posterior evaluation from a worker process."""

    return posterior([0.1])


def distance_modulus_model(z_val, hubble_parameter):
    """Toy distance modulus helper that stays trivially picklable."""

    return float(z_val) + float(hubble_parameter)


def get_comoving_distance_mpc(z_val, hubble_parameter):
    """Return a linearised comoving distance for testing only."""

    return float(z_val) * 100.0 / max(float(hubble_parameter), 1.0)


def get_luminosity_distance_mpc(z_val, hubble_parameter):
    """Derive luminosity distance directly from the comoving result."""

    return (1.0 + float(z_val)) * get_comoving_distance_mpc(
        z_val, hubble_parameter
    )


def get_angular_diameter_distance_mpc(z_val, hubble_parameter):
    """Derive angular diameter distance from the comoving helper."""

    return get_comoving_distance_mpc(z_val, hubble_parameter) / (
        1.0 + float(z_val)
    )


def get_hz_per_mpc(z_val, hubble_parameter):
    """Return a monotonic H(z) scaling for deterministic assertions."""

    return float(hubble_parameter) * (1.0 + float(z_val))


def get_dv_mpc(z_val, hubble_parameter):
    """Return a BAO-inspired helper anchored to the comoving distance."""

    dm_val = get_comoving_distance_mpc(z_val, hubble_parameter)
    numerator = dm_val * dm_val * 299792.458 * float(z_val)
    ratio = numerator / get_hz_per_mpc(z_val, hubble_parameter)
    return ratio ** (1.0 / 3.0)


def get_sound_horizon_rs_mpc(hubble_parameter):
    """Simple sound horizon approximation suitable for tests."""

    return 144.0 / max(float(hubble_parameter), 1.0)


def helper_extra_function():
    """Extra helper stored on the plugin to prove extras stay intact."""

    return "extra"


def _inspect_plugin(plugin: model_plugin_validation.ModelPlugin):
    """Return round-trip observations from a worker process."""

    return (
        isinstance(plugin.extras, model_plugin_validation.FrozenMapping),
        plugin.extras["custom_extra"](),
        plugin.FIXED_PARAMS["H0"],
    )


def _build_sample_plugin() -> model_plugin_validation.ModelPlugin:
    """Create a minimal plugin suitable for pickling tests."""

    model_data = {
        "model_name": "TestModel",
        "valid_for_cmb": False,
        "description": "Synthetic plugin used for pickling tests.",
        "abstract": "Ensures FrozenMapping wrappers survive pickle.",
        "parameters": [
            {
                "name": "H0",
                "latex_name": "$H_0$",
                "unit": "km/s/Mpc",
                "bounds": (60.0, 80.0),
                "prior": {"type": "fixed", "value": 70.0},
            }
        ],
        "equations": {"sne": ["H_0"], "bao": []},
        "likelihood": {"datasets": ["sne"]},
    }
    func_dict = {
        "distance_modulus_model": distance_modulus_model,
        "get_comoving_distance_Mpc": get_comoving_distance_mpc,
        "get_luminosity_distance_Mpc": get_luminosity_distance_mpc,
        "get_angular_diameter_distance_Mpc": (
            get_angular_diameter_distance_mpc
        ),
        "get_Hz_per_Mpc": get_hz_per_mpc,
        "get_DV_Mpc": get_dv_mpc,
        "get_sound_horizon_rs_Mpc": get_sound_horizon_rs_mpc,
        "custom_extra": helper_extra_function,
    }
    return model_plugin_validation.build_model_plugin(model_data, func_dict)


class TestModelAdapterExports(unittest.TestCase):
    """Verify the root adapter module exports the expected surface."""

    def test_public_exports_are_present(self) -> None:
        self.assertTrue(
            callable(model_plugin_validation.build_model_plugin)
        )
        self.assertTrue(callable(model_plugin_validation.build_plugin))
        self.assertTrue(callable(model_plugin_validation.validate_plugin))
        self.assertTrue(hasattr(model_plugin_validation, "ModelPlugin"))
        self.assertTrue(
            hasattr(model_plugin_validation, "CMBContractEvaluator")
        )
        self.assertTrue(
            hasattr(model_plugin_validation, "CMBParameterEvaluator")
        )
        self.assertTrue(hasattr(model_plugin_validation, "FrozenMapping"))
        self.assertTrue(
            hasattr(model_plugin_validation, "PluginValidationError")
        )
        self.assertTrue(callable(model_plugin_validation.sanitize_equation))
        contract_evaluator = model_plugin_validation.CMBContractEvaluator
        self.assertTrue(hasattr(contract_evaluator, "evaluate_param_map"))
        self.assertTrue(
            hasattr(model_plugin_validation.ModelPlugin, "get_cmb_params")
        )
        self.assertTrue(
            hasattr(
                model_plugin_validation.ModelPlugin,
                "get_cmb_contract",
            )
        )
        self.assertTrue(
            hasattr(
                model_plugin_validation.ModelPlugin,
                "get_cmb_declared_runtime",
            )
        )
        self.assertTrue(
            hasattr(
                model_plugin_validation.ModelPlugin,
                "get_cmb_perturbation_contract",
            )
        )
        self.assertTrue(
            hasattr(
                model_plugin_validation.ModelPlugin,
                "get_cmb_perturbation_data",
            )
        )
        self.assertFalse(
            hasattr(model_plugin_validation, "CMB_BACKEND_CAPABILITIES")
        )
        self.assertIn("ModelPlugin", model_plugin_validation.__all__)
        self.assertIn("validate_plugin", model_plugin_validation.__all__)
        self.assertIs(
            cmb_contract.CMBContractEvaluator,
            model_plugin_validation.CMBContractEvaluator,
        )
        self.assertIs(
            cmb_contract.CMBParameterEvaluator,
            model_plugin_validation.CMBParameterEvaluator,
        )
        self.assertIs(
            cmb_contract._validate_cmb_contract_definition,
            model_plugin_validation._validate_cmb_contract_definition,
        )

    def test_public_helpers_behave_as_expected(self) -> None:
        frozen = model_plugin_validation.FrozenMapping(
            {"alpha": 1, "beta": [2, 3]}
        )
        self.assertEqual(frozen.to_dict(), {"alpha": 1, "beta": [2, 3]})
        evaluator = model_plugin_validation.CMBParameterEvaluator(
            ("x",),
            ("x",),
            {"H0": "x"},
        )
        self.assertEqual(evaluator((4.0,))["H0"], 4.0)
        self.assertIsInstance(
            model_plugin_validation.PluginValidationError("boom"),
            RuntimeError,
        )
        self.assertIsInstance(
            model_plugin_validation.sanitize_equation("x"), str
        )


class ModelInterfaceTestCase(unittest.TestCase):
    """Validate model adapter construction and associated helpers."""

    def test_validation_summary_helpers_are_exposed(self):
        self.assertTrue(hasattr(validation_module, "read_validation_summary"))
        self.assertTrue(
            hasattr(validation_module, "write_validation_summary")
        )

    def setUp(self):
        """Build a minimal model adapter for reuse across tests."""
        self.base_param_map = {
            "H0": "H_0",
            "ombh2": 0.022,
            "omch2": 0.12,
            "Neff": 3.044,
            "num_massive_neutrinos": 3,
            "sum_mnu": 0.06,
        }
        self.base_cmb_contract = {
            "param_map": self.base_param_map,
            "grids": {},
            "values": {},
            "calls": [],
        }
        self.base_cmb_contract["perturbations"] = (
            self._make_declared_perturbations()
        )
        self.model_data = {
            "model_name": "Dummy",
            "description": "desc",
            "abstract": "abs",
            "parameters": [
                {
                    "python_var": "hubble_parameter",
                    "latex_name": "H_0",
                    "bounds": [60, 80],
                }
            ],
            "equations": {"sne": ["$$E=mc^2$$"], "bao": []},
            "valid_for_cmb": True,
            "cmb": copy.deepcopy(self.base_cmb_contract),
        }
        req = model_plugin_validation.REQUIRED_FUNCTIONS
        funcs = {name: _dummy_func for name in req}
        self.funcs = funcs
        build_plugin = model_plugin_validation.build_plugin
        self.plugin = build_plugin(self.model_data, funcs)

    def _make_declared_perturbations(
        self,
        *,
        background_adapter: bool = False,
    ) -> dict[str, object]:
        """Return a fully declared perturbation contract."""

        perturbations = {
            "contract_version": 2,
            "gauge": "conformal_newtonian",
            "variables": {
                "delta_x": {
                    "kind": "density_contrast",
                    "description": "Example density perturbation.",
                },
                "theta_x": {
                    "kind": "velocity_divergence",
                    "description": "Example velocity perturbation.",
                },
                "phi_aux": {
                    "kind": "metric_potential_phi",
                    "description": "Example Newtonian potential.",
                },
                "psi_aux": {
                    "kind": "metric_potential_psi",
                    "description": "Example curvature potential.",
                },
            },
            "derived": {
                "density_drive": {
                    "expression": "delta_x + phi_aux",
                    "description": "Effective density perturbation.",
                },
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
                "no_anisotropic_stress": {
                    "target": "psi_aux",
                    "expression": "phi_aux",
                    "role": "closure",
                }
            },
            "sources": {
                "poisson": {
                    "expression": "visibility * density_drive",
                    "role": "monopole",
                },
                "polarization": {
                    "expression": "visibility * theta_x",
                    "role": "polarization",
                }
            },
            "observables": {
                "temperature": {
                    "kind": "transfer_component",
                    "projection": "line_of_sight_temperature",
                    "source_terms": {"monopole": "poisson"},
                },
                "polarization_e": {
                    "kind": "transfer_component",
                    "projection": "line_of_sight_polarization_e",
                    "source_terms": {"polarization": "polarization"},
                },
                "TT": {
                    "kind": "angular_power_spectrum",
                    "primary": "temperature",
                    "secondary": "temperature",
                },
                "TE": {
                    "kind": "angular_power_spectrum",
                    "primary": "temperature",
                    "secondary": "polarization_e",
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
            "numerics": {
                "ode_rtol": 1.0e-5,
                "ode_atol": 1.0e-8,
            },
            "validity": {
                "regimes": ["linear", "scalar"],
                "notes": "Declared for first-order scalar perturbations.",
            },
            "notes": "Declared perturbation mathematics are declared here.",
        }
        if background_adapter:
            perturbations["validity"]["regimes"].append(
                "declared_background_adapter"
            )
        return perturbations

    def test_plugin_validation(self):
        """Plugin built from minimal data should validate."""
        self.assertTrue(model_plugin_validation.validate_plugin(self.plugin))

    def test_missing_attribute_fails_validation(self):
        """A plugin lacking required attributes is rejected."""
        bad = SimpleNamespace()
        with self.assertLogs(level="ERROR") as captured_logs:
            with self.assertRaises(PluginValidationError):
                model_plugin_validation.validate_plugin(bad)
        self.assertIn("Plugin validation issue", "".join(captured_logs.output))

    def test_get_cmb_params_expression(self):
        """LaTeX expressions in ``cmb.param_map`` evaluate correctly."""
        cmb_params = self.plugin.get_cmb_params([70.0])
        self.assertEqual(cmb_params["H0"], 70.0)
        self.assertAlmostEqual(cmb_params["ombh2"], 0.022)

    def test_empty_calls_preserve_scalar_cmb_params(self):
        """An explicit empty call list keeps the scalar mapping intact."""

        cmb_params = self.plugin.get_cmb_params([70.0])
        self.assertEqual(cmb_params["Neff"], 3.044)
        self.assertEqual(cmb_params["sum_mnu"], 0.06)

    def test_get_cmb_contract_preserves_strings_and_arrays(self):
        """Structured contracts keep arrays and string kwargs intact."""

        model_data = copy.deepcopy(self.model_data)
        model_data["parameters"].append(
            {
                "python_var": "a_T",
                "latex_name": "a_T",
                "bounds": [0.5, 2.0],
            }
        )
        model_data["cmb"] = {
            "param_map": copy.deepcopy(self.base_param_map),
            "model_parameters": {"Tcmb_K": 2.7255},
            "grids": {
                "a_grid": {
                    "symbol": "a",
                    "lower": 0.001,
                    "upper": 1.0,
                    "points": 4,
                    "spacing": "linear",
                }
            },
            "values": {
                "x": {
                    "grid": "a_grid",
                    "expression": "(a/a_T)**3",
                }
            },
            "calls": [
                {
                    "method": "set_dark_energy_w_a",
                    "args": {
                        "a": "@grid.a_grid",
                        "w": "@value.x",
                    },
                    "kwargs": {"dark_energy_model": "ppf"},
                }
            ],
            "perturbations": self._make_declared_perturbations(
                background_adapter=True
            ),
        }
        plugin = model_plugin_validation.build_plugin(model_data, self.funcs)
        contract = plugin.get_cmb_contract(plugin.INITIAL_GUESSES)
        self.assertNotIn("backend", contract)
        self.assertEqual(contract["param_map"]["H0"], 70.0)
        self.assertEqual(contract["model_parameters"]["Tcmb_K"], 2.7255)
        self.assertTrue(numpy.all(numpy.isfinite(contract["grids"]["a_grid"])))
        self.assertTrue(
            numpy.all(numpy.diff(contract["grids"]["a_grid"]) > 0.0)
        )
        self.assertTrue(numpy.all(numpy.isfinite(contract["values"]["x"])))
        numpy.testing.assert_allclose(
            contract["grids"]["a_grid"],
            numpy.linspace(0.001, 1.0, 4),
        )
        self.assertIsInstance(contract["values"]["x"], numpy.ndarray)
        self.assertEqual(
            contract["calls"][0]["kwargs"]["dark_energy_model"],
            "ppf",
        )
        declared_runtime = plugin.get_cmb_declared_runtime(
            plugin.INITIAL_GUESSES
        )
        self.assertEqual(
            declared_runtime["model_parameters"]["Tcmb_K"],
            2.7255,
        )
        self.assertIsInstance(contract["calls"][0]["args"]["a"], numpy.ndarray)
        self.assertIsInstance(contract["calls"][0]["args"]["w"], numpy.ndarray)

    def test_get_cmb_perturbation_contract_preserves_structure(self):
        """Perturbation contracts keep the declared YAML shape intact."""

        self.assertTrue(
            callable(self.plugin.get_cmb_perturbation_contract)
        )
        contract = self.plugin.get_cmb_perturbation_contract(
            self.plugin.INITIAL_GUESSES
        )
        self.assertEqual(contract["model_name"], self.plugin.MODEL_NAME)
        self.assertNotIn("backend", contract)
        self.assertNotIn("standard", contract)
        self.assertNotIn("backend_mapping", contract)
        self.assertEqual(contract["gauge"], "conformal_newtonian")
        perturbation_data = self.plugin.get_cmb_perturbation_data(
            self.plugin.INITIAL_GUESSES
        )
        self.assertIsInstance(perturbation_data, PerturbationContractData)
        declared_runtime = self.plugin.get_cmb_declared_runtime(
            self.plugin.INITIAL_GUESSES
        )
        self.assertEqual(
            declared_runtime["model_name"],
            self.plugin.MODEL_NAME,
        )
        self.assertNotIn("backend", declared_runtime)
        self.assertIn("param_map", declared_runtime)
        self.assertIn("model_parameters", declared_runtime)
        self.assertIn("perturbation_data", declared_runtime)
        self.assertIs(declared_runtime["perturbation_data"], perturbation_data)

    def test_get_cmb_params_rejects_malicious_expression(self):
        """Expressions attempting attribute access raise ``ValueError``."""
        bad_expression = "np.__class__.__mro__[2].__subclasses__()"
        self.plugin.CMB_CONTRACT["param_map"]["bad"] = bad_expression
        with self.assertRaises(ValueError):
            self.plugin.get_cmb_params([70.0])

    def test_get_cmb_params_rejects_recursion_depth(self):
        """Deeply nested calls exceed the evaluator's recursion limit."""
        expr = "exp(" * 30 + "1" + ")" * 30
        self.plugin.CMB_CONTRACT["param_map"]["deep"] = expr
        with self.assertRaises(ValueError):
            self.plugin.get_cmb_params([70.0])

    def test_get_cmb_params_rejects_node_blowup(self):
        """Expressions with too many nodes trigger a ``ValueError``."""
        expr = "+".join(["1"] * 200)
        self.plugin.CMB_CONTRACT["param_map"]["wide"] = expr
        with self.assertRaises(ValueError):
            self.plugin.get_cmb_params([70.0])

    def test_cmb_param_map_rejects_invalid_keys(self):
        """Model interface should reject unsupported CMB parameters."""

        bad_model = dict(self.model_data)
        bad_model["cmb"] = {
            "param_map": {"H0": "H_0", "bad_key": 1},
            "grids": {},
            "values": {},
            "calls": [],
            "perturbations": self._make_declared_perturbations(),
        }
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_cmb_param_map_rejects_conflicting_neutrino_specs(self):
        """Sum and individual neutrino masses cannot be combined."""

        clash = dict(self.model_data)
        clash["cmb"] = {
            "param_map": {
                "H0": "H_0",
                "ombh2": 0.022,
                "omch2": 0.12,
                "sum_mnu": 0.06,
                "mnu1": 0.01,
            },
            "grids": {},
            "values": {},
            "calls": [],
            "perturbations": self._make_declared_perturbations(),
        }
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(clash, self.funcs)

    def test_cmb_backend_selector_fails(self):
        """A CMB-capable model must reject a backend selector."""

        bad_model = copy.deepcopy(self.model_data)
        bad_model["cmb"]["backend"] = "external"
        with self.assertRaisesRegex(ValueError, "removed route key.*backend"):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_cmb_valid_model_without_calls_fails(self):
        """A CMB-capable model must declare its adapter calls."""

        bad_model = copy.deepcopy(self.model_data)
        del bad_model["cmb"]["calls"]
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_cmb_valid_model_without_perturbations_fails(self):
        """A CMB-capable model must declare perturbations."""

        bad_model = copy.deepcopy(self.model_data)
        del bad_model["cmb"]["perturbations"]
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_cmb_perturbation_route_flag_fails(self):
        """The perturbation contract must reject a route flag."""

        bad_model = copy.deepcopy(self.model_data)
        bad_model["cmb"]["perturbations"]["standard"] = False
        with self.assertRaisesRegex(
            ValueError,
            "removed route key.*standard",
        ):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_cmb_valid_model_with_invalid_perturbation_gauge_fails(self):
        """Invalid perturbation gauges are rejected."""

        bad_model = copy.deepcopy(self.model_data)
        bad_model["cmb"]["perturbations"]["gauge"] = "galactic"
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_declared_perturbation_contract_validates(self):
        """A declared perturbation contract validates when declared."""

        model_data = copy.deepcopy(self.model_data)
        model_data["cmb"]["perturbations"] = (
            self._make_declared_perturbations()
        )
        plugin = model_plugin_validation.build_plugin(model_data, self.funcs)
        self.assertTrue(plugin.valid_for_cmb)
        self.assertFalse(hasattr(plugin, "CMB_PERTURBATION_STANDARD"))
        self.assertEqual(
            plugin.CMB_PERTURBATION_CONTRACT["gauge"],
            "conformal_newtonian",
        )
        self.assertEqual(
            plugin.CMB_PERTURBATION_CONTRACT["contract_version"],
            2,
        )
        self.assertIsInstance(
            plugin.get_cmb_perturbation_data(plugin.INITIAL_GUESSES),
            PerturbationContractData,
        )
        declared_runtime = plugin.get_cmb_declared_runtime(
            plugin.INITIAL_GUESSES
        )
        self.assertNotIn("standard", declared_runtime["perturbations"])
        self.assertIs(
            declared_runtime["perturbation_data"],
            plugin.get_cmb_perturbation_data(plugin.INITIAL_GUESSES),
        )

    def test_declared_perturbation_contract_without_math_fails(self):
        """Declared perturbations need declared mathematical content."""

        model_data = copy.deepcopy(self.model_data)
        model_data["cmb"]["perturbations"] = {
            "contract_version": 2,
            "gauge": "conformal_newtonian",
            "variables": {
                "delta_x": {
                    "kind": "density_contrast",
                    "description": "Example density perturbation.",
                }
            },
            "derived": {},
            "constraints": {},
            "equations": {},
            "closures": {},
            "sources": {},
            "observables": {},
            "initial_conditions": {},
            "boundary_conditions": {},
            "validity": {
                "regimes": ["linear"],
                "notes": "Declared but incomplete.",
            },
            "notes": "Missing mathematical content.",
        }
        with self.assertRaisesRegex(
            ValueError,
            "must declare equations",
        ):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_standard_route_flag_is_rejected(self):
        """Removed standard-route declarations must fail validation."""

        model_data = copy.deepcopy(self.model_data)
        model_data["cmb"]["perturbations"]["standard"] = True
        with self.assertRaisesRegex(
            ValueError,
            "removed route key.*standard",
        ):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_free_text_equation_lhs_fails(self):
        """Equation left-hand sides must use typed derivative syntax."""

        model_data = copy.deepcopy(self.model_data)
        model_data["cmb"]["perturbations"] = (
            self._make_declared_perturbations()
        )
        model_data["cmb"]["perturbations"]["equations"]["continuity_x"][
            "lhs"
        ] = "delta_x"
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_undeclared_perturbation_symbol_fails(self):
        """Perturbation expressions must not reference undeclared symbols."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["derived"]["density_drive"]["expression"] = "unknown_x"
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_unsafe_perturbation_expression_fails(self):
        """Unsafe perturbation expressions are rejected."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["sources"]["poisson"]["expression"] = "delta_x.__class__"
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_unknown_perturbation_key_fails(self):
        """Unknown perturbation contract keys are rejected."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["unexpected"] = {}
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_missing_declared_variables_fails(self):
        """Declared perturbations must declare variables."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["variables"] = {}
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_missing_declared_equations_fail(self):
        """Declared perturbations must declare equations."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["equations"] = {}
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaisesRegex(ValueError, "must declare equations"):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_missing_declared_initial_conditions_fail(self):
        """Declared perturbations must declare initial conditions."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["initial_conditions"] = {}
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaisesRegex(
            ValueError,
            "must declare initial_conditions",
        ):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_backend_mapping_fails(self):
        """Declared perturbations must reject backend mappings."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["backend_mapping"] = {}
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_backend_mapping_selector_fails(self):
        """Backend mapping selectors cannot enter declared contracts."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["backend_mapping"] = {
            "external": {"theory_selector": "default"}
        }
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_derived_cycle_fails(self):
        """Derived perturbation expressions must not cycle."""

        model_data = copy.deepcopy(self.model_data)
        perturbations = self._make_declared_perturbations()
        perturbations["derived"]["alpha"] = {"expression": "beta"}
        perturbations["derived"]["beta"] = {"expression": "alpha"}
        model_data["cmb"]["perturbations"] = perturbations
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_cmb_invalid_model_does_not_require_cmb(self):
        """Models that opt out of CMB do not need a contract block."""

        model_data = copy.deepcopy(self.model_data)
        model_data["valid_for_cmb"] = False
        model_data.pop("cmb", None)
        plugin = model_plugin_validation.build_plugin(model_data, self.funcs)
        self.assertFalse(plugin.valid_for_cmb)
        self.assertEqual(plugin.CMB_CONTRACT, {})
        self.assertIsNone(plugin.CMB_PERTURBATION_DATA)

    def test_declared_cmb_models_validate(self):
        """All CMB-capable model assets must expose their exact ontology."""

        repo_root = Path(__file__).resolve().parents[3]
        models_dir = repo_root / "copernican" / "models"
        model_names = [
            "model_lcdm.yml",
            "model_lcdm_mnu.yml",
            "model_ref_planck2018.yml",
            "model_tog.yml",
            "model_torg.yml",
            "model_usmf2.yml",
            "model_wcdm.yml",
            "model_w0wa.yml",
            "model_qauc.yml",
            "model_qrsf.yml",
        ]
        expected_species = {
            "model_lcdm.yml": {
                "baryon",
                "cdm",
                "massless_neutrino",
                "photon",
            },
            "model_lcdm_mnu.yml": {
                "baryon",
                "cdm",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_ref_planck2018.yml": {
                "baryon",
                "cdm",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_tog.yml": {
                "baryon",
                "cdm",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_torg.yml": {
                "baryon",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_usmf2.yml": {
                "baryon",
                "massless_neutrino",
                "photon",
            },
            "model_wcdm.yml": {
                "baryon",
                "cdm",
                "dark_energy",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_w0wa.yml": {
                "baryon",
                "cdm",
                "dark_energy",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_qauc.yml": {
                "baryon",
                "cdm",
                "dark_energy",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
            "model_qrsf.yml": {
                "baryon",
                "dark_energy",
                "massless_neutrino",
                "massive_neutrino",
                "photon",
            },
        }
        expected_source_closures = {
            "model_qrsf.yml": {
                "qrsf_matter_density",
                "qrsf_matter_momentum",
                "qrsf_baryon_euler",
            },
            "model_torg.yml": {
                "torg_matter_density",
                "torg_matter_momentum",
                "torg_baryon_euler",
            },
        }
        expected_source_names = {
            "model_usmf2.yml": {
                "lensing_potential_source",
                "polarization_b_source",
                "polarization_e_source",
                "temperature_doppler_source",
                "temperature_isw_source",
                "temperature_monopole_source",
            }
        }
        common_sources = {
            "lensing_potential",
            "polarization_b_source",
            "polarization_source",
            "temperature_doppler",
            "temperature_isw",
            "temperature_monopole",
            "temperature_quadrupole",
            "temperature_quadrupole_derivative",
        }
        for model_name in model_names:
            with self.subTest(model_name=model_name):
                yaml_path = models_dir / model_name
                with tempfile.TemporaryDirectory() as cache_dir:
                    cache_path = (
                        model_spec_validator.validate_and_cache_model(
                            yaml_path,
                            cache_dir,
                        )
                    )
                    funcs, parsed = model_coder.generate_callables(cache_path)
                plugin = model_plugin_validation.build_plugin(parsed, funcs)
                validate_plugin = model_plugin_validation.validate_plugin
                self.assertTrue(validate_plugin(plugin))
                contract = plugin.get_cmb_contract(plugin.INITIAL_GUESSES)
                self.assertNotIn("backend", contract)
                self.assertIsNotNone(
                    plugin.get_cmb_perturbation_data(plugin.INITIAL_GUESSES)
                )
                self.assertIsNotNone(
                    plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
                )
                self.assertFalse(
                    hasattr(plugin, "CMB_PERTURBATION_STANDARD")
                )
                summary = plugin.get_cmb_perturbation_data(
                    plugin.INITIAL_GUESSES
                ).manifest_summary
                self.assertEqual(
                    summary["execution_route"]["solver_id"],
                    CCMBS_ID,
                )
                self.assertTrue(summary["execution_route"]["ready"])
                self.assertEqual(
                    set(summary["species_names"]),
                    expected_species[model_name],
                )
                self.assertEqual(set(summary["sector_names"]), {"scalar"})
                self.assertEqual(
                    set(summary["initial_condition_family_names"]),
                    {"adiabatic_scalar"},
                )
                self.assertEqual(
                    set(summary["source_names"]),
                    expected_source_names.get(
                        model_name,
                        common_sources
                        | expected_source_closures.get(model_name, set()),
                    ),
                )
                self.assertEqual(
                    set(summary["angular_power_spectrum_targets"]),
                    {"TT", "TE", "EE", "BB", "PP", "TP", "EP"},
                )
                self.assertTrue(summary["equation_names"])
                self.assertTrue(summary["initial_condition_names"])
                equation_names = set(summary["equation_names"])
                initial_names = set(summary["initial_condition_names"])
                has_cdm = "cdm" in expected_species[model_name]
                self.assertEqual("evolve_delta_c" in equation_names, has_cdm)
                self.assertEqual("delta_c_seed" in initial_names, has_cdm)

    def test_declared_model_asset_cutover_is_complete(self):
        """The model corpus must contain one canonical declared LCDM asset."""

        repo_root = Path(__file__).resolve().parents[3]
        models_dir = repo_root / "copernican" / "models"
        expected_names = {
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
        }
        self.assertEqual(
            {path.name for path in models_dir.glob("model_*.yml")},
            expected_names,
        )
        forbidden_text = {
            "backend:",
            "backend_mapping",
            "ccmbs",
            "fallback integration",
            "legacy inference",
            "migration artifact",
            "standard:",
        }
        for yaml_path in sorted(models_dir.glob("model_*.yml")):
            with self.subTest(model_name=yaml_path.name):
                source_text = yaml_path.read_text(encoding="utf-8").casefold()
                for term in forbidden_text:
                    self.assertNotIn(term, source_text)

                model_data = yaml.safe_load(source_text)
                perturbations = model_data["cmb"]["perturbations"]
                declared_species = set(perturbations["species"])
                scalar_species = set(
                    perturbations["sectors"]["scalar"]["species"]
                )
                self.assertEqual(scalar_species, declared_species)

                param_map = model_data["cmb"]["param_map"]
                background = model_data["cmb"]["background"]["derived"]
                if "cdm" not in declared_species:
                    self.assertNotIn("omch2", param_map)
                    self.assertNotIn("omega_c0", background)
                if "massive_neutrino" not in declared_species:
                    self.assertNotIn("sum_mnu", param_map)
                    self.assertNotIn("num_massive_neutrinos", param_map)

    def test_usmf2_declared_route_is_available(self):
        """USMF2 exposes its complete closure through the declared solver."""

        repo_root = Path(__file__).resolve().parents[3]
        yaml_path = repo_root / "copernican" / "models" / "model_usmf2.yml"
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_path = model_spec_validator.validate_and_cache_model(
                yaml_path,
                cache_dir,
            )
            funcs, parsed = model_coder.generate_callables(cache_path)
        plugin = model_plugin_validation.build_plugin(parsed, funcs)

        self.assertTrue(plugin.valid_for_cmb)
        perturbations = parsed["cmb"]["perturbations"]
        self.assertTrue(perturbations["variables"])
        self.assertTrue(perturbations["equations"])
        self.assertTrue(perturbations["observables"])
        self.assertIn(
            "usmf2_declared_production",
            perturbations["validity"]["regimes"],
        )
        self.assertNotIn("standard", perturbations)
        self.assertNotIn("backend_mapping", perturbations)
        self.assertNotIn("cdm", perturbations["species"])
        self.assertIsNotNone(plugin.CMB_DECLARED_RUNTIME)
        self.assertIsNotNone(plugin.CMB_PERTURBATION_DATA)

    def test_declared_models_use_theory_neutral_scalar_metadata(self):
        """Scalar metadata must not smuggle LCDM assumptions into models."""

        repo_root = Path(__file__).resolve().parents[3]
        models_dir = repo_root / "copernican" / "models"
        forbidden_terms = ("lcdm", "flat", "cold dark matter", "standard")
        for yaml_path in sorted(models_dir.glob("model_*.yml")):
            with self.subTest(model_name=yaml_path.name):
                model_data = yaml.safe_load(
                    yaml_path.read_text(encoding="utf-8")
                )
                cmb_contract = model_data.get("cmb")
                if not isinstance(cmb_contract, dict):
                    continue
                perturbations = cmb_contract.get("perturbations")
                if not isinstance(perturbations, dict):
                    continue
                scalar = perturbations["sectors"]["scalar"]
                description = scalar["description"].casefold()
                self.assertNotIn("standard", perturbations)
                self.assertNotIn("backend_mapping", perturbations)
                self.assertFalse(
                    any(term in description for term in forbidden_terms)
                )

    def test_declared_cmb_models_execute_finite_declared_surfaces(self):
        """Every CMB-capable model must execute its declared surfaces."""

        repo_root = Path(__file__).resolve().parents[3]
        models_dir = repo_root / "copernican" / "models"
        model_names = [
            "model_lcdm.yml",
            "model_lcdm_mnu.yml",
            "model_ref_planck2018.yml",
            "model_tog.yml",
            "model_torg.yml",
            "model_usmf2.yml",
            "model_wcdm.yml",
            "model_w0wa.yml",
            "model_qauc.yml",
            "model_qrsf.yml",
        ]
        for model_name in model_names:
            with self.subTest(model_name=model_name):
                model_data = yaml.safe_load(
                    (models_dir / model_name).read_text(encoding="utf-8")
                )
                numerical, _perturbation_numerics, controls = (
                    _legacy_numerical_test_blocks(model_data)
                )
                numerical.update(
                    {
                        "ell_min": 2,
                        "ell_max": 20,
                        "k_min": 1.0e-4,
                        "k_max": 2.0e-2,
                        "k_sample_count": 1,
                        "eta_sample_count": 16,
                        "evolution_eta_sample_count": 16,
                        "source_grid_multiplier": 1,
                    }
                )
                controls["scalar_reference_ells"] = [2, 20]
                controls["minimum_k_sample_count"] = 1
                plugin = _build_legacy_test_plugin(
                    models_dir / model_name,
                    model_data,
                )
                perturbation_data = plugin.get_cmb_perturbation_data(
                    plugin.INITIAL_GUESSES
                )
                declared_surfaces = cmb_contract.audit_cmb_capabilities(
                    perturbation_data
                ).supported_observables
                self.assertTrue(declared_surfaces)
                spectra = cmb.compute_cmb_spectrum_cached(
                    plugin,
                    plugin.INITIAL_GUESSES,
                    numpy.asarray([2], dtype=int),
                    spectra=declared_surfaces,
                    workload="fixed_parameter_diagnostic",
                    numerical_overrides=numerical,
                    diagnostic_matrix_fast_path=True,
                )
                for values in spectra.values():
                    self.assertTrue(numpy.all(numpy.isfinite(values)))

    def test_unknown_cmb_key_fails(self):
        """Unknown contract keys are rejected early."""

        bad_model = copy.deepcopy(self.model_data)
        bad_model["cmb"]["unexpected"] = 1
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_unknown_call_method_fails(self):
        """Unsupported CMB contract methods are rejected."""

        bad_model = copy.deepcopy(self.model_data)
        bad_model["cmb"]["calls"] = [{"method": "set_unknown"}]
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_unknown_call_reference_fails(self):
        """Unknown grid and value references are rejected."""

        bad_model = copy.deepcopy(self.model_data)
        bad_model["cmb"] = {
            "param_map": copy.deepcopy(self.base_param_map),
            "grids": {
                "a_grid": {
                    "symbol": "a",
                    "lower": 0.001,
                    "upper": 1.0,
                    "points": 16,
                    "spacing": "linear",
                }
            },
            "values": {
                "w_tog": {
                    "grid": "a_grid",
                    "expression": "-1 - x",
                }
            },
            "calls": [
                {
                    "method": "set_dark_energy_w_a",
                    "args": {
                        "a": "@grid.a_grid",
                        "w": "@value.missing",
                    },
                    "kwargs": {"dark_energy_model": "ppf"},
                }
            ],
            "perturbations": self._make_declared_perturbations(
                background_adapter=True
            ),
        }
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(bad_model, self.funcs)

    def test_declared_value_parameter_is_accepted(self):
        """Declared parameters used only by values pass validation."""

        model_data = copy.deepcopy(self.model_data)
        model_data["parameters"].append(
            {
                "python_var": "a_T",
                "latex_name": "a_T",
                "bounds": [0.5, 2.0],
            }
        )
        model_data["cmb"] = {
            "param_map": copy.deepcopy(self.base_param_map),
            "grids": {
                "a_grid": {
                    "symbol": "a",
                    "lower": 0.001,
                    "upper": 1.0,
                    "points": 8,
                    "spacing": "linear",
                }
            },
            "values": {
                "x": {
                    "grid": "a_grid",
                    "expression": "(a/a_T)**3",
                }
            },
            "calls": [],
            "perturbations": self._make_declared_perturbations(),
        }
        plugin = model_plugin_validation.build_plugin(model_data, self.funcs)
        contract = plugin.get_cmb_contract(plugin.INITIAL_GUESSES)
        self.assertIn("x", contract["values"])

    def test_undeclared_value_parameter_fails(self):
        """Values referencing undeclared parameters fail validation."""

        model_data = copy.deepcopy(self.model_data)
        model_data["cmb"] = {
            "param_map": copy.deepcopy(self.base_param_map),
            "grids": {
                "a_grid": {
                    "symbol": "a",
                    "lower": 0.001,
                    "upper": 1.0,
                    "points": 8,
                    "spacing": "linear",
                }
            },
            "values": {
                "x": {
                    "grid": "a_grid",
                    "expression": "(a/a_T)**3",
                }
            },
            "calls": [],
            "perturbations": self._make_declared_perturbations(),
        }
        with self.assertRaises(ValueError):
            model_plugin_validation.build_plugin(model_data, self.funcs)

    def test_equation_sanitization(self):
        """Equations are sanitized into Matplotlib-friendly form."""
        self.assertEqual(self.plugin.MODEL_EQUATIONS_LATEX_SN[0], "$E=mc^2$")

    def test_make_logposterior_applies_priors(self):
        """Combined posterior should include prior contributions and bounds."""

        calls: list[tuple[float, ...]] = []

        def like(params):
            calls.append(tuple(params))
            return -0.5 * sum(value * value for value in params)

        like.parameter_bounds = [(0.0, 1.0), (None, None)]
        priors = [
            {"type": "uniform", "lower": 0.0, "upper": 1.0},
            {"type": "gaussian", "mean": 0.0, "sigma": 0.5},
        ]
        posterior = model_plugin_validation.make_logposterior(like, priors)

        rejected = posterior((-0.1, 0.0))
        self.assertTrue(math.isinf(rejected) and rejected < 0)
        value = posterior((0.5, 0.0))
        base = like((0.5, 0.0))
        gaussian = -math.log(0.5 * math.sqrt(2.0 * math.pi))
        self.assertAlmostEqual(value, base + gaussian, places=7)
        self.assertIn((0.5, 0.0), calls)

    def test_make_logposterior_respects_transforms(self):
        """Transforms should apply Jacobian corrections automatically."""

        def like(params):
            return -0.5 * sum(value * value for value in params)

        def exp_transform(raw):
            transformed = math.exp(raw)
            return transformed, raw

        like.parameter_bounds = [(None, None), (0.5, 2.0)]
        like.parameter_transforms = [None, exp_transform]
        priors = [
            {"type": "uniform"},
            {"type": "uniform", "lower": 0.5, "upper": 2.0},
        ]
        posterior = model_plugin_validation.make_logposterior(like, priors)

        # Raw value of 0.0 transforms to 1.0 and remains inside bounds.
        value = posterior((0.0, 0.0))
        expected = like((0.0, math.exp(0.0))) - math.log(2.0 - 0.5) + 0.0
        self.assertAlmostEqual(value, expected)
        # Raw value of log(3) transforms outside the allowed range and is
        # rejected.
        transformed = posterior((0.0, math.log(3.0)))
        self.assertTrue(math.isinf(transformed) and transformed < 0)

    def test_make_logposterior_is_picklable(self):
        """Posterior evaluator pickles with log-uniform transforms."""

        priors = [
            {"type": "loguniform", "lower": 1e-3, "upper": 1.0},
        ]
        posterior = MAKE_POSTERIOR(_linear_like, priors)
        with multiprocessing_module.get_context("spawn").Pool(1) as pool:
            restored_value = pool.apply(_evaluate_posterior, (posterior,))
        self.assertAlmostEqual(restored_value, posterior([0.1]))


class FrozenMappingTests(unittest.TestCase):
    """Validate the FrozenMapping wrapper used across ModelPlugin fields."""

    def test_model_plugin_pickles_with_frozen_mappings(self) -> None:
        """ModelPlugin should survive pickle round-trips under spawn pools."""

        plugin = _build_sample_plugin()
        with multiprocessing_module.get_context("spawn").Pool(1) as pool:
            is_frozen, custom_value, fixed_h0 = pool.apply(
                _inspect_plugin,
                (plugin,),
            )

        self.assertIsInstance(
            plugin.extras,
            model_plugin_validation.FrozenMapping,
        )
        self.assertTrue(is_frozen)
        self.assertEqual(custom_value, "extra")
        self.assertAlmostEqual(fixed_h0, 70.0)

    def test_frozen_mapping_to_dict_returns_copy(self) -> None:
        """The FrozenMapping copy helper must not expose internal state."""

        plugin = _build_sample_plugin()
        extras_copy = plugin.extras.to_dict()
        extras_copy["custom_extra"] = "shadowed"
        self.assertEqual(plugin.extras["custom_extra"](), "extra")


class DeclaredLCDMModelTestCase(unittest.TestCase):
    """Verify that the declared LambdaCDM file reaches the declared solver."""

    @staticmethod
    def _build_plugin(model_name: str = "model_lcdm.yml"):
        """Build the declared model through the repository validation path."""

        model_path = (
            Path(__file__).resolve().parents[3]
            / "copernican"
            / "models"
            / model_name
        )
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_path = model_spec_validator.validate_and_cache_model(
                model_path,
                cache_dir,
            )
            functions, model_data = model_coder.generate_callables(cache_path)
        plugin = model_plugin_validation.build_plugin(model_data, functions)
        plugin.MODEL_FILENAME = model_path.name
        return plugin

    @staticmethod
    def _build_bounded_bundled_plugin(
        model_name: str,
        *,
        ell_max: int = 20,
        k_max: float = 2.0e-2,
        k_sample_count: int = 4,
        eta_sample_count: int = 64,
        evolution_eta_sample_count: int = 48,
    ):
        """Build one bundled declaration on an explicit bounded test grid."""

        source_path = (
            Path(__file__).resolve().parents[3]
            / "copernican"
            / "models"
            / model_name
        )
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        numerical, perturbation_numerics, controls = (
            _legacy_numerical_test_blocks(model_data)
        )
        for numerics in (numerical, perturbation_numerics):
            numerics.update(
                {
                    "ell_min": 2,
                    "ell_max": int(ell_max),
                    "k_min": 1.0e-4,
                    "k_max": float(k_max),
                    "k_sample_count": int(k_sample_count),
                    "eta_sample_count": int(eta_sample_count),
                    "evolution_eta_sample_count": int(
                        evolution_eta_sample_count
                    ),
                    "photon_hierarchy_l_max": 8,
                    "photon_polarization_hierarchy_l_max": 8,
                    "neutrino_hierarchy_l_max": 8,
                    "massive_neutrino_hierarchy_l_max": 5,
                    "source_grid_multiplier": 1,
                    "a_min": 1.0e-6,
                    "initial_redshift": 2.0e4,
                }
            )
        controls.pop("accuracy_tier", None)
        controls.pop("production_scalar_convergence", None)
        controls["minimum_k_sample_count"] = 1
        controls["scalar_reference_ells"] = [2, int(ell_max)]
        controls["scalar_constraint_reference_eta_samples"] = int(
            eta_sample_count
        )
        controls["scalar_constraint_tolerances"] = {
            "einstein_energy_residual": 1.0e-3,
            "einstein_momentum_residual": 5.0e-6,
            "einstein_shear_residual": 1.0e-6,
        }
        plugin = _build_legacy_test_plugin(source_path, model_data)
        plugin.MODEL_FILENAME = source_path.name
        return plugin

    def test_usmf2_declared_route_is_promoted(self) -> None:
        """USMF2 must expose its declared graph as a declared CMB route."""

        plugin = self._build_plugin("model_usmf2.yml")

        self.assertTrue(plugin.valid_for_cmb)
        self.assertIsNotNone(plugin.CMB_DECLARED_RUNTIME)
        self.assertIsNotNone(plugin.CMB_PERTURBATION_DATA)
        self.assertEqual(
            plugin.get_cmb_perturbation_data(
                plugin.INITIAL_GUESSES
            ).manifest_summary["execution_route"]["solver_id"],
            CCMBS_ID,
        )
        controls = plugin.get_cmb_declared_runtime(
            plugin.INITIAL_GUESSES
        )["perturbation_data"].accuracy_controls
        self.assertTrue(controls["production_scalar_convergence"]["enabled"])
        self.assertEqual(
            tuple(
                controls["production_scalar_convergence"][
                    "required_spectra"
                ]
            ),
            ("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
        )

    def test_planck_reference_separates_cdm_and_massive_neutrinos(
        self,
    ) -> None:
        """The Planck anchor must count each matter component once."""

        plugin = self._build_plugin("model_ref_planck2018.yml")
        contract = plugin.get_cmb_contract(plugin.INITIAL_GUESSES)
        self.assertIn("omnuh2", contract["param_map"])
        # Thermal Fermi-Dirac density with the explicit 3.044 heating law.
        expected_omnuh2 = 0.06 / 94.06410581217612 * (3.044 / 3.0) ** 0.75
        self.assertAlmostEqual(
            float(contract["param_map"]["omnuh2"]),
            expected_omnuh2,
        )
        expected_omch2 = (0.3111 - 0.04897) * (67.66 / 100.0) ** 2
        expected_omch2 -= expected_omnuh2
        self.assertAlmostEqual(
            float(contract["param_map"]["omch2"]),
            expected_omch2,
        )
        runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        present = cmb_background._resolve_declared_background_context(
            runtime, a_values=1.0, z_values=0.0
        )
        expected_rest = expected_omnuh2 / (67.66 / 100.0) ** 2
        self.assertAlmostEqual(
            present["Omega_nu_massive_nr0"], expected_rest, places=14
        )
        self.assertGreater(present["Omega_nu_massive0"], expected_rest)
        controls = runtime["perturbation_data"].accuracy_controls
        self.assertEqual(controls["accuracy_tier"], "final")
        self.assertTrue(controls["phase_aware_k_quadrature"])
        self.assertTrue(controls["production_scalar_convergence"]["enabled"])

    def test_lcdm_declared_cmb_uses_derived_photon_density(self) -> None:
        """Declared LCDM CMB closure must use its derived photon density."""

        plugin = self._build_plugin()
        runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        physical = cmb_background._resolve_custom_cmb_physical_parameters(
            runtime
        )
        hubble_ratio = float(runtime["param_map"]["H0"]) / 100.0
        expected_gamma = 2.472975328714087e-5 / hubble_ratio**2
        provenance = dict(physical.quantity_provenance)

        self.assertAlmostEqual(
            float(physical.Omega_gamma0),
            expected_gamma,
            places=15,
        )
        self.assertEqual(
            provenance["Omega_gamma0"],
            "background.derived:Omega_gamma0",
        )
        self.assertAlmostEqual(
            float(physical.Omega_r0),
            float(physical.Omega_gamma0) + float(physical.Omega_nu0),
            places=15,
        )

    def test_independent_declared_photon_density_and_temperature(self):
        """Distinct declared photon densities survive at fixed temperature."""

        for model_name in (
            "model_lcdm_mnu.yml",
            "model_wcdm.yml",
            "model_w0wa.yml",
        ):
            with self.subTest(model=model_name):
                plugin = self._build_plugin(model_name)
                initial = list(plugin.INITIAL_GUESSES)
                varied = list(initial)
                index = list(plugin.PARAMETER_NAMES).index("Omega_gamma")
                varied[index] *= 1.1
                base = plugin.get_cmb_declared_runtime(initial)
                changed = plugin.get_cmb_declared_runtime(varied)
                resolver = (
                    cmb_background._resolve_custom_cmb_physical_parameters
                )
                original_physical = resolver(base)
                changed_physical = resolver(changed)
                self.assertAlmostEqual(
                    original_physical.Omega_gamma0, initial[index], places=15
                )
                self.assertAlmostEqual(
                    changed_physical.Omega_gamma0, varied[index], places=15
                )
                self.assertEqual(
                    original_physical.Tcmb_K, changed_physical.Tcmb_K
                )
                self.assertEqual(
                    dict(changed_physical.quantity_provenance)["Omega_gamma0"],
                    "background.derived:Omega_gamma0",
                )
                early = {"a_values": 1 / 1101, "z_values": 1100.0}
                original_context = (
                    cmb_background._resolve_declared_background_context(
                        base, **early
                    )
                )
                changed_context = (
                    cmb_background._resolve_declared_background_context(
                        changed, **early
                    )
                )
                self.assertNotEqual(
                    original_context["H"], changed_context["H"]
                )

    def test_reference_photons_follow_one_blackbody_temperature(self):
        """Temperature determines the same density in all declared routes."""

        from scipy import constants

        mpc = 3.0856775814913673e22
        for filename in ("model_lcdm.yml", "model_ref_planck2018.yml"):
            plugin = self._build_plugin(filename)
            self.assertNotIn("Omega_gamma", plugin.PARAMETER_NAMES)
            for temperature, hubble in ((2.7255, 67.66), (3.0, 75.0)):
                values = list(plugin.INITIAL_GUESSES)
                values[plugin.PARAMETER_NAMES.index("Tcmb_K")] = (
                    temperature
                )
                values[plugin.PARAMETER_NAMES.index("H_0")] = (
                    hubble
                )
                runtime = plugin.get_cmb_declared_runtime(values)
                physical = (
                    cmb_background._resolve_custom_cmb_physical_parameters(
                        runtime
                    )
                )
                rho_gamma = (
                    numpy.pi**2 * constants.k**4 * temperature**4
                    / (15 * constants.hbar**3 * constants.c**5)
                )
                rho_crit = (
                    3 * (hubble * 1000 / mpc)**2
                    / (8 * numpy.pi * constants.G)
                )
                self.assertAlmostEqual(physical.Tcmb_K, temperature)
                self.assertAlmostEqual(
                    physical.Omega_gamma0 / (rho_gamma / rho_crit), 1.0,
                    places=13,
                )
                if filename == "model_lcdm.yml":
                    redshift = numpy.asarray((0.0, 10.0, 1000.0, 1e5))
                    context = (
                        cmb_background._resolve_declared_background_context(
                            runtime, a_values=1 / (1 + redshift),
                            z_values=redshift,
                        )
                    )
                    numpy.testing.assert_allclose(
                        plugin.get_Hz_per_Mpc(redshift, *values),
                        context["H"], rtol=1e-13,
                    )

    def test_lcdm_mnu_background_splits_dynamic_neutrino_density(self) -> None:
        """The massive-neutrino background must close at every scale factor."""

        from scipy.constants import Boltzmann, electron_volt
        from scipy.integrate import quad

        plugin = self._build_plugin("model_lcdm_mnu.yml")
        runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        scale_factors = numpy.asarray((1.0e-6, 1.0e-3, 1.0e-2, 0.1, 1.0))
        context = cmb_background._resolve_declared_background_context(
            runtime,
            a_values=scale_factors,
            z_values=1.0 / scale_factors - 1.0,
        )

        for name in (
            "H",
            "Omega_nu_massless0",
            "Omega_nu_massive_rel0",
            "Omega_nu_massive_nr0",
            "Omega_nu_massive0",
            "Omega_r0",
            "Omega_de0",
        ):
            self.assertTrue(numpy.all(numpy.isfinite(context[name])), name)
        self.assertTrue(numpy.all(context["H"] > 0.0))
        self.assertAlmostEqual(
            float(
                context["Omega_nu_massless0"]
                + context["Omega_nu_massive_rel0"]
            ),
            float(context["Omega_nu0"]),
            places=15,
        )
        self.assertAlmostEqual(
            float(
                context["Omega_gamma0"]
                + context["Omega_nu_massless0"]
                + context["Omega_nu_massive_rel0"]
            ),
            float(context["Omega_r0"]),
            places=15,
        )
        present_total = (
            context["Omega_b0"]
            + context["Omega_c0"]
            + context["Omega_nu_massive0"]
            + context["Omega_gamma0"]
            + context["Omega_nu_massless0"]
            + context["Omega_de0"]
            + context["Omega_k0"]
        )
        self.assertAlmostEqual(float(present_total), 1.0, places=12)
        self.assertAlmostEqual(
            float(context["H"][-1]),
            float(plugin.INITIAL_GUESSES[0]),
            places=10,
        )
        physical = cmb_background._resolve_custom_cmb_physical_parameters(
            runtime
        )
        # The declared early radiation density fixes the phase-space
        # amplitude; independent integrals determine rest and total energy.
        temperature_ev = (
            physical.Tcmb_K * (4 / 11)**(1 / 3) * Boltzmann / electron_volt
        )
        mass_ratio = (
            float(context["massive_neutrino_mass_eV"]) / temperature_ev
        )
        number_moment = quad(
            lambda momentum: momentum**2 * numpy.exp(-momentum)
            / (1 + numpy.exp(-momentum)), 0.0, numpy.inf,
        )[0]
        relativistic_moment = quad(
            lambda momentum: momentum**3 * numpy.exp(-momentum)
            / (1 + numpy.exp(-momentum)), 0.0, numpy.inf,
        )[0]
        expected_rest = (
            float(context["Omega_nu_massive_rel0"])
            * mass_ratio * number_moment / relativistic_moment
        )
        self.assertAlmostEqual(
            float(runtime["param_map"]["omnuh2"])
            / physical.hubble_ratio**2 / expected_rest,
            1.0, delta=1e-10,
        )
        # The independently planned finite q grid has its own integration
        # error; the declared normalization above is checked more tightly.
        self.assertAlmostEqual(
            float(context["Omega_nu_massive_nr0"]) / expected_rest,
            1.0, delta=1e-6,
        )
        energy_moment = quad(
            lambda momentum: (
                momentum**2 * numpy.hypot(momentum, mass_ratio)
                * numpy.exp(-momentum) / (1 + numpy.exp(-momentum))
            ),
            0.0, numpy.inf,
        )[0]
        expected_total = float(context["Omega_nu_massive_rel0"]) * (
            energy_moment / relativistic_moment
        )
        self.assertGreater(
            float(context["Omega_nu_massive0"]),
            float(context["Omega_nu_massive_nr0"]),
        )
        self.assertAlmostEqual(
            float(context["Omega_nu_massive0"]) / expected_total,
            1.0, delta=1e-6,
        )
        expected_from_rest = (
            float(context["Omega_nu_massive_nr0"])
            * energy_moment / (mass_ratio * number_moment)
        )
        self.assertAlmostEqual(
            float(context["Omega_nu_massive0"]) / expected_from_rest,
            1.0, delta=1e-9,
        )

    def test_phase_space_model_parameter_reaches_background(self) -> None:
        """A declared temperature symbol works in either parameter source."""
        source = (
            Path(__file__).resolve().parents[3]
            / "copernican/models/model_wcdm.yml"
        )
        model = yaml.safe_load(source.read_text(encoding="utf-8"))
        model["cmb"]["model_parameters"]["species_temperature_ratio"] = (
            (4.0 / 11.0) ** (1.0 / 3.0)
        )
        family = model["cmb"]["perturbations"]["hierarchy_families"]
        family["massive_neutrino"]["phase_space"]["temperature_ratio"] = (
            "species_temperature_ratio"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model_custom.yml"
            path.write_text(yaml.safe_dump(model), encoding="utf-8")
            cached = model_spec_validator.validate_and_cache_model(
                path, folder
            )
            functions, parsed = model_coder.generate_callables(cached)
        plugin = model_plugin_validation.build_plugin(parsed, functions)
        baseline = self._build_plugin("model_wcdm.yml")
        epochs = numpy.asarray((0.001, 0.01, 1.0))
        histories = []
        for current in (plugin, baseline):
            runtime = current.get_cmb_declared_runtime(current.INITIAL_GUESSES)
            histories.append(
                cmb_background._resolve_declared_background_context(
                    runtime, a_values=epochs, z_values=1.0 / epochs - 1.0
                )["H"]
            )
        numpy.testing.assert_allclose(histories[0], histories[1], rtol=1e-12)
        changed = dict(plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES))
        changed["model_parameters"] = dict(changed["model_parameters"])
        changed["model_parameters"]["species_temperature_ratio"] *= 1.2
        changed_history = cmb_background._resolve_declared_background_context(
            changed, a_values=epochs, z_values=1.0 / epochs - 1.0
        )["H"]
        self.assertGreater(
            float(numpy.max(numpy.abs(changed_history - histories[0]))), 1.0
        )

    def test_lcdm_mnu_zero_mass_limit_remains_finite(self) -> None:
        """The q-resolved massless limit must not create a singular H(a)."""

        plugin = self._build_plugin("model_lcdm_mnu.yml")
        scale_factors = numpy.asarray((1.0e-6, 1.0e-3, 1.0e-2, 1.0))
        zero_mass_context = None
        near_zero_mass_context = None
        for sum_mnu in (0.0, 1.0e-8, 0.06):
            values = list(plugin.INITIAL_GUESSES)
            values[5] = sum_mnu
            runtime = plugin.get_cmb_declared_runtime(tuple(values))
            context = cmb_background._resolve_declared_background_context(
                runtime,
                a_values=scale_factors,
                z_values=1.0 / scale_factors - 1.0,
            )
            self.assertTrue(numpy.all(numpy.isfinite(context["H"])))
            self.assertTrue(numpy.all(context["H"] > 0.0))
            if sum_mnu == 0.0:
                zero_mass_context = context
            elif sum_mnu == 1.0e-8:
                near_zero_mass_context = context
        self.assertIsNotNone(zero_mass_context)
        self.assertIsNotNone(near_zero_mass_context)
        numpy.testing.assert_allclose(
            zero_mass_context["H"], near_zero_mass_context["H"], rtol=1e-6
        )
        self.assertAlmostEqual(
            float(zero_mass_context["Omega_nu_massive0"]),
            float(zero_mass_context["Omega_nu_massive_rel0"]),
            places=15,
        )

    def test_dark_energy_kinetic_amplitude_tracks_photon_density(self) -> None:
        """Photon changes preserve both matter and radiation splits."""
        for filename in ("model_wcdm.yml", "model_w0wa.yml"):
            plugin = self._build_plugin(filename)
            for multiplier in (0.8, 1.2):
                with self.subTest(model=filename, multiplier=multiplier):
                    values = list(plugin.INITIAL_GUESSES)
                    names = list(plugin.PARAMETER_NAMES)
                    values[names.index("Omega_gamma")] *= multiplier
                    runtime = plugin.get_cmb_declared_runtime(values)
                    context = (
                        cmb_background._resolve_declared_background_context(
                            runtime, a_values=1.0, z_values=0.0
                        )
                    )
                    neff = values[names.index("Neff")]
                    expected_rel = (
                        0.22710731766 * values[names.index("Omega_gamma")]
                        * min(neff, 3.0)
                    )
                    self.assertAlmostEqual(
                        context["Omega_nu_massive_rel0"], expected_rel,
                        places=15,
                    )
                    self.assertAlmostEqual(
                        context["Omega_b0"] + context["Omega_c0"]
                        + context["Omega_nu_massive_nr0"],
                        values[names.index("Omega_m0")], delta=1e-8,
                    )

    def test_lcdm_mnu_low_neff_does_not_overcount_neutrinos(self) -> None:
        """Low ``N_eff`` must allocate the available species only once."""

        plugin = self._build_plugin("model_lcdm_mnu.yml")
        values = list(plugin.INITIAL_GUESSES)
        values[4] = 2.5
        values[5] = 0.0
        runtime = plugin.get_cmb_declared_runtime(tuple(values))
        physical = cmb_background._resolve_custom_cmb_physical_parameters(
            runtime
        )
        context = cmb_background._resolve_declared_background_context(
            runtime,
            a_values=numpy.asarray((1.0e-6, 1.0)),
            z_values=numpy.asarray((1.0e6 - 1.0, 0.0)),
        )
        momentum = evolution._declared_momentum_grid_context(
            runtime["perturbation_data"],
            model_parameters=cmb_background._momentum_model_parameters(
                runtime
            ),
            physical_params=physical,
            scale_factor=numpy.asarray((1.0e-6, 1.0)),
        )
        neutrino_total = float(context["Omega_nu0"])
        self.assertGreater(neutrino_total, 0.0)
        self.assertGreaterEqual(
            float(context["Omega_nu_massless0"]),
            0.0,
        )
        self.assertLessEqual(
            float(context["Omega_nu_massive_rel0"]),
            neutrino_total,
        )
        self.assertAlmostEqual(
            float(
                context["Omega_nu_massless0"]
                + context["Omega_nu_massive_rel0"]
            ),
            neutrino_total,
            places=15,
        )
        numpy.testing.assert_allclose(
            numpy.asarray(momentum["massive_neutrino_density_fraction"])[-1],
            neutrino_total,
            rtol=1.0e-10,
            atol=1.0e-30,
        )
        self.assertAlmostEqual(
            float(momentum["massive_neutrino_density_fraction"][0])
            * 1.0e-24,
            neutrino_total,
            delta=neutrino_total * 1.0e-10,
        )

    def test_lcdm_mnu_mass_neff_matrix_closes_q_background(self) -> None:
        """Mass and ``N_eff`` anchors preserve q-density closure."""

        plugin = self._build_plugin("model_lcdm_mnu.yml")
        for neff in (2.5, 3.046, 3.5):
            for sum_mnu in (0.0, 0.06, 0.15, 0.30):
                with self.subTest(neff=neff, sum_mnu=sum_mnu):
                    values = list(plugin.INITIAL_GUESSES)
                    values[4] = neff
                    values[5] = sum_mnu
                    runtime = plugin.get_cmb_declared_runtime(tuple(values))
                    physical = (
                        cmb_background._resolve_custom_cmb_physical_parameters(
                            runtime
                        )
                    )
                    context = (
                        cmb_background._resolve_declared_background_context(
                            runtime,
                            a_values=numpy.asarray((1.0e-6, 1.0)),
                            z_values=numpy.asarray((1.0e6 - 1.0, 0.0)),
                        )
                    )
                    momentum = evolution._declared_momentum_grid_context(
                        runtime["perturbation_data"],
                        model_parameters=(
                            cmb_background._momentum_model_parameters(runtime)
                        ),
                        physical_params=physical,
                        scale_factor=numpy.asarray((1.0e-6, 1.0)),
                    )
                    for key in (
                        "Omega_nu_massless0",
                        "Omega_nu_massive_rel0",
                        "Omega_nu_massive_nr0",
                        "Omega_nu_massive0",
                    ):
                        self.assertTrue(numpy.isfinite(float(context[key])))
                    self.assertGreaterEqual(
                        float(context["Omega_nu_massless0"]),
                        0.0,
                    )
                    self.assertLessEqual(
                        float(context["Omega_nu_massive_rel0"]),
                        float(context["Omega_nu0"]) + 1.0e-30,
                    )
                    self.assertAlmostEqual(
                        float(
                            context["Omega_nu_massless0"]
                            + context["Omega_nu_massive_rel0"]
                        ),
                        float(context["Omega_nu0"]),
                        places=15,
                    )
                    self.assertTrue(
                        numpy.all(
                            numpy.isfinite(
                                momentum[
                                    "massive_neutrino_density_fraction"
                                ]
                            )
                        )
                    )
                    self.assertAlmostEqual(
                        float(
                            momentum[
                                "massive_neutrino_density_fraction"
                            ][-1]
                        ),
                        float(context["Omega_nu_massive0"]),
                        places=12,
                    )

    def test_engine_background_records_drag_and_refinement_evidence(self):
        """Production backgrounds expose automatic drag/refinement evidence."""

        for model_name in (
            "model_lcdm.yml",
            "model_lcdm_mnu.yml",
            "model_qrsf.yml",
        ):
            with self.subTest(model_name=model_name):
                plugin = self._build_plugin(model_name)
                runtime = plugin.get_cmb_declared_runtime(
                    plugin.INITIAL_GUESSES
                )
                physical = (
                    cmb_background._resolve_custom_cmb_physical_parameters(
                        runtime
                    )
                )
                numerics = cmb_background._resolve_custom_cmb_numerics(
                    runtime
                )
                cache.clear_cmb_caches()
                resolved = cmb_background._build_custom_cmb_background(
                    runtime,
                    physical,
                    numerics,
                )
                evidence = resolved.resolution_evidence
                refinement = evidence["refinement"]
                self.assertTrue(refinement["converged"])
                self.assertGreater(
                    refinement["fine_eta_nodes"],
                    refinement["coarse_eta_nodes"],
                )
                self.assertGreater(resolved.drag_sound_horizon_mpc, 0.0)
                self.assertGreater(resolved.drag_redshift, 0.0)
                self.assertEqual(
                    evidence["drag_transition"],
                    "remaining_optical_depth_unity",
                )

    def test_engine_background_continues_measured_refinement_ladder(self):
        """Unresolved first refinements continue until the bound is met."""

        def fake_background(_contract, _physical, numerics, **_kwargs):
            """Return a history whose error decreases with node count."""

            node_count = float(numerics.eta_sample_count)
            value = 1.0 + 1.0 / node_count

            def history(eta):
                """Return one node-count-dependent constant history."""

                return numpy.full_like(eta, value, dtype=float)

            return SimpleNamespace(
                a_grid=numpy.asarray([1.0e-8, 1.0]),
                eta_of_a=lambda values: numpy.asarray(values, dtype=float),
                eta0=value,
                sound_horizon_mpc=value,
                drag_sound_horizon_mpc=value,
                drag_redshift=value,
                visibility_of_eta=history,
                x_e_of_eta=history,
                resolution_evidence={},
            )

        contract = {
            "perturbations": {
                "accuracy_controls": {
                    "accuracy_tier": "final",
                    "background_refinement_factor": 2,
                    "background_refinement_tolerance": 1.0e-2,
                    "background_refinement_max_attempts": 4,
                }
            }
        }
        numerics = cmb_background._CustomCMBNumerics(
            eta_sample_count=8,
            evolution_eta_sample_count=8,
        )
        cached_backgrounds = []
        with mock.patch.object(
            cmb_background,
            "_build_custom_cmb_background_impl",
            side_effect=fake_background,
        ), mock.patch.object(
            cmb_background.cache,
            "set_cmb_background",
            side_effect=lambda _key, value: cached_backgrounds.append(value),
        ), mock.patch.object(
            cmb_background,
            "_get_cached_custom_cmb_background",
            side_effect=lambda _key: cached_backgrounds[-1],
        ), mock.patch.object(
            cmb_background,
            "_custom_cmb_background_cache_key",
            return_value="test-background",
        ):
            resolved = cmb_background._build_custom_cmb_background(
                contract,
                SimpleNamespace(),
                numerics,
            )

        refinement = resolved.resolution_evidence["refinement"]
        self.assertTrue(refinement["converged"])
        self.assertEqual(refinement["attempt_count"], 4)
        self.assertEqual(refinement["fine_eta_nodes"], 128)
        self.assertEqual(
            [attempt["fine_eta_nodes"] for attempt in refinement["attempts"]],
            [16, 32, 64, 128],
        )

    def test_massive_background_retains_q_density_and_pressure_histories(self):
        """Massive background products retain the perturbation q moments."""

        plugin = self._build_plugin("model_lcdm_mnu.yml")
        runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        physical = cmb_background._resolve_custom_cmb_physical_parameters(
            runtime
        )
        numerics = cmb_background._resolve_custom_cmb_numerics(runtime)
        cache.clear_cmb_caches()
        resolved = cmb_background._build_custom_cmb_background(
            runtime,
            physical,
            numerics,
        )
        density = resolved.massive_neutrino_density_grid
        pressure = resolved.massive_neutrino_pressure_grid
        self.assertIsNotNone(density)
        self.assertIsNotNone(pressure)
        self.assertEqual(density.shape, resolved.a_grid.shape)
        self.assertEqual(pressure.shape, resolved.a_grid.shape)
        self.assertTrue(numpy.all(numpy.isfinite(density)))
        self.assertTrue(numpy.all(numpy.isfinite(pressure)))
        self.assertTrue(numpy.all(density >= 0.0))
        self.assertTrue(numpy.all(pressure >= 0.0))
        self.assertGreater(float(density[-1]), 0.0)
        self.assertLess(float(pressure[-1]), float(density[-1]))

    def test_lcdm_mnu_declared_surfaces_are_finite(self) -> None:
        """The massive-neutrino route must emit every declared surface."""

        source_path = (
            Path(__file__).resolve().parents[3]
            / "copernican"
            / "models"
            / "model_lcdm_mnu.yml"
        )
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        numerical, perturbation_numerics, controls = (
            _legacy_numerical_test_blocks(model_data)
        )
        for numerics in (numerical, perturbation_numerics):
            numerics.update(
                {
                    "ell_min": 2,
                    "ell_max": 20,
                    "k_min": 1.0e-4,
                    "k_max": 2.0e-2,
                    "k_sample_count": 4,
                    "eta_sample_count": 48,
                    "source_grid_multiplier": 1,
                    "a_min": 1.0e-3,
                    "initial_redshift": 99.0,
                }
            )
        controls["minimum_k_sample_count"] = 1
        controls["scalar_reference_ells"] = [2, 20]
        plugin = _build_legacy_test_plugin(source_path, model_data)
        ells = numpy.arange(2, 21, dtype=int)
        spectra = cmb.compute_cmb_spectrum_cached(
            plugin,
            plugin.INITIAL_GUESSES,
            ells,
            spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
        )
        self.assertEqual(
            set(spectra),
            {"TT", "TE", "EE", "BB", "PP", "TP", "EP"},
        )
        for values in spectra.values():
            self.assertEqual(values.shape, ells.shape)
            self.assertTrue(numpy.all(numpy.isfinite(values)))

    @staticmethod
    def _build_low_resolution_dark_energy_plugin(model_name: str):
        """Build a wCDM-family model on a deterministic small grid."""

        source_path = (
            Path(__file__).resolve().parents[3]
            / "copernican"
            / "models"
            / model_name
        )
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        numerical, perturbation_numerics, controls = (
            _legacy_numerical_test_blocks(model_data)
        )
        for numerics in (numerical, perturbation_numerics):
            numerics.update(
                {
                    "ell_min": 2,
                    "ell_max": 20,
                    "k_min": 1.0e-4,
                    "k_max": 2.0e-2,
                    "k_sample_count": 4,
                    "eta_sample_count": 48,
                    "source_grid_multiplier": 1,
                    "a_min": 1.0e-3,
                    "initial_redshift": 99.0,
                }
            )
        controls["minimum_k_sample_count"] = 1
        controls["scalar_reference_ells"] = [2, 20]
        plugin = _build_legacy_test_plugin(source_path, model_data)
        plugin.MODEL_FILENAME = source_path.name
        return plugin

    def test_dark_energy_background_closes_and_has_standard_limit(
        self,
    ) -> None:
        """wCDM and CPL backgrounds close and share their Λ limit."""

        scale_factors = numpy.asarray((1.0e-3, 1.0e-2, 0.1, 0.5, 1.0))
        contexts = {}
        for model_name in ("model_wcdm.yml", "model_w0wa.yml"):
            plugin = self._build_low_resolution_dark_energy_plugin(model_name)
            runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
            context = cmb_background._resolve_declared_background_context(
                runtime,
                a_values=scale_factors,
                z_values=1.0 / scale_factors - 1.0,
            )
            contexts[model_name] = context
            for name in (
                "H",
                "Omega_r0",
                "Omega_nu_massive0",
                "Omega_de0",
                "dark_energy_density_factor",
            ):
                self.assertTrue(numpy.all(numpy.isfinite(context[name])), name)
            self.assertTrue(numpy.all(context["H"] > 0.0))
            present_total = (
                context["Omega_b0"]
                + context["Omega_c0"]
                + context["Omega_nu_massive0"]
                + context["Omega_gamma0"]
                + context["Omega_nu_massless0"]
                + context["Omega_de0"]
                + context["Omega_k0"]
            )
            self.assertAlmostEqual(float(present_total), 1.0, places=12)
            self.assertAlmostEqual(
                float(context["H"][-1]),
                float(plugin.INITIAL_GUESSES[0]),
                places=10,
            )

        numpy.testing.assert_allclose(
            contexts["model_wcdm.yml"]["H"],
            contexts["model_w0wa.yml"]["H"],
            rtol=1.0e-12,
            atol=1.0e-8,
        )

        wcdm = self._build_low_resolution_dark_energy_plugin("model_wcdm.yml")
        changed = list(wcdm.INITIAL_GUESSES)
        changed[6] = -0.7
        changed_runtime = wcdm.get_cmb_declared_runtime(tuple(changed))
        changed_context = cmb_background._resolve_declared_background_context(
            changed_runtime,
            a_values=scale_factors,
            z_values=1.0 / scale_factors - 1.0,
        )
        self.assertFalse(
            numpy.allclose(
                changed_context["H"],
                contexts["model_wcdm.yml"]["H"],
                rtol=1.0e-12,
                atol=1.0e-8,
            )
        )

    def test_dark_energy_models_emit_finite_declared_surfaces(self) -> None:
        """wCDM and CPL routes emit all declared finite surfaces."""

        ell_grid = numpy.asarray([2, 5, 10, 20], dtype=int)
        for model_name, parameter_index, delta in (
            ("model_wcdm.yml", 6, 0.2),
            ("model_w0wa.yml", 7, 0.5),
        ):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                baseline = cmb.compute_cmb_spectrum_cached(
                    plugin,
                    plugin.INITIAL_GUESSES,
                    ell_grid,
                    spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
                )
                changed = list(plugin.INITIAL_GUESSES)
                changed[parameter_index] += delta
                response = cmb.compute_cmb_spectrum_cached(
                    plugin,
                    tuple(changed),
                    ell_grid,
                    spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
                )
                expected = {"TT", "TE", "EE", "BB", "PP", "TP", "EP"}
                self.assertEqual(set(baseline), expected)
                self.assertEqual(set(response), expected)
                for values in baseline.values():
                    self.assertEqual(values.shape, ell_grid.shape)
                    self.assertTrue(numpy.all(numpy.isfinite(values)))
                self.assertFalse(
                    numpy.allclose(
                        baseline["TT"],
                        response["TT"],
                        rtol=1.0e-12,
                        atol=0.0,
                    )
                )

    def test_dark_energy_contract_declares_conserved_ppf_closure(
        self,
    ) -> None:
        """The analytic background and PPF perturbation are explicit."""

        scale_factors = numpy.asarray((1.0e-3, 0.01, 0.1, 1.0))
        for model_name in ("model_wcdm.yml", "model_w0wa.yml"):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                perturbations = plugin.get_cmb_perturbation_data(
                    plugin.INITIAL_GUESSES
                )
                dark_energy = perturbations.species["dark_energy"]
                self.assertIsNone(dark_energy.hierarchy_family)
                self.assertEqual(dark_energy.background_reference, "Omega_de0")
                self.assertEqual(dark_energy.anisotropic_stress, "zero")
                self.assertEqual(dark_energy.sound_speed, "1.0")
                self.assertEqual(dark_energy.scalar_closure["kind"], "ppf")
                self.assertIn("ppf_gamma", perturbations.variables)
                self.assertIn("evolve_ppf_gamma", perturbations.equations)
                runtime = plugin.get_cmb_declared_runtime(
                    plugin.INITIAL_GUESSES
                )
                context = cmb_background._resolve_declared_background_context(
                    runtime,
                    a_values=scale_factors,
                    z_values=1.0 / scale_factors - 1.0,
                )
                audit = cmb_background._audit_declared_dark_energy_background(
                    context,
                    scale_factor=scale_factors,
                )
                self.assertTrue(audit["declared"])
                self.assertEqual(audit["treatment"], "smooth_background")
                self.assertLessEqual(
                    audit["density_factor_max_relative_error"],
                    1.0e-12,
                )
                self.assertLessEqual(
                    audit["pressure_factor_max_relative_error"],
                    1.0e-12,
                )
                self.assertAlmostEqual(
                    audit["density_factor_at_present"],
                    1.0,
                    places=12,
                )

    def test_qauc_qrsf_backgrounds_close_at_present(self) -> None:
        """Modified backgrounds stay normalized and neutrino-consistent."""

        scale_factors = numpy.asarray((1.0e-3, 1.0e-2, 0.1, 1.0))
        for model_name in ("model_qauc.yml", "model_qrsf.yml"):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                runtime = plugin.get_cmb_declared_runtime(
                    plugin.INITIAL_GUESSES
                )
                context = cmb_background._resolve_declared_background_context(
                    runtime,
                    a_values=scale_factors,
                    z_values=1.0 / scale_factors - 1.0,
                )
                self.assertTrue(numpy.all(numpy.isfinite(context["H"])))
                self.assertTrue(numpy.all(context["H"] > 0.0))
                self.assertAlmostEqual(
                    float(context["H"][-1]),
                    float(plugin.INITIAL_GUESSES[0]),
                    places=10,
                )
                self.assertAlmostEqual(
                    float(
                        context["Omega_nu_massless0"]
                        + context["Omega_nu_massive_rel0"]
                    ),
                    float(context["Omega_nu0"]),
                    places=15,
                )
                audit = cmb_background._audit_modified_model_background(
                    context,
                    scale_factor=scale_factors,
                )
                self.assertIn(
                    "qauc" if model_name == "model_qauc.yml" else "qrsf",
                    audit,
                )
                if model_name == "model_qauc.yml":
                    self.assertAlmostEqual(
                        float(context["qauc_dark_energy_factor"][-1]),
                        1.0,
                        places=12,
                    )
                    present_total = (
                        context["Omega_b0"]
                        + context["Omega_c0"]
                        + context["Omega_nu_massive0"]
                        + context["Omega_gamma0"]
                        + context["Omega_nu_massless0"]
                        + context["Omega_de0"]
                        + context["Omega_k0"]
                    )
                    self.assertAlmostEqual(
                        float(present_total),
                        1.0,
                        places=12,
                    )
                else:
                    self.assertTrue(
                        numpy.all(
                            context["qrsf_matter_factor"] > 0.0
                        )
                    )
                    self.assertGreater(
                        float(context["qrsf_background_normalization"]),
                        0.0,
                    )
                    self.assertAlmostEqual(
                        float(context["Omega_de0"]),
                        float(
                            context["Omega_rel0"]
                            * context["qrsf_density_normalization"]
                        ),
                        places=12,
                    )

    def test_qauc_qrsf_parameter_responses_are_not_lcdm_surrogates(
        self,
    ) -> None:
        """Modified-theory controls change their declared H(a) histories."""

        scale_factors = numpy.asarray((1.0e-3, 0.01, 0.1, 1.0))
        for model_name, parameter_index, delta in (
            ("model_qauc.yml", 7, 0.1),
            ("model_qrsf.yml", 5, 0.2),
        ):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                baseline_runtime = plugin.get_cmb_declared_runtime(
                    plugin.INITIAL_GUESSES
                )
                baseline = cmb_background._resolve_declared_background_context(
                    baseline_runtime,
                    a_values=scale_factors,
                    z_values=1.0 / scale_factors - 1.0,
                )
                changed = list(plugin.INITIAL_GUESSES)
                changed[parameter_index] += delta
                changed_runtime = plugin.get_cmb_declared_runtime(
                    tuple(changed)
                )
                response = cmb_background._resolve_declared_background_context(
                    changed_runtime,
                    a_values=scale_factors,
                    z_values=1.0 / scale_factors - 1.0,
                )
                self.assertFalse(
                    numpy.allclose(
                        baseline["H"],
                        response["H"],
                        rtol=1.0e-12,
                        atol=1.0e-8,
                    )
                )

    def test_qauc_qrsf_emit_finite_declared_surfaces(self) -> None:
        """QAUC and QRSF routes emit every declared scalar surface."""

        ell_grid = numpy.asarray([2, 5, 10, 20], dtype=int)
        expected = {"TT", "TE", "EE", "BB", "PP", "TP", "EP"}
        for model_name in ("model_qauc.yml", "model_qrsf.yml"):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                spectra = cmb.compute_cmb_spectrum_cached(
                    plugin,
                    plugin.INITIAL_GUESSES,
                    ell_grid,
                    spectra=tuple(sorted(expected)),
                )
                self.assertEqual(set(spectra), expected)
                for values in spectra.values():
                    self.assertEqual(values.shape, ell_grid.shape)
                    self.assertTrue(numpy.all(numpy.isfinite(values)))

    def test_tog_torg_backgrounds_close_at_present(self) -> None:
        """TOG and TORG preserve their relational present-day closures."""

        scale_factors = numpy.asarray((1.0e-3, 1.0e-2, 0.1, 1.0))
        for model_name in ("model_tog.yml", "model_torg.yml"):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                runtime = plugin.get_cmb_declared_runtime(
                    plugin.INITIAL_GUESSES
                )
                context = cmb_background._resolve_declared_background_context(
                    runtime,
                    a_values=scale_factors,
                    z_values=1.0 / scale_factors - 1.0,
                )
                self.assertTrue(numpy.all(numpy.isfinite(context["H"])))
                self.assertTrue(numpy.all(context["H"] > 0.0))
                self.assertAlmostEqual(
                    float(context["H"][-1]),
                    float(plugin.INITIAL_GUESSES[0]),
                    places=10,
                )
                self.assertAlmostEqual(
                    float(
                        context["Omega_nu_massless0"]
                        + context["Omega_nu_massive_rel0"]
                    ),
                    float(context["Omega_nu0"]),
                    places=15,
                )
                audit = cmb_background._audit_modified_model_background(
                    context,
                    scale_factor=scale_factors,
                )
                self.assertIn(
                    "tog" if model_name == "model_tog.yml" else "torg",
                    audit,
                )
                if model_name == "model_tog.yml":
                    present_total = (
                        context["Omega_b0"]
                        + context["Omega_c0"]
                        + context["Omega_nu_massive0"]
                        + context["Omega_gamma0"]
                        + context["Omega_nu_massless0"]
                        + context["Omega_de0"]
                        + context["Omega_k0"]
                    )
                else:
                    present_total = (
                        context["Omega_b0"]
                        * context["torg_matter_factor_today"]
                        + context["Omega_nu_massive0"]
                        + context["Omega_gamma0"]
                        + context["Omega_rel0"]
                        + context["Omega_nu_massless0"]
                        + context["Omega_de0"]
                        + context["Omega_k0"]
                    )
                self.assertAlmostEqual(
                    float(present_total),
                    1.0,
                    places=12,
                )

    def test_tog_torg_emit_finite_declared_surfaces(self) -> None:
        """TOG and TORG routes emit every declared scalar surface."""

        ell_grid = numpy.asarray([2, 5, 10, 20], dtype=int)
        expected = {"TT", "TE", "EE", "BB", "PP", "TP", "EP"}
        for model_name in ("model_tog.yml", "model_torg.yml"):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                spectra = cmb.compute_cmb_spectrum_cached(
                    plugin,
                    plugin.INITIAL_GUESSES,
                    ell_grid,
                    spectra=tuple(sorted(expected)),
                )
                self.assertEqual(set(spectra), expected)
                for values in spectra.values():
                    self.assertEqual(values.shape, ell_grid.shape)
                    self.assertTrue(numpy.all(numpy.isfinite(values)))

    def test_tog_torg_keep_explicit_gauge_and_source_contracts(self) -> None:
        """Relational models retain both gauge routes and source metadata."""

        for model_name in ("model_tog.yml", "model_torg.yml"):
            with self.subTest(model_name=model_name):
                plugin = self._build_low_resolution_dark_energy_plugin(
                    model_name
                )
                perturbations = plugin.get_cmb_perturbation_data(
                    plugin.INITIAL_GUESSES
                )
                scalar = perturbations.sectors["scalar"]
                self.assertIn("conformal_newtonian", scalar.supported_gauges)
                self.assertIn("synchronous", scalar.supported_gauges)
                summary = perturbations.manifest_summary
                self.assertEqual(
                    summary["execution_route"]["solver_id"],
                    CCMBS_ID,
                )
                self.assertTrue(summary["source_names"])

    @staticmethod
    def _build_low_resolution_usmf2_plugin(
        eta_sample_count: int = 32,
        *,
        k_sample_count: int = 3,
        production_enabled: bool = False,
    ):
        """Build USMF2 with a small deterministic grid for contract tests."""

        repo_root = Path(__file__).resolve().parents[3]
        source_path = repo_root / "copernican" / "models" / "model_usmf2.yml"
        model_data = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        numerical, perturbation_numerics, controls = (
            _legacy_numerical_test_blocks(model_data)
        )
        for control_block in (numerical, perturbation_numerics):
            control_block.update(
                {
                    "ell_min": 2,
                    "ell_max": 20,
                    "k_min": 1.0e-4,
                    "k_max": 2.0e-2,
                    "k_sample_count": k_sample_count,
                    "eta_sample_count": eta_sample_count,
                    "source_grid_multiplier": 1,
                    "a_min": 1.0e-2,
                    "initial_redshift": 99.0,
                }
            )
        controls["scalar_reference_ells"] = [2, 20]
        controls["minimum_k_sample_count"] = 1
        controls.setdefault("production_scalar_convergence", {})[
            "enabled"
        ] = production_enabled
        plugin = _build_legacy_test_plugin(source_path, model_data)
        plugin.MODEL_FILENAME = source_path.name
        return plugin

    def test_usmf2_declared_spectra_are_finite_and_responsive(self) -> None:
        """USMF2 spectra must be finite and respond to a model parameter."""

        plugin = self._build_low_resolution_usmf2_plugin()
        ell_grid = numpy.asarray([2, 8, 20], dtype=int)
        baseline = cmb.compute_cmb_spectrum_cached(
            plugin,
            plugin.INITIAL_GUESSES,
            ell_grid,
            spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
        )
        changed = list(plugin.INITIAL_GUESSES)
        changed[1] += 0.1
        response = cmb.compute_cmb_spectrum_cached(
            plugin,
            tuple(changed),
            ell_grid,
            spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
        )
        self.assertEqual(
            set(baseline),
            {"TT", "TE", "EE", "BB", "PP", "TP", "EP"},
        )
        for values in baseline.values():
            self.assertEqual(values.shape, ell_grid.shape)
            self.assertTrue(numpy.all(numpy.isfinite(values)))
        self.assertFalse(
            numpy.allclose(
                baseline["TT"],
                response["TT"],
                rtol=1.0e-12,
                atol=0.0,
            )
        )

    def test_usmf2_background_contract_is_closed(self) -> None:
        """USMF2 keeps its declared shrinking background self-consistent."""

        plugin = self._build_low_resolution_usmf2_plugin()
        scale_factors = numpy.asarray((1.0e-4, 1.0e-3, 0.1, 1.0))
        runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        context = cmb_background._resolve_declared_background_context(
            runtime,
            a_values=scale_factors,
            z_values=1.0 / scale_factors - 1.0,
        )
        audit = cmb_background._audit_modified_model_background(
            context,
            scale_factor=scale_factors,
        )
        self.assertIn("usmf2", audit)
        self.assertLessEqual(audit["usmf2"]["h_max_relative_error"], 1.0e-10)
        self.assertAlmostEqual(
            float(context["Omega_r0"]),
            float(context["Omega_gamma0"] + context["Omega_nu0"]),
            places=15,
        )
        self.assertAlmostEqual(
            float(context["Omega_m0"]),
            float(context["Omega_b0"]),
            places=15,
        )

    def test_usmf2_graph_exposes_physical_closures(self) -> None:
        """USMF2 exposes every state, closure, collision, and source route."""

        plugin = self._build_low_resolution_usmf2_plugin()
        perturbation_data = plugin.get_cmb_perturbation_data(
            plugin.INITIAL_GUESSES
        )
        self.assertEqual(
            set(perturbation_data.equations),
            {
                "baryon_density_evolution",
                "baryon_velocity_evolution",
                "neutrino_density_evolution",
                "neutrino_shear_evolution",
                "neutrino_velocity_evolution",
                "photon_dipole_evolution",
                "photon_monopole_evolution",
                "photon_quadrupole_evolution",
                "polarization_b_mode_evolution",
                "shrink_field_evolution",
                "shrink_rate_evolution",
            },
        )
        self.assertEqual(
            set(perturbation_data.constraints),
            {"shrink_metric_constraint"},
        )
        self.assertEqual(
            set(perturbation_data.closures),
            {
                "neutrino_octopole_truncation",
                "photon_octopole_truncation",
                "polarization_quadrupole_closure",
                "zero_scalar_shear",
            },
        )
        self.assertEqual(
            set(perturbation_data.collision_operators),
            {"baryon_thomson_drag", "thomson_drag"},
        )
        self.assertTrue(
            {
                "temperature_monopole_source",
                "temperature_doppler_source",
                "temperature_isw_source",
                "polarization_e_source",
                "polarization_b_source",
                "lensing_potential_source",
            }.issubset(perturbation_data.sources)
        )

    def test_usmf2_production_k_refinement_is_recorded(self) -> None:
        """USMF2 records a converged doubled-k production comparison."""

        plugin = self._build_low_resolution_usmf2_plugin(
            k_sample_count=64,
            production_enabled=True,
        )
        cache.clear_cmb_caches()
        spectrum_data = execution._compute_custom_cmb_spectrum_data(
            plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES),
            numpy.asarray((2, 8, 20), dtype=int),
            requested_spectra=("TT", "TE", "EE", "PP"),
        )
        record = spectrum_data.runtime_envelope[
            "production_scalar_k_convergence"
        ]
        self.assertTrue(record["converged"])
        self.assertEqual(record["declared_base_count"], 64)
        self.assertEqual(record["declared_refined_count"], 128)
        self.assertGreater(record["refined_count"], record["base_count"])
        self.assertEqual(
            tuple(record["required_spectra"]),
            ("TT", "TE", "EE", "PP"),
        )

    def test_usmf2_default_declared_mode_is_finite(self) -> None:
        """The declared default history must support a finite TT mode."""

        plugin = self._build_bounded_bundled_plugin("model_usmf2.yml")
        spectra = cmb.compute_cmb_spectrum_cached(
            plugin,
            plugin.INITIAL_GUESSES,
            numpy.asarray([2], dtype=int),
            spectra=("TT",),
        )

        self.assertTrue(numpy.all(numpy.isfinite(spectra)))

    def test_usmf2_declared_history_converges_on_declared_grid(self) -> None:
        """USMF2 transfer spectra must agree across declared resolutions."""

        ell_grid = numpy.asarray([2, 8, 20], dtype=int)
        coarse_plugin = self._build_low_resolution_usmf2_plugin(
            eta_sample_count=16
        )
        coarse = cmb.compute_cmb_spectrum_cached(
            coarse_plugin,
            coarse_plugin.INITIAL_GUESSES,
            ell_grid,
            spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
        )
        reference_plugin = self._build_low_resolution_usmf2_plugin(
            eta_sample_count=32
        )
        reference = cmb.compute_cmb_spectrum_cached(
            reference_plugin,
            reference_plugin.INITIAL_GUESSES,
            ell_grid,
            spectra=("TT", "TE", "EE", "BB", "PP", "TP", "EP"),
        )

        for spectrum_name in ("TT", "TE", "EE", "BB", "PP", "TP", "EP"):
            numpy.testing.assert_allclose(
                coarse[spectrum_name],
                reference[spectrum_name],
                rtol=1.0e-8,
                atol=1.0e-12,
            )

    def test_declared_lcdm_declares_compiled_scalar_graph(self) -> None:
        """The artifact must compile a declared graph with declared outputs."""

        plugin = self._build_plugin()
        perturbation_data = plugin.get_cmb_perturbation_data(
            plugin.INITIAL_GUESSES
        )
        summary = perturbation_data.manifest_summary
        route = summary["execution_route"]

        self.assertFalse(hasattr(plugin, "CMB_PERTURBATION_STANDARD"))
        self.assertEqual(route["solver_id"], CCMBS_ID)
        self.assertTrue(route["ready"])
        self.assertIn("evolve_theta_gamma0", summary["equation_names"])
        self.assertIn(
            "adiabatic_scalar", summary["initial_condition_family_names"]
        )
        self.assertEqual(
            set(summary["angular_power_spectrum_targets"]),
            {"TT", "TE", "EE", "BB", "PP", "TP", "EP"},
        )

    def test_declared_lcdm_declared_spectra_are_finite(self) -> None:
        """Declared LCDM spectra must execute without an external solver."""

        plugin = self._build_bounded_bundled_plugin("model_lcdm.yml")
        ell_grid = numpy.asarray([2, 10, 20], dtype=int)
        spectra = cmb.compute_cmb_spectrum_cached(
            plugin,
            plugin.INITIAL_GUESSES,
            ell_grid,
            spectra=("TT", "TE", "EE", "PP", "TP", "EP"),
        )

        self.assertEqual(
            set(spectra),
            {"TT", "TE", "EE", "PP", "TP", "EP"},
        )
        for values in spectra.values():
            self.assertEqual(values.shape, ell_grid.shape)
            self.assertTrue(numpy.all(numpy.isfinite(values)))

    def test_lcdm_and_torg_enforce_reference_scalar_constraints(self) -> None:
        """Reference histories retain declared scalar closure evidence."""

        for model_name in ("model_lcdm.yml", "model_torg.yml"):
            plugin = self._build_bounded_bundled_plugin(model_name)
            boundary_parameters = list(plugin.INITIAL_GUESSES)
            boundary_parameters[0] = 50.0
            for point_name, parameters in (
                ("interior", plugin.INITIAL_GUESSES),
                ("lower_hubble_boundary", tuple(boundary_parameters)),
            ):
                with self.subTest(
                    model_name=model_name,
                    point=point_name,
                ):
                    spectrum_data = (
                        execution._compute_custom_cmb_spectrum_data(
                            plugin.get_cmb_declared_runtime(parameters),
                            numpy.asarray((2, 10, 20), dtype=int),
                            requested_spectra=("TT",),
                        )
                    )
                    self.assertTrue(
                        numpy.all(
                            numpy.isfinite(spectrum_data.spectra["TT"])
                        )
                    )
                    diagnostics = spectrum_data.runtime_envelope[
                        "scalar_constraint_diagnostics"
                    ]
                    self.assertEqual(
                        set(diagnostics),
                        {
                            "einstein_energy_residual",
                            "einstein_momentum_residual",
                            "einstein_shear_residual",
                        },
                    )
                    for metrics in diagnostics.values():
                        self.assertTrue(metrics["enforced"])
                        self.assertTrue(metrics["reference_resolution_met"])
                        self.assertEqual(
                            metrics["resolution_status"],
                            "reference",
                        )
                        self.assertEqual(
                            metrics["physical_judgement"],
                            "evaluated",
                        )
                        self.assertEqual(
                            metrics["normalization_source"],
                            "sum_abs_declared_einstein_terms",
                        )
                        self.assertEqual(
                            metrics["tolerance_kind"],
                            "normalized",
                        )
                        self.assertEqual(
                            metrics["tolerance_source"],
                            "accuracy_controls.scalar_constraint_tolerances",
                        )
                        self.assertGreaterEqual(
                            float(metrics["maximum_eta"]),
                            0.0,
                        )
                        self.assertTrue(metrics["normalization_terms"])
                        self.assertLessEqual(
                            float(metrics["maximum_normalized"]),
                            float(metrics["tolerance"]),
                        )
                    reconstruction = spectrum_data.runtime_envelope[
                        "scalar_constraint_projection"
                    ]
                    self.assertEqual(
                        reconstruction["method"],
                        "source_history_coupled_einstein_reconstruction",
                    )
                    self.assertEqual(int(reconstruction["mode_count"]), 0)
                    self.assertFalse(
                        spectrum_data.runtime_envelope[
                            "source_history_reconstruction_enabled"
                        ]
                    )
                    self.assertTrue(
                        spectrum_data.runtime_envelope[
                            "source_history_reconstruction_diagnostic_only"
                        ]
                    )

    def test_declared_lcdm_anchor_spectra_return_finite_spectra(
        self,
    ) -> None:
        """A bounded declared LCDM anchor request returns finite spectra."""

        plugin = self._build_bounded_bundled_plugin(
            "model_lcdm.yml",
            ell_max=40,
            k_max=2.0e-2,
            k_sample_count=1,
            eta_sample_count=48,
            evolution_eta_sample_count=32,
        )
        ell_grid = numpy.asarray((2, 20, 40), dtype=int)
        spectra = cmb.compute_cmb_spectrum_cached(
            plugin,
            plugin.INITIAL_GUESSES,
            ell_grid,
            spectra=("TT", "TE", "EE", "PP"),
            workload="fixed_parameter_diagnostic",
            diagnostic_matrix_fast_path=True,
        )
        self.assertEqual(
            set(spectra),
            {"TT", "TE", "EE", "PP"},
        )
        for values in spectra.values():
            self.assertEqual(values.shape, ell_grid.shape)
            self.assertTrue(numpy.all(numpy.isfinite(values)))

    def test_declared_lcdm_manifest_records_provenance(self) -> None:
        """A run manifest must identify declared execution and controls."""

        plugin = self._build_plugin()
        manifest = run_manifest.build_manifest(
            [(plugin, "1.0"), (plugin, "1.0")],
            SimpleNamespace(__name__="declared_test", SAMPLER_VERSION="test"),
            [],
        )
        model_entry = manifest["cmb"]["models"][0]
        route = model_entry["declared_cmb_execution"]

        self.assertEqual(
            model_entry["execution_solver"],
            CCMBS_ID,
        )
        self.assertEqual(route["solver_id"], CCMBS_ID)
        self.assertTrue(route["ready"])
        self.assertEqual(
            model_entry["declared_cmb_numerical_settings"]["ell_max"],
            2500,
        )
        numerical_envelope = model_entry["declared_cmb_numerical_envelope"]
        self.assertEqual(numerical_envelope["accuracy_tier"], "final")
        self.assertTrue(numerical_envelope["bounded"])
        self.assertEqual(
            numerical_envelope["numerical_controls"][
                "lensing_sampling_factor"
            ],
            1.4,
        )
        self.assertEqual(
            set(numerical_envelope["hierarchy_controls"]),
            {
                "massless_neutrino",
                "photon_polarization",
                "photon_temperature",
            },
        )
        self.assertEqual(
            model_entry["declared_cmb_runtime_manifest_summary"][
                "compile_diagnostics"
            ]["compiler"],
            "copernican.lib.model_coder.compile_declared_cmb_runtime",
        )

    def test_declared_lcdm_declares_converged_scalar_transfer_grid(
        self,
    ) -> None:
        """Production LCDM must not use the under-resolved 18-node grid."""

        plugin = self._build_plugin()
        runtime = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        perturbation_data = runtime["perturbation_data"]
        controls = perturbation_data.accuracy_controls
        numerics = perturbation_data.numerics

        self.assertEqual(int(controls["minimum_k_sample_count"]), 64)
        self.assertGreaterEqual(int(numerics["k_sample_count"]), 64)

    def test_explicit_public_request_keeps_production_planner_controls(
        self,
    ) -> None:
        """Explicit public ell requests must not fall back to bounded mode."""

        plugin = self._build_plugin()
        contract = plugin.get_cmb_declared_runtime(plugin.INITIAL_GUESSES)
        fake_data = cmb_background.CustomCMBSpectrumData(
            ell_grid=numpy.asarray((2, 2500), dtype=int),
            k_grid=numpy.asarray((0.1, 0.2), dtype=float),
            transfer_components={},
            spectra={"TT": numpy.asarray((1.0, 1.0))},
            spectrum_availability={"TT": "computed"},
        )
        with mock.patch.object(
            ccmbs,
            "_compute_custom_cmb_spectrum_data",
            return_value=fake_data,
        ) as execute:
            result = ccmbs._compute_declared_perturbation_spectrum_impl(
                contract,
                numpy.asarray((2, 2500), dtype=int),
                spectra=("TT",),
            )

        self.assertEqual(result.shape, (2,))
        planned = execute.call_args.args[0]
        self.assertEqual(planned["_engine_request_mode"], "production")
        self.assertEqual(
            planned["_engine_accuracy_controls"]["accuracy_tier"],
            "final",
        )
        self.assertGreater(
            float(planned["_engine_numerical_plan"]["k_max"]),
            0.30,
        )
        resolved = cmb_background._resolve_custom_cmb_numerics(planned)
        self.assertEqual(
            int(resolved.k_sample_count),
            int(planned["_engine_numerical_plan"]["k_sample_count"]),
        )


if __name__ == "__main__":
    unittest.main()
# fmt: on
