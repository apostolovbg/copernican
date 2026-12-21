r"""Declared background, recombination, and shared cache helpers."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import spherical_jn

from ....cmb_output import canonical_cmb_spectrum_name
from ....model_adapter import (
    _ALLOWED_CONSTANTS,
    _ALLOWED_MATH_FUNCS,
    FrozenMapping,
    _evaluate_safe_expression,
    _freeze_for_cache,
)
from ....perturbation_contract import (
    _evaluate_compiled_expression_noerr,
    evaluate_compiled_expression,
)
from . import cache, scaled_arithmetic
from .scalar_radau import ScalarRadau
from .time_features import _DECLARED_TIME_FEATURE_VERSION

_C_LIGHT_KM_S = 299_792.458
_CACHE_PRECISION = 15
_EVOLUTION_VALIDATION_VERSION = 1
_BESSEL_RECURRENCE_CELL_BUDGET = 8_000_000
_G_NEWTON_SI = 6.674_30e-11
_MPC_M = 3.085_677_581_491_3673e22
_PROTON_MASS_KG = 1.672_621_923_69e-27
_HYDROGEN_MASS_KG = 1.673_532_838e-27
_LEGACY_DECLARED_EVOLUTION_COORDINATES = {"eta", "tau"}
_PHYSICAL_QUANTITY_ALIASES = {
    "H0_km_s_Mpc": (
        "H0",
        "H0_km_s_Mpc",
        "expansion_rate_today",
        "hubble_constant",
        "Hubble constant",
    ),
    "hubble_ratio": (
        "h",
        "hubble_ratio",
    ),
    "Omega_b0": (
        "Omega_b",
        "Omega_b0",
        "baryon_density_fraction",
        "baryon_fraction_today",
        "omega_b",
    ),
    "ombh2": (
        "Omega_b_h2",
        "baryon_density_h2",
        "ombh2",
        "omega_b_h2",
    ),
    "rho_b0_kg_m3": (
        "baryon_mass_density_today_kg_m3",
        "baryon_rest_mass_density_today",
        "rho_b0_kg_m3",
    ),
    "n_b0_m3": (
        "baryon_number_density_today",
        "baryon_number_density_today_m3",
        "n_b0_m3",
    ),
    "n_H0_m3": (
        "hydrogen_number_density_today",
        "hydrogen_number_density_today_m3",
        "n_H0_m3",
    ),
    "Omega_c0": (
        "Omega_c",
        "Omega_c0",
        "Omega_cdm",
        "Omega_cdm0",
        "cdm_density_fraction",
        "cold_dark_matter_fraction_today",
        "omega_c",
        "omega_cdm",
    ),
    "omch2": (
        "Omega_c_h2",
        "cdm_density_h2",
        "cold_dark_matter_density_h2",
        "omch2",
        "omega_c_h2",
    ),
    "rho_c0_kg_m3": (
        "cold_dark_matter_mass_density_today_kg_m3",
        "cold_dark_matter_rest_mass_density_today",
        "rho_c0_kg_m3",
    ),
    "Tcmb_K": (
        "T_cmb",
        "Tcmb",
        "Tcmb_K",
        "cmb_temperature_K",
        "cmb_temperature_kelvin",
    ),
    "YHe": (
        "YHe",
        "Yp",
        "helium_fraction",
        "helium_mass_fraction",
    ),
    "Neff": (
        "N_eff",
        "Neff",
        "effective_neutrino_count",
    ),
    "Omega_gamma0": (
        "Omega_gamma",
        "Omega_gamma0",
        "omgamma",
        "omega_gamma",
        "photon_density_fraction",
        "photon_fraction_today",
    ),
    "Omega_nu0": (
        "Omega_nu",
        "Omega_nu0",
        "omega_nu",
        "relativistic_neutrino_density_fraction",
        "relativistic_neutrino_fraction_today",
    ),
    "Omega_r0": (
        "Omega_r",
        "Omega_r0",
        "omega_r",
        "radiation_density_fraction",
        "radiation_fraction_today",
    ),
    "Omega_k0": (
        "Omega_k",
        "Omega_k0",
        "curvature_fraction_today",
        "curvature_density_fraction",
        "omk",
        "omega_k",
    ),
    "Omega_m0": (
        "Omega_m",
        "Omega_m0",
        "matter_density_fraction",
        "matter_fraction_today",
        "omega_m",
    ),
    "Omega_de0": (
        "Omega_Lambda",
        "Omega_de",
        "Omega_de0",
        "Omega_lambda",
        "dark_energy_density_fraction",
        "dark_energy_fraction_today",
        "omega_de",
    ),
    "w0": (
        "dark_energy_eos0",
        "dark_component_eos_today",
        "dark_energy_w0",
        "equation_of_state_today",
        "w",
        "w0",
    ),
    "wa": (
        "dark_energy_eos1",
        "equation_of_state_derivative",
        "wa",
    ),
    "primordial_amplitude": (
        "A_s",
        "As",
        "primordial_amplitude",
        "primordial_power_amplitude",
        "scalar_power_amplitude",
    ),
    "primordial_spectral_index": (
        "n_s",
        "ns",
        "primordial_power_tilt",
        "primordial_spectral_index",
        "primordial_tilt",
        "scalar_tilt",
        "scalar_tilt_index",
    ),
    "tensor_to_scalar_ratio": (
        "r",
        "tensor_amplitude_ratio",
        "tensor_ratio",
        "tensor_to_scalar_ratio",
    ),
    "tensor_spectral_index": (
        "n_t",
        "nt",
        "tensor_spectral_index",
        "tensor_tilt",
    ),
    "chi": (
        "chi",
        "comoving_distance",
    ),
    "angular_diameter_distance": (
        "D_A",
        "angular_diameter_distance",
        "da",
    ),
}
_BACKGROUND_PROVENANCE_ROLE_KEYS = {
    "expansion": ("H0_km_s_Mpc", "hubble_ratio"),
    "density": (
        "Omega_b0",
        "ombh2",
        "rho_b0_kg_m3",
        "n_b0_m3",
        "n_H0_m3",
        "Omega_c0",
        "omch2",
        "rho_c0_kg_m3",
        "Omega_gamma0",
        "Omega_nu0",
        "Omega_r0",
        "Omega_m0",
        "Omega_de0",
    ),
    "pressure": ("w0",),
    "equation_of_state": ("w0", "wa"),
    "curvature": ("Omega_k0", "chi", "angular_diameter_distance"),
    "primordial": (
        "primordial_amplitude",
        "primordial_spectral_index",
        "tensor_to_scalar_ratio",
        "tensor_spectral_index",
    ),
}


def _remaining_baryon_drag_depth(
    eta: numpy.ndarray,
    opacity: numpy.ndarray,
    baryon_loading: numpy.ndarray,
) -> numpy.ndarray:
    """Integrate remaining baryon drag with R=3 rho_b/(4 rho_gamma).

    The baryon Euler rate is opacity/R. Integrating backwards from today
    retains the post-visibility tail and avoids subtracting two large early
    optical depths. Inputs use conformal Mpc and positive inverse-Mpc rates.
    """

    eta = numpy.asarray(eta, dtype=float)
    opacity = numpy.asarray(opacity, dtype=float)
    baryon_loading = numpy.asarray(baryon_loading, dtype=float)
    if (
        eta.ndim != 1
        or eta.size < 2
        or opacity.shape != eta.shape
        or baryon_loading.shape != eta.shape
        or not numpy.all(numpy.isfinite(eta))
        or not numpy.all(numpy.isfinite(opacity))
        or not numpy.all(numpy.isfinite(baryon_loading))
        or numpy.any(numpy.diff(eta) <= 0.0)
        or numpy.any(opacity < 0.0)
        or numpy.any(baryon_loading <= 0.0)
    ):
        raise ValueError("Baryon drag requires finite ordered physical grids")
    return -cumulative_trapezoid(
        (opacity / baryon_loading)[::-1], eta[::-1], initial=0.0
    )[::-1]


def _normalise_value(entry_value: Any) -> Any:
    """Return a cache-friendly representation of ``entry_value``."""

    if isinstance(entry_value, (int, float, numpy.integer, numpy.floating)):
        return float(entry_value)
    return str(entry_value)


def _normalise_items(
    param_dict: Mapping[str, Any],
) -> tuple[tuple[str, Any], ...]:
    """Convert ``param_dict`` into a deterministic tuple of items."""

    normalised: list[tuple[str, Any]] = []
    for key in sorted(param_dict):
        normalised.append((str(key), _normalise_value(param_dict[key])))
    return tuple(normalised)


def _coerce_numeric_scalar(value: Any, *, name: str) -> float:
    """Return ``value`` as a finite scalar float."""

    array_value = numpy.asarray(value, dtype=float)
    if array_value.ndim != 0:
        raise ValueError(f"{name} must evaluate to a scalar")
    scalar = float(array_value)
    if not numpy.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _coerce_numeric_array(value: Any, *, name: str) -> numpy.ndarray:
    """Return ``value`` as a finite one-dimensional array."""

    array_value = numpy.asarray(value, dtype=float)
    if array_value.ndim != 1:
        raise ValueError(f"{name} must evaluate to a one-dimensional array")
    if array_value.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not numpy.all(numpy.isfinite(array_value)):
        raise ValueError(f"{name} must contain only finite values")
    return array_value


def _get_declared_background_section(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the declared background mapping for declared CMB execution."""

    section = contract.get("background")
    if not isinstance(section, Mapping):
        raise ValueError(
            "Declared CMB declared execution requires a 'background' mapping."
        )
    derived = section.get("derived", {})
    if not isinstance(derived, Mapping):
        raise ValueError("background.derived must be a mapping.")
    recombination = section.get("recombination", {})
    if recombination is None:
        recombination = {}
    if not isinstance(recombination, Mapping):
        raise ValueError("background.recombination must be a mapping.")
    recombination_quantities = recombination.get("quantities", {})
    if recombination_quantities is None:
        recombination_quantities = {}
    if not isinstance(recombination_quantities, Mapping):
        raise ValueError(
            "background.recombination.quantities must be a mapping."
        )
    reionization = section.get("reionization", {})
    if reionization is None:
        reionization = {}
    if not isinstance(reionization, Mapping):
        raise ValueError("background.reionization must be a mapping.")
    calibration = reionization.get("calibration", {})
    if calibration is None:
        calibration = {}
    if not isinstance(calibration, Mapping):
        raise ValueError(
            "background.reionization.calibration must be a mapping."
        )
    quantities = reionization.get("quantities", {})
    if quantities is None:
        quantities = {}
    if not isinstance(quantities, Mapping):
        raise ValueError(
            "background.reionization.quantities must be a mapping."
        )
    return section


def _expression_symbol_names(expression: str) -> set[str]:
    """Return bare symbol names referenced by ``expression``."""

    try:
        node = ast.parse(str(expression), mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Invalid declared background expression: {expression!r}"
        ) from exc
    names = {
        child.id for child in ast.walk(node) if isinstance(child, ast.Name)
    }
    names.difference_update(_ALLOWED_CONSTANTS)
    names.difference_update(_ALLOWED_MATH_FUNCS)
    return names


def _evaluate_declared_symbol_plan(
    plan: Sequence[tuple[str, Any, Any]],
    *,
    base_context: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    """Evaluate one ordered declared symbol plan against ``base_context``."""

    resolved: dict[str, Any] = dict(base_context)
    with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for entry in plan:
            kind, name, payload = entry
            if kind == "literal":
                resolved[name] = float(payload)
                continue
            compiled_expression = payload
            missing_names = sorted(
                dependency
                for dependency in compiled_expression.dependencies
                if dependency not in resolved
            )
            if missing_names:
                missing_text = ", ".join(missing_names)
                raise ValueError(
                    f"{label}.{name} references unknown symbol(s): "
                    f"{missing_text}"
                )
            resolved[name] = _evaluate_compiled_expression_noerr(
                compiled_expression,
                resolved,
            )
    return resolved


def _momentum_model_parameters(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Combine declared scalar sources with param-map precedence for q."""
    result: dict[str, Any] = {}
    for source in ("param_map", "model_parameters"):
        values = contract.get(source, {}) or {}
        if isinstance(values, Mapping):
            for name, value in values.items():
                result.setdefault(str(name), value)
    return result


def _resolve_declared_background_context(
    contract: Mapping[str, Any],
    *,
    a_values: Any,
    z_values: Any,
    include_q_resolved: bool = True,
    momentum_grid_cache: dict | None = None,
    momentum_grid_cache_parameters: Mapping[str, Any] | None = None,
    momentum_grid_cache_physical: Any = None,
) -> dict[str, Any]:
    """Return the resolved declared background graph context.

    ``include_q_resolved`` is disabled while resolving the scalar physical
    parameter contract.  That stage must be able to read the declared
    algebraic background even when a later momentum-grid validation is the
    operation expected to report a malformed q definition.
    """

    env: dict[str, Any] = {
        "a": a_values,
        "z": z_values,
    }
    for source in (
        contract.get("param_map", {}) or {},
        contract.get("model_parameters", {}) or {},
    ):
        if not isinstance(source, Mapping):
            continue
        for name, value in source.items():
            key = str(name)
            if key in env:
                continue
            if isinstance(value, (int, float, numpy.integer, numpy.floating)):
                env[key] = float(value)
    background_runtime = contract.get("background_runtime")
    if background_runtime is None:
        raise ValueError(
            "Declared CMB background execution requires precompiled "
            "background_runtime. Prepare the runtime through model_coder "
            "before likelihood evaluation."
        )
    resolved = _evaluate_declared_symbol_plan(
        getattr(background_runtime, "derived_plan", ()),
        base_context=env,
        label="background.derived",
    )
    # Massive-neutrino background terms are evaluated by the same thermal
    # q quadrature that supplies the perturbation hierarchy.  A declaration
    # may still expose algebraic neutrino terms for readability, but those
    # terms are only a provisional graph input: once a q family is present,
    # replace its present density and the compensating dark-energy closure,
    # and rebuild H(a) with the smooth q-resolved density.  Keeping this
    # normalization in the shared context means direct background diagnostics
    # and the full CMB runtime observe exactly the same physical history.
    perturbation_data = contract.get("perturbation_data")
    if perturbation_data is not None and include_q_resolved:
        try:
            from types import SimpleNamespace

            from .evolution import _declared_momentum_grid_context

            def _scalar(name: str, default: float = 0.0) -> float:
                """Read one scalar from the resolved background context."""

                value = resolved.get(name, env.get(name, default))
                array = numpy.asarray(value, dtype=float)
                if array.size == 0:
                    return float(default)
                return float(array.reshape(-1)[-1])

            physical_stub = SimpleNamespace(
                hubble_ratio=_scalar(
                    "h",
                    _scalar("H0", _scalar("H_0", 100.0)) / 100.0,
                ),
                Omega_nu0=_scalar("Omega_nu0", 0.0),
                Neff=_scalar("Neff", 0.0),
                Tcmb_K=_scalar("Tcmb_K", _scalar("Tcmb", 2.7255)),
            )
            q_parameters = _momentum_model_parameters(contract)
            scale = numpy.asarray(a_values, dtype=float)
            # Reuse full stage moments when available. Background-only
            # moments use a separate cache key because hierarchy consumers
            # require per-bin pressure, momentum, and shear terms.
            share_q = (
                momentum_grid_cache is not None
                and momentum_grid_cache_parameters is not None
                and momentum_grid_cache_physical is not None
                and scale.ndim == 0
                and len(q_parameters) == len(momentum_grid_cache_parameters)
                and all(
                    isinstance(
                        value, (int, float, numpy.integer, numpy.floating)
                    )
                    and name in momentum_grid_cache_parameters
                    and float(value) == momentum_grid_cache_parameters[name]
                    for name, value in q_parameters.items()
                )
                and all(
                    getattr(physical_stub, name)
                    == getattr(momentum_grid_cache_physical, name, None)
                    for name in (
                        "hubble_ratio",
                        "Omega_nu0",
                        "Neff",
                        "Tcmb_K",
                    )
                )
            )
            background_cache_key = None
            q_context = None
            if share_q:
                background_cache_key = ("background_only", float(scale))
                q_context = momentum_grid_cache.get(float(scale))
                if q_context is None:
                    q_context = momentum_grid_cache.get(background_cache_key)
            if q_context is None:
                q_context = _declared_momentum_grid_context(
                    perturbation_data,
                    model_parameters=q_parameters,
                    physical_params=physical_stub,
                    scale_factor=scale,
                    background_only=True,
                )
                if share_q:
                    momentum_grid_cache[("background_only", float(scale))] = (
                        q_context
                    )
            exact_density = q_context.get("massive_neutrino_density_fraction")
            if exact_density is not None and "Omega_nu_massive0" in resolved:
                exact_array = numpy.asarray(exact_density, dtype=float)
                # A requested epoch or the final array element need not be
                # today. The q owner retains its actual a=1 normalization.
                exact_present = float(
                    q_context["massive_neutrino_density_today"]
                )
                old_massive = float(resolved["Omega_nu_massive0"])
                resolved["Omega_nu_massive0"] = exact_present
                # Keep rest energy distinct from the full kinetic moment.
                if "Omega_nu_massive_nr0" in resolved:
                    resolved["Omega_nu_massive_nr0"] = float(
                        q_context["massive_neutrino_rest_density_today"]
                    )
                transition = resolved.get("massive_neutrino_transition_a")
                hubble_history = resolved.get("H")
                qrsf_normalization = resolved.get(
                    "qrsf_background_normalization"
                )
                qrsf_density_normalization = resolved.get(
                    "qrsf_density_normalization"
                )
                qrsf_rel_factor = resolved.get("qrsf_rel_factor")
                qrsf_matter_factor = resolved.get("qrsf_matter_factor")
                if (
                    qrsf_normalization is not None
                    and qrsf_density_normalization is not None
                    and qrsf_rel_factor is not None
                    and qrsf_matter_factor is not None
                ):
                    # QRSF normalizes all background components by one
                    # present-day relational sum.  Recompute that sum after
                    # replacing the algebraic massive-neutrino term so the
                    # relational density remains exactly normalized.
                    old_normalization = float(qrsf_normalization)
                    new_normalization = (
                        old_normalization - old_massive + exact_present
                    )
                    if not numpy.isfinite(new_normalization) or (
                        new_normalization <= 0.0
                    ):
                        raise ValueError(
                            "QRSF q-resolved background normalization "
                            "is invalid"
                        )
                    density_normalization = 1.0 / new_normalization
                    resolved["qrsf_background_normalization"] = (
                        new_normalization
                    )
                    resolved["qrsf_density_normalization"] = (
                        density_normalization
                    )
                    omega_rel0 = float(resolved.get("Omega_rel0", 0.0))
                    resolved["Omega_de0"] = omega_rel0 * density_normalization
                    if "Omega_m0" in resolved:
                        matter_today = float(
                            numpy.asarray(
                                resolved.get("qrsf_matter_factor_today", 1.0),
                                dtype=float,
                            ).reshape(-1)[-1]
                        )
                        resolved["Omega_m0"] = (
                            float(resolved.get("Omega_b0", 0.0)) * matter_today
                            + exact_present * density_normalization
                        )
                    if hubble_history is not None:
                        a_array = numpy.asarray(a_values, dtype=float)
                        old_hubble = numpy.asarray(hubble_history, dtype=float)
                        if old_hubble.ndim == 0:
                            old_hubble = numpy.full_like(
                                a_array,
                                float(old_hubble),
                                dtype=float,
                            )
                        exact_array = numpy.broadcast_to(
                            exact_array,
                            a_array.shape,
                        )

                        def _history(
                            name: str, default: float
                        ) -> numpy.ndarray:
                            """Broadcast one resolved history to the a-grid."""

                            values = numpy.asarray(
                                resolved.get(name, default),
                                dtype=float,
                            )
                            if values.ndim == 0:
                                return numpy.full_like(
                                    a_array,
                                    float(values),
                                    dtype=float,
                                )
                            return numpy.broadcast_to(values, a_array.shape)

                        gamma_plus_massless = float(
                            resolved.get("Omega_gamma0", 0.0)
                        ) + _history("Omega_nu_massless0", 0.0)
                        matter_factor = _history(
                            "qrsf_matter_factor",
                            1.0,
                        )
                        relational_factor = _history(
                            "qrsf_rel_factor",
                            1.0,
                        )
                        h0_value = _scalar(
                            "H0",
                            _scalar(
                                "H_0",
                                float(old_hubble.reshape(-1)[-1]),
                            ),
                        )
                        a_safe = numpy.maximum(a_array, 1.0e-30)
                        hubble_squared = (
                            gamma_plus_massless
                            * density_normalization
                            / numpy.power(a_safe, 4.0)
                            + exact_array * density_normalization
                            + float(resolved.get("Omega_b0", 0.0))
                            * matter_factor
                            * density_normalization
                            / numpy.power(a_safe, 3.0)
                            + float(resolved.get("Omega_de0", 0.0))
                            * relational_factor
                        )
                        if not numpy.all(
                            numpy.isfinite(hubble_squared)
                        ) or numpy.any(hubble_squared <= 0.0):
                            raise ValueError(
                                "QRSF q-resolved closure produced an invalid "
                                "H(a)"
                            )
                        resolved["H"] = h0_value * numpy.sqrt(hubble_squared)
                else:
                    old_dark_energy = resolved.get("Omega_de0")
                    if old_dark_energy is not None:
                        resolved["Omega_de0"] = float(old_dark_energy) + (
                            old_massive - exact_present
                        )
                if (
                    transition is not None
                    and hubble_history is not None
                    and qrsf_normalization is None
                ):
                    a_array = numpy.asarray(a_values, dtype=float)
                    old_hubble = numpy.asarray(hubble_history, dtype=float)
                    if old_hubble.ndim == 0:
                        old_hubble = numpy.full_like(
                            a_array,
                            float(old_hubble),
                            dtype=float,
                        )
                    transition_value = float(
                        numpy.asarray(transition, dtype=float).reshape(-1)[-1]
                    )
                    a_safe = numpy.maximum(a_array, 1.0e-30)
                    old_term = (
                        old_massive
                        * numpy.sqrt(
                            a_safe * a_safe
                            + transition_value * transition_value
                        )
                        / (
                            numpy.sqrt(
                                1.0 + transition_value * transition_value
                            )
                            * numpy.power(a_safe, 4.0)
                        )
                    )
                    h0_value = _scalar(
                        "H0",
                        _scalar("H_0", float(old_hubble.reshape(-1)[-1])),
                    )
                    exact_array = numpy.broadcast_to(
                        exact_array,
                        a_array.shape,
                    )
                    hubble_squared = numpy.square(
                        old_hubble / max(h0_value, 1.0e-30)
                    )
                    hubble_squared += exact_array - old_term
                    hubble_squared += old_massive - exact_present
                    if not numpy.all(
                        numpy.isfinite(hubble_squared)
                    ) or numpy.any(hubble_squared <= 0.0):
                        raise ValueError(
                            "Q-resolved neutrino closure produced an invalid "
                            "H(a)"
                        )
                    rebuilt_hubble = max(h0_value, 1.0e-30) * numpy.sqrt(
                        hubble_squared
                    )
                    resolved["H"] = (
                        float(rebuilt_hubble)
                        if rebuilt_hubble.ndim == 0
                        else rebuilt_hubble
                    )
                resolved["_q_resolved_neutrino_closure"] = True
        except (AttributeError, KeyError, TypeError, ValueError):
            raise
    return resolved


def _dark_energy_density_factor(
    scale_factor: Any,
    *,
    equation_of_state_today: float,
    equation_of_state_slope: float = 0.0,
) -> numpy.ndarray:
    """Return the normalized constant-w/CPL dark-energy density factor.

    The expression is evaluated in logarithmic scale-factor space to keep
    the constant-w and CPL branches identical at ``a=1`` and to avoid the
    cancellation that occurs when the CPL exponent is assembled from several
    powers.  A non-positive or non-finite scale factor is a contract error;
    overflow is reported rather than silently clipped into a surrogate.
    """

    values = numpy.asarray(scale_factor, dtype=float)
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "Dark-energy scale-factor grid must be one-dimensional"
        )
    if not numpy.all(numpy.isfinite(values)) or numpy.any(values <= 0.0):
        raise ValueError(
            "Dark-energy scale-factor grid must be finite and positive"
        )
    eos_today = float(equation_of_state_today)
    eos_slope = float(equation_of_state_slope)
    if not numpy.isfinite(eos_today) or not numpy.isfinite(eos_slope):
        raise ValueError("Dark-energy equation-of-state values must be finite")
    with numpy.errstate(over="ignore", invalid="ignore", divide="ignore"):
        log_factor = -3.0 * (
            (1.0 + eos_today + eos_slope) * numpy.log(values)
            + eos_slope * (1.0 - values)
        )
        factor = numpy.exp(log_factor)
    if not numpy.all(numpy.isfinite(factor)) or numpy.any(factor <= 0.0):
        raise ValueError(
            "Dark-energy density factor is non-finite or non-positive"
        )
    return numpy.asarray(factor, dtype=float)


def _audit_declared_dark_energy_background(
    context: Mapping[str, Any],
    *,
    scale_factor: Any,
) -> dict[str, Any]:
    """Validate declared dark-energy density, pressure, and EoS histories.

    Smooth dark energy is intentionally a background-only component in the
    current scalar hierarchy.  The audit makes that choice explicit and
    checks the declared factor against the exact constant-w/CPL law before
    recombination or line-of-sight evolution consumes it.
    """

    if "dark_energy_density_factor" not in context:
        return {"declared": False, "treatment": "not_declared"}
    a_values = numpy.asarray(scale_factor, dtype=float)
    factor = numpy.asarray(context["dark_energy_density_factor"], dtype=float)
    if factor.ndim == 0:
        factor = numpy.full(a_values.shape, float(factor), dtype=float)
    if factor.shape != a_values.shape:
        raise ValueError(
            "Declared dark-energy density factor has an invalid shape"
        )
    eos_today_history = context.get("w0")
    eos_slope_history = context.get("wa", 0.0)
    if eos_today_history is None:
        raise ValueError(
            "Declared dark-energy density factor requires a w0 history"
        )
    eos_today_array = numpy.asarray(eos_today_history, dtype=float)
    eos_slope_array = numpy.asarray(eos_slope_history, dtype=float)
    if eos_today_array.ndim == 0:
        eos_today_array = numpy.full(
            a_values.shape,
            float(eos_today_array),
            dtype=float,
        )
    if eos_slope_array.ndim == 0:
        eos_slope_array = numpy.full(
            a_values.shape,
            float(eos_slope_array),
            dtype=float,
        )
    if (
        eos_today_array.shape != a_values.shape
        or eos_slope_array.shape != a_values.shape
    ):
        raise ValueError("Declared dark-energy EoS histories have bad shapes")
    expected = _dark_energy_density_factor(
        a_values,
        equation_of_state_today=float(eos_today_array[-1]),
        equation_of_state_slope=float(eos_slope_array[-1]),
    )
    relative_error = numpy.abs(factor - expected) / numpy.maximum(
        numpy.abs(expected), 1.0e-300
    )
    if (
        not numpy.all(numpy.isfinite(relative_error))
        or float(numpy.max(relative_error)) > 1.0e-10
    ):
        raise ValueError(
            "Declared dark-energy density factor does not match its "
            "constant-w/CPL equation"
        )
    present_index = int(numpy.argmax(a_values))
    if abs(float(factor[present_index]) - 1.0) > 1.0e-10:
        raise ValueError(
            "Declared dark-energy density factor must be normalized at a=1"
        )
    pressure = context.get("dark_energy_pressure_factor")
    pressure_error = 0.0
    if pressure is not None:
        pressure_array = numpy.asarray(pressure, dtype=float)
        if pressure_array.ndim == 0:
            pressure_array = numpy.full(a_values.shape, float(pressure_array))
        if pressure_array.shape != a_values.shape:
            raise ValueError(
                "Declared dark-energy pressure factor has an invalid shape"
            )
        eos_history = context.get("dark_energy_eos_a")
        if eos_history is None:
            eos_array = eos_today_array
        else:
            eos_array = numpy.asarray(eos_history, dtype=float)
            if eos_array.ndim == 0:
                eos_array = numpy.full(a_values.shape, float(eos_array))
            if eos_array.shape != a_values.shape or not numpy.all(
                numpy.isfinite(eos_array)
            ):
                raise ValueError(
                    "Declared dark-energy EoS history has an invalid shape"
                )
        pressure_expected = eos_array * factor
        pressure_error = float(
            numpy.max(
                numpy.abs(pressure_array - pressure_expected)
                / numpy.maximum(numpy.abs(pressure_expected), 1.0e-300)
            )
        )
        if not numpy.isfinite(pressure_error) or pressure_error > 1.0e-10:
            raise ValueError(
                "Declared dark-energy pressure factor does not match w(a)"
            )
    sound_speed = context.get("dark_energy_sound_speed_sq")
    if sound_speed is not None:
        sound_speed_array = numpy.asarray(sound_speed, dtype=float)
        if sound_speed_array.ndim == 0:
            sound_speed_array = numpy.full(
                a_values.shape,
                float(sound_speed_array),
            )
        if (
            sound_speed_array.shape != a_values.shape
            or not numpy.all(numpy.isfinite(sound_speed_array))
            or numpy.any(sound_speed_array < 0.0)
        ):
            raise ValueError(
                "Declared dark-energy sound speed must be finite and "
                "non-negative"
            )
    return {
        "declared": True,
        "treatment": "smooth_background",
        "w0": float(eos_today_array[-1]),
        "wa": float(eos_slope_array[-1]),
        "density_factor_max_relative_error": float(numpy.max(relative_error)),
        "pressure_factor_max_relative_error": pressure_error,
        "density_factor_at_present": float(factor[present_index]),
        "sound_speed_squared": (
            None
            if sound_speed is None
            else float(numpy.asarray(sound_speed, dtype=float).reshape(-1)[-1])
        ),
    }


def _audit_modified_model_background(
    context: Mapping[str, Any],
    *,
    scale_factor: Any,
) -> dict[str, Any]:
    """Validate explicit modified-model background contracts.

    Modified models must expose their own normalized background terms to the
    CCMBS runtime.  This audit deliberately keys off those declarations
    rather than model names, so a future model can opt into the same checks
    without being routed through a LambdaCDM surrogate.
    """

    a_values = numpy.asarray(scale_factor, dtype=float)
    if a_values.ndim != 1 or a_values.size == 0:
        raise ValueError("Modified-model scale-factor grid is invalid")
    audit: dict[str, Any] = {}

    if (
        "qauc_dark_energy_factor" in context
        or "qauc_attractor_envelope" in context
    ):
        if (
            "qauc_dark_energy_factor" not in context
            or "qauc_attractor_envelope" not in context
        ):
            raise ValueError("QAUC background must declare both factors")
        factor = numpy.asarray(
            context.get("qauc_dark_energy_factor"),
            dtype=float,
        )
        envelope = numpy.asarray(
            context.get("qauc_attractor_envelope"),
            dtype=float,
        )
        if factor.ndim == 0 or envelope.ndim == 0:
            raise ValueError("QAUC background factors must be grid histories")
        if factor.shape != a_values.shape or envelope.shape != a_values.shape:
            raise ValueError("QAUC background factors have invalid shapes")
        if (
            not numpy.all(numpy.isfinite(factor))
            or not numpy.all(numpy.isfinite(envelope))
            or numpy.any(factor <= 0.0)
            or numpy.any(envelope <= 0.0)
        ):
            raise ValueError(
                "QAUC background factors must be finite and positive"
            )
        present_index = int(numpy.argmax(a_values))
        factor_at_present = float(factor[present_index])
        if abs(factor_at_present - 1.0) > 1.0e-10:
            raise ValueError(
                "QAUC dark-energy factor is not present-normalized"
            )
        expected_factor = envelope / envelope[present_index]
        relative_error = numpy.abs(factor - expected_factor) / numpy.maximum(
            numpy.abs(expected_factor),
            1.0e-300,
        )
        if float(numpy.max(relative_error)) > 1.0e-10:
            raise ValueError(
                "QAUC dark-energy factor is inconsistently normalized"
            )
        eos = context.get("qauc_attractor_eos")
        if eos is not None:
            eos_array = numpy.asarray(eos, dtype=float)
            if eos_array.shape != a_values.shape or not numpy.all(
                numpy.isfinite(eos_array)
            ):
                raise ValueError("QAUC attractor EoS history is invalid")
        audit["qauc"] = {
            "normalization": "present_attractor",
            "factor_at_present": factor_at_present,
            "factor_max_relative_error": float(numpy.max(relative_error)),
            "factor_min": float(numpy.min(factor)),
            "factor_max": float(numpy.max(factor)),
        }

    if (
        "qrsf_background_normalization" in context
        or "qrsf_density_normalization" in context
    ):
        if (
            "qrsf_background_normalization" not in context
            or "qrsf_density_normalization" not in context
        ):
            raise ValueError(
                "QRSF background must declare both normalizations"
            )
        normalization = float(
            numpy.asarray(
                context.get("qrsf_background_normalization"),
                dtype=float,
            ).reshape(-1)[0]
        )
        density_normalization = float(
            numpy.asarray(
                context.get("qrsf_density_normalization"),
                dtype=float,
            ).reshape(-1)[0]
        )
        if (
            not numpy.isfinite(normalization)
            or not numpy.isfinite(density_normalization)
            or normalization <= 0.0
            or density_normalization <= 0.0
        ):
            raise ValueError("QRSF background normalizations must be positive")
        normalization_error = abs(normalization * density_normalization - 1.0)
        if normalization_error > 1.0e-10:
            raise ValueError("QRSF density normalization is not reciprocal")
        histories: dict[str, numpy.ndarray] = {}
        for name in ("qrsf_matter_factor", "qrsf_rel_factor"):
            if name not in context:
                raise ValueError(f"QRSF background is missing {name}")
            history = numpy.asarray(context[name], dtype=float)
            if history.ndim == 0:
                history = numpy.full(a_values.shape, float(history))
            if (
                history.shape != a_values.shape
                or not numpy.all(numpy.isfinite(history))
                or numpy.any(history <= 0.0)
            ):
                raise ValueError(f"QRSF {name} history is invalid")
            histories[name] = history
        today_factor = context.get("qrsf_matter_factor_today")
        if today_factor is not None:
            today_value = float(
                numpy.asarray(today_factor, dtype=float).reshape(-1)[0]
            )
            if (
                abs(today_value - histories["qrsf_matter_factor"][-1])
                > 1.0e-10
            ):
                raise ValueError("QRSF present matter factor is inconsistent")
        omega_rel0 = context.get("Omega_rel0")
        omega_de0 = context.get("Omega_de0")
        if omega_rel0 is not None and omega_de0 is not None:
            expected_de = float(omega_rel0) * density_normalization
            if abs(float(omega_de0) - expected_de) > 1.0e-10 * max(
                abs(expected_de),
                1.0,
            ):
                raise ValueError("QRSF relational density is not normalized")
        audit["qrsf"] = {
            "normalization": "present_density_sum",
            "background_normalization": normalization,
            "density_normalization": density_normalization,
            "matter_factor_min": float(
                numpy.min(histories["qrsf_matter_factor"])
            ),
            "matter_factor_max": float(
                numpy.max(histories["qrsf_matter_factor"])
            ),
            "rel_factor_min": float(numpy.min(histories["qrsf_rel_factor"])),
            "rel_factor_max": float(numpy.max(histories["qrsf_rel_factor"])),
        }

    if "tog_temporal_factor" in context:
        temporal_factor = numpy.asarray(
            context["tog_temporal_factor"],
            dtype=float,
        )
        if (
            temporal_factor.shape != a_values.shape
            or not numpy.all(numpy.isfinite(temporal_factor))
            or numpy.any(temporal_factor < 0.0)
        ):
            raise ValueError("TOG temporal factor history is invalid")
        present_index = int(numpy.argmax(a_values))
        if abs(float(temporal_factor[present_index]) - 1.0) > 1.0e-10:
            raise ValueError("TOG temporal factor is not present-normalized")
        audit["tog"] = {
            "normalization": "present_temporal_activation",
            "factor_at_present": float(temporal_factor[present_index]),
            "factor_min": float(numpy.min(temporal_factor)),
            "factor_max": float(numpy.max(temporal_factor)),
        }

    if "torg_matter_factor" in context or "torg_dark_factor" in context:
        if (
            "torg_matter_factor" not in context
            or "torg_dark_factor" not in context
        ):
            raise ValueError("TORG background must declare both factors")
        matter_factor = numpy.asarray(
            context["torg_matter_factor"],
            dtype=float,
        )
        dark_factor = numpy.asarray(context["torg_dark_factor"], dtype=float)
        if (
            matter_factor.shape != a_values.shape
            or dark_factor.shape != a_values.shape
            or not numpy.all(numpy.isfinite(matter_factor))
            or not numpy.all(numpy.isfinite(dark_factor))
            or numpy.any(matter_factor <= 0.0)
            or numpy.any(dark_factor < 0.0)
        ):
            raise ValueError("TORG response histories are invalid")
        present_index = int(numpy.argmax(a_values))
        matter_today = context.get("torg_matter_factor_today")
        if matter_today is not None:
            matter_today_value = float(
                numpy.asarray(matter_today, dtype=float).reshape(-1)[0]
            )
            if (
                abs(matter_today_value - matter_factor[present_index])
                > 1.0e-10
            ):
                raise ValueError("TORG present matter factor is inconsistent")
        if abs(float(dark_factor[present_index]) - 1.0) > 1.0e-10:
            raise ValueError("TORG dark factor is not present-normalized")
        audit["torg"] = {
            "normalization": "present_relational_response",
            "matter_factor_at_present": float(matter_factor[present_index]),
            "dark_factor_at_present": float(dark_factor[present_index]),
            "matter_factor_min": float(numpy.min(matter_factor)),
            "matter_factor_max": float(numpy.max(matter_factor)),
            "dark_factor_min": float(numpy.min(dark_factor)),
            "dark_factor_max": float(numpy.max(dark_factor)),
        }

    if any(name in context for name in ("p_alpha", "k_exp", "s_exp", "H_A")):
        required = ("H_A", "p_alpha", "k_exp", "s_exp")
        missing = [name for name in required if name not in context]
        if missing:
            raise ValueError(
                "USMF2 background is missing " + ", ".join(missing)
            )
        h_values = numpy.asarray(context.get("H"), dtype=float)
        if (
            h_values.shape != a_values.shape
            or not numpy.all(numpy.isfinite(h_values))
            or numpy.any(h_values <= 0.0)
        ):
            raise ValueError("USMF2 H history is invalid")
        h_a = float(numpy.asarray(context["H_A"], dtype=float).reshape(-1)[0])
        p_alpha = float(
            numpy.asarray(context["p_alpha"], dtype=float).reshape(-1)[0]
        )
        k_exp = float(
            numpy.asarray(context["k_exp"], dtype=float).reshape(-1)[0]
        )
        s_exp = float(
            numpy.asarray(context["s_exp"], dtype=float).reshape(-1)[0]
        )
        if not all(
            numpy.isfinite(value) for value in (h_a, p_alpha, k_exp, s_exp)
        ):
            raise ValueError("USMF2 background parameters are invalid")
        expected_h = (
            h_a
            * (1.0 / a_values) ** (1.0 + p_alpha)
            * numpy.exp(
                k_exp
                * (numpy.arctan((1.0 / a_values) ** s_exp) - numpy.pi / 4.0)
            )
        )
        relative_error = numpy.abs(h_values - expected_h) / numpy.maximum(
            numpy.abs(expected_h),
            1.0e-300,
        )
        if float(numpy.max(relative_error)) > 1.0e-10:
            raise ValueError("USMF2 H history disagrees with its declaration")
        density_names = (
            "Omega_gamma0",
            "Omega_nu0",
            "Omega_r0",
            "Omega_b0",
            "Omega_m0",
        )
        missing_densities = [
            name for name in density_names if name not in context
        ]
        if missing_densities:
            raise ValueError(
                "USMF2 background is missing densities "
                + ", ".join(missing_densities)
            )
        omega_gamma = float(
            numpy.asarray(context["Omega_gamma0"], dtype=float).reshape(-1)[0]
        )
        omega_nu = float(
            numpy.asarray(context["Omega_nu0"], dtype=float).reshape(-1)[0]
        )
        omega_r = float(
            numpy.asarray(context["Omega_r0"], dtype=float).reshape(-1)[0]
        )
        omega_b = float(
            numpy.asarray(context["Omega_b0"], dtype=float).reshape(-1)[0]
        )
        omega_m = float(
            numpy.asarray(context["Omega_m0"], dtype=float).reshape(-1)[0]
        )
        density_values = (
            omega_gamma,
            omega_nu,
            omega_r,
            omega_b,
            omega_m,
        )
        if not all(
            numpy.isfinite(value) and value >= 0.0 for value in density_values
        ):
            raise ValueError("USMF2 density closure contains invalid values")
        if abs(omega_r - omega_gamma - omega_nu) > 1.0e-12:
            raise ValueError("USMF2 radiation density is not closed")
        if abs(omega_m - omega_b) > 1.0e-12:
            raise ValueError("USMF2 matter density is not baryon-only")
        present_index = int(numpy.argmax(a_values))
        if abs(float(a_values[present_index]) - 1.0) <= 1.0e-10:
            present_error = abs(float(h_values[present_index]) - h_a)
            if present_error > 1.0e-10 * max(abs(h_a), 1.0):
                raise ValueError("USMF2 H history is not present-normalized")
        audit["usmf2"] = {
            "normalization": "declared_shrinking_background",
            "h_present": float(h_values[present_index]),
            "h_reference": h_a,
            "h_max_relative_error": float(numpy.max(relative_error)),
            "omega_r0": omega_r,
            "omega_m0": omega_m,
            "omega_gamma0": omega_gamma,
            "omega_nu0": omega_nu,
        }

    return audit


def _get_declared_reionization_section(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the declared reionization mapping for declared CMB execution."""

    section = _get_declared_background_section(contract)
    reionization = section.get("reionization", {}) or {}
    return reionization


def _get_declared_recombination_section(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the declared recombination mapping for declared CMB execution."""

    section = _get_declared_background_section(contract)
    recombination = section.get("recombination", {}) or {}
    return recombination


def _resolve_declared_reionization_context(
    contract: Mapping[str, Any],
    *,
    base_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Return resolved declared reionization quantities."""

    background_runtime = contract.get("background_runtime")
    if background_runtime is None:
        raise ValueError(
            "Declared CMB reionization execution requires precompiled "
            "background_runtime. Prepare the runtime through model_coder "
            "before likelihood evaluation."
        )
    return _evaluate_declared_symbol_plan(
        getattr(background_runtime, "reionization_quantity_plan", ()),
        base_context=base_context,
        label="background.reionization.quantities",
    )


def _resolve_declared_reionization_quantity_grids(
    contract: Mapping[str, Any],
    *,
    a_values: numpy.ndarray,
    z_values: numpy.ndarray,
    n_h_values: numpy.ndarray,
    x_h_floor_values: numpy.ndarray,
    helium_electron_floor_values: numpy.ndarray,
    x_e_floor_values: numpy.ndarray,
    hubble_rates: numpy.ndarray,
    helium_number_ratio: float,
    hubble0_si: float,
    calibration_symbol: str | None,
    calibration_value: float | None,
) -> dict[str, numpy.ndarray]:
    """Resolve declared reionization quantities on one shared stage grid."""

    a_grid = numpy.asarray(a_values, dtype=float)
    if a_grid.ndim != 1 or a_grid.size == 0:
        raise ValueError(
            "Reionization quantity grids require one non-empty axis"
        )
    named_values = {
        "z": z_values,
        "n_H": n_h_values,
        "x_h_floor": x_h_floor_values,
        "helium_electron_floor": helium_electron_floor_values,
        "x_e_floor": x_e_floor_values,
        "H_SI": hubble_rates,
    }
    normalized_values: dict[str, numpy.ndarray] = {}
    for name, values in named_values.items():
        array = numpy.asarray(values, dtype=float)
        if array.shape != a_grid.shape or not numpy.all(numpy.isfinite(array)):
            raise ValueError(
                "Reionization quantity grid has an invalid shape or values: "
                f"{name}"
            )
        normalized_values[name] = array
    background_context = _resolve_declared_background_context(
        contract,
        a_values=a_grid,
        z_values=normalized_values["z"],
    )
    reionization_context = dict(background_context)
    reionization_context.update(normalized_values)
    reionization_context.update(
        {
            "neutral_h_floor": numpy.maximum(
                1.0 - normalized_values["x_h_floor"],
                0.0,
            ),
            "neutral_he_floor": numpy.maximum(
                float(helium_number_ratio)
                - normalized_values["helium_electron_floor"],
                0.0,
            ),
            "helium_number_ratio": float(helium_number_ratio),
            "H0_SI": float(hubble0_si),
        }
    )
    if calibration_symbol is not None and calibration_value is not None:
        reionization_context[calibration_symbol] = float(calibration_value)
    resolved = _resolve_declared_reionization_context(
        contract,
        base_context=reionization_context,
    )
    normalized_context: dict[str, numpy.ndarray] = {}
    for name, value in resolved.items():
        array = numpy.asarray(value, dtype=float)
        if array.ndim == 0:
            array = numpy.full(a_grid.shape, float(array), dtype=float)
        elif array.shape != a_grid.shape:
            raise ValueError(
                "Declared reionization quantity has an invalid grid shape: "
                f"{name}"
            )
        if not numpy.all(numpy.isfinite(array)):
            raise ValueError(
                "Declared reionization quantity produced non-finite values: "
                f"{name}"
            )
        normalized_context[str(name)] = numpy.asarray(array, dtype=float)
    return normalized_context


def _resolve_declared_recombination_context(
    contract: Mapping[str, Any],
    *,
    base_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Return resolved declared recombination quantities."""

    background_runtime = contract.get("background_runtime")
    if background_runtime is None:
        raise ValueError(
            "Declared CMB recombination execution requires precompiled "
            "background_runtime. Prepare the runtime through model_coder "
            "before likelihood evaluation."
        )
    return _evaluate_declared_symbol_plan(
        getattr(background_runtime, "recombination_quantity_plan", ()),
        base_context=base_context,
        label="background.recombination.quantities",
    )


def _resolve_declared_recombination_role_histories(
    contract: Mapping[str, Any],
    *,
    a_values: numpy.ndarray,
    z_values: numpy.ndarray,
    hubble_rates: numpy.ndarray,
    n_h_values: numpy.ndarray,
    tcmb_k: float,
    hubble0_si: float,
) -> dict[str, numpy.ndarray]:
    """Evaluate a theory's generic recombination role graph on one grid.

    Role targets are declaration names, not LambdaCDM vocabulary.  The
    universal background uses only their physical meanings: electron
    fraction, positive opacity magnitude, visibility, and (optionally)
    matter temperature.  The standard hydrogen/Peebles adapter remains the
    fallback when no role graph is declared.
    """

    background_runtime = contract.get("background_runtime")
    roles = dict(getattr(background_runtime, "recombination_roles", ()) or ())
    if not roles:
        return {}
    grid = numpy.asarray(a_values, dtype=float)
    z_grid = numpy.asarray(z_values, dtype=float)
    h_grid = numpy.asarray(hubble_rates, dtype=float)
    n_h_grid = numpy.asarray(n_h_values, dtype=float)
    if any(
        values.shape != grid.shape for values in (z_grid, h_grid, n_h_grid)
    ):
        raise ValueError("Generic recombination role inputs have bad shapes")
    context = _resolve_declared_background_context(
        contract,
        a_values=grid,
        z_values=z_grid,
    )
    context.update(
        {
            "n_H": n_h_grid,
            "H_SI": h_grid * 1000.0 / _MPC_M,
            "H0_SI": float(hubble0_si),
            "Tcmb_K": float(tcmb_k),
        }
    )
    resolved = _resolve_declared_recombination_context(
        contract,
        base_context=context,
    )
    histories: dict[str, numpy.ndarray] = {}
    required_roles = ("electron_fraction", "opacity", "visibility")
    for role in required_roles:
        target = roles.get(role)
        if target not in resolved:
            raise ValueError(
                f"Generic recombination role '{role}' resolved no history"
            )
        values = numpy.asarray(resolved[target], dtype=float)
        if values.ndim == 0:
            values = numpy.full(grid.shape, float(values), dtype=float)
        if values.shape != grid.shape or not numpy.all(numpy.isfinite(values)):
            raise ValueError(
                f"Generic recombination role '{role}' produced invalid values"
            )
        histories[role] = values
    if numpy.any(histories["electron_fraction"] < 0.0):
        raise ValueError("Generic electron fraction must be non-negative")
    if numpy.any(histories["opacity"] < 0.0):
        raise ValueError("Generic opacity must be non-negative")
    if numpy.any(histories["visibility"] < 0.0) or not numpy.any(
        histories["visibility"] > 0.0
    ):
        raise ValueError("Generic visibility must be non-negative and nonzero")
    temperature_target = roles.get("matter_temperature")
    if temperature_target is not None:
        values = numpy.asarray(resolved[temperature_target], dtype=float)
        if values.ndim == 0:
            values = numpy.full(grid.shape, float(values), dtype=float)
        if (
            values.shape != grid.shape
            or not numpy.all(numpy.isfinite(values))
            or numpy.any(values <= 0.0)
        ):
            raise ValueError(
                "Generic matter temperature must be finite and positive"
            )
        histories["matter_temperature"] = values
    for role, target in roles.items():
        if role in histories or target not in resolved:
            continue
        values = numpy.asarray(resolved[target], dtype=float)
        if values.ndim == 0:
            values = numpy.full(grid.shape, float(values), dtype=float)
        if values.shape != grid.shape or not numpy.all(numpy.isfinite(values)):
            raise ValueError(
                f"Generic recombination role '{role}' produced invalid values"
            )
        histories[role] = values
    return histories


def _lookup_declared_background_scalar(
    contract: Mapping[str, Any],
    background_context: Mapping[str, Any],
    names: Sequence[str],
) -> float | None:
    """Return the first declared scalar value among ``names``."""

    value = _extract_contract_scalar(contract, names, default=None)
    if value is not None:
        return float(value)
    for name in names:
        if name not in background_context:
            continue
        return _coerce_numeric_scalar(
            background_context[name],
            name=f"background.derived.{name}",
        )
    return None


def _lookup_declared_background_scalar_with_source(
    contract: Mapping[str, Any],
    background_context: Mapping[str, Any],
    names: Sequence[str],
) -> tuple[float, str] | None:
    """Return the first declared scalar among ``names`` and its source."""

    contract_value = _extract_contract_scalar_with_source(contract, names)
    if contract_value is not None:
        return contract_value
    for name in names:
        if name not in background_context:
            continue
        return (
            _coerce_numeric_scalar(
                background_context[name],
                name=f"background.derived.{name}",
            ),
            f"background.derived:{name}",
        )
    return None


def _physical_quantity_names(quantity_key: str) -> tuple[str, ...]:
    """Return accepted aliases for one physical quantity."""

    return tuple(_PHYSICAL_QUANTITY_ALIASES.get(quantity_key, (quantity_key,)))


def _summarize_declared_background_manifest_summary(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Return manifest-friendly background provenance for a CMB contract."""

    section = _get_declared_background_section(contract)
    recombination = section.get("recombination", {}) or {}
    reionization = section.get("reionization", {}) or {}
    calibration = reionization.get("calibration", {}) or {}
    derived_names = tuple(
        sorted(str(name) for name in (section.get("derived", {}) or {}))
    )
    recombination_names = tuple(
        sorted(
            str(name) for name in ((recombination.get("quantities", {})) or {})
        )
    )
    recombination_roles = tuple(
        sorted(
            (str(role), str(target))
            for role, target in (
                (recombination.get("roles", {})) or {}
            ).items()
        )
    )
    reionization_names = tuple(
        sorted(
            str(name) for name in ((reionization.get("quantities", {})) or {})
        )
    )
    contract_scalar_names = {
        str(name)
        for source_name in ("param_map", "model_parameters")
        for name in (
            (contract.get(source_name, {}) or {})
            if isinstance(contract.get(source_name, {}) or {}, Mapping)
            else {}
        )
    }
    available_names = set(derived_names) | contract_scalar_names
    quantity_aliases = {
        quantity_name: tuple(
            sorted(
                alias
                for alias in _physical_quantity_names(quantity_name)
                if alias in available_names
            )
        )
        for quantity_name in _PHYSICAL_QUANTITY_ALIASES
    }
    quantity_aliases = {
        key: value for key, value in quantity_aliases.items() if value
    }
    role_names = {}
    for role_name, quantity_names in _BACKGROUND_PROVENANCE_ROLE_KEYS.items():
        role_aliases = tuple(
            sorted(
                alias
                for quantity_name in quantity_names
                for alias in quantity_aliases.get(quantity_name, ())
            )
        )
        if role_aliases:
            role_names[role_name] = role_aliases
    return {
        "background_derived_names": derived_names,
        "background_recombination_quantity_names": recombination_names,
        "background_reionization_quantity_names": reionization_names,
        "background_quantity_aliases": quantity_aliases,
        "background_quantity_role_names": role_names,
        "reionization_calibration": {
            "symbol": calibration.get("symbol"),
            "target_optical_depth": calibration.get("target_optical_depth"),
            "lower": calibration.get("lower"),
            "upper": calibration.get("upper"),
        },
        "recombination_runtime": {
            "hydrogen_model": (
                recombination.get("prescription", "peebles_case_b_ode")
                if not recombination_roles
                else "declaration_role_graph"
            ),
            "declared_quantity_names": recombination_names,
            "declared_role_map": dict(recombination_roles),
            "helium_electron_contribution": True,
            "reionization_ode": bool(reionization_names)
            and "electron_fraction" not in reionization_names,
            "reionization_history": (
                "declared_electron_fraction"
                if "electron_fraction" in reionization_names
                else (
                    "declared_ionization_rates"
                    if reionization_names
                    else "none"
                )
            ),
        },
    }


@dataclass(slots=True)
class _CustomCMBNumerics:
    """Numerical settings used by the declared-graph CCMBS solver."""

    ell_min: int = 2
    ell_max: int = 2500
    k_min: float = 1.0e-5
    k_max: float = 0.4
    k_sample_count: int = 64
    eta_sample_count: int = 1024
    evolution_eta_sample_count: int | None = None
    evolution_phase_step: float = 0.5
    photon_hierarchy_l_max: int = 8
    photon_polarization_hierarchy_l_max: int = 8
    neutrino_hierarchy_l_max: int = 8
    massive_neutrino_hierarchy_l_max: int = 5
    ode_rtol: float = 1.0e-6
    ode_atol: float = 1.0e-9
    tight_coupling_ratio: float = 50.0
    tight_coupling_exit_ratio: float = 0.1
    a_min: float = 1.0e-8
    source_grid_multiplier: int = 2
    initial_redshift: float = 1.0e5
    lensing_sampling_factor: float = 1.4
    k_grid_refinement_factor: int = 1


@dataclass(slots=True)
class _CustomCMBPhysicalParameters:
    """Resolved physical background inputs for the declared CMB solver."""

    H0_km_s_Mpc: float
    hubble_ratio: float
    H0_over_c_Mpc_inv: float
    rho_crit0_kg_m3: float
    ombh2: float
    omch2: float | None
    Omega_b0: float
    Omega_c0: float | None
    Omega_m0_background: float | None
    Omega_gamma0: float
    Omega_nu0: float | None
    Omega_r0: float | None
    Omega_k0: float | None
    Omega_de0: float | None
    dark_energy_eos0: float | None
    dark_energy_eos1: float | None
    YHe: float
    Neff: float | None
    primordial_amplitude: float
    primordial_spectral_index: float
    tensor_to_scalar_ratio: float | None
    tensor_spectral_index: float | None
    z_rec: float
    tau_reio: float
    Tcmb_K: float
    n_b0_m3: float
    n_H0_m3: float
    rho_b0_kg_m3: float
    rho_c0_kg_m3: float | None
    has_cdm: bool
    has_dark_energy: bool
    quantity_provenance: tuple[tuple[str, str], ...] = ()


class _ConformalTimeMap:
    """Integrate and invert one expansion history in log scale factor."""

    def __init__(self, scale, hubble, initial_eta):
        """Construct the monotone time integral from physical expansion."""

        self.log_scale = numpy.log(numpy.asarray(scale, dtype=float))
        hubble = numpy.asarray(hubble, dtype=float)
        if (
            self.log_scale.ndim != 1
            or hubble.shape != self.log_scale.shape
            or not numpy.all(numpy.diff(self.log_scale) > 0)
            or not numpy.all(numpy.isfinite(hubble))
            or not numpy.all(hubble > 0)
        ):
            raise ValueError("conformal-time expansion grid is invalid")
        self.rate = PchipInterpolator(
            self.log_scale,
            _C_LIGHT_KM_S / (numpy.exp(self.log_scale) * hubble),
            extrapolate=False,
        )
        self.integral = self.rate.antiderivative()
        self.rate_derivative = self.rate.derivative()
        self.initial_eta = float(initial_eta)
        self.eta_grid = self.initial_eta + self.integral(self.log_scale)
        if not numpy.all(numpy.diff(self.eta_grid) > 0):
            raise ValueError("conformal-time expansion is not monotone")
        self.inverse_seed = PchipInterpolator(
            self.eta_grid, self.log_scale, extrapolate=False
        )
        self._last_sample = None

    def eta_of_a(self, scale):
        """Return conformal time, with linear endpoint extrapolation."""

        scale = numpy.asarray(scale, dtype=float)
        limits = numpy.exp(self.log_scale[[0, -1]])
        clipped = numpy.clip(scale, limits[0], limits[1])
        result = self.initial_eta + self.integral(numpy.log(clipped))
        for index, mask in ((0, scale < limits[0]), (-1, scale > limits[1])):
            slope = limits[index] / self.rate(self.log_scale[index])
            result = numpy.where(
                mask,
                self.eta_grid[index] + (scale - limits[index]) / slope,
                result,
            )
        return result

    def values(self, eta):
        """Return scale factor and its first two conformal derivatives."""

        eta = numpy.asarray(eta, dtype=float)
        scalar = eta.ndim == 0
        cached = self._last_sample
        if scalar and cached is not None and cached[0] == float(eta):
            return cached[1]
        if scalar:
            value = float(eta)
            if value < self.eta_grid[0] or value > self.eta_grid[-1]:
                index = 0 if value < self.eta_grid[0] else -1
                endpoint = math.exp(float(self.log_scale[index]))
                first = endpoint / float(self.rate(self.log_scale[index]))
                result = (
                    endpoint + first * (value - self.eta_grid[index]),
                    first,
                    0.0,
                )
            else:
                interval = min(
                    max(int(numpy.searchsorted(self.eta_grid, value)) - 1, 0),
                    len(self.eta_grid) - 2,
                )
                lower = float(self.log_scale[interval])
                upper = float(self.log_scale[interval + 1])
                loga = min(max(float(self.inverse_seed(value)), lower), upper)
                for _ in range(6):
                    residual = float(
                        self.initial_eta + self.integral(loga) - value
                    )
                    if residual == 0.0:
                        break
                    if residual < 0.0:
                        lower = loga
                    else:
                        upper = loga
                    updated = loga - residual / float(self.rate(loga))
                    if not lower <= updated <= upper:
                        updated = 0.5 * (lower + upper)
                    if updated == loga:
                        break
                    loga = updated
                tolerance = (
                    32
                    * numpy.finfo(float).eps
                    * max(abs(value), abs(self.initial_eta), 1e-30)
                )
                if (
                    abs(self.initial_eta + self.integral(loga) - value)
                    > tolerance
                ):
                    loga = brentq(
                        lambda x: self.initial_eta + self.integral(x) - value,
                        lower,
                        upper,
                        xtol=1e-14,
                    )
                scale = math.exp(loga)
                rate = float(self.rate(loga))
                result = (
                    scale,
                    scale / rate,
                    scale * (rate - self.rate_derivative(loga)) / rate**3,
                )
            result = tuple(float(item) for item in result)
            self._last_sample = (value, result)
            return result
        clipped = numpy.clip(eta, self.eta_grid[0], self.eta_grid[-1])
        intervals = numpy.clip(
            numpy.searchsorted(self.eta_grid, clipped) - 1,
            0,
            len(self.eta_grid) - 2,
        )
        lower = self.log_scale[intervals].copy()
        upper = self.log_scale[intervals + 1].copy()
        loga = numpy.clip(
            numpy.asarray(self.inverse_seed(clipped), dtype=float),
            lower,
            upper,
        )
        for _ in range(6):
            residual = self.initial_eta + self.integral(loga) - clipped
            lower = numpy.where(residual < 0, loga, lower)
            upper = numpy.where(residual > 0, loga, upper)
            updated = loga - residual / self.rate(loga)
            loga = numpy.where(
                (updated >= lower) & (updated <= upper),
                updated,
                0.5 * (lower + upper),
            )
        residual = numpy.abs(self.initial_eta + self.integral(loga) - clipped)
        tolerance = (
            32
            * numpy.finfo(float).eps
            * numpy.maximum(
                numpy.maximum(numpy.abs(clipped), abs(self.initial_eta)), 1e-30
            )
        )
        for index in numpy.flatnonzero(residual > tolerance):
            target = clipped.flat[index]
            loga.flat[index] = brentq(
                lambda x: self.initial_eta + self.integral(x) - target,
                lower.flat[index],
                upper.flat[index],
                xtol=1e-14,
            )
        scale = numpy.exp(loga)
        rate = self.rate(loga)
        first = scale / rate
        second = scale * (rate - self.rate_derivative(loga)) / rate**3
        for index, mask in (
            (0, eta < self.eta_grid[0]),
            (-1, eta > self.eta_grid[-1]),
        ):
            endpoint = numpy.exp(self.log_scale[index])
            slope = endpoint / self.rate(self.log_scale[index])
            scale = numpy.where(
                mask, endpoint + slope * (eta - self.eta_grid[index]), scale
            )
            first = numpy.where(mask, slope, first)
            second = numpy.where(mask, 0.0, second)
        return scale, first, second

    def hubble(self, eta):
        """Return the expansion rate consistent with the time mapping."""

        scale, first, _ = self.values(eta)
        return _C_LIGHT_KM_S * first / scale**2


class _ConformalScale:
    """Expose the scale factor and its supported derivatives as callables."""

    def __init__(self, mapping, order=0):
        """Select a derivative of the shared conformal-time mapping."""

        self.mapping = mapping
        self.order = order

    def __call__(self, eta):
        """Evaluate the selected scale-factor derivative."""

        return self.mapping.values(eta)[self.order]

    def derivative(self, order=1):
        """Return the requested conformal-time derivative."""

        order = self.order + order
        if order not in (0, 1, 2):
            raise ValueError("conformal scale derivative is unsupported")
        return _ConformalScale(self.mapping, order)


@dataclass(slots=True)
class _CustomCMBBackgroundData:
    """Background and recombination tables for declared execution."""

    a_grid: numpy.ndarray
    z_grid: numpy.ndarray
    eta_grid: numpy.ndarray
    eta0: float
    chi_grid: numpy.ndarray
    da_grid: numpy.ndarray
    H_grid: numpy.ndarray
    Hconf_grid: numpy.ndarray
    tau_grid: numpy.ndarray
    tau_dot_grid: numpy.ndarray
    visibility_grid: numpy.ndarray
    x_e_grid: numpy.ndarray
    matter_temperature_grid: numpy.ndarray
    n_e_grid: numpy.ndarray
    n_H_grid: numpy.ndarray
    sound_speed_grid: numpy.ndarray
    baryon_sound_speed_sq_grid: numpy.ndarray
    sound_horizon_mpc: float
    reionization_z: float
    reionization_tau: float
    eta_rec: float
    a_rec: float
    z_rec: float
    eta_of_a: Callable
    a_of_eta: _ConformalScale
    z_of_eta: PchipInterpolator
    H_of_eta: Callable
    chi_of_eta: PchipInterpolator
    da_of_eta: PchipInterpolator
    tau_of_eta: PchipInterpolator
    tau_dot_of_eta: PchipInterpolator
    visibility_of_eta: PchipInterpolator
    x_e_of_eta: PchipInterpolator
    matter_temperature_of_eta: PchipInterpolator
    sound_speed_of_eta: PchipInterpolator
    baryon_sound_speed_sq_of_eta: PchipInterpolator
    dark_energy_audit: Mapping[str, Any] = field(default_factory=dict)
    modified_background_audit: Mapping[str, Any] = field(default_factory=dict)
    drag_sound_horizon_mpc: float = float("nan")
    drag_redshift: float = float("nan")
    resolution_evidence: Mapping[str, Any] = field(default_factory=dict)
    massive_neutrino_density_grid: numpy.ndarray | None = None
    massive_neutrino_pressure_grid: numpy.ndarray | None = None

    def sample(
        self, eta_values: numpy.ndarray | float
    ) -> dict[str, numpy.ndarray]:
        """Return the background quantities interpolated at ``eta_values``."""

        eta_arr = numpy.asarray(eta_values, dtype=float)
        return {
            "a": numpy.asarray(self.a_of_eta(eta_arr), dtype=float),
            "z": numpy.asarray(self.z_of_eta(eta_arr), dtype=float),
            "H": numpy.asarray(self.H_of_eta(eta_arr), dtype=float),
            "chi": numpy.asarray(self.chi_of_eta(eta_arr), dtype=float),
            "angular_diameter_distance": numpy.asarray(
                self.da_of_eta(eta_arr), dtype=float
            ),
            "tau": numpy.asarray(self.tau_of_eta(eta_arr), dtype=float),
            "tau_dot": numpy.asarray(
                self.tau_dot_of_eta(eta_arr), dtype=float
            ),
            "visibility": numpy.asarray(
                self.visibility_of_eta(eta_arr), dtype=float
            ),
            "x_e": numpy.asarray(self.x_e_of_eta(eta_arr), dtype=float),
            "matter_temperature": numpy.asarray(
                self.matter_temperature_of_eta(eta_arr), dtype=float
            ),
            "sound_speed": numpy.asarray(
                self.sound_speed_of_eta(eta_arr), dtype=float
            ),
            "baryon_sound_speed_sq": numpy.asarray(
                self.baryon_sound_speed_sq_of_eta(eta_arr), dtype=float
            ),
        }


_BACKGROUND_INTERPOLATION_FIELDS = {
    "a_of_eta": "a_grid",
    "z_of_eta": "z_grid",
    "H_of_eta": "H_grid",
    "chi_of_eta": "chi_grid",
    "da_of_eta": "da_grid",
    "tau_of_eta": "tau_grid",
    "tau_dot_of_eta": "tau_dot_grid",
    "visibility_of_eta": "visibility_grid",
    "x_e_of_eta": "x_e_grid",
    "matter_temperature_of_eta": "matter_temperature_grid",
    "sound_speed_of_eta": "sound_speed_grid",
    "baryon_sound_speed_sq_of_eta": "baryon_sound_speed_sq_grid",
}


def _background_raw_product(background):
    """Retain raw background tables without a convergence certificate."""

    excluded = {*_BACKGROUND_INTERPOLATION_FIELDS, "eta_of_a"}
    product = {
        entry.name: getattr(background, entry.name)
        for entry in fields(_CustomCMBBackgroundData)
        if entry.name not in excluded
    }
    product["resolution_evidence"] = {
        key: value
        for key, value in background.resolution_evidence.items()
        if key != "refinement"
    }
    return product


def _background_from_raw_product(product):
    """Validate tables and rebuild the original declared interpolators."""

    excluded = {*_BACKGROUND_INTERPOLATION_FIELDS, "eta_of_a"}
    expected = {
        entry.name
        for entry in fields(_CustomCMBBackgroundData)
        if entry.name not in excluded
    }
    if not isinstance(product, Mapping) or set(product) != expected:
        raise ValueError("durable background fields differ")
    values = dict(product)
    eta = values["eta_grid"]
    scale = values["a_grid"]
    if (
        not isinstance(eta, numpy.ndarray)
        or eta.ndim != 1
        or eta.size < 2
        or not isinstance(scale, numpy.ndarray)
        or scale.shape != eta.shape
        or not numpy.all(numpy.diff(eta) > 0)
        or not numpy.all(numpy.diff(scale) > 0)
    ):
        raise ValueError("durable background grids are invalid")
    for name, raw in values.items():
        if (
            name.endswith("_grid")
            and raw is not None
            and (
                not isinstance(raw, numpy.ndarray)
                or raw.shape != eta.shape
                or not numpy.all(numpy.isfinite(raw))
            )
        ):
            raise ValueError("durable background table is invalid: " + name)
    for name in (
        "dark_energy_audit",
        "modified_background_audit",
        "resolution_evidence",
    ):
        if not isinstance(values[name], Mapping):
            raise ValueError("durable background metadata is invalid")
    if "refinement" in values["resolution_evidence"]:
        raise ValueError("durable background contains a certificate")
    for name in (
        "eta0",
        "sound_horizon_mpc",
        "reionization_z",
        "reionization_tau",
        "eta_rec",
        "a_rec",
        "z_rec",
        "drag_sound_horizon_mpc",
        "drag_redshift",
    ):
        if not isinstance(values[name], (int, float)) or not numpy.isfinite(
            values[name]
        ):
            raise ValueError("durable background scalar is invalid: " + name)
    mapping = _ConformalTimeMap(scale, values["H_grid"], eta[0])
    if not numpy.allclose(mapping.eta_grid, eta, rtol=2e-14, atol=1e-12):
        raise ValueError("durable conformal-time mapping differs")
    values["eta_of_a"] = mapping.eta_of_a
    for name, table in _BACKGROUND_INTERPOLATION_FIELDS.items():
        if name == "a_of_eta":
            values[name] = _ConformalScale(mapping)
        elif name == "H_of_eta":
            values[name] = mapping.hubble
        else:
            values[name] = PchipInterpolator(
                eta, values[table], extrapolate=True
            )
    return _CustomCMBBackgroundData(**values)


def _physical_runtime_scalars(
    physical_params: _CustomCMBPhysicalParameters,
) -> dict[str, float]:
    """Return the documented physical runtime scalars for graph execution."""

    runtime_scalars = {
        "H0_km_s_Mpc": float(physical_params.H0_km_s_Mpc),
        "hubble_ratio": float(physical_params.hubble_ratio),
        "H0_over_c_Mpc_inv": float(physical_params.H0_over_c_Mpc_inv),
        "rho_crit0_kg_m3": float(physical_params.rho_crit0_kg_m3),
        "ombh2": float(physical_params.ombh2),
        "Omega_b0": float(physical_params.Omega_b0),
        "Omega_gamma0": float(physical_params.Omega_gamma0),
        "YHe": float(physical_params.YHe),
        "primordial_amplitude": float(physical_params.primordial_amplitude),
        "primordial_spectral_index": float(
            physical_params.primordial_spectral_index
        ),
        "Tcmb_K": float(physical_params.Tcmb_K),
        "n_b0_m3": float(physical_params.n_b0_m3),
        "n_H0_m3": float(physical_params.n_H0_m3),
        "rho_b0_kg_m3": float(physical_params.rho_b0_kg_m3),
    }
    optional_scalars = {
        "omch2": physical_params.omch2,
        "Omega_c0": physical_params.Omega_c0,
        "Omega_m0": physical_params.Omega_m0_background,
        "Omega_nu0": physical_params.Omega_nu0,
        "Omega_r0": physical_params.Omega_r0,
        "Omega_k0": physical_params.Omega_k0,
        "Omega_de0": physical_params.Omega_de0,
        "w0": physical_params.dark_energy_eos0,
        "wa": physical_params.dark_energy_eos1,
        "Neff": physical_params.Neff,
        "tensor_to_scalar_ratio": physical_params.tensor_to_scalar_ratio,
        "tensor_spectral_index": physical_params.tensor_spectral_index,
        "rho_c0_kg_m3": physical_params.rho_c0_kg_m3,
    }
    for name, value in optional_scalars.items():
        if value is None:
            continue
        runtime_scalars[name] = float(value)
    return runtime_scalars


@dataclass(frozen=True, slots=True)
class CustomCMBSpectrumData:
    """Internal transfer-component and spectrum payload for CMB outputs."""

    ell_grid: numpy.ndarray
    k_grid: numpy.ndarray
    transfer_components: Mapping[str, numpy.ndarray]
    spectra: Mapping[str, numpy.ndarray]
    runtime_envelope: Mapping[str, Any] = field(default_factory=dict)
    spectrum_availability: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze cached arrays and mappings before exposing the payload."""

        ell_grid = numpy.asarray(self.ell_grid)
        k_grid = numpy.asarray(self.k_grid)
        ell_grid.setflags(write=False)
        k_grid.setflags(write=False)
        transfer_components = {}
        for name, values in self.transfer_components.items():
            array = numpy.asarray(values)
            array.setflags(write=False)
            transfer_components[str(name)] = array
        spectra = {}
        for name, values in self.spectra.items():
            array = numpy.asarray(values)
            array.setflags(write=False)
            spectra[canonical_cmb_spectrum_name(name)] = array
        object.__setattr__(self, "ell_grid", ell_grid)
        object.__setattr__(self, "k_grid", k_grid)
        object.__setattr__(
            self,
            "transfer_components",
            FrozenMapping(transfer_components),
        )
        object.__setattr__(self, "spectra", FrozenMapping(spectra))
        object.__setattr__(
            self,
            "runtime_envelope",
            FrozenMapping(self.runtime_envelope),
        )
        object.__setattr__(
            self,
            "spectrum_availability",
            FrozenMapping(
                {
                    canonical_cmb_spectrum_name(name): str(status)
                    for name, status in self.spectrum_availability.items()
                }
            ),
        )

    def _transfer_component(self, name: str) -> numpy.ndarray:
        """Return one declared transfer or fail instead of fabricating it."""

        if name not in self.transfer_components:
            raise KeyError(f"Transfer component '{name}' is unavailable")
        return numpy.asarray(self.transfer_components[name])

    def _spectrum(self, name: str) -> numpy.ndarray:
        """Return one computed spectrum or fail instead of returning empty."""

        if name not in self.spectra:
            status = self.spectrum_availability.get(name, "unavailable")
            raise KeyError(f"Spectrum '{name}' is {status}")
        return numpy.asarray(self.spectra[name])

    @property
    def Delta_l_T(self) -> numpy.ndarray:
        """Return the temperature transfer component when present."""

        return self._transfer_component("temperature")

    @property
    def Delta_l_E(self) -> numpy.ndarray:
        """Return the E-mode transfer component when present."""

        return self._transfer_component("polarization_e")

    @property
    def C_l_TT(self) -> numpy.ndarray:
        """Return the TT power spectrum when present."""

        return self._spectrum("TT")

    @property
    def C_l_TE(self) -> numpy.ndarray:
        """Return the TE power spectrum when present."""

        return self._spectrum("TE")

    @property
    def C_l_EE(self) -> numpy.ndarray:
        """Return the EE power spectrum when present."""

        return self._spectrum("EE")


@dataclass(frozen=True, slots=True)
class CustomCMBTransferData:
    """Cache transfer products independently from primordial spectra."""

    ell_grid: numpy.ndarray
    k_grid: numpy.ndarray
    transfer_components: Mapping[str, numpy.ndarray]
    runtime_envelope: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze transfer arrays and diagnostic mappings in the cache."""

        ell_grid = numpy.asarray(self.ell_grid)
        k_grid = numpy.asarray(self.k_grid)
        ell_grid.setflags(write=False)
        k_grid.setflags(write=False)
        transfer_components = {}
        for name, values in self.transfer_components.items():
            array = numpy.asarray(values)
            array.setflags(write=False)
            transfer_components[str(name)] = array
        object.__setattr__(self, "ell_grid", ell_grid)
        object.__setattr__(self, "k_grid", k_grid)
        object.__setattr__(
            self,
            "transfer_components",
            FrozenMapping(transfer_components),
        )
        object.__setattr__(
            self,
            "runtime_envelope",
            FrozenMapping(self.runtime_envelope),
        )


@dataclass(frozen=True, slots=True)
class _DeclaredProjectionKernelBatch:
    """Cache scalar, vector, and tensor radial projection kernels."""

    j_l: numpy.ndarray
    j_l_derivative: numpy.ndarray
    j_l_second_derivative: numpy.ndarray
    e_kernel: numpy.ndarray
    b_kernel: numpy.ndarray
    vector_temperature_1: numpy.ndarray
    vector_temperature_2: numpy.ndarray
    vector_e: numpy.ndarray
    vector_b: numpy.ndarray
    tensor_temperature: numpy.ndarray
    tensor_e: numpy.ndarray
    tensor_b: numpy.ndarray


def _resolve_declared_accuracy_controls(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the engine-owned accuracy envelope for ``contract``."""

    engine_controls = contract.get("_engine_accuracy_controls")
    if isinstance(engine_controls, Mapping):
        return engine_controls

    perturbation_data = contract.get("perturbation_data")
    if perturbation_data is not None:
        return getattr(perturbation_data, "accuracy_controls", {}) or {}
    perturbations = contract.get("perturbations", {}) or {}
    if isinstance(perturbations, Mapping):
        return perturbations.get("accuracy_controls", {}) or {}
    return {}


def _accuracy_control_value(
    controls: Mapping[str, Any],
    key: str,
) -> Any:
    """Return one accuracy value from the declared control envelopes.

    Projection controls are grouped under ``los_phase_quadrature`` in model
    contracts.  Resolving that group here keeps the declaration authoritative
    for both production and fixed-point diagnostics instead of silently
    falling back to a different phase density.
    """

    if key in controls:
        return controls[key]
    for group_name in (
        "runtime_envelope",
        "los_phase_quadrature",
        "production_scalar_convergence",
    ):
        group = controls.get(group_name)
        if isinstance(group, Mapping) and key in group:
            return group[key]
    return None


def _accuracy_control_positive_int(
    controls: Mapping[str, Any],
    key: str,
) -> int | None:
    """Return one positive integer accuracy-control value when present."""

    value = _accuracy_control_value(controls, key)
    if value is None:
        return None
    numeric = int(
        _coerce_numeric_scalar(
            value,
            name=f"cmb.perturbations.accuracy_controls.{key}",
        )
    )
    if numeric < 1:
        raise ValueError(
            f"cmb.perturbations.accuracy_controls.{key} must be positive"
        )
    return numeric


def _get_cached_custom_cmb_background(
    cache_key: tuple[Any, ...],
) -> "_CustomCMBBackgroundData":
    """Return a cached declared background payload."""

    cached = cache.get_cmb_background(cache_key)
    if cached is None:  # pragma: no cover - callers guard existence first
        raise KeyError(cache_key)
    return cached


def _get_cached_custom_cmb_spectrum_data(
    cache_key: tuple[Any, ...],
) -> "CustomCMBSpectrumData":
    """Return a cached declared spectrum payload."""

    cached = cache.get_cmb_spectrum(cache_key)
    if cached is None:  # pragma: no cover - callers guard existence first
        raise KeyError(cache_key)
    return cached


def _get_cached_spherical_bessel_values(
    ell: int,
    x_signature: str,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return cached spherical Bessel values for one ell and x-grid."""

    cache_key = (int(ell), x_signature)
    cached = cache.get_bessel_values(cache_key)
    if cached is not None:
        return cached
    x_values = cache.get_bessel_inputs(x_signature)
    if x_values is None:  # pragma: no cover - projection stores inputs first
        raise KeyError(x_signature)
    values = (
        spherical_jn(int(ell), x_values),
        spherical_jn(int(ell), x_values, derivative=True),
    )
    cache.set_bessel_values(cache_key, values)
    return values


def _compute_spherical_bessel_batch(
    ell_signature: tuple[int, ...],
    x_values: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Compute requested radial Bessel values with bounded work arrays."""

    if not ell_signature:
        empty = numpy.empty((0, numpy.asarray(x_values).size), dtype=float)
        return empty, empty.copy()
    ell_indices = numpy.asarray(ell_signature, dtype=int)
    x_array = numpy.asarray(x_values, dtype=float)
    if numpy.any(x_array < 0.0):
        positive_x_array = numpy.abs(x_array)
        positive_bessel = _compute_spherical_bessel_batch(
            ell_signature,
            positive_x_array,
        )
        positive_values = positive_bessel[0]
        positive_derivatives = positive_bessel[1]
        value_parity = numpy.where(ell_indices % 2 == 0, 1.0, -1.0)
        derivative_parity = -value_parity
        negative_mask = x_array < 0.0
        values = positive_values.copy()
        derivatives = positive_derivatives.copy()
        values[:, negative_mask] *= value_parity[:, numpy.newaxis]
        derivatives[:, negative_mask] *= derivative_parity[:, numpy.newaxis]
        return values, derivatives

    maximum_ell = max(int(ell_indices.max()), 1)
    # A mode can require a long physical time grid. Partition columns of
    # the recurrence rather than materializing all its intermediate orders
    # at once; the returned requested rows and their arithmetic are intact.
    column_count = max(1, _BESSEL_RECURRENCE_CELL_BUDGET // (maximum_ell + 65))
    if x_array.size > column_count:
        result = numpy.empty((len(ell_signature), x_array.size), dtype=float)
        derivative_result = numpy.empty_like(result)
        for start in range(0, x_array.size, column_count):
            stop = min(start + column_count, x_array.size)
            part, derivative_part = _compute_spherical_bessel_batch(
                ell_signature, x_array[start:stop]
            )
            result[:, start:stop] = part
            derivative_result[:, start:stop] = derivative_part
        return result, derivative_result
    values = numpy.zeros((maximum_ell + 1, x_array.size), dtype=float)
    positive_mask = x_array > 0.0
    zero_mask = ~positive_mask
    positive_indices = numpy.flatnonzero(positive_mask)
    if positive_indices.size:
        positive_x = x_array[positive_mask]
        downward_mask = positive_x <= float(maximum_ell)
        if numpy.any(downward_mask):
            downward_x = positive_x[downward_mask]
            downward_columns = positive_indices[downward_mask]
            # The downward recurrence is normalized at j_0.  Its numerical
            # error depends on the highest order at which it is started, so
            # choosing that order from the caller's ell subset makes a low
            # multipole change when a high multipole is requested alongside
            # it.  Use the same phase-derived safe order for every request;
            # only the requested rows are copied into the output below.
            effective_maximum = (
                numpy.ceil(
                    (
                        downward_x
                        + 32.0
                        + 8.0 * numpy.sqrt(numpy.maximum(downward_x, 0.0))
                    )
                    / 32.0
                ).astype(int)
                * 32
            )
            for local_maximum in numpy.unique(effective_maximum):
                column_mask = effective_maximum == local_maximum
                group_x = downward_x[column_mask]
                group_columns = downward_columns[column_mask]
                group_maximum = max(int(local_maximum), 1)
                safe_x = numpy.maximum(group_x, 1.0e-300)
                work = numpy.zeros((group_maximum + 1, group_x.size))
                scales = numpy.zeros_like(work)
                current = numpy.ones(group_x.size)
                next_value = numpy.zeros(group_x.size)
                log_scale = numpy.zeros(group_x.size)
                for order in range(group_maximum + 64, 0, -1):
                    previous = (2.0 * order + 1.0) / safe_x * current
                    previous -= next_value
                    magnitude = numpy.maximum(
                        numpy.abs(previous),
                        numpy.abs(current),
                    )
                    rescale_mask = (magnitude > 1.0e100) | (
                        (magnitude > 0.0) & (magnitude < 1.0e-100)
                    )
                    factors = numpy.ones(group_x.size)
                    factors[rescale_mask] = magnitude[rescale_mask]
                    previous[rescale_mask] /= factors[rescale_mask]
                    current[rescale_mask] /= factors[rescale_mask]
                    log_scale[rescale_mask] += numpy.log(factors[rescale_mask])
                    if order - 1 <= group_maximum:
                        work[order - 1] = previous
                        scales[order - 1] = log_scale
                    next_value, current = current, previous
                work *= numpy.exp(scales - scales[0])
                work *= numpy.sinc(group_x / math.pi) / work[0]
                copy_rows = min(group_maximum, maximum_ell) + 1
                values[:copy_rows, group_columns] = work[:copy_rows]
        upward_mask = ~downward_mask
        if numpy.any(upward_mask):
            upward_x = positive_x[upward_mask]
            upward_values = numpy.zeros((maximum_ell + 1, upward_x.size))
            upward_values[0] = numpy.sin(upward_x) / upward_x
            if maximum_ell >= 1:
                upward_values[1] = (
                    numpy.sin(upward_x) / upward_x**2
                    - numpy.cos(upward_x) / upward_x
                )
            for order in range(1, maximum_ell):
                upward_values[order + 1] = (
                    2.0 * order + 1.0
                ) / upward_x * upward_values[order] - upward_values[order - 1]
            values[:, positive_indices[upward_mask]] = upward_values
    if numpy.any(zero_mask):
        zero_values, _ = _get_zero_argument_bessel_batch(
            tuple(range(maximum_ell + 1)),
            int(numpy.count_nonzero(zero_mask)),
        )
        values[:, zero_mask] = zero_values

    selected_values = values[ell_indices]
    derivatives = numpy.empty_like(selected_values)
    safe_x = numpy.maximum(x_array, 1.0e-300)
    for row, ell_value in enumerate(ell_indices):
        if ell_value == 0:
            derivatives[row] = -values[1]
        else:
            derivatives[row] = (
                values[ell_value - 1]
                - (float(ell_value) + 1.0) * values[ell_value] / safe_x
            )
    if numpy.any(zero_mask):
        _, zero_derivatives = _get_zero_argument_bessel_batch(
            tuple(int(value) for value in ell_indices),
            int(numpy.count_nonzero(zero_mask)),
        )
        derivatives[:, zero_mask] = zero_derivatives
    return selected_values, derivatives


def _compute_spherical_bessel_mode_batch(
    ell_signature: tuple[int, ...],
    x_values: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Compute one radial-order batch for several Fourier-mode grids.

    Flattening the mode and conformal-time axes lets the recurrence share its
    order loop across modes.  The returned axes are ``(ell, mode, eta)`` so
    projection can retain one cache entry per mode without repeating the
    expensive radial recurrence.
    """

    grids = numpy.asarray(x_values, dtype=float)
    if grids.ndim != 2:
        raise ValueError("Mode Bessel inputs must have shape (mode, eta)")
    mode_count, eta_count = grids.shape
    if mode_count == 0 or eta_count == 0:
        empty = numpy.empty(
            (len(ell_signature), mode_count, eta_count),
            dtype=float,
        )
        return empty, empty.copy()
    values, derivatives = _compute_spherical_bessel_batch(
        ell_signature,
        grids.reshape(-1),
    )
    return (
        numpy.asarray(values, dtype=float).reshape(
            len(ell_signature),
            mode_count,
            eta_count,
        ),
        numpy.asarray(derivatives, dtype=float).reshape(
            len(ell_signature),
            mode_count,
            eta_count,
        ),
    )


def _get_zero_argument_bessel_batch(
    ell_signature: tuple[int, ...],
    column_count: int,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the exact spherical-Bessel limits at zero argument."""

    values = numpy.zeros((len(ell_signature), column_count), dtype=float)
    derivatives = numpy.zeros_like(values)
    for row, ell_value in enumerate(ell_signature):
        if ell_value == 0:
            values[row] = 1.0
        elif ell_value == 1:
            derivatives[row] = 1.0 / 3.0
    return values, derivatives


def _get_cached_declared_projection_kernel_batch(
    ell_signature: tuple[int, ...],
    x_signature: str,
    *,
    x_values: numpy.ndarray | None = None,
    precomputed_bessel: (
        tuple[tuple[int, ...], numpy.ndarray, numpy.ndarray] | None
    ) = None,
    required_sectors: Iterable[str] | None = None,
) -> _DeclaredProjectionKernelBatch:
    """Return cached radial kernels, allocating only declared sectors."""

    sector_key = (
        ("all",)
        if required_sectors is None
        else tuple(sorted({str(value) for value in required_sectors}))
    )
    cache_key = (ell_signature, x_signature, sector_key)
    cached = cache.get_declared_projection_kernel_batch(cache_key)
    if cached is not None:
        return cached
    cached_x_values = cache.get_bessel_inputs(x_signature)
    if cached_x_values is None:
        cached_x_values = x_values
    if cached_x_values is None:
        # Projection normally supplies the mode-local grid when a bounded
        # cache evicts an older mode before its prepared kernel is consumed.
        # Keep this guard for direct helper callers that omit both sources.
        raise KeyError(x_signature)
    x_values = numpy.asarray(cached_x_values, dtype=float)
    shape = (len(ell_signature), x_values.size)
    if precomputed_bessel is None:
        j_l_matrix, j_l_derivative_matrix = _compute_spherical_bessel_batch(
            ell_signature,
            numpy.asarray(x_values, dtype=float),
        )
    else:
        precomputed_ells, precomputed_values, precomputed_derivatives = (
            precomputed_bessel
        )
        precomputed_index = {
            int(ell_value): index
            for index, ell_value in enumerate(precomputed_ells)
        }
        try:
            selected_indices = [
                precomputed_index[int(ell_value)]
                for ell_value in ell_signature
            ]
        except KeyError as exc:
            raise ValueError(
                "Precomputed projection Bessel values do not cover the "
                "requested ell batch."
            ) from exc
        j_l_matrix = numpy.asarray(
            precomputed_values[selected_indices],
            dtype=float,
        )
        j_l_derivative_matrix = numpy.asarray(
            precomputed_derivatives[selected_indices],
            dtype=float,
        )
    j_l_second_derivative_matrix = numpy.empty(shape, dtype=float)
    e_kernel = numpy.zeros(shape, dtype=float)
    b_kernel = numpy.zeros(shape, dtype=float)
    needs_vector = "all" in sector_key or "vector" in sector_key
    needs_tensor = "all" in sector_key or "tensor" in sector_key
    empty_kernel = numpy.empty((0, 0), dtype=float)
    vector_temperature_1 = (
        numpy.zeros(shape, dtype=float) if needs_vector else empty_kernel
    )
    vector_temperature_2 = (
        numpy.zeros(shape, dtype=float) if needs_vector else empty_kernel
    )
    vector_e = (
        numpy.zeros(shape, dtype=float) if needs_vector else empty_kernel
    )
    vector_b = (
        numpy.zeros(shape, dtype=float) if needs_vector else empty_kernel
    )
    tensor_temperature = (
        numpy.zeros(shape, dtype=float) if needs_tensor else empty_kernel
    )
    tensor_e = (
        numpy.zeros(shape, dtype=float) if needs_tensor else empty_kernel
    )
    tensor_b = (
        numpy.zeros(shape, dtype=float) if needs_tensor else empty_kernel
    )
    zero_mask = numpy.asarray(x_values == 0.0, dtype=bool)
    safe_x = numpy.where(
        zero_mask,
        1.0,
        numpy.asarray(x_values, dtype=float),
    )
    inverse_x = 1.0 / safe_x
    inverse_x_sq = inverse_x * inverse_x
    for ell_index, ell_value in enumerate(ell_signature):
        j_l = j_l_matrix[ell_index]
        j_l_derivative = j_l_derivative_matrix[ell_index]
        j_l_second_derivative_matrix[ell_index] = (
            float(ell_value * (ell_value + 1)) * inverse_x_sq * j_l
            - j_l
            - 2.0 * inverse_x * j_l_derivative
        )
        if int(ell_value) < 2:
            continue
        prefactor = math.exp(
            0.5
            * (
                math.lgamma(int(ell_value) + 3)
                - math.lgamma(int(ell_value) - 1)
            )
        )
        vector_prefactor = math.sqrt(
            float((int(ell_value) - 1) * (int(ell_value) + 2))
        )
        spherical_jn_second = (
            float(ell_value) * float(ell_value + 1) * inverse_x_sq - 1.0
        ) * j_l - 2.0 * inverse_x * j_l_derivative
        e_kernel[ell_index] = prefactor * j_l * inverse_x_sq
        b_kernel[ell_index] = (
            0.5 * prefactor * (j_l_derivative + 2.0 * j_l * inverse_x)
        )
        if needs_vector:
            vector_temperature_1[ell_index] = (
                math.sqrt(float(ell_value * (ell_value + 1)) / 2.0)
                * j_l
                * inverse_x
            )
            vector_temperature_2[ell_index] = math.sqrt(
                3.0 * float(ell_value * (ell_value + 1)) / 2.0
            ) * (j_l_derivative * inverse_x - j_l * inverse_x_sq)
            vector_e[ell_index] = (
                0.5
                * vector_prefactor
                * (j_l * inverse_x_sq + j_l_derivative * inverse_x)
            )
            vector_b[ell_index] = 0.5 * vector_prefactor * j_l * inverse_x
        if needs_tensor:
            tensor_temperature[ell_index] = (
                math.sqrt(3.0 / 8.0) * prefactor * j_l * inverse_x_sq
            )
            tensor_e[ell_index] = 0.25 * (
                -j_l
                + spherical_jn_second
                + 2.0 * j_l * inverse_x_sq
                + 4.0 * j_l_derivative * inverse_x
            )
            tensor_b[ell_index] = 0.5 * (
                j_l_derivative + 2.0 * j_l * inverse_x
            )
    if numpy.any(zero_mask):
        zero_indices = numpy.flatnonzero(zero_mask)
        for ell_index, ell_value in enumerate(ell_signature):
            if int(ell_value) == 0:
                zero_second_derivative = -1.0 / 3.0
                zero_slice = (ell_index, zero_indices)
                j_l_second_derivative_matrix[zero_slice] = (
                    zero_second_derivative
                )
            elif int(ell_value) == 2:
                zero_second_derivative = 2.0 / 15.0
                zero_slice = (ell_index, zero_indices)
                j_l_second_derivative_matrix[zero_slice] = (
                    zero_second_derivative
                )
                prefactor = math.sqrt(24.0)
                e_kernel[zero_slice] = prefactor / 15.0
                if needs_vector:
                    vector_temperature_2[zero_slice] = 1.0 / 5.0
                    zero_vector_e = math.sqrt(8.0) / 10.0
                    vector_e[zero_slice] = zero_vector_e
                if needs_tensor:
                    tensor_temperature[zero_slice] = 1.0 / 5.0
                    tensor_e[zero_slice] = 1.0 / 15.0
    batch = _DeclaredProjectionKernelBatch(
        j_l=j_l_matrix,
        j_l_derivative=j_l_derivative_matrix,
        j_l_second_derivative=j_l_second_derivative_matrix,
        e_kernel=e_kernel,
        b_kernel=b_kernel,
        vector_temperature_1=vector_temperature_1,
        vector_temperature_2=vector_temperature_2,
        vector_e=vector_e,
        vector_b=vector_b,
        tensor_temperature=tensor_temperature,
        tensor_e=tensor_e,
        tensor_b=tensor_b,
    )
    cache.set_declared_projection_kernel_batch(cache_key, batch)
    return batch


def _custom_cmb_provider_key(background_provider: Any | None) -> int:
    """Return the provider-independent declared-background cache key.

    Declared background construction is wholly defined by the prepared
    contract and physical parameters; the provider is only the caller's
    ownership context.  Keeping it out of cache identity lets likelihood and
    direct-spectrum calls reuse one completed background and spectrum.
    """

    del background_provider
    return 0


_BACKGROUND_CACHE_PHYSICAL_FIELDS = (
    "H0_km_s_Mpc",
    "hubble_ratio",
    "H0_over_c_Mpc_inv",
    "rho_crit0_kg_m3",
    "ombh2",
    "omch2",
    "Omega_b0",
    "Omega_c0",
    "Omega_m0_background",
    "Omega_gamma0",
    "Omega_nu0",
    "Omega_r0",
    "Omega_k0",
    "Omega_de0",
    "dark_energy_eos0",
    "dark_energy_eos1",
    "YHe",
    "Neff",
    "z_rec",
    "tau_reio",
    "Tcmb_K",
    "n_b0_m3",
    "n_H0_m3",
    "rho_b0_kg_m3",
    "rho_c0_kg_m3",
    "has_cdm",
    "has_dark_energy",
)


def _background_parameter_values_for_cache(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the declared parameter values that affect the background."""

    section = _get_declared_background_section(contract)
    dependency_names: set[str] = set()
    for raw_value in (section.get("derived", {}) or {}).values():
        if isinstance(raw_value, str) and raw_value.strip():
            dependency_names.update(
                _expression_symbol_names(raw_value.strip())
            )
    recombination = section.get("recombination", {}) or {}
    for raw_value in (recombination.get("quantities", {}) or {}).values():
        if isinstance(raw_value, str) and raw_value.strip():
            dependency_names.update(
                _expression_symbol_names(raw_value.strip())
            )
    reionization = section.get("reionization", {}) or {}
    for raw_value in (reionization.get("quantities", {}) or {}).values():
        if isinstance(raw_value, str) and raw_value.strip():
            dependency_names.update(
                _expression_symbol_names(raw_value.strip())
            )
    target_tau = (reionization.get("calibration", {}) or {}).get(
        "target_optical_depth"
    )
    if isinstance(target_tau, str) and target_tau.strip():
        dependency_names.update(_expression_symbol_names(target_tau.strip()))
    parameter_values: dict[str, Any] = {}
    for source_name in ("param_map", "model_parameters"):
        source = contract.get(source_name, {}) or {}
        if not isinstance(source, Mapping):
            continue
        for dependency_name in sorted(dependency_names):
            if dependency_name in source:
                parameter_values[dependency_name] = source[dependency_name]
    return parameter_values


def _custom_cmb_background_cache_key(
    contract: Mapping[str, Any],
    physical_params: _CustomCMBPhysicalParameters,
    numerics: _CustomCMBNumerics,
    background_provider: Any | None,
) -> cache.RuntimeCacheIdentity:
    """Return a cache key for the declared CMB background tables."""

    physical_key = tuple(
        (
            field_name,
            _freeze_for_cache(getattr(physical_params, field_name)),
        )
        for field_name in _BACKGROUND_CACHE_PHYSICAL_FIELDS
    )
    momentum_key = ()
    perturbation_data = contract.get("perturbation_data")
    if perturbation_data is not None:
        from .evolution import _resolve_declared_momentum_grid_runtimes

        parameters = _momentum_model_parameters(contract)
        momentum = _resolve_declared_momentum_grid_runtimes(
            perturbation_data,
            model_parameters=parameters,
            physical_params=physical_params,
        )
        if momentum:
            momentum_key = (
                _freeze_for_cache(parameters),
                tuple(
                    tuple(
                        (
                            entry.name,
                            _freeze_for_cache(getattr(grid, entry.name)),
                        )
                        for entry in fields(grid)
                    )
                    for grid in momentum
                ),
            )
    return cache.RuntimeCacheIdentity(
        contract_static=_freeze_for_cache(
            _get_declared_background_section(contract)
        ),
        model_static=(
            "conformal_time_integral",
            _freeze_for_cache(
                _background_parameter_values_for_cache(contract)
            ),
            physical_key,
            _custom_cmb_provider_key(background_provider),
            momentum_key,
            bool(contract.get("_diagnostic_matrix_fast_path", False)),
        ),
        # The k ladder only changes perturbation sampling, not the
        # background tables. Preserve every other numerical setting.
        request_specific=tuple(
            getattr(numerics, entry.name)
            for entry in fields(numerics)
            if entry.name not in {"k_sample_count", "k_grid_refinement_factor"}
        ),
    )


def _evolution_validation_cache_identity(contract):
    """Separate results produced under different refinement requirements."""

    controls = _resolve_declared_accuracy_controls(contract)
    section = controls.get("adaptive_evolution")
    if section is None:
        section = controls.get("scalar_evolution_convergence")
    if isinstance(section, Mapping) and section.get("enabled", True):
        return ("evolution_validation", _EVOLUTION_VALIDATION_VERSION)
    return None


def _custom_cmb_spectrum_cache_key(
    contract_or_params: Mapping[str, Any],
    ells: Iterable[int],
    background_provider: Any | None,
    requested_spectra: Iterable[str] | None = None,
) -> cache.RuntimeCacheIdentity:
    """Return a cache key for declared spectrum transfer data."""

    ell_key = tuple(int(ell) for ell in numpy.asarray(list(ells), dtype=int))
    requested_key = None
    if requested_spectra is not None:
        requested_key = tuple(
            sorted(
                {
                    canonical_cmb_spectrum_name(name)
                    for name in requested_spectra
                }
            )
        )
    request_identity = (
        ell_key,
        requested_key,
        ("declared_time_features", _DECLARED_TIME_FEATURE_VERSION),
    )
    validation_identity = _evolution_validation_cache_identity(
        contract_or_params
    )
    if validation_identity is not None:
        request_identity += (validation_identity,)
    if scaled_arithmetic._NORMALIZED_BDF_VERSION is not None:
        request_identity += (
            (
                "normalized_bdf",
                scaled_arithmetic._NORMALIZED_BDF_VERSION,
                scaled_arithmetic._NORMALIZED_BDF_SCALE_SCHEMA,
            ),
        )
    return cache.RuntimeCacheIdentity(
        contract_static=_freeze_for_cache(
            _contract_structural_cache_view(contract_or_params)
        ),
        model_static=(
            _custom_cmb_provider_key(background_provider),
            _freeze_for_cache(
                _contract_dynamic_cache_view(contract_or_params)
            ),
        ),
        request_specific=request_identity,
    )


_PRIMORDIAL_CACHE_PARAMETER_NAMES = frozenset(
    name
    for name in _PHYSICAL_QUANTITY_ALIASES["primordial_amplitude"]
    + _PHYSICAL_QUANTITY_ALIASES["primordial_spectral_index"]
    + _PHYSICAL_QUANTITY_ALIASES["tensor_to_scalar_ratio"]
    + _PHYSICAL_QUANTITY_ALIASES["tensor_spectral_index"]
)
_PRIMORDIAL_CACHE_PARAMETER_NAMES_LOWER = frozenset(
    name.lower() for name in _PRIMORDIAL_CACHE_PARAMETER_NAMES
)


def _contract_transfer_dynamic_cache_view(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return bound parameters that can change transfer products."""

    dynamic_values: dict[str, Any] = {}
    for parameter_group in ("param_map", "model_parameters"):
        raw_values = contract.get(parameter_group)
        if not isinstance(raw_values, Mapping):
            continue
        dynamic_values[parameter_group] = {
            str(name): value
            for name, value in raw_values.items()
            if str(name) not in _PRIMORDIAL_CACHE_PARAMETER_NAMES
            and str(name).lower()
            not in _PRIMORDIAL_CACHE_PARAMETER_NAMES_LOWER
        }
    return dynamic_values


def _custom_cmb_transfer_cache_key(
    contract_or_params: Mapping[str, Any],
    ells: Iterable[int],
    background_provider: Any | None,
    requested_spectra: Iterable[str] | None = None,
) -> cache.RuntimeCacheIdentity:
    """Return a cache key for transfer products before primordial scaling."""

    ell_key = tuple(int(ell) for ell in numpy.asarray(list(ells), dtype=int))
    requested_key = None
    if requested_spectra is not None:
        requested_key = tuple(
            sorted(
                {
                    canonical_cmb_spectrum_name(name)
                    for name in requested_spectra
                }
            )
        )
    request_identity = (
        ell_key,
        requested_key,
        ("declared_time_features", _DECLARED_TIME_FEATURE_VERSION),
    )
    validation_identity = _evolution_validation_cache_identity(
        contract_or_params
    )
    if validation_identity is not None:
        request_identity += (validation_identity,)
    if scaled_arithmetic._NORMALIZED_BDF_VERSION is not None:
        request_identity += (
            (
                "normalized_bdf",
                scaled_arithmetic._NORMALIZED_BDF_VERSION,
                scaled_arithmetic._NORMALIZED_BDF_SCALE_SCHEMA,
            ),
        )
    return cache.RuntimeCacheIdentity(
        contract_static=_freeze_for_cache(
            _contract_structural_cache_view(contract_or_params)
        ),
        model_static=(
            _custom_cmb_provider_key(background_provider),
            _freeze_for_cache(
                _contract_transfer_dynamic_cache_view(contract_or_params)
            ),
        ),
        request_specific=request_identity,
    )


def _contract_cache_view(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the cache-relevant view of a declared-runtime contract."""

    transient_keys = {
        "background_runtime",
        "_background_provider",
        "compile_diagnostics",
        "perturbation_data",
        "runtime_signature",
        "value_definitions",
    }
    view = {
        key: value
        for key, value in contract.items()
        if key not in transient_keys and key != "model_name"
    }
    perturbations = view.get("perturbations")
    if isinstance(perturbations, Mapping):
        view["perturbations"] = {
            key: value
            for key, value in perturbations.items()
            if key != "model_name"
        }
    return view


def _contract_structural_cache_view(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the runtime structure without bound parameter values."""

    view = dict(_contract_cache_view(contract))
    for parameter_group in ("param_map", "model_parameters"):
        raw_values = view.get(parameter_group)
        if isinstance(raw_values, Mapping):
            view[parameter_group] = tuple(
                sorted(str(name) for name in raw_values)
            )
    runtime_signature = str(contract.get("runtime_signature", "")).strip()
    if runtime_signature:
        view["runtime_signature"] = runtime_signature
    return view


def _contract_dynamic_cache_view(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return bound values that distinguish parameter-specific results."""

    dynamic_values: dict[str, Any] = {}
    for parameter_group in ("param_map", "model_parameters"):
        raw_values = contract.get(parameter_group)
        if isinstance(raw_values, Mapping):
            dynamic_values[parameter_group] = dict(raw_values)
    return dynamic_values


def _expression_symbol_name(expression: str) -> str | None:
    """Return the bare symbol name in ``expression`` when one is present."""

    try:
        node = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    body = node.body
    if isinstance(body, ast.Name):
        return body.id
    return None


def _extract_contract_scalar(
    contract: Mapping[str, Any],
    names: Sequence[str],
    *,
    default: float | None = None,
) -> float | None:
    """Return the first finite scalar matching ``names`` from ``contract``."""

    for source in (
        contract.get("param_map", {}) or {},
        contract.get("model_parameters", {}) or {},
    ):
        if not isinstance(source, Mapping):
            continue
        for name in names:
            if name not in source:
                continue
            try:
                return _coerce_numeric_scalar(source[name], name=name)
            except ValueError:
                continue
    if default is None:
        return None
    return float(default)


def _extract_contract_scalar_with_source(
    contract: Mapping[str, Any],
    names: Sequence[str],
) -> tuple[float, str] | None:
    """Return the first finite scalar with its contract source."""

    for source_name in ("param_map", "model_parameters"):
        source = contract.get(source_name, {}) or {}
        if not isinstance(source, Mapping):
            continue
        for name in names:
            if name not in source:
                continue
            try:
                return (
                    _coerce_numeric_scalar(source[name], name=name),
                    f"{source_name}:{name}",
                )
            except ValueError:
                continue
    return None


def _resolve_custom_cmb_numerics(
    contract: Mapping[str, Any],
) -> _CustomCMBNumerics:
    """Return engine-planned numerical settings for declared execution."""

    raw = contract.get("_engine_numerical_plan")
    if raw is None:
        raw = contract.get("numerical", {}) or {}
    elif str(contract.get("_engine_request_mode", "")) == "diagnostic":
        # A prepared runtime carries an immutable engine plan.  A caller may
        # still create a bounded diagnostic request by supplying explicit
        # top-level overrides; merge those request values without mutating
        # the compiled plan or the source declaration.
        overrides = contract.get("numerical", {}) or {}
        if isinstance(overrides, Mapping):
            raw = {**dict(raw), **dict(overrides)}
    if not isinstance(raw, Mapping):
        raise ValueError("cmb.numerical must be a mapping when declared")
    raw = dict(raw)
    overrides = contract.get("_numerical_overrides", {}) or {}
    if not isinstance(overrides, Mapping):
        raise ValueError("_numerical_overrides must be a mapping")
    raw.update(overrides)
    k_grid_refinement_factor = int(
        _coerce_numeric_scalar(
            contract.get("_k_grid_refinement_factor", 1),
            name="_k_grid_refinement_factor",
        )
    )
    if k_grid_refinement_factor < 1:
        raise ValueError("_k_grid_refinement_factor must be positive")
    accuracy_controls = _resolve_declared_accuracy_controls(contract)
    defaults = _CustomCMBNumerics()

    def _read_int(name: str, default: int) -> int:
        """Return a positive integer from ``raw`` or ``default``."""

        value = raw.get(name, default)
        numeric = int(_coerce_numeric_scalar(value, name=name))
        if numeric < 1:
            raise ValueError(f"cmb.numerical.{name} must be positive")
        return numeric

    def _read_float(name: str, default: float) -> float:
        """Return a positive float from ``raw`` or ``default``."""

        value = raw.get(name, default)
        numeric = float(_coerce_numeric_scalar(value, name=name))
        if numeric <= 0.0:
            raise ValueError(f"cmb.numerical.{name} must be positive")
        return numeric

    ell_min = max(2, _read_int("ell_min", defaults.ell_min))
    ell_max = max(ell_min, _read_int("ell_max", defaults.ell_max))
    k_min = _read_float("k_min", defaults.k_min)
    k_max = _read_float("k_max", defaults.k_max)
    diagnostic_matrix_fast_path = bool(
        contract.get("_diagnostic_matrix_fast_path", False)
    )
    k_sample_count = max(
        1 if diagnostic_matrix_fast_path else 8,
        _read_int("k_sample_count", defaults.k_sample_count),
    )
    eta_sample_count = max(
        16 if diagnostic_matrix_fast_path else 32,
        _read_int("eta_sample_count", defaults.eta_sample_count),
    )
    raw_evolution_eta_sample_count = raw.get(
        "evolution_eta_sample_count",
        defaults.evolution_eta_sample_count,
    )
    evolution_eta_sample_count = None
    if raw_evolution_eta_sample_count is not None:
        numeric_evolution_eta_sample_count = int(
            _coerce_numeric_scalar(
                raw_evolution_eta_sample_count,
                name="evolution_eta_sample_count",
            )
        )
        if numeric_evolution_eta_sample_count < 1:
            raise ValueError(
                "cmb.numerical.evolution_eta_sample_count must be positive"
            )
        evolution_eta_sample_count = max(
            16 if diagnostic_matrix_fast_path else 32,
            numeric_evolution_eta_sample_count,
        )
    evolution_phase_step = _read_float(
        "evolution_phase_step",
        defaults.evolution_phase_step,
    )
    photon_hierarchy_l_max = max(
        2,
        _read_int(
            "photon_hierarchy_l_max",
            defaults.photon_hierarchy_l_max,
        ),
    )
    photon_polarization_hierarchy_l_max = max(
        2,
        _read_int(
            "photon_polarization_hierarchy_l_max",
            defaults.photon_polarization_hierarchy_l_max,
        ),
    )
    neutrino_hierarchy_l_max = max(
        2,
        _read_int(
            "neutrino_hierarchy_l_max",
            defaults.neutrino_hierarchy_l_max,
        ),
    )
    massive_neutrino_hierarchy_l_max = max(
        2,
        _read_int(
            "massive_neutrino_hierarchy_l_max",
            defaults.massive_neutrino_hierarchy_l_max,
        ),
    )
    ode_rtol = _read_float("ode_rtol", defaults.ode_rtol)
    ode_atol = _read_float("ode_atol", defaults.ode_atol)
    tight_coupling_ratio = _read_float(
        "tight_coupling_ratio",
        defaults.tight_coupling_ratio,
    )
    tight_coupling_exit_ratio = _read_float(
        "tight_coupling_exit_ratio",
        defaults.tight_coupling_exit_ratio,
    )
    if tight_coupling_exit_ratio >= 1.0:
        raise ValueError(
            "cmb.numerical.tight_coupling_exit_ratio must be below 1"
        )
    a_min = _read_float("a_min", defaults.a_min)
    source_grid_multiplier = max(
        1,
        _read_int(
            "source_grid_multiplier",
            defaults.source_grid_multiplier,
        ),
    )
    initial_redshift = _read_float(
        "initial_redshift",
        defaults.initial_redshift,
    )
    lensing_sampling_factor = _read_float(
        "lensing_sampling_factor",
        defaults.lensing_sampling_factor,
    )
    if lensing_sampling_factor < 1.0:
        raise ValueError(
            "cmb.numerical.lensing_sampling_factor must be at least 1"
        )
    minimum_ell_max = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_ell_max",
    )
    if minimum_ell_max is not None and ell_max < minimum_ell_max:
        raise ValueError(
            "Declared accuracy_controls require "
            f"cmb.numerical.ell_max >= {minimum_ell_max}"
        )
    scalar_reference_ells = accuracy_controls.get("scalar_reference_ells")
    if scalar_reference_ells:
        reference_ells = _coerce_numeric_array(
            scalar_reference_ells,
            name="cmb.perturbations.accuracy_controls.scalar_reference_ells",
        )
        if ell_max < int(numpy.max(reference_ells)):
            raise ValueError(
                "Declared accuracy_controls scalar_reference_ells require "
                "cmb.numerical.ell_max to cover the reference multipoles"
            )
    minimum_k_sample_count = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_k_sample_count",
    )
    if (
        minimum_k_sample_count is not None
        and k_sample_count < minimum_k_sample_count
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            f"cmb.numerical.k_sample_count >= {minimum_k_sample_count}"
        )
    minimum_eta_sample_count = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_eta_sample_count",
    )
    if (
        minimum_eta_sample_count is not None
        and eta_sample_count < minimum_eta_sample_count
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.eta_sample_count >= "
            f"{minimum_eta_sample_count}"
        )
    minimum_evolution_eta_sample_count = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_evolution_eta_sample_count",
    )
    if minimum_evolution_eta_sample_count is not None and (
        evolution_eta_sample_count is None
        or evolution_eta_sample_count < minimum_evolution_eta_sample_count
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.evolution_eta_sample_count >= "
            f"{minimum_evolution_eta_sample_count}"
        )
    minimum_source_grid_multiplier = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_source_grid_multiplier",
    )
    if (
        minimum_source_grid_multiplier is not None
        and source_grid_multiplier < minimum_source_grid_multiplier
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.source_grid_multiplier >= "
            f"{minimum_source_grid_multiplier}"
        )
    minimum_photon_l_max = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_photon_hierarchy_l_max",
    )
    if (
        minimum_photon_l_max is not None
        and photon_hierarchy_l_max < minimum_photon_l_max
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.photon_hierarchy_l_max >= "
            f"{minimum_photon_l_max}"
        )
    minimum_neutrino_l_max = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_neutrino_hierarchy_l_max",
    )
    if (
        minimum_neutrino_l_max is not None
        and neutrino_hierarchy_l_max < minimum_neutrino_l_max
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.neutrino_hierarchy_l_max >= "
            f"{minimum_neutrino_l_max}"
        )
    minimum_polarization_l_max = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_photon_polarization_hierarchy_l_max",
    )
    if (
        minimum_polarization_l_max is not None
        and photon_polarization_hierarchy_l_max < minimum_polarization_l_max
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.photon_polarization_hierarchy_l_max >= "
            f"{minimum_polarization_l_max}"
        )
    minimum_massive_neutrino_l_max = _accuracy_control_positive_int(
        accuracy_controls,
        "minimum_massive_neutrino_hierarchy_l_max",
    )
    if (
        minimum_massive_neutrino_l_max is not None
        and massive_neutrino_hierarchy_l_max < minimum_massive_neutrino_l_max
    ):
        raise ValueError(
            "Declared accuracy_controls require "
            "cmb.numerical.massive_neutrino_hierarchy_l_max >= "
            f"{minimum_massive_neutrino_l_max}"
        )
    raw_minimum_lensing_sampling = _accuracy_control_value(
        accuracy_controls,
        "minimum_lensing_sampling_factor",
    )
    if raw_minimum_lensing_sampling is not None:
        minimum_lensing_sampling = float(
            _coerce_numeric_scalar(
                raw_minimum_lensing_sampling,
                name="minimum_lensing_sampling_factor",
            )
        )
        if minimum_lensing_sampling < 1.0:
            raise ValueError(
                "cmb.perturbations.accuracy_controls."
                "minimum_lensing_sampling_factor must be at least 1"
            )
        if lensing_sampling_factor < minimum_lensing_sampling:
            raise ValueError(
                "Declared accuracy_controls require "
                "cmb.numerical.lensing_sampling_factor >= "
                f"{minimum_lensing_sampling:g}"
            )
    return _CustomCMBNumerics(
        ell_min=ell_min,
        ell_max=ell_max,
        k_min=k_min,
        k_max=k_max,
        k_sample_count=k_sample_count,
        eta_sample_count=eta_sample_count,
        evolution_eta_sample_count=evolution_eta_sample_count,
        evolution_phase_step=evolution_phase_step,
        photon_hierarchy_l_max=photon_hierarchy_l_max,
        photon_polarization_hierarchy_l_max=(
            photon_polarization_hierarchy_l_max
        ),
        neutrino_hierarchy_l_max=neutrino_hierarchy_l_max,
        massive_neutrino_hierarchy_l_max=(massive_neutrino_hierarchy_l_max),
        ode_rtol=ode_rtol,
        ode_atol=ode_atol,
        tight_coupling_ratio=tight_coupling_ratio,
        tight_coupling_exit_ratio=tight_coupling_exit_ratio,
        a_min=a_min,
        source_grid_multiplier=source_grid_multiplier,
        initial_redshift=initial_redshift,
        lensing_sampling_factor=lensing_sampling_factor,
        k_grid_refinement_factor=k_grid_refinement_factor,
    )


def _resolve_custom_cmb_physical_parameters(
    contract: Mapping[str, Any],
    background_provider: Any | None = None,
) -> _CustomCMBPhysicalParameters:
    """Return physical CMB parameters from the structured contract."""

    del background_provider
    prepared_contract = contract
    if prepared_contract.get("background_runtime") is None:
        from .... import model_coder

        prepared_contract = (
            model_coder.prepare_declared_cmb_execution_contract(
                prepared_contract
            )
        )
    background_scalar_context = _resolve_declared_background_context(
        prepared_contract,
        a_values=1.0,
        z_values=0.0,
        include_q_resolved=False,
    )
    quantity_provenance: dict[str, str] = {}

    def _record_quantity(
        quantity_name: str,
        source: str,
        *,
        derived_suffix: str | None = None,
    ) -> None:
        """Store one resolved-quantity provenance record."""

        provenance = source
        if derived_suffix is not None:
            provenance = f"derived:{derived_suffix}[{source}]"
        quantity_provenance[quantity_name] = provenance

    def _lookup_quantity(
        quantity_name: str,
    ) -> tuple[float, str] | None:
        """Return one resolved physical quantity and its source."""

        # A model may expose a legacy ``Omega_gamma`` parameter for its
        # distance/BAO equations while the declared CMB background derives
        # ``Omega_gamma0`` from the CMB temperature and Hubble parameter.
        # The latter is the CMB graph's canonical radiation quantity.  Do not
        # let an unrelated model parameter replace it unless the CMB
        # ``param_map`` explicitly binds the photon density itself.
        if quantity_name == "Omega_gamma0":
            param_map = prepared_contract.get("param_map", {}) or {}
            aliases = _physical_quantity_names(quantity_name)
            if isinstance(param_map, Mapping) and not any(
                name in param_map for name in aliases
            ):
                if "Omega_gamma0" in background_scalar_context:
                    return (
                        _coerce_numeric_scalar(
                            background_scalar_context["Omega_gamma0"],
                            name="background.derived.Omega_gamma0",
                        ),
                        "background.derived:Omega_gamma0",
                    )
        return _lookup_declared_background_scalar_with_source(
            prepared_contract,
            background_scalar_context,
            _physical_quantity_names(quantity_name),
        )

    def _require_quantity(
        quantity_name: str,
        *,
        label: str,
    ) -> tuple[float, str]:
        """Return a declared scalar quantity or fail clearly."""

        entry = _lookup_quantity(quantity_name)
        if entry is not None:
            return entry
        names_text = ", ".join(_physical_quantity_names(quantity_name))
        raise ValueError(
            "Declared CMB declared execution requires explicit "
            f"{label}. Provide one of: {names_text}"
        )

    hubble_entry = _lookup_quantity("H0_km_s_Mpc")
    if hubble_entry is None:
        hubble_ratio_entry = _lookup_quantity("hubble_ratio")
        if hubble_ratio_entry is not None:
            hubble_entry = (
                100.0 * hubble_ratio_entry[0],
                hubble_ratio_entry[1],
            )
            _record_quantity("hubble_ratio", hubble_ratio_entry[1])
            _record_quantity(
                "H0_km_s_Mpc",
                hubble_ratio_entry[1],
                derived_suffix="hubble_ratio",
            )
        hubble_entry = (
            _lookup_declared_background_scalar_with_source(
                prepared_contract,
                background_scalar_context,
                ("H",),
            )
            if hubble_entry is None
            else hubble_entry
        )
        if hubble_entry is None:
            raise ValueError(
                "Declared CMB declared execution requires explicit background "
                "H(z) at a=1 or an H0 scalar."
            )
        if "H0_km_s_Mpc" not in quantity_provenance:
            _record_quantity(
                "H0_km_s_Mpc",
                hubble_entry[1],
                derived_suffix="H",
            )
    else:
        _record_quantity("H0_km_s_Mpc", hubble_entry[1])
    hubble_km_s_mpc = hubble_entry[0]
    hubble_km_s_mpc = max(float(hubble_km_s_mpc), 1.0e-6)
    hubble_ratio = hubble_km_s_mpc / 100.0
    hubble_over_c = hubble_km_s_mpc / _C_LIGHT_KM_S

    Tcmb_K, Tcmb_source = _require_quantity(
        "Tcmb_K",
        label="CMB temperature",
    )
    _record_quantity("Tcmb_K", Tcmb_source)
    YHe, YHe_source = _require_quantity(
        "YHe",
        label="helium fraction",
    )
    _record_quantity("YHe", YHe_source)
    Neff_entry = _lookup_quantity("Neff")
    Neff = None if Neff_entry is None else Neff_entry[0]
    if Neff_entry is not None:
        _record_quantity("Neff", Neff_entry[1])

    if "hubble_ratio" not in quantity_provenance:
        _record_quantity(
            "hubble_ratio",
            quantity_provenance["H0_km_s_Mpc"],
            derived_suffix="H0_km_s_Mpc",
        )

    hubble_si = hubble_km_s_mpc * 1000.0 / _MPC_M
    rho_crit0 = 3.0 * hubble_si * hubble_si / (8.0 * math.pi * _G_NEWTON_SI)
    _record_quantity(
        "rho_crit0_kg_m3",
        quantity_provenance["H0_km_s_Mpc"],
        derived_suffix="H0_km_s_Mpc",
    )

    baryon_entry = _lookup_quantity("Omega_b0")
    ombh2_entry = _lookup_quantity("ombh2")
    rho_b_entry = _lookup_quantity("rho_b0_kg_m3")
    n_b_entry = _lookup_quantity("n_b0_m3")
    n_H_entry = _lookup_quantity("n_H0_m3")
    rho_b0: float | None = None
    if rho_b_entry is not None:
        rho_b0 = rho_b_entry[0]
        _record_quantity("rho_b0_kg_m3", rho_b_entry[1])
    elif n_b_entry is not None:
        rho_b0 = n_b_entry[0] * _PROTON_MASS_KG
        _record_quantity("n_b0_m3", n_b_entry[1])
        _record_quantity(
            "rho_b0_kg_m3",
            n_b_entry[1],
            derived_suffix="n_b0_m3",
        )
    elif n_H_entry is not None:
        hydrogen_fraction = max(1.0 - YHe, 1.0e-12)
        rho_b0 = n_H_entry[0] * _HYDROGEN_MASS_KG / hydrogen_fraction
        _record_quantity("n_H0_m3", n_H_entry[1])
        _record_quantity(
            "rho_b0_kg_m3",
            n_H_entry[1],
            derived_suffix="n_H0_m3",
        )
    elif baryon_entry is not None:
        Omega_b0 = baryon_entry[0]
        _record_quantity("Omega_b0", baryon_entry[1])
        rho_b0 = Omega_b0 * rho_crit0
        _record_quantity(
            "rho_b0_kg_m3",
            baryon_entry[1],
            derived_suffix="Omega_b0",
        )
    elif ombh2_entry is not None:
        Omega_b0 = ombh2_entry[0] / (hubble_ratio * hubble_ratio)
        _record_quantity("Omega_b0", ombh2_entry[1], derived_suffix="ombh2")
        rho_b0 = Omega_b0 * rho_crit0
        _record_quantity(
            "rho_b0_kg_m3",
            ombh2_entry[1],
            derived_suffix="ombh2",
        )
    else:
        baryon_names = (
            _physical_quantity_names("Omega_b0")
            + _physical_quantity_names("ombh2")
            + _physical_quantity_names("rho_b0_kg_m3")
            + _physical_quantity_names("n_b0_m3")
            + _physical_quantity_names("n_H0_m3")
        )
        raise ValueError(
            "Declared CMB declared execution requires explicit baryon "
            "density. "
            "Provide one of: " + ", ".join(dict.fromkeys(baryon_names))
        )
    Omega_b0 = rho_b0 / rho_crit0
    ombh2 = Omega_b0 * hubble_ratio * hubble_ratio
    if "Omega_b0" not in quantity_provenance:
        _record_quantity(
            "Omega_b0",
            quantity_provenance["rho_b0_kg_m3"],
            derived_suffix="rho_b0_kg_m3",
        )
    if "ombh2" not in quantity_provenance:
        _record_quantity(
            "ombh2",
            quantity_provenance["Omega_b0"],
            derived_suffix="Omega_b0",
        )
    if "n_b0_m3" not in quantity_provenance:
        n_b0_m3 = rho_b0 / _PROTON_MASS_KG
        _record_quantity(
            "n_b0_m3",
            quantity_provenance["rho_b0_kg_m3"],
            derived_suffix="rho_b0_kg_m3",
        )
    else:
        n_b0_m3 = n_b_entry[0]
    if "n_H0_m3" not in quantity_provenance:
        n_H0_m3 = rho_b0 * max(0.0, 1.0 - YHe) / _HYDROGEN_MASS_KG
        _record_quantity(
            "n_H0_m3",
            quantity_provenance["rho_b0_kg_m3"],
            derived_suffix="rho_b0_kg_m3",
        )
    else:
        n_H0_m3 = n_H_entry[0]

    cdm_entry = _lookup_quantity("Omega_c0")
    omch2_entry = _lookup_quantity("omch2")
    rho_c_entry = _lookup_quantity("rho_c0_kg_m3")
    rho_c0: float | None = None
    if rho_c_entry is not None:
        rho_c0 = rho_c_entry[0]
        _record_quantity("rho_c0_kg_m3", rho_c_entry[1])
    elif cdm_entry is not None:
        rho_c0 = cdm_entry[0] * rho_crit0
        _record_quantity("Omega_c0", cdm_entry[1])
        _record_quantity(
            "rho_c0_kg_m3",
            cdm_entry[1],
            derived_suffix="Omega_c0",
        )
    elif omch2_entry is not None:
        rho_c0 = omch2_entry[0] / (hubble_ratio * hubble_ratio) * rho_crit0
        _record_quantity("Omega_c0", omch2_entry[1], derived_suffix="omch2")
        _record_quantity(
            "rho_c0_kg_m3",
            omch2_entry[1],
            derived_suffix="omch2",
        )
    Omega_c0: float | None = None
    omch2: float | None = None
    if rho_c0 is not None:
        Omega_c0 = rho_c0 / rho_crit0
        omch2 = Omega_c0 * hubble_ratio * hubble_ratio
        if "Omega_c0" not in quantity_provenance:
            _record_quantity(
                "Omega_c0",
                quantity_provenance["rho_c0_kg_m3"],
                derived_suffix="rho_c0_kg_m3",
            )
        if omch2_entry is not None:
            omch2 = omch2_entry[0]
            _record_quantity("omch2", omch2_entry[1])
        else:
            _record_quantity(
                "omch2",
                quantity_provenance["Omega_c0"],
                derived_suffix="Omega_c0",
            )
    has_cdm = Omega_c0 is not None or omch2 is not None

    photon_entry = _lookup_quantity("Omega_gamma0")
    if photon_entry is None:
        omega_gamma_h2 = 2.469e-5 * (Tcmb_K / 2.7255) ** 4
        Omega_gamma0 = omega_gamma_h2 / (hubble_ratio * hubble_ratio)
        _record_quantity(
            "Omega_gamma0",
            quantity_provenance["Tcmb_K"],
            derived_suffix="Tcmb_K_blackbody",
        )
    else:
        Omega_gamma0 = photon_entry[0]
        _record_quantity("Omega_gamma0", photon_entry[1])

    radiation_entry = _lookup_quantity("Omega_r0")
    neutrino_entry = _lookup_quantity("Omega_nu0")
    Omega_nu0: float | None = None
    Omega_r0: float | None = None
    if neutrino_entry is not None:
        Omega_nu0 = neutrino_entry[0]
        _record_quantity("Omega_nu0", neutrino_entry[1])
    elif radiation_entry is not None:
        Omega_nu0 = radiation_entry[0] - Omega_gamma0
        _record_quantity(
            "Omega_nu0",
            f"derived:Omega_r0_minus_Omega_gamma0[{radiation_entry[1]}]",
        )
    elif Neff is not None:
        Omega_nu0 = max(0.0, Omega_gamma0) * 0.2271 * max(Neff, 0.0)
        _record_quantity(
            "Omega_nu0",
            quantity_provenance["Neff"],
            derived_suffix="Neff_radiation_closure",
        )
    if radiation_entry is not None:
        Omega_r0 = radiation_entry[0]
        _record_quantity("Omega_r0", radiation_entry[1])
    elif Omega_nu0 is not None:
        Omega_r0 = Omega_gamma0 + Omega_nu0
        _record_quantity(
            "Omega_r0",
            quantity_provenance["Omega_gamma0"],
            derived_suffix="Omega_gamma0_plus_Omega_nu0",
        )

    Omega_k0_entry = _lookup_quantity("Omega_k0")
    Omega_k0 = None if Omega_k0_entry is None else Omega_k0_entry[0]
    if Omega_k0_entry is not None:
        _record_quantity("Omega_k0", Omega_k0_entry[1])
    matter_entry = _lookup_quantity("Omega_m0")
    Omega_m0_background = None if matter_entry is None else matter_entry[0]
    if matter_entry is not None:
        _record_quantity("Omega_m0", matter_entry[1])
    dark_energy_entry = _lookup_quantity("Omega_de0")
    Omega_de0 = None if dark_energy_entry is None else dark_energy_entry[0]
    if dark_energy_entry is not None:
        _record_quantity("Omega_de0", dark_energy_entry[1])
    has_dark_energy = Omega_de0 is not None and abs(float(Omega_de0)) > 1.0e-12

    dark_energy_eos0_entry = _lookup_quantity("w0")
    dark_energy_eos0 = (
        None if dark_energy_eos0_entry is None else dark_energy_eos0_entry[0]
    )
    if dark_energy_eos0_entry is not None:
        _record_quantity("w0", dark_energy_eos0_entry[1])
    dark_energy_eos1_entry = _lookup_quantity("wa")
    dark_energy_eos1 = (
        None if dark_energy_eos1_entry is None else dark_energy_eos1_entry[0]
    )
    if dark_energy_eos1_entry is not None:
        _record_quantity("wa", dark_energy_eos1_entry[1])

    primordial_amplitude, primordial_amplitude_source = _require_quantity(
        "primordial_amplitude",
        label="primordial amplitude",
    )
    _record_quantity(
        "primordial_amplitude",
        primordial_amplitude_source,
    )
    primordial_spectral_index, primordial_tilt_source = _require_quantity(
        "primordial_spectral_index",
        label="primordial tilt",
    )
    _record_quantity(
        "primordial_spectral_index",
        primordial_tilt_source,
    )
    tensor_ratio_entry = _lookup_quantity("tensor_to_scalar_ratio")
    tensor_to_scalar_ratio = (
        None if tensor_ratio_entry is None else tensor_ratio_entry[0]
    )
    if tensor_ratio_entry is not None:
        _record_quantity("tensor_to_scalar_ratio", tensor_ratio_entry[1])
    tensor_tilt_entry = _lookup_quantity("tensor_spectral_index")
    tensor_spectral_index = (
        None if tensor_tilt_entry is None else tensor_tilt_entry[0]
    )
    if tensor_tilt_entry is not None:
        _record_quantity("tensor_spectral_index", tensor_tilt_entry[1])
    z_rec = _lookup_declared_background_scalar(
        prepared_contract,
        background_scalar_context,
        ("z_rec",),
    )
    if z_rec is None or z_rec <= 0.0:
        z_rec = 0.0
    tau_reio = _lookup_declared_background_scalar(
        prepared_contract,
        background_scalar_context,
        ("tau", "tau_reio", "reionization_tau"),
    )
    if tau_reio is None:
        tau_reio = 0.0

    return _CustomCMBPhysicalParameters(
        H0_km_s_Mpc=hubble_km_s_mpc,
        hubble_ratio=hubble_ratio,
        H0_over_c_Mpc_inv=hubble_over_c,
        rho_crit0_kg_m3=rho_crit0,
        ombh2=ombh2,
        omch2=omch2,
        Omega_b0=Omega_b0,
        Omega_c0=Omega_c0,
        Omega_m0_background=Omega_m0_background,
        Omega_gamma0=Omega_gamma0,
        Omega_nu0=Omega_nu0,
        Omega_r0=Omega_r0,
        Omega_k0=Omega_k0,
        Omega_de0=Omega_de0,
        dark_energy_eos0=dark_energy_eos0,
        dark_energy_eos1=dark_energy_eos1,
        YHe=YHe,
        Neff=Neff,
        primordial_amplitude=primordial_amplitude,
        primordial_spectral_index=primordial_spectral_index,
        tensor_to_scalar_ratio=tensor_to_scalar_ratio,
        tensor_spectral_index=tensor_spectral_index,
        z_rec=z_rec,
        tau_reio=tau_reio,
        Tcmb_K=Tcmb_K,
        n_b0_m3=n_b0_m3,
        n_H0_m3=n_H0_m3,
        rho_b0_kg_m3=rho_b0,
        rho_c0_kg_m3=rho_c0,
        has_cdm=has_cdm,
        has_dark_energy=has_dark_energy,
        quantity_provenance=tuple(sorted(quantity_provenance.items())),
    )


def _build_custom_cmb_background_impl(
    contract: Mapping[str, Any],
    physical_params: _CustomCMBPhysicalParameters,
    numerics: _CustomCMBNumerics,
    *,
    background_provider: Any | None = None,
) -> _CustomCMBBackgroundData:
    """Return the interpolated background and recombination solution."""

    cache_key = _custom_cmb_background_cache_key(
        contract,
        physical_params,
        numerics,
        background_provider,
    )
    cached_background = cache.get_cmb_background(cache_key)
    if cached_background is not None:
        return _get_cached_custom_cmb_background(cache_key)
    del background_provider

    MPC_M = 3.085_677_581_491_3673e22
    SIGMA_T_M2 = 6.652_458_7321e-29

    # Keep the background ahead of even the earliest declared hierarchy
    # start.  A request may legitimately ask for an initial redshift at the
    # model's nominal lower bound; the scalar regular-mode prefix still needs
    # a genuinely pre-start interval to evolve that seed before the first
    # visible sample.  Extending the engine grid is safe because the physical
    # background equations, rather than a model-authored solver cutoff, own
    # this early-time domain.
    a_min = min(max(float(numerics.a_min), 1.0e-8), 1.0e-8)
    # The planner's eta count is a total background budget.  The previous
    # implementation allocated that budget independently to the global,
    # recombination, and reionization grids, then concatenated all three;
    # a nominal 528-node plan consequently became a 2,000+ node history.
    # Allocate the budget across the three physical regions before merging so
    # visibility features remain represented without tripling every ODE and
    # source evaluation.
    diagnostic_matrix_fast_path = bool(
        contract.get("_diagnostic_matrix_fast_path", False)
    )
    eta_budget = max(
        16 if diagnostic_matrix_fast_path else 64,
        int(numerics.eta_sample_count),
    )
    # Keep the global logarithmic scaffold responsive even for bounded
    # diagnostics.  A fixed floor in the recombination/reionization windows
    # must not make distinct requested eta budgets collapse to one grid.
    global_count = max(
        8 if diagnostic_matrix_fast_path else 32,
        int(round(0.25 * eta_budget)),
    )
    # Recombination is the stiffest background feature.  Give it a stable
    # floor so increasing the nominal total budget cannot leave the coarse
    # and refined histories under-resolving the visibility transition.
    recombination_count = max(
        64 if diagnostic_matrix_fast_path else 512,
        int(round(0.82 * eta_budget)),
    )
    reionization_count = max(
        32 if diagnostic_matrix_fast_path else 256,
        eta_budget - global_count - recombination_count,
    )
    log_a = numpy.geomspace(a_min, 1.0, global_count)

    helium_ionization_energy_j = 24.587_387 * 1.602_176_634e-19
    helium_double_ionization_energy_j = 54.417_763 * 1.602_176_634e-19
    boltzmann_j_k = 1.380_649e-23
    planck_j_s = 6.626_070_15e-34
    electron_mass_kg = 9.109_383_7015e-31
    proton_mass_kg = 1.672_621_923_69e-27
    recombination_section = _get_declared_recombination_section(contract)
    coupled_thermal = (
        recombination_section.get("prescription") == "effective_three_level"
    )
    helium_mass_ratio = 3.971425883512839 if coupled_thermal else 4.0
    helium_number_ratio = max(
        0.0,
        physical_params.YHe
        / (helium_mass_ratio * max(1.0 - physical_params.YHe, 1.0e-6)),
    )
    recombination_window = numpy.geomspace(
        1.0 / 5_000.0,
        1.0 / 30.0,
        recombination_count,
    )
    saha_window = numpy.geomspace(
        max(a_min, 1.0e-4),
        float(recombination_window[0]),
        max(64, min(256, recombination_count // 2)),
    )
    reionization_window = numpy.geomspace(
        1.0 / 30.0,
        1.0,
        reionization_count,
    )
    a_grid = numpy.unique(
        numpy.clip(
            numpy.concatenate(
                (log_a, saha_window, recombination_window, reionization_window)
            ),
            a_min,
            1.0,
        )
    )
    a_grid.sort()
    z_grid = numpy.maximum(1.0 / a_grid - 1.0, 0.0)
    massive_neutrino_density_grid = None
    massive_neutrino_pressure_grid = None
    background_grid_context = _resolve_declared_background_context(
        contract,
        a_values=a_grid,
        z_values=z_grid,
    )
    dark_energy_audit = _audit_declared_dark_energy_background(
        background_grid_context,
        scale_factor=a_grid,
    )
    modified_background_audit = _audit_modified_model_background(
        background_grid_context,
        scale_factor=a_grid,
    )

    def _coerce_background_history(
        *,
        names: Sequence[str],
        label: str,
    ) -> tuple[numpy.ndarray, str] | None:
        """Return one declared background history on the LOS grid."""

        for name in names:
            if name not in background_grid_context:
                continue
            history = numpy.asarray(background_grid_context[name], dtype=float)
            if history.ndim == 0:
                history = numpy.full_like(z_grid, float(history), dtype=float)
            if history.shape != z_grid.shape:
                raise ValueError(
                    "Declared CMB background quantity produced an invalid "
                    f"shape for {label}: {name}"
                )
            if not numpy.all(numpy.isfinite(history)):
                raise ValueError(
                    "Declared CMB background quantity produced non-finite "
                    f"values for {label}: {name}"
                )
            return history, name
        return None

    hubble_entry = _coerce_background_history(
        names=("H", "expansion_rate"),
        label="expansion rate",
    )
    if hubble_entry is None:
        raise ValueError(
            "Declared CMB background must provide a derived expansion "
            "history such as 'H'."
        )
    if numpy.any(hubble_entry[0] <= 0.0):
        raise ValueError(
            "Declared CMB background expansion history must stay positive."
        )
    H_grid = numpy.asarray(hubble_entry[0], dtype=float)
    # Massive-neutrino declarations expose a q-resolved Fermi-Dirac
    # background through the perturbation runtime.  The model expression is
    # retained as the declared baseline, but its interpolation is replaced
    # by the exact q moment here so the expansion history and hierarchy use
    # the same energy density.  This also removes the non-differentiable
    # ``max(relativistic, nonrelativistic)`` construction from the physical
    # background while preserving each model's own matter and dark-energy
    # terms.
    perturbation_data = contract.get("perturbation_data")
    if perturbation_data is not None:
        from .evolution import _declared_momentum_grid_context

        momentum_context = _declared_momentum_grid_context(
            perturbation_data,
            model_parameters=_momentum_model_parameters(contract),
            physical_params=physical_params,
            scale_factor=a_grid,
        )
        exact_massive = momentum_context.get(
            "massive_neutrino_density_fraction"
        )
        if exact_massive is not None and not bool(
            background_grid_context.get("_q_resolved_neutrino_closure", False)
        ):
            massive_density = numpy.asarray(exact_massive, dtype=float)
            if massive_density.ndim == 0:
                massive_density = numpy.full_like(
                    a_grid,
                    float(massive_density),
                    dtype=float,
                )
            if massive_density.shape != a_grid.shape:
                raise ValueError(
                    "Declared massive-neutrino q density has an invalid "
                    "shape for the background grid."
                )
            if not numpy.all(numpy.isfinite(massive_density)) or numpy.any(
                massive_density < 0.0
            ):
                raise ValueError(
                    "Declared massive-neutrino q density must be finite and "
                    "non-negative."
                )
            declared_massive = background_grid_context.get("Omega_nu_massive0")
            transition = background_grid_context.get(
                "massive_neutrino_transition_a"
            )
            if declared_massive is not None and transition is not None:
                declared_massive = float(
                    numpy.asarray(declared_massive, dtype=float).reshape(-1)[0]
                )
                transition = float(
                    numpy.asarray(transition, dtype=float).reshape(-1)[0]
                )
                a_safe = numpy.maximum(a_grid, 1.0e-30)
                transition_sq = transition * transition
                approximate_massive = (
                    declared_massive
                    * numpy.sqrt(a_safe * a_safe + transition_sq)
                    / (
                        numpy.sqrt(1.0 + transition_sq)
                        * numpy.power(a_safe, 4.0)
                    )
                )
                hubble_constant = float(physical_params.H0_km_s_Mpc)
                h2_grid = numpy.square(H_grid / hubble_constant)
                h2_grid = h2_grid + massive_density - approximate_massive
                if not numpy.all(numpy.isfinite(h2_grid)) or numpy.any(
                    h2_grid <= 0.0
                ):
                    raise ValueError(
                        "Q-resolved massive-neutrino correction produced an "
                        "invalid expansion history."
                    )
                H_grid = hubble_constant * numpy.sqrt(h2_grid)
        if exact_massive is not None:
            massive_neutrino_density_grid = numpy.asarray(
                exact_massive,
                dtype=float,
            )
            exact_pressure = momentum_context.get(
                "massive_neutrino_pressure_fraction"
            )
            if exact_pressure is not None:
                massive_neutrino_pressure_grid = numpy.asarray(
                    exact_pressure,
                    dtype=float,
                )
    radiation_density = max(
        float(physical_params.Omega_r0 or 0.0),
        float(physical_params.Omega_gamma0),
        1.0e-30,
    )
    early_eta_offset = float(a_grid[0]) / (
        float(physical_params.H0_over_c_Mpc_inv) * math.sqrt(radiation_density)
    )
    conformal_time = _ConformalTimeMap(a_grid, H_grid, early_eta_offset)
    eta_grid = numpy.asarray(conformal_time.eta_grid, dtype=float)
    eta0 = float(eta_grid[-1])

    z_asc = z_grid[::-1]
    H_asc = H_grid[::-1]
    chi_asc = cumulative_trapezoid(
        _C_LIGHT_KM_S / numpy.maximum(H_asc, 1.0e-12),
        z_asc,
        initial=0.0,
    )
    derived_chi_grid = chi_asc[::-1]
    chi_entry = _coerce_background_history(
        names=_physical_quantity_names("chi"),
        label="comoving distance",
    )
    angular_diameter_entry = _coerce_background_history(
        names=_physical_quantity_names("angular_diameter_distance"),
        label="angular diameter distance",
    )
    if (chi_entry is None) != (angular_diameter_entry is None):
        raise ValueError(
            "Declared CMB background curvature override must provide both "
            "chi and angular_diameter_distance together."
        )
    if chi_entry is not None and angular_diameter_entry is not None:
        chi_grid = numpy.asarray(chi_entry[0], dtype=float)
        da_grid = numpy.asarray(angular_diameter_entry[0], dtype=float)
        if numpy.any(chi_grid < 0.0) or numpy.any(da_grid < 0.0):
            raise ValueError(
                "Declared CMB background curvature histories must stay "
                "non-negative."
            )
    else:
        chi_grid = derived_chi_grid
        omega_k = physical_params.Omega_k0
        if omega_k is None:
            raise ValueError(
                "Declared CMB background must declare Omega_k0 when "
                "curvature distances are not provided explicitly."
            )
        if abs(omega_k) > 1.0e-8:
            sqrt_ok = math.sqrt(abs(omega_k))
            hubble_distance_mpc = _C_LIGHT_KM_S / physical_params.H0_km_s_Mpc
            arg = sqrt_ok * chi_grid / max(hubble_distance_mpc, 1.0e-12)
            if omega_k > 0.0:
                d_m = hubble_distance_mpc / sqrt_ok * numpy.sinh(arg)
            else:
                d_m = hubble_distance_mpc / sqrt_ok * numpy.sin(arg)
        else:
            d_m = chi_grid
        da_grid = numpy.divide(d_m, 1.0 + z_grid, dtype=float)
    n_H_grid = physical_params.n_H0_m3 * numpy.power(1.0 + z_grid, 3.0)
    if physical_params.Omega_gamma0 <= 0.0:
        raise ValueError(
            "Declared CMB declared execution requires a positive photon "
            "density."
        )

    def _safe_exp(log_value: float) -> float:
        """Return ``exp(log_value)`` while avoiding overflow."""

        if log_value > 700.0:
            return float("inf")
        if log_value < -700.0:
            return 0.0
        return math.exp(log_value)

    def _saha_ratio(
        temperature_k: float,
        ionization_energy_j: float,
        statistical_weight_ratio: float,
    ) -> float:
        """Return the Saha equilibrium ratio for a bound state transition."""

        if temperature_k <= 0.0:
            return 0.0
        thermal_prefactor = (
            2.0
            * math.pi
            * electron_mass_kg
            * boltzmann_j_k
            * temperature_k
            / (planck_j_s * planck_j_s)
        )
        log_ratio = 1.5 * math.log(max(thermal_prefactor, 1.0e-300))
        log_ratio += math.log(max(statistical_weight_ratio, 1.0e-12))
        log_ratio -= ionization_energy_j / (boltzmann_j_k * temperature_k)
        return _safe_exp(log_ratio)

    def _hydrogen_alpha_coefficient(temperature_k: float) -> float:
        """Return the case-B hydrogen recombination coefficient in m^3/s."""

        temperature_10k_ratio = max(temperature_k / 1.0e4, 1.0e-4)
        numerator = 4.309e-19 * temperature_10k_ratio**-0.6166
        denominator = 1.0 + 0.6703 * temperature_10k_ratio**0.5300
        return numerator / denominator

    def _helium_electron_fraction(
        z_value: float,
        hydrogen_fraction: float,
        n_h_value: float,
    ) -> tuple[float, float]:
        """Return the total and helium electron fractions at ``z_value``."""

        temperature_k = physical_params.Tcmb_K * (1.0 + z_value)
        total_fraction = hydrogen_fraction + 2.0 * helium_number_ratio
        helium_fraction = 2.0 * helium_number_ratio
        for _ in range(32):
            n_e_value = max(total_fraction * n_h_value, 1.0e-30)
            he_ii_ratio = (
                _saha_ratio(
                    temperature_k,
                    helium_ionization_energy_j,
                    4.0,
                )
                / n_e_value
            )
            he_iii_ratio = (
                _saha_ratio(
                    temperature_k,
                    helium_double_ionization_energy_j,
                    1.0,
                )
                / n_e_value
            )
            he_denominator = 1.0 + he_ii_ratio + he_ii_ratio * he_iii_ratio
            helium_fraction = (
                helium_number_ratio
                * (he_ii_ratio + 2.0 * he_ii_ratio * he_iii_ratio)
                / he_denominator
            )
            updated_fraction = hydrogen_fraction + helium_fraction
            if abs(updated_fraction - total_fraction) <= 1.0e-8 * max(
                abs(total_fraction),
                abs(updated_fraction),
                1.0e-8,
            ):
                total_fraction = updated_fraction
                break
            total_fraction = 0.5 * (total_fraction + updated_fraction)
        return total_fraction, helium_fraction

    hydrogen_ground_state_energy_j = 13.605_693_122_994
    hydrogen_ground_state_energy_j *= 1.602_176_634e-19
    hydrogen_n2_binding_energy_j = 0.25 * hydrogen_ground_state_energy_j
    lyman_alpha_energy_j = (
        hydrogen_ground_state_energy_j - hydrogen_n2_binding_energy_j
    )
    lambda_alpha_m = planck_j_s * 299_792_458.0 / lyman_alpha_energy_j
    hydrogen_two_photon_decay_rate = 8.22458
    hydrogen_rate_grid = H_grid * 1000.0 / MPC_M
    hubble0_si = physical_params.H0_km_s_Mpc * 1000.0 / MPC_M
    recombination_section = _get_declared_recombination_section(contract)
    recombination_quantities = (
        recombination_section.get("quantities", {}) or {}
    )
    background_runtime = contract.get("background_runtime")
    recombination_roles = dict(
        getattr(background_runtime, "recombination_roles", ()) or ()
    )
    generic_recombination = bool(recombination_roles)
    if generic_recombination:
        # The generic role graph supplies its own state and opacity histories;
        # do not route it through the hydrogen/Peebles derivative adapter.
        recombination_quantities = {}

    def _hydrogen_temperature(z_value: float) -> float:
        """Return matter temperature after Compton decoupling."""

        decoupling_z = 150.0
        photon_temperature = physical_params.Tcmb_K * (1.0 + z_value)
        if z_value >= decoupling_z:
            return photon_temperature
        decoupling_temperature = physical_params.Tcmb_K * (1.0 + decoupling_z)
        return (
            decoupling_temperature
            * ((1.0 + z_value) / (1.0 + decoupling_z)) ** 2
        )

    def _hydrogen_saha_fraction(
        z_value: float,
        helium_fraction: float,
        n_h_value: float,
    ) -> float:
        """Return the Saha hydrogen ionization fraction at ``z_value``."""

        temperature_k = physical_params.Tcmb_K * (1.0 + z_value)
        saha_ratio = _saha_ratio(
            temperature_k,
            hydrogen_ground_state_energy_j,
            1.0,
        ) / max(n_h_value, 1.0e-30)
        coefficient_b = helium_fraction + saha_ratio
        discriminant = coefficient_b * coefficient_b + 4.0 * saha_ratio
        return float(
            numpy.clip(
                0.5 * (-coefficient_b + math.sqrt(max(discriminant, 0.0))),
                1.0e-8,
                1.0,
            )
        )

    def _hydrogen_recombination_rate(
        *,
        a_value: float,
        hydrogen_fraction: float,
        z_value: float,
        n_h_value: float,
        hubble_rate: float,
    ) -> float:
        """Return the Peebles hydrogen derivative with respect to ``a``."""

        total_fraction, _ = _helium_electron_fraction(
            z_value,
            float(numpy.clip(hydrogen_fraction, 1.0e-8, 1.0)),
            n_h_value,
        )
        neutral_fraction = max(1.0 - hydrogen_fraction, 1.0e-12)
        if recombination_quantities:
            background_context = _resolve_declared_background_context(
                contract,
                a_values=float(a_value),
                z_values=float(z_value),
            )
            recombination_context = dict(background_context)
            recombination_context.update(
                {
                    "n_H": float(n_h_value),
                    "x_h": float(hydrogen_fraction),
                    "x_e": float(total_fraction),
                    "neutral_h": float(neutral_fraction),
                    "helium_number_ratio": float(helium_number_ratio),
                    "H_SI": float(hubble_rate),
                    "H0_SI": float(hubble0_si),
                }
            )
            declared_quantities = _resolve_declared_recombination_context(
                contract,
                base_context=recombination_context,
            )
            for required_name in (
                "hydrogen_temperature_K",
                "hydrogen_alpha_B",
                "beta_continuum",
                "peebles_c",
            ):
                if required_name not in declared_quantities:
                    raise ValueError(
                        "Declared recombination quantities must define "
                        f"'{required_name}'."
                    )
            temperature_k = _coerce_numeric_scalar(
                declared_quantities["hydrogen_temperature_K"],
                name=(
                    "background.recombination.quantities."
                    "hydrogen_temperature_K"
                ),
            )
            alpha_b = _coerce_numeric_scalar(
                declared_quantities["hydrogen_alpha_B"],
                name=(
                    "background.recombination.quantities." "hydrogen_alpha_B"
                ),
            )
            beta_continuum = _coerce_numeric_scalar(
                declared_quantities["beta_continuum"],
                name=("background.recombination.quantities.beta_continuum"),
            )
            peebles_c = _coerce_numeric_scalar(
                declared_quantities["peebles_c"],
                name="background.recombination.quantities.peebles_c",
            )
        else:
            temperature_k = _hydrogen_temperature(z_value)
            alpha_b = 1.14 * _hydrogen_alpha_coefficient(temperature_k)
            beta_n2 = alpha_b * _saha_ratio(
                temperature_k,
                hydrogen_n2_binding_energy_j,
                1.0,
            )
            beta_continuum = beta_n2 * math.exp(
                -lyman_alpha_energy_j / (boltzmann_j_k * temperature_k)
            )
            peebles_k = lambda_alpha_m**3 / (
                8.0 * math.pi * max(hubble_rate, 1.0e-30)
            )
            peebles_c = (
                1.0
                + peebles_k
                * hydrogen_two_photon_decay_rate
                * n_h_value
                * neutral_fraction
            ) / (
                1.0
                + peebles_k
                * (hydrogen_two_photon_decay_rate + beta_n2)
                * n_h_value
                * neutral_fraction
            )
        dx_dt = peebles_c * (
            beta_continuum * neutral_fraction
            - n_h_value * alpha_b * total_fraction * hydrogen_fraction
        )
        return dx_dt / max(a_value * hubble_rate, 1.0e-30)

    hydrogen_saha_grid = numpy.ones_like(z_grid, dtype=float)
    hydrogen_recombination_start_index = int(
        numpy.searchsorted(
            a_grid,
            float(recombination_window[0]),
            side="left",
        )
    )
    saha_break_index = z_grid.size
    peebles_switch_fraction = 0.99
    hydrogen_guess = 1.0
    for index in range(hydrogen_recombination_start_index, z_grid.size):
        z_value = float(z_grid[index])
        n_h_value = float(n_H_grid[index])
        local_guess = hydrogen_guess
        # Solve the local Saha closure to a fixed point at each scale factor;
        # carrying only one previous-grid iterate makes the result depend on
        # the requested background resolution.
        for _ in range(12):
            _, helium_fraction_guess = _helium_electron_fraction(
                z_value,
                local_guess,
                n_h_value,
            )
            candidate = _hydrogen_saha_fraction(
                z_value,
                float(helium_fraction_guess),
                n_h_value,
            )
            if abs(candidate - local_guess) <= 1.0e-12:
                local_guess = candidate
                break
            local_guess = candidate
        hydrogen_saha_grid[index] = float(local_guess)
        hydrogen_guess = float(hydrogen_saha_grid[index])
        if (
            saha_break_index == z_grid.size
            and float(hydrogen_saha_grid[index]) < peebles_switch_fraction
        ):
            saha_break_index = index

    x_h_grid = numpy.empty_like(z_grid, dtype=float)
    if saha_break_index > 0:
        x_h_grid[:saha_break_index] = hydrogen_saha_grid[:saha_break_index]
    if saha_break_index < z_grid.size and not coupled_thermal:
        initial_fraction = float(hydrogen_saha_grid[saha_break_index])
        # The recombination ODE must not inherit first-order interpolation
        # error from the outer background grid.  Smooth monotone interpolants
        # keep coarse and refined background requests on the same physical
        # trajectory while retaining the requested output grid.
        z_of_a_for_ode = PchipInterpolator(a_grid, z_grid, extrapolate=True)
        n_h_of_a_for_ode = PchipInterpolator(
            a_grid,
            n_H_grid,
            extrapolate=True,
        )
        hubble_of_a_for_ode = PchipInterpolator(
            a_grid,
            hydrogen_rate_grid,
            extrapolate=True,
        )

        def _hydrogen_ode(
            a_value: float,
            state: numpy.ndarray,
        ) -> numpy.ndarray:
            """Return the stiff hydrogen recombination derivative."""

            z_value = float(z_of_a_for_ode(a_value))
            n_h_value = float(n_h_of_a_for_ode(a_value))
            hubble_rate = float(hubble_of_a_for_ode(a_value))
            derivative = _hydrogen_recombination_rate(
                a_value=float(a_value),
                hydrogen_fraction=float(numpy.clip(state[0], 1.0e-8, 1.0)),
                z_value=z_value,
                n_h_value=n_h_value,
                hubble_rate=hubble_rate,
            )
            return numpy.asarray((derivative,), dtype=float)

        recombination_solution = solve_ivp(
            _hydrogen_ode,
            (
                float(a_grid[saha_break_index]),
                float(a_grid[-1]),
            ),
            numpy.asarray((initial_fraction,), dtype=float),
            method=ScalarRadau,
            t_eval=numpy.asarray(a_grid[saha_break_index:], dtype=float),
            rtol=1.0e-6,
            atol=1.0e-9,
        )
        if not recombination_solution.success:
            raise ValueError(
                "Hydrogen recombination integration failed: "
                f"{recombination_solution.message}"
            )
        x_h_grid[saha_break_index:] = numpy.clip(
            recombination_solution.y[0],
            1.0e-8,
            1.0,
        )
    else:
        x_h_grid[:] = hydrogen_saha_grid
    helium_electron_grid = numpy.empty_like(z_grid, dtype=float)
    x_e_recomb_grid = numpy.empty_like(z_grid, dtype=float)
    for index, (z_value, n_h_value, hydrogen_fraction) in enumerate(
        zip(z_grid, n_H_grid, x_h_grid, strict=True)
    ):
        total_fraction, helium_fraction = _helium_electron_fraction(
            float(z_value),
            float(hydrogen_fraction),
            float(n_h_value),
        )
        helium_electron_grid[index] = helium_fraction
        x_e_recomb_grid[index] = total_fraction

    coupled_matter_temperature = None
    if coupled_thermal:
        from .recombination import evolve_thermal_history

        # Begin below HeIII recombination on a temperature surface, so
        # changing the declared photon temperature moves the atomic epoch.
        thermal_scale = physical_params.Tcmb_K / (3501.0 * 2.7255)
        thermal_start = int(numpy.searchsorted(a_grid, thermal_scale))
        thermal_history = evolve_thermal_history(
            a_grid[thermal_start:],
            hydrogen_rate_grid[thermal_start:],
            hydrogen_today=physical_params.n_H0_m3,
            temperature_today=physical_params.Tcmb_K,
            helium_ratio=helium_number_ratio,
            initial_hydrogen=float(x_h_grid[thermal_start]),
            initial_helium=min(
                float(helium_electron_grid[thermal_start])
                / max(helium_number_ratio, 1e-30),
                1.0,
            ),
        )
        x_h_grid[thermal_start:] = thermal_history.hydrogen_fraction
        helium_electron_grid[thermal_start:] = thermal_history.helium_electrons
        x_e_recomb_grid[thermal_start:] = (
            thermal_history.hydrogen_fraction
            + thermal_history.helium_electrons
        )
        coupled_matter_temperature = physical_params.Tcmb_K * (1.0 + z_grid)
        coupled_matter_temperature[thermal_start:] = (
            thermal_history.matter_temperature
        )

    reionization_section = _get_declared_reionization_section(contract)
    calibration_section = reionization_section.get("calibration", {}) or {}
    reionization_quantities = reionization_section.get("quantities", {}) or {}
    background_runtime = contract.get("background_runtime")
    helium_floor_grid = numpy.minimum(
        helium_electron_grid,
        helium_number_ratio,
    )

    def _resolve_reionization_target_tau() -> float | None:
        """Return the declared reionization optical-depth target."""

        target_entry = calibration_section.get("target_optical_depth")
        if background_runtime is not None:
            target_entry = getattr(
                background_runtime,
                "reionization_target_tau",
                target_entry,
            )
        if target_entry is None:
            return None
        scalar_context = _resolve_declared_background_context(
            contract,
            a_values=1.0,
            z_values=0.0,
        )
        if isinstance(
            target_entry, (int, float, numpy.integer, numpy.floating)
        ):
            return float(target_entry)
        if hasattr(target_entry, "program"):
            return _coerce_numeric_scalar(
                evaluate_compiled_expression(target_entry, scalar_context),
                name=(
                    "background.reionization.calibration."
                    "target_optical_depth"
                ),
            )
        if not isinstance(target_entry, str) or not target_entry.strip():
            raise ValueError(
                "background.reionization.calibration.target_optical_depth "
                "must be numeric or a string expression."
            )
        return _coerce_numeric_scalar(
            _evaluate_safe_expression(target_entry.strip(), scalar_context),
            name="background.reionization.calibration.target_optical_depth",
        )

    calibration_symbol = (
        getattr(
            background_runtime,
            "reionization_calibration_symbol",
            calibration_section.get("symbol"),
        )
        if background_runtime is not None
        else calibration_section.get("symbol")
    )
    if calibration_symbol is not None:
        if (
            not isinstance(calibration_symbol, str)
            or not calibration_symbol.strip()
        ):
            raise ValueError(
                "background.reionization.calibration.symbol must be a "
                "non-empty string."
            )
        calibration_symbol = calibration_symbol.strip()
    target_reionization_tau = _resolve_reionization_target_tau()
    if target_reionization_tau is not None:
        if not reionization_quantities:
            raise ValueError(
                "Declared reionization calibration requires "
                "background.reionization.quantities."
            )
        if calibration_symbol is None:
            raise ValueError(
                "background.reionization.calibration.symbol is required "
                "when target_optical_depth is declared."
            )
        if (
            "lower" not in calibration_section
            or "upper" not in calibration_section
        ):
            raise ValueError(
                "background.reionization.calibration must declare lower "
                "and upper bounds."
            )
        calibration_lower = _coerce_numeric_scalar(
            calibration_section["lower"],
            name="background.reionization.calibration.lower",
        )
        calibration_upper = _coerce_numeric_scalar(
            calibration_section["upper"],
            name="background.reionization.calibration.upper",
        )
        if calibration_upper <= calibration_lower:
            raise ValueError(
                "background.reionization.calibration.upper must be "
                "greater than lower."
            )
    else:
        calibration_lower = 0.0
        calibration_upper = 0.0

    def _helium_recombination_coefficient(temperature_k: float) -> float:
        """Return an effective case-B He I recombination coefficient."""

        temperature_10k_ratio = max(temperature_k / 1.0e4, 1.0e-4)
        return 1.54e-19 * temperature_10k_ratio**-0.486

    def _helium_double_recombination_coefficient(
        temperature_k: float,
    ) -> float:
        """Return the hydrogenic case-B coefficient for He III -> He II."""

        return 4.0 * _hydrogen_alpha_coefficient(temperature_k / 4.0)

    def _resolve_stage_reionization_quantities(
        *,
        a_value: float,
        z_value: float,
        n_h_value: float,
        x_h_floor: float,
        helium_electron_floor: float,
        x_e_floor: float,
        hubble_rate: float,
        calibration_value: float | None,
    ) -> Mapping[str, Any]:
        """Return the resolved declared reionization quantities."""

        if not reionization_quantities:
            return {}
        background_context = _resolve_declared_background_context(
            contract,
            a_values=float(a_value),
            z_values=float(z_value),
        )
        reionization_context = dict(background_context)
        reionization_context.update(
            {
                "n_H": float(n_h_value),
                "x_h_floor": float(x_h_floor),
                "helium_electron_floor": float(helium_electron_floor),
                "x_e_floor": float(x_e_floor),
                "neutral_h_floor": max(1.0 - float(x_h_floor), 0.0),
                "neutral_he_floor": max(
                    helium_number_ratio - float(helium_electron_floor),
                    0.0,
                ),
                "helium_number_ratio": float(helium_number_ratio),
                "H_SI": float(hubble_rate),
                "H0_SI": float(hubble0_si),
            }
        )
        if calibration_symbol is not None and calibration_value is not None:
            reionization_context[calibration_symbol] = float(calibration_value)
        return _resolve_declared_reionization_context(
            contract,
            base_context=reionization_context,
        )

    def _reionization_state_da(
        a_value: float,
        state_vector: numpy.ndarray,
        *,
        calibration_value: float | None,
        declared_quantities: Mapping[str, float] | None = None,
        a_left: float,
        a_right: float,
        floor_h_left: float,
        floor_h_right: float,
        floor_he_left: float,
        floor_he_right: float,
        x_e_floor_left: float,
        x_e_floor_right: float,
        n_h_left: float,
        n_h_right: float,
        rate_left: float,
        rate_right: float,
    ) -> numpy.ndarray:
        """Return reionization-state derivatives with respect to ``a``."""

        interval = max(a_right - a_left, 1.0e-30)
        blend = numpy.clip((a_value - a_left) / interval, 0.0, 1.0)
        floor_h = float((1.0 - blend) * floor_h_left + blend * floor_h_right)
        floor_he = float(
            (1.0 - blend) * floor_he_left + blend * floor_he_right
        )
        x_e_floor = float(
            (1.0 - blend) * x_e_floor_left + blend * x_e_floor_right
        )
        n_h_value = float((1.0 - blend) * n_h_left + blend * n_h_right)
        hubble_rate = float((1.0 - blend) * rate_left + blend * rate_right)
        delta_h = float(
            numpy.clip(
                state_vector[0],
                0.0,
                max(1.0 - floor_h, 0.0),
            )
        )
        delta_he_double = float(
            numpy.clip(
                state_vector[2],
                0.0,
                helium_number_ratio,
            )
        )
        delta_he_single = float(
            numpy.clip(
                state_vector[1],
                0.0,
                max(helium_number_ratio - delta_he_double, 0.0),
            )
        )
        total_x_e = (
            x_e_floor + delta_h + delta_he_single + 2.0 * delta_he_double
        )
        n_e_value = max(total_x_e * n_h_value, 1.0e-30)
        neutral_h = max(1.0 - floor_h - delta_h, 0.0)
        neutral_he = max(
            helium_number_ratio - floor_he - delta_he_single - delta_he_double,
            0.0,
        )
        if declared_quantities is None:
            reionization_context = _resolve_stage_reionization_quantities(
                a_value=float(a_value),
                z_value=1.0 / float(a_value) - 1.0,
                n_h_value=n_h_value,
                x_h_floor=floor_h,
                helium_electron_floor=floor_he,
                x_e_floor=x_e_floor,
                hubble_rate=hubble_rate,
                calibration_value=calibration_value,
            )
        else:
            reionization_context = declared_quantities
        if not reionization_context:
            return numpy.zeros(3, dtype=float)
        for required_name in (
            "hydrogen_ionization_rate",
            "helium_ionization_rate",
            "helium_double_ionization_rate",
            "hydrogen_temperature_K",
            "helium_temperature_K",
            "helium_double_temperature_K",
        ):
            if required_name not in reionization_context:
                raise ValueError(
                    "Declared reionization quantities must define "
                    f"'{required_name}'."
                )
        gamma_h = _coerce_numeric_scalar(
            reionization_context["hydrogen_ionization_rate"],
            name="background.reionization.quantities.hydrogen_ionization_rate",
        )
        gamma_he = _coerce_numeric_scalar(
            reionization_context["helium_ionization_rate"],
            name="background.reionization.quantities.helium_ionization_rate",
        )
        gamma_he_double = _coerce_numeric_scalar(
            reionization_context["helium_double_ionization_rate"],
            name=(
                "background.reionization.quantities."
                "helium_double_ionization_rate"
            ),
        )
        hydrogen_temperature_k = _coerce_numeric_scalar(
            reionization_context["hydrogen_temperature_K"],
            name="background.reionization.quantities.hydrogen_temperature_K",
        )
        helium_temperature_k = _coerce_numeric_scalar(
            reionization_context["helium_temperature_K"],
            name="background.reionization.quantities.helium_temperature_K",
        )
        helium_double_temperature_k = _coerce_numeric_scalar(
            reionization_context["helium_double_temperature_K"],
            name=(
                "background.reionization.quantities."
                "helium_double_temperature_K"
            ),
        )
        alpha_h = _hydrogen_alpha_coefficient(hydrogen_temperature_k)
        alpha_he = _helium_recombination_coefficient(helium_temperature_k)
        alpha_he_double = _helium_double_recombination_coefficient(
            helium_double_temperature_k
        )
        hydrogen_dt = gamma_h * neutral_h - alpha_h * n_e_value * delta_h
        helium_single_dt = (
            gamma_he * neutral_he
            - alpha_he * n_e_value * delta_he_single
            - gamma_he_double * delta_he_single
            + alpha_he_double * n_e_value * delta_he_double
        )
        helium_double_dt = (
            gamma_he_double * delta_he_single
            - alpha_he_double * n_e_value * delta_he_double
        )
        return numpy.asarray(
            (
                hydrogen_dt,
                helium_single_dt,
                helium_double_dt,
            ),
            dtype=float,
        ) / max(a_value * hubble_rate, 1.0e-30)

    reionization_stage_grid_cache: dict[
        float | None,
        tuple[dict[str, numpy.ndarray], dict[str, numpy.ndarray]],
    ] = {}

    def _reionization_stage_quantity_grids(
        calibration_value: float | None,
    ) -> tuple[dict[str, numpy.ndarray], dict[str, numpy.ndarray]]:
        """Return endpoint and midpoint declared quantities for one trial."""

        cached = reionization_stage_grid_cache.get(calibration_value)
        if cached is not None:
            return cached
        endpoint_values = _resolve_declared_reionization_quantity_grids(
            contract,
            a_values=a_grid,
            z_values=z_grid,
            n_h_values=n_H_grid,
            x_h_floor_values=x_h_grid,
            helium_electron_floor_values=helium_floor_grid,
            x_e_floor_values=x_e_recomb_grid,
            hubble_rates=hydrogen_rate_grid,
            helium_number_ratio=helium_number_ratio,
            hubble0_si=hubble0_si,
            calibration_symbol=calibration_symbol,
            calibration_value=calibration_value,
        )
        midpoint_values = _resolve_declared_reionization_quantity_grids(
            contract,
            a_values=0.5 * (a_grid[:-1] + a_grid[1:]),
            z_values=2.0 / (a_grid[:-1] + a_grid[1:]) - 1.0,
            n_h_values=0.5 * (n_H_grid[:-1] + n_H_grid[1:]),
            x_h_floor_values=0.5 * (x_h_grid[:-1] + x_h_grid[1:]),
            helium_electron_floor_values=0.5
            * (helium_floor_grid[:-1] + helium_floor_grid[1:]),
            x_e_floor_values=0.5
            * (x_e_recomb_grid[:-1] + x_e_recomb_grid[1:]),
            hubble_rates=0.5
            * (hydrogen_rate_grid[:-1] + hydrogen_rate_grid[1:]),
            helium_number_ratio=helium_number_ratio,
            hubble0_si=hubble0_si,
            calibration_symbol=calibration_symbol,
            calibration_value=calibration_value,
        )
        cached = (endpoint_values, midpoint_values)
        reionization_stage_grid_cache[calibration_value] = cached
        return cached

    def _complete_reionization_history(
        reionization_xe_grid: numpy.ndarray,
    ) -> tuple[numpy.ndarray, float, float]:
        """Integrate the declared extra electrons and retain their midpoint."""

        tau_reion_grid = -cumulative_trapezoid(
            (a_grid * n_H_grid * reionization_xe_grid * SIGMA_T_M2 * MPC_M)[
                ::-1
            ],
            eta_grid[::-1],
            initial=0.0,
        )[::-1]
        ionization_progress = numpy.maximum.accumulate(reionization_xe_grid)
        midpoint_electrons = 0.5 * float(ionization_progress[-1])
        midpoint_z = 0.0
        if midpoint_electrons > 0.0:
            midpoint_z = float(
                numpy.interp(
                    midpoint_electrons,
                    ionization_progress,
                    z_grid,
                )
            )
        return (
            numpy.asarray(reionization_xe_grid, dtype=float),
            float(tau_reion_grid[0]),
            midpoint_z,
        )

    def _integrate_reionization_history(
        calibration_value: float | None,
    ) -> tuple[numpy.ndarray, float, float]:
        """Return reionization electrons, tau, and midpoint redshift."""

        if not reionization_quantities:
            return (
                numpy.zeros_like(z_grid, dtype=float),
                0.0,
                0.0,
            )
        endpoint_quantities, midpoint_quantities = (
            _reionization_stage_quantity_grids(calibration_value)
        )
        if "electron_fraction" in reionization_quantities:
            rate_names = (
                "hydrogen_ionization_rate",
                "helium_ionization_rate",
                "helium_double_ionization_rate",
            )
            if any(name in reionization_quantities for name in rate_names):
                raise ValueError(
                    "Declare either reionization electron_fraction or "
                    "ionization rates, not both"
                )
            electrons = endpoint_quantities["electron_fraction"]
            if numpy.any(electrons < x_e_recomb_grid - 1.0e-10) or numpy.any(
                electrons > 1.0 + 2.0 * helium_number_ratio + 1.0e-10
            ):
                raise ValueError(
                    "Declared reionization electron_fraction must lie "
                    "between the recombination floor and full ionization"
                )
            return _complete_reionization_history(
                numpy.maximum(electrons - x_e_recomb_grid, 0.0)
            )
        state_quantity_names = (
            "hydrogen_ionization_rate",
            "helium_ionization_rate",
            "helium_double_ionization_rate",
            "hydrogen_temperature_K",
            "helium_temperature_K",
            "helium_double_temperature_K",
        )
        endpoint_stage_values = tuple(
            {
                name: float(values[index])
                for name, values in endpoint_quantities.items()
                if name in state_quantity_names
            }
            for index in range(a_grid.size)
        )
        midpoint_stage_values = tuple(
            {
                name: float(values[index])
                for name, values in midpoint_quantities.items()
                if name in state_quantity_names
            }
            for index in range(a_grid.size - 1)
        )
        state = numpy.zeros(3, dtype=float)
        delta_h_grid = numpy.zeros_like(z_grid, dtype=float)
        delta_he_single_grid = numpy.zeros_like(z_grid, dtype=float)
        delta_he_double_grid = numpy.zeros_like(z_grid, dtype=float)
        for index, a_value in enumerate(a_grid):
            delta_h_grid[index] = state[0]
            delta_he_single_grid[index] = state[1]
            delta_he_double_grid[index] = state[2]
            if index == a_grid.size - 1:
                break
            a_left = float(a_value)
            a_right = float(a_grid[index + 1])
            step = a_right - a_left
            if step <= 0.0:
                continue

            def _stage_derivative(
                stage_a: float,
                stage_state: numpy.ndarray,
                declared_quantities: Mapping[str, float],
            ) -> numpy.ndarray:
                """Return one RK4 stage for the reionization state."""

                return _reionization_state_da(
                    stage_a,
                    stage_state,
                    calibration_value=calibration_value,
                    declared_quantities=declared_quantities,
                    a_left=a_left,
                    a_right=a_right,
                    floor_h_left=float(x_h_grid[index]),
                    floor_h_right=float(x_h_grid[index + 1]),
                    floor_he_left=float(helium_floor_grid[index]),
                    floor_he_right=float(helium_floor_grid[index + 1]),
                    x_e_floor_left=float(x_e_recomb_grid[index]),
                    x_e_floor_right=float(x_e_recomb_grid[index + 1]),
                    n_h_left=float(n_H_grid[index]),
                    n_h_right=float(n_H_grid[index + 1]),
                    rate_left=float(hydrogen_rate_grid[index]),
                    rate_right=float(hydrogen_rate_grid[index + 1]),
                )

            slope_start = _stage_derivative(
                a_left,
                state,
                endpoint_stage_values[index],
            )
            midpoint_a = a_left + 0.5 * step
            slope_mid_a = _stage_derivative(
                midpoint_a,
                state + 0.5 * step * slope_start,
                midpoint_stage_values[index],
            )
            slope_mid_b = _stage_derivative(
                midpoint_a,
                state + 0.5 * step * slope_mid_a,
                midpoint_stage_values[index],
            )
            slope_end = _stage_derivative(
                a_right,
                state + step * slope_mid_b,
                endpoint_stage_values[index + 1],
            )
            candidate_state = state + (step / 6.0) * (
                slope_start + 2.0 * slope_mid_a + 2.0 * slope_mid_b + slope_end
            )
            if not numpy.all(numpy.isfinite(candidate_state)):
                raise ValueError(
                    "Physical reionization history produced non-finite "
                    "state values"
                )
            state = numpy.asarray(candidate_state, dtype=float)
            state[0] = float(
                numpy.clip(
                    state[0],
                    0.0,
                    max(1.0 - float(x_h_grid[index + 1]), 0.0),
                )
            )
            state[2] = float(
                numpy.clip(
                    state[2],
                    0.0,
                    helium_number_ratio,
                )
            )
            state[1] = float(
                numpy.clip(
                    state[1],
                    0.0,
                    max(helium_number_ratio - state[2], 0.0),
                )
            )

        reionization_xe_grid = (
            delta_h_grid + delta_he_single_grid + 2.0 * delta_he_double_grid
        )
        return _complete_reionization_history(reionization_xe_grid)

    reionization_history_cache: dict[
        float | None, tuple[numpy.ndarray, float, float]
    ] = {}

    def _get_reionization_history(
        calibration_value: float | None,
    ) -> tuple[numpy.ndarray, float, float]:
        """Return the cached reionization history for one calibration value."""

        if calibration_value not in reionization_history_cache:
            reionization_history_cache[calibration_value] = (
                _integrate_reionization_history(calibration_value)
            )
        return reionization_history_cache[calibration_value]

    chosen_calibration: float | None = None
    if target_reionization_tau is not None:
        calibration_seed_key = (
            _freeze_for_cache(reionization_section),
            str(calibration_symbol),
            float(target_reionization_tau),
            float(calibration_lower),
            float(calibration_upper),
        )

        def _calibration_offset(value: float) -> float:
            """Return the optical-depth residual for one trial amplitude."""

            return float(
                _get_reionization_history(float(value))[1]
                - target_reionization_tau
            )

        warm_seed = cache.get_reionization_calibration_seed(
            calibration_seed_key
        )
        if warm_seed is not None and (
            calibration_lower < warm_seed < calibration_upper
        ):
            local_lower = max(calibration_lower, warm_seed - 1.0)
            local_upper = min(calibration_upper, warm_seed + 1.0)
            seed_offset = _calibration_offset(warm_seed)
            if seed_offset == 0.0:
                chosen_calibration = warm_seed
            else:
                local_lower_offset = _calibration_offset(local_lower)
                local_upper_offset = _calibration_offset(local_upper)
                if local_lower_offset == 0.0:
                    chosen_calibration = local_lower
                elif local_upper_offset == 0.0:
                    chosen_calibration = local_upper
                elif local_lower_offset * local_upper_offset < 0.0:
                    chosen_calibration = float(
                        brentq(
                            _calibration_offset,
                            local_lower,
                            local_upper,
                            maxiter=96,
                        )
                    )
        if chosen_calibration is None:
            lower_offset = _calibration_offset(calibration_lower)
            upper_offset = _calibration_offset(calibration_upper)
            if lower_offset == 0.0:
                chosen_calibration = calibration_lower
            elif upper_offset == 0.0:
                chosen_calibration = calibration_upper
            elif lower_offset * upper_offset > 0.0:
                raise ValueError(
                    "Declared reionization calibration range does not bracket "
                    "the requested optical depth."
                )
            else:
                chosen_calibration = float(
                    brentq(
                        _calibration_offset,
                        calibration_lower,
                        calibration_upper,
                        maxiter=96,
                    )
                )
        cache.set_reionization_calibration_seed(
            calibration_seed_key,
            chosen_calibration,
        )
        reionization_xe_grid, reionization_tau, z_reion = (
            _get_reionization_history(chosen_calibration)
        )
    else:
        reionization_xe_grid, reionization_tau, z_reion = (
            _get_reionization_history(None)
        )

    generic_recombination_histories = (
        _resolve_declared_recombination_role_histories(
            contract,
            a_values=a_grid,
            z_values=z_grid,
            hubble_rates=H_grid,
            n_h_values=n_H_grid,
            tcmb_k=physical_params.Tcmb_K,
            hubble0_si=hubble0_si,
        )
        if generic_recombination
        else {}
    )
    if generic_recombination_histories:
        x_e_recomb_grid = generic_recombination_histories["electron_fraction"]
        reionization_xe_grid = numpy.zeros_like(x_e_recomb_grid)
        reionization_tau = 0.0
        z_reion = 0.0

    x_e_grid = numpy.clip(
        x_e_recomb_grid + reionization_xe_grid,
        1.0e-8,
        1.0 + 2.0 * helium_number_ratio + 1.0e-6,
    )
    n_e_grid = x_e_grid * n_H_grid
    tau_dot_grid = -a_grid * n_e_grid * SIGMA_T_M2 * MPC_M
    tau_grid = -cumulative_trapezoid(
        (-tau_dot_grid)[::-1],
        eta_grid[::-1],
        initial=0.0,
    )[::-1]
    tau_grid = numpy.minimum(tau_grid, 700.0)
    visibility_grid = -tau_dot_grid * numpy.exp(-tau_grid)
    if generic_recombination_histories:
        # Generic opacity is declared as the positive magnitude of d tau/d
        # eta in inverse Mpc; visibility is an independent declared kernel.
        tau_dot_grid = -generic_recombination_histories["opacity"]
        tau_grid = -cumulative_trapezoid(
            (-tau_dot_grid)[::-1],
            eta_grid[::-1],
            initial=0.0,
        )[::-1]
        tau_grid = numpy.minimum(tau_grid, 700.0)
        visibility_grid = generic_recombination_histories["visibility"]
    peak_index = int(numpy.argmax(visibility_grid))
    peak_z = float(z_grid[peak_index])
    visibility_integral = float(
        cumulative_trapezoid(visibility_grid, eta_grid, initial=0.0)[-1]
    )
    if not numpy.isfinite(visibility_integral) or visibility_integral <= 0.0:
        raise ValueError("Failed to construct a physical visibility function")
    photon_temperature_grid = physical_params.Tcmb_K * (1.0 + z_grid)
    decoupling_z = 150.0
    decoupling_temperature = physical_params.Tcmb_K * (1.0 + decoupling_z)
    matter_temperature_grid = numpy.where(
        z_grid >= decoupling_z,
        photon_temperature_grid,
        decoupling_temperature * ((1.0 + z_grid) / (1.0 + decoupling_z)) ** 2,
    )
    if coupled_matter_temperature is not None:
        matter_temperature_grid = coupled_matter_temperature
    if generic_recombination_histories.get("matter_temperature") is not None:
        matter_temperature_grid = generic_recombination_histories[
            "matter_temperature"
        ]
    baryon_particle_factor = (1.0 + helium_number_ratio + x_e_grid) / max(
        1.0 + 4.0 * helium_number_ratio, 1.0e-12
    )
    baryon_sound_speed_sq_grid = (
        (5.0 / 3.0)
        * boltzmann_j_k
        * matter_temperature_grid
        / (proton_mass_kg * (299_792_458.0**2))
        * baryon_particle_factor
    )
    sound_speed_grid = _C_LIGHT_KM_S / numpy.sqrt(
        3.0
        * (
            1.0
            + 3.0
            * physical_params.Omega_b0
            * a_grid
            / (4.0 * max(physical_params.Omega_gamma0, 1.0e-12))
        )
    )
    a_rec_value = float(a_grid[peak_index])
    eta_rec = float(eta_grid[peak_index])
    sound_speed_over_a2_h = sound_speed_grid / numpy.maximum(
        a_grid * a_grid * H_grid,
        1.0e-12,
    )
    sound_horizon_grid = cumulative_trapezoid(
        sound_speed_over_a2_h,
        a_grid,
        initial=0.0,
    )
    sound_horizon_grid += (
        float(sound_speed_grid[0]) / _C_LIGHT_KM_S * early_eta_offset
    )
    sound_horizon_mpc = float(
        numpy.interp(
            a_rec_value,
            a_grid,
            sound_horizon_grid,
            left=float(sound_horizon_grid[0]),
            right=float(sound_horizon_grid[-1]),
        )
    )

    # The BAO ruler is set by baryon drag, not by the last-scattering
    # visibility peak.  Resolve the transition from the same opacity and
    # expansion histories used above: the remaining drag optical depth
    # reaches unity at ``a_drag``.  This is independent of the CMB
    # likelihood entry point and remains valid for a declared non-standard
    # recombination law whenever it supplies a physical opacity history.
    baryon_loading = (
        3.0
        * float(physical_params.Omega_b0)
        * a_grid
        / (4.0 * float(physical_params.Omega_gamma0))
    )
    # Use the recombination opacity, excluding the separately evolved late
    # reionization component. Never terminate the drag integral at the
    # visibility peak: baryon decoupling can occur after photon last scatter.
    # Planck 2013 XVI, section 2.2, defines tau_d = integral opacity/R.
    drag_opacity = (
        -tau_dot_grid
        if generic_recombination_histories
        else a_grid * n_H_grid * x_e_recomb_grid * SIGMA_T_M2 * MPC_M
    )
    remaining_drag_depth = _remaining_baryon_drag_depth(
        eta_grid, drag_opacity, baryon_loading
    )
    crossing = numpy.flatnonzero(remaining_drag_depth <= 1.0)
    if float(remaining_drag_depth[0]) < 1.0:
        # A model with optically thin photons has no finite drag transition;
        # its BAO ruler is the complete acoustic integral to a=1.
        drag_index = a_grid.size - 1
        a_drag = float(a_grid[-1])
        drag_status = "optically_thin"
    else:
        drag_index = int(crossing[0])
        if drag_index == 0:
            a_drag = float(a_grid[0])
        else:
            left = drag_index - 1
            right = drag_index
            depth_left = float(remaining_drag_depth[left])
            depth_right = float(remaining_drag_depth[right])
            if depth_left == depth_right:
                a_drag = float(a_grid[right])
            else:
                a_drag = float(
                    numpy.interp(
                        1.0,
                        (depth_right, depth_left),
                        (float(a_grid[right]), float(a_grid[left])),
                    )
                )
        drag_status = "remaining_optical_depth_unity"
    drag_redshift = max(1.0 / max(a_drag, 1.0e-30) - 1.0, 0.0)
    drag_sound_horizon_mpc = float(
        numpy.interp(
            a_drag,
            a_grid,
            sound_horizon_grid,
            left=float(sound_horizon_grid[0]),
            right=float(sound_horizon_grid[-1]),
        )
    )
    if not (
        numpy.isfinite(drag_sound_horizon_mpc)
        and drag_sound_horizon_mpc > 0.0
        and numpy.isfinite(drag_redshift)
    ):
        raise ValueError("Baryon-drag ruler is non-finite or non-positive")
    resolution_evidence = {
        "eta_budget": int(eta_budget),
        "global_nodes": int(global_count),
        "recombination_nodes": int(recombination_count),
        "reionization_nodes": int(reionization_count),
        "reionization_calibration_symbol": calibration_symbol,
        "reionization_calibration_value": chosen_calibration,
        "background_nodes": int(a_grid.size),
        "drag_transition": drag_status,
        "drag_transition_index": int(drag_index),
        "drag_remaining_depth_at_visibility_peak": float(
            remaining_drag_depth[peak_index]
        ),
        "drag_remaining_depth_at_transition": float(
            numpy.interp(a_drag, a_grid, remaining_drag_depth)
        ),
    }

    eta_of_a = conformal_time.eta_of_a
    a_of_eta = _ConformalScale(conformal_time)
    z_of_eta = PchipInterpolator(eta_grid, z_grid, extrapolate=True)
    H_of_eta = conformal_time.hubble
    chi_of_eta = PchipInterpolator(eta_grid, chi_grid, extrapolate=True)
    da_of_eta = PchipInterpolator(eta_grid, da_grid, extrapolate=True)
    tau_of_eta = PchipInterpolator(eta_grid, tau_grid, extrapolate=True)
    tau_dot_of_eta = PchipInterpolator(
        eta_grid,
        tau_dot_grid,
        extrapolate=True,
    )
    visibility_of_eta = PchipInterpolator(
        eta_grid,
        visibility_grid,
        extrapolate=True,
    )
    x_e_of_eta = PchipInterpolator(eta_grid, x_e_grid, extrapolate=True)
    sound_speed_of_eta = PchipInterpolator(
        eta_grid,
        sound_speed_grid,
        extrapolate=True,
    )
    baryon_sound_speed_sq_of_eta = PchipInterpolator(
        eta_grid,
        baryon_sound_speed_sq_grid,
        extrapolate=True,
    )

    background_data = _CustomCMBBackgroundData(
        a_grid=a_grid,
        z_grid=z_grid,
        eta_grid=eta_grid,
        eta0=eta0,
        chi_grid=chi_grid,
        da_grid=da_grid,
        H_grid=H_grid,
        Hconf_grid=a_grid * H_grid / _C_LIGHT_KM_S,
        tau_grid=tau_grid,
        tau_dot_grid=tau_dot_grid,
        visibility_grid=visibility_grid,
        x_e_grid=x_e_grid,
        matter_temperature_grid=matter_temperature_grid,
        n_e_grid=n_e_grid,
        n_H_grid=n_H_grid,
        sound_speed_grid=sound_speed_grid,
        baryon_sound_speed_sq_grid=baryon_sound_speed_sq_grid,
        sound_horizon_mpc=sound_horizon_mpc,
        reionization_z=float(z_reion),
        reionization_tau=float(reionization_tau),
        eta_rec=eta_rec,
        a_rec=a_rec_value,
        z_rec=peak_z,
        eta_of_a=eta_of_a,
        a_of_eta=a_of_eta,
        z_of_eta=z_of_eta,
        H_of_eta=H_of_eta,
        chi_of_eta=chi_of_eta,
        da_of_eta=da_of_eta,
        tau_of_eta=tau_of_eta,
        tau_dot_of_eta=tau_dot_of_eta,
        visibility_of_eta=visibility_of_eta,
        x_e_of_eta=x_e_of_eta,
        matter_temperature_of_eta=PchipInterpolator(
            eta_grid, matter_temperature_grid, extrapolate=True
        ),
        sound_speed_of_eta=sound_speed_of_eta,
        baryon_sound_speed_sq_of_eta=baryon_sound_speed_sq_of_eta,
        dark_energy_audit=dark_energy_audit,
        modified_background_audit=modified_background_audit,
        drag_sound_horizon_mpc=drag_sound_horizon_mpc,
        drag_redshift=drag_redshift,
        resolution_evidence=resolution_evidence,
        massive_neutrino_density_grid=massive_neutrino_density_grid,
        massive_neutrino_pressure_grid=massive_neutrino_pressure_grid,
    )
    cache.set_cmb_background(cache_key, background_data)
    return _get_cached_custom_cmb_background(cache_key)


def _build_custom_cmb_background(
    contract: Mapping[str, Any],
    physical_params: _CustomCMBPhysicalParameters,
    numerics: _CustomCMBNumerics,
    *,
    background_provider: Any | None = None,
) -> _CustomCMBBackgroundData:
    """Build a background and prove its physical-grid refinement.

    Production plans perform independent eta refinements of the complete
    background/recombination solution.  Refinement is allowed to continue
    through a bounded engine-owned ladder when the first comparison remains
    unresolved; a theoretical node count is not itself evidence of closure.
    Diagnostic requests carrying legacy controls intentionally use the
    implementation directly so focused tests can inspect their requested
    grids without paying for production work.
    """

    base = _build_custom_cmb_background_impl(
        contract,
        physical_params,
        numerics,
        background_provider=background_provider,
    )
    controls = _resolve_declared_accuracy_controls(contract)
    if controls.get("accuracy_tier") != "final":
        return base
    cached_refinement = base.resolution_evidence.get("refinement")
    if isinstance(cached_refinement, Mapping) and bool(
        cached_refinement.get("converged", False)
    ):
        return base

    refinement_factor = int(controls.get("background_refinement_factor", 2))
    if refinement_factor < 2:
        raise ValueError("Background refinement factor must be at least two")
    tolerance = float(controls.get("background_refinement_tolerance", 1.0e-2))
    maximum_attempts = int(
        controls.get("background_refinement_max_attempts", 4)
    )
    if maximum_attempts < 1:
        raise ValueError(
            "Background refinement maximum attempts must be positive"
        )

    def _relative_error(
        coarse_background: Any,
        fine_background: Any,
        coarse_history: Any,
        fine_history: Any,
    ) -> float:
        """Return a finite relative max error on one common a-grid."""

        common_a = numpy.unique(
            numpy.concatenate(
                (
                    numpy.geomspace(
                        max(
                            float(coarse_background.a_grid[0]),
                            float(fine_background.a_grid[0]),
                            1.0e-8,
                        ),
                        1.0,
                        256,
                    ),
                    numpy.asarray(coarse_background.a_grid, dtype=float),
                    numpy.asarray(fine_background.a_grid, dtype=float),
                )
            )
        )
        common_a = common_a[
            (
                common_a
                >= max(
                    float(coarse_background.a_grid[0]),
                    float(fine_background.a_grid[0]),
                )
            )
            & (common_a <= 1.0)
        ]
        coarse_values = numpy.asarray(
            coarse_history(coarse_background.eta_of_a(common_a)),
            dtype=float,
        )
        fine_values = numpy.asarray(
            fine_history(fine_background.eta_of_a(common_a)),
            dtype=float,
        )
        # Relative error is ill-conditioned in the exponentially suppressed
        # tails of visibility/ionization histories.  Normalize those tails
        # to the feature amplitude while retaining a true relative metric for
        # the bulk of each physical history.
        floor = max(
            float(numpy.max(numpy.abs(fine_values))) * 1.0e-8, 1.0e-300
        )
        denominator = numpy.maximum(numpy.abs(fine_values), floor)
        error = numpy.max(numpy.abs(coarse_values - fine_values) / denominator)
        if not numpy.isfinite(error):
            raise ValueError("Background refinement produced non-finite error")
        return float(error)

    def _errors(
        coarse_background: Any,
        fine_background: Any,
    ) -> dict[str, float]:
        """Measure all scalar and history differences for one refinement."""

        def _sampled_grid_error(
            coarse_values: numpy.ndarray | None,
            fine_values: numpy.ndarray | None,
        ) -> float:
            """Compare optional native-grid thermal histories on common a."""

            if coarse_values is None and fine_values is None:
                return 0.0
            if coarse_values is None or fine_values is None:
                return float("inf")
            common_a = numpy.unique(
                numpy.concatenate(
                    (
                        numpy.asarray(coarse_background.a_grid, dtype=float),
                        numpy.asarray(fine_background.a_grid, dtype=float),
                    )
                )
            )
            coarse_sample = numpy.interp(
                common_a,
                coarse_background.a_grid,
                numpy.asarray(coarse_values, dtype=float),
            )
            fine_sample = numpy.interp(
                common_a,
                fine_background.a_grid,
                numpy.asarray(fine_values, dtype=float),
            )
            scale = max(
                float(numpy.max(numpy.abs(fine_sample), initial=0.0)),
                1.0e-300,
            )
            return float(
                numpy.max(
                    numpy.abs(fine_sample - coarse_sample)
                    / numpy.maximum(numpy.abs(fine_sample), scale * 1.0e-8),
                    initial=0.0,
                )
            )

        def _optional_history_error(name: str) -> float:
            """Compare an optional eta history when both products expose it."""

            coarse_history = getattr(coarse_background, name, None)
            fine_history = getattr(fine_background, name, None)
            if coarse_history is None and fine_history is None:
                return 0.0
            if coarse_history is None or fine_history is None:
                return float("inf")
            return _relative_error(
                coarse_background,
                fine_background,
                coarse_history,
                fine_history,
            )

        def _visibility_integral(background: Any) -> float:
            """Integrate native visibility or sample its public accessor."""

            eta_values = getattr(background, "eta_grid", None)
            visibility_values = getattr(background, "visibility_grid", None)
            if eta_values is None or visibility_values is None:
                eta_values = numpy.asarray(
                    background.eta_of_a(background.a_grid),
                    dtype=float,
                )
                visibility_values = numpy.asarray(
                    background.visibility_of_eta(eta_values),
                    dtype=float,
                )
            return float(
                numpy.trapz(
                    numpy.asarray(visibility_values, dtype=float),
                    numpy.asarray(eta_values, dtype=float),
                )
            )

        coarse_visibility_integral = _visibility_integral(coarse_background)
        fine_visibility_integral = _visibility_integral(fine_background)
        errors = {
            "a_start": abs(
                float(coarse_background.a_grid[0])
                - float(fine_background.a_grid[0])
            )
            / max(abs(float(fine_background.a_grid[0])), 1.0e-300),
            "a_end": abs(
                float(coarse_background.a_grid[-1])
                - float(fine_background.a_grid[-1])
            ),
            "eta0": abs(
                float(coarse_background.eta0) - float(fine_background.eta0)
            )
            / max(abs(float(fine_background.eta0)), 1.0e-300),
            "sound_horizon_mpc": abs(
                float(coarse_background.sound_horizon_mpc)
                - float(fine_background.sound_horizon_mpc)
            )
            / max(abs(float(fine_background.sound_horizon_mpc)), 1.0e-300),
            "drag_sound_horizon_mpc": abs(
                float(coarse_background.drag_sound_horizon_mpc)
                - float(fine_background.drag_sound_horizon_mpc)
            )
            / max(
                abs(float(fine_background.drag_sound_horizon_mpc)), 1.0e-300
            ),
            "drag_redshift": abs(
                float(coarse_background.drag_redshift)
                - float(fine_background.drag_redshift)
            )
            / max(abs(float(fine_background.drag_redshift)), 1.0),
            "visibility": _relative_error(
                coarse_background,
                fine_background,
                coarse_background.visibility_of_eta,
                fine_background.visibility_of_eta,
            ),
            "electron_fraction": _relative_error(
                coarse_background,
                fine_background,
                coarse_background.x_e_of_eta,
                fine_background.x_e_of_eta,
            ),
            "opacity": _optional_history_error("tau_dot_of_eta"),
            "sound_speed": _optional_history_error("sound_speed_of_eta"),
            "visibility_integral": abs(
                coarse_visibility_integral - fine_visibility_integral
            )
            / max(abs(fine_visibility_integral), 1.0e-300),
            "massive_neutrino_density": _sampled_grid_error(
                getattr(
                    coarse_background,
                    "massive_neutrino_density_grid",
                    None,
                ),
                getattr(
                    fine_background,
                    "massive_neutrino_density_grid",
                    None,
                ),
            ),
            "massive_neutrino_pressure": _sampled_grid_error(
                getattr(
                    coarse_background,
                    "massive_neutrino_pressure_grid",
                    None,
                ),
                getattr(
                    fine_background,
                    "massive_neutrino_pressure_grid",
                    None,
                ),
            ),
        }
        if not all(numpy.isfinite(value) for value in errors.values()):
            raise ValueError(
                "Background refinement produced non-finite evidence"
            )
        return errors

    coarse = base
    coarse_numerics = numerics
    attempts: list[dict[str, Any]] = []
    refined = base
    refined_numerics = numerics
    errors: dict[str, float] = {}
    converged = False
    for attempt_index in range(maximum_attempts):
        refined_eta_count = max(
            int(coarse_numerics.eta_sample_count) * refinement_factor,
            int(coarse_numerics.eta_sample_count) + 1,
        )
        refined_numerics = replace(
            coarse_numerics,
            eta_sample_count=refined_eta_count,
            evolution_eta_sample_count=(
                None
                if coarse_numerics.evolution_eta_sample_count is None
                else max(
                    int(coarse_numerics.evolution_eta_sample_count)
                    * refinement_factor,
                    int(coarse_numerics.evolution_eta_sample_count) + 1,
                )
            ),
        )
        refined = _build_custom_cmb_background_impl(
            contract,
            physical_params,
            refined_numerics,
            background_provider=background_provider,
        )
        errors = _errors(coarse, refined)
        converged = bool(max(errors.values()) <= tolerance)
        attempts.append(
            {
                "attempt": attempt_index + 1,
                "coarse_eta_nodes": int(coarse_numerics.eta_sample_count),
                "fine_eta_nodes": int(refined_numerics.eta_sample_count),
                "relative_errors": errors,
                "converged": converged,
            }
        )
        if converged:
            break
        coarse = refined
        coarse_numerics = refined_numerics

    evidence = dict(refined.resolution_evidence)
    evidence.update(
        {
            "refinement": {
                "coarse_eta_nodes": int(numerics.eta_sample_count),
                "fine_eta_nodes": int(refined_numerics.eta_sample_count),
                "relative_errors": errors,
                "tolerance": tolerance,
                "converged": converged,
                "attempts": attempts,
                "attempt_count": len(attempts),
                "maximum_attempts": maximum_attempts,
            },
            "selected_eta_nodes": int(refined_numerics.eta_sample_count),
        }
    )
    if not converged:
        raise ValueError(
            "Automatic background refinement did not converge: "
            + ", ".join(
                f"{name}={value:.6g}" for name, value in errors.items()
            )
        )
    refined.resolution_evidence = evidence
    cache_key = _custom_cmb_background_cache_key(
        contract,
        physical_params,
        numerics,
        background_provider,
    )
    cache.set_cmb_background(cache_key, refined)
    return _get_cached_custom_cmb_background(cache_key)
