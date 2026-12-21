# Declared CMB Solver Convention
**Last Updated:** 2026-12-21
**Project Version:** 12.0.26

## Overview
This document is the canonical physical convention for Copernican's declared
CMB solver path. Every bundled production CMB model uses one route-neutral
declared graph selected through the CMB solver registry. CCMBS is the single
public solver; hardware selection is internal to that engine.

The production execution identity is `ccmbs`, displayed as CCMBS — Copernican
Cosmic Microwave Background Solver. CLI and GUI workflows select control and
test model contracts and a sampler; the default manifest selection is
`selection.cmb_solver.id: ccmbs`.

The public solver boundary is implemented by `CMBSolverProtocol`. It
separates immutable contract preparation from scalar and ordered batch
evaluation, and every `CMBResult` carries requested order, diagnostics, cache
provenance, phase timings, solver identity, and a typed failure when
evaluation cannot complete. Internal CPU and accelerator backends are chosen
by CCMBS without changing samplers or likelihood callers.

This optional acceleration boundary does not add Taichi to the ordinary
runtime. CCMBS records path-free Metal, Vulkan, or CUDA candidate
evidence and uses a fixed-shape exact two-state collision pilot only after
CPU-equivalence validation. Unsupported full-graph work falls back inside
CCMBS to the CPU path, so CPU-only tests remain deterministic.

The scalar, vector, and tensor sectors follow this contract. Implementations
must preserve the meaning of states, source terms, gauge labels, and public
spectra defined here. A model may mark CMB output unavailable only when its
declaration explicitly has no linear perturbation sector. Unfamiliar but
complete mathematics is accepted by the same compiler and cannot be
relabelled as unsupported.

## Ordered batch contract

Callers that evaluate several cosmologies may use
`compute_cmb_spectrum_batch(contracts, ells, requested_spectra=...)`. Results
retain input order and carry the input index, either a declared spectrum or a
typed failure, a performance envelope, and cache provenance. A domain or
solver failure is isolated to its item and cannot replace a neighboring
result. The initial implementation is an exact scalar-to-batch adapter; it
therefore shares only identities that the declared cache already proves safe
and
does not approximate parameter-dependent background or transfer state.
Successful results retain requested multipole and spectrum order, solver
identity, and an optional raw-spectrum payload. The diagnostics parity audit
compares public arrays exactly and checks raw arrays and runtime metadata when
present; missing cache identities or required request metadata are failures.

The MCMC sampler accepts `cmb_batch_size` as an explicit setting. `0` is the
default and preserves the scalar reference path. A value greater than one
uses bounded ordered worker batches while retaining the scalar fallback for
serial execution and any unsupported batch capability.

The declared route uses conformal time `tau`, conformal distance
`chi = eta0 - eta`, and comoving wave number `k` in inverse Mpc. All
dimensionless perturbations are Fourier amplitudes in the same plane-wave
convention used by the declared graph compiler and the declared line-of-sight
integrator.

Kinetic phase-space expressions consume the resolved `param_map` and
`model_parameters` in background and hierarchy execution. If both declare
the same name, `param_map` has precedence. Scalar stages reuse the same
momentum-grid moments for the background and hierarchy only when their
parameters and physical inputs match exactly; otherwise each resolves its
own moments. Stage context caches retain at most 512 recent coordinates per
cache and recompute evicted values. A model may declare its transverse
distance separately through
the `transverse_geometry` model convention;
this distance is shared by the generated BAO and SNe geometry helpers.
With `geometry: cmb.background`, `sound_horizon_redshift` can declare a
parameter-dependent recombination-ruler endpoint. The generated helper
integrates the sound speed over the same declared expansion; the drag ruler
continues to use the independently resolved baryon-drag epoch.

## Fixed-Parameter Diagnostics

The `runtime/performance.py` timer charges each interval to its innermost
phase. Projection adds each mode's own quadrature interval, rather than
repeated prefixes of the complete projection span. Outer k refinement shares
the request clock and contributes its phase times and scoped work records.
Heartbeat `elapsed` is accumulated exclusive phase time; `scope_elapsed`
is wall time since that subtask began; `request_elapsed` includes the whole
request. `estimated_scope_remaining_wall_time` extrapolates only explicitly
weighted scheduled work. It does not predict unplanned adaptive rounds.
RK weights count the actual power-of-two substeps for every mode row;
projection weights count ell/eta cells. Scalar adaptive integration reports
RHS activity with unknown remaining work. Cache hits do not supply an
estimated compute rate, and counters cannot exceed or silently reset their
scope totals.
Each batched RK heartbeat also records the group's mode count and k range,
eta-grid bounds, and interval count. Groups of up to eight modes include the
exact k values, so a singleton heartbeat identifies its active mode and mesh.

The evolution owner plans its native history independently of projection.
Large batched RK trajectories use scoped temporary mappings; chunk sizing
bounds live RK working arrays rather than thinning saved states. Runtime
accounting separates resident ndarray cells, logical mapped history cells
and the operating system's file cache. Full requests can therefore require
substantial temporary disk space as well as time. Resource-aware full-history
batching and streaming of the graph's required products are planned; they are
not current production behavior. Full-window matched scientific acceptance
remains open.

Request-owned raw source retention in
`runtime/history_store.py` survives global LRU eviction through refinements.
Eligible oversized mapped RK histories with durable retention write a
temporary blocked companion as rows complete or checkpoints are restored.
The original mapping remains authoritative for interpolation and checkpoints.
The companion uses at most two million staging cells, plus a bounded
transpose of up to the same size; it requires additional temporary disk.
Runtime evidence records staging capacity and mapped companion cells, and
the companion is released after its mode group is consumed.
Diagnostic snapshots expose native state columns as views. Eligible singleton
mappings transfer ownership; other cases copy the row. Oversized bundles use
the durable history owner when available, or spill their input views directly
to digest-checked bundles. Two keys for the same complete mapped row share a
spill only after the archive and each typed array match through bounded tiles.
Independent hard links preserve key-specific removal; missing link support
uses a fresh spill. Each read checks the shared archive's digest, so corruption
invalidates either key. The request store records `shared_spills` and
`shared_spill_bytes` as cumulative avoided writes and logical archive bytes.
Spill files are released on success or failure. Physical parameters, equations,
source grids, phase-space laws and effective controls identify compatible
work. Planner labels and Fourier sampling counts do not identify a fixed mode.
The store carries no acceptance certificates. Repeated scope names archive
their previous attempts rather than silently resetting accounting.

`runtime/equation_kernel.py` batches equal validated arithmetic trees across
both equations and modes. It preserves the declared operands, expression
order, context rebinding and coordinate rates. Scalar evaluation remains the
comparison authority. Singleton mode groups with scalar-valued equation
contexts use that scalar program directly without rescanning every equation
operand at each RK stage; length-one vector contexts retain the generated row
executor and per-stage shape checks. Collision schedules measure the
spectral radius
of the absolute declared rate/coefficient operator; unlike a raw matrix row
norm, this scale is invariant under diagonal changes of state units. A
state-dependent operator uses adaptive continuous integration rather than an
invented fixed future split schedule.
A stiff block without a declared fast manifold uses component-scaled local
BDF integration of its full authoritative matrix and forcing. The interval
owner retains activation, conservation and boundary projection semantics.
Nonstiff split intervals retain RK phase control; failures stop at floating
point resolution rather than an arbitrary substep-count ceiling. Momentum
binding caches include only the actual law/temperature/mass dependencies;
an unrelated primordial amplitude does not invalidate kinetic quadrature.

Parameter-scoped resolution hints retain accepted starting controls for the
same physical/numerical intent and Fourier support. Observation sampling
labels do not identify that physical domain. Hints skip obsolete failed grid
searches but carry no acceptance certificate; current requests still check
all applicable axes. Result-cache clearing preserves these controls, while
parameter-cache clearing removes them. Grouped scalar arithmetic is checked
against the independent ungrouped CPU equation program, which remains the
reference in the scalar/batch regression.
One pending compatible physical mode retains the shared executor instead
of switching ODE methods when other rows came from cache. Singleton
independent-reference partitions retain that executor too. Independently
required transfer nodes also use bounded compatible batches. Their counts
are recorded separately from primary-mode work, and incompatible contracts
retain their scalar path. Kinetic single/pair and original ungrouped scalar
TT/TE/EE comparisons cover these execution choices under LRU pressure.
Joint-budget searches retain measured before/after axis contributions.
An unproductive source-grid trial yields to another material contributor;
a tiny remaining error cannot monopolize the search. The total budget,
including normalized cross errors, still decides acceptance. Stagnation
comparisons keep failure kinds and error measures consistent.
Source/projection promotion raises the measured LOS ladder minima without
changing the physical background seed. Native event searches use physical
background samples. Pilot/reference reuse identities include physical inputs,
compiled equations, momentum weights, integration controls and exact native
background/coordinate/rate arrays. Source-only sampling changes therefore
reuse raw states while freshly evaluating sources, constraints and comparison
errors. Changed integration controls require a new solve. The existing
request-owned spill store bounds retention and verifies loaded arrays;
no certificate is stored with the native histories. Primary state statistics
remain distinct from independent-reference diagnostics.
`background_minimum_nodes` resolves only the background's numerical seed.
Promotions use the accepted background refinement control, not the original
LOS seed; a separate regression requires a genuinely different actual
background mesh while preserving the LOS seed. The observable-budget failure
retains that accepted background control for the next planning decision.
`stage_background.py` evaluates the same physical interpolants and declared
background graph at every already scheduled RK coordinate in bounded vector
blocks. It introduces no surrogate mesh. Field-by-field comparisons against
the independent scalar owner cover both LCDM and the kinetic Planck graph.
Background-stage work has its own exclusive phase and weighted progress scope.
Constant momentum bindings and varying columns are classified once per batch,
preserving their original values while avoiding repeated metadata work.
The grouped equation program gathers interior state operands directly and
inserts only declared boundary or rebound values from the context. RHS
contexts bind the state dependencies actually consumed by that graph;
diagnostics, collisions and custom coordinates retain their full contexts.
Independent scalar comparisons cover mixed bindings and numeric promotion.
Background, native evolution and source sampling retain independent
controls and measured acceptance. Background sample count no longer seeds
unrelated native/source densities. Every native refinement applies its
phase and feature criteria, including promoted final-tier references.
Deterministic wave cohorts share native grids without letting unrelated
high-k modes impose their phase resolution on every low-k trajectory.
Compatible schedules preserve each mode's required subdivisions and limit
total and per-interval extra work. Cohort grids require independent native
acceptance; requests without that check retain their shared request mesh.
Accepted results retain the original request's
exact cache identity together with their effective numerical controls.
The historical ordinary LCDM and kinetic Planck measurements each pass cold,
exact-repeat, warm, changed-request, subset, changed-parameter and ordered
batch checks under the same final accuracy requirements. Their retained
source-bound reports include complete products, combined budgets, spill/reuse
work and machine costs. On the recorded Intel machine, cold costs are
617.956 and 3053.376 seconds. `PLAN.md` records the detailed measured scope;
this numerical evidence does not replace matched external angular parity or
demonstrate full-discovery performance. The later workflow exposed failures
and excessive all-mode projection retention; the slice is reopened.

All angular requests now consume and release one mode chunk of radial kernels
before preparing another, including adaptive requests below ell=500.
Independent evolution, source/geometry uncertainties and coarse projection
still run. Bessel recurrence columns are partitioned, with byte-bounded
input/value caches. Memory partitioning retains all physical nodes and
equations. `projection_peak_kernel_bytes`, `projection_peak_live_modes` and
`projection_peak_bessel_cells` report measured array work rather than a
constant advertised as a measured peak.

The dense graph physics case is retained in
`tests.project.lib.ccmbs_production_graph.ProductionGraphTestCase` for explicit
invocation with `python -m unittest -v` in the managed environment. Its
physical-shape, TE-wave, final-accuracy, exact-repeat and artifact assertions
are preserved. Ordinary discovery tests supplied wave rendering, corruption
rejection and fresh-process reload without another production calculation.
Alias-routing fixtures bind diagnostic sampling and role-based hierarchy
controls after preparation, preserving their original physical graph through
public replanning. They check finite, nonzero spectra and every requested
alias. Independent physics/refinement tests retain their original domains and
thresholds. A separate compiler check enters the expanded public graph and
compares all Jacobian probe columns with the scalar RHS before integration.
Phase-space law dependencies are checked before numerical planning, so an
undeclared thermal constant cannot fail only after expensive evolution.
For continuous stiff intervals, the compiler can prove affine dependence
from the actual equation/value/derivative/collision graph. Such systems
evaluate Jacobian coefficient probes together while keeping the original
scalar trajectory RHS, tolerances and interval projections. Collision matrix
products retain each scalar column's reduction order to preserve cancelling
conservation rows. Nonlinear dependence keeps the centered general Jacobian.
An actual vector graph compares every probe column with its scalar owner;
an independent stiff analytic solution retains its tiny 1e-20 forced state.
Projected local intervals use L-stable Radau collocation, avoiding repeated
BDF startup at every output boundary while preserving all projections and
error tolerances. Whole-history integration retains BDF. Independent analytic
stiff solutions compare both methods, including initially zero driven states;
the affine initial-scale probes share the same scalar-equivalent graph.
Continuous integration selects dense or sparse LU storage from the initial
Jacobian density and keeps that format throughout the solve. Sparse storage
retains every nonzero entry, including new entries at later times; it applies
no coefficient threshold or hierarchy truncation. This avoids dense LU work
for expanded hierarchies whose moments couple only to a few neighbors.
Independent exact stiff trajectories test both BDF and Radau with amplitudes
down to 1e-25 and a matrix that becomes dense after sparse startup.

Families declare their `physical_role`; a kinetic family additionally declares
its `phase_space` distribution or occupation/log-derivative expressions,
physical mass/multiplicity parameters and present temperature ratio.
Nonstandard populations declare either a present density parameter or a
`relativistic_density` expression, but not both. The expression gives the
dimensionless density today in the zero-mass limit; actual massive density
is that amplitude times the ratio of massive to massless q-energy moments.
`phase_space.py` measures support expansion and quadrature density using
positive relativistic/nonrelativistic moments. Names cannot assign an
undeclared thermal distribution. Bound distributions participate in runtime
and source-cache identities.

For ordinary final requests, actual independent background, hierarchy-depth
and momentum refinements evolve informative modes including both endpoints.
The background comparison must use a distinct accepted grid; a different seed
ending on the same adaptive grid is insufficient. Generated hierarchy/q
comparisons must materialize more states. Their actual compiled source
errors join independently measured evolution and source-sampling errors.
Theoretical free-streaming tail estimates initialize candidate depth; they
are not measured acceptance evidence. The ell-scaled candidate phase can
be smaller than the actual phase admitted by the independently chosen
Fourier support, so it cannot replace the native-source comparison.

`runtime/error_budget.py` propagates each per-source pointwise uncertainty
through absolute LOS operators, then bounds transfer products using the
absolute weights of the actual not-a-knot spline integral. The quadratic
error term includes every cross-axis transfer product, allocated equally to
its contributing axes. Final closure retains the larger measured axis bound
from the coarse and finer Fourier calculations. Background geometry/kernel
changes remain explicit. Axis bounds add without cancellation; normalized
cross spectra also include uncertain
auto-spectrum denominators. Geometry/operator changes multiply the entire
source uncertainty, including other axes. Zero or unscalable source histories
retain absolute error envelopes instead of multiplying a normalized error
by zero. Projection and nested Fourier differences join that combined
observable budget. The source envelopes use the maximum
normalized discrepancy measured on informative independently evolved modes;
this is an explicitly recorded sampled-domain assumption, not a universal
analytic error theorem. Failures promote the responsible engine axis with
unchanged final tolerances; measured stagnation fails explicitly.

Adaptive observation subsets can accept different meshes. Numerical
consistency compares both raw and public products on their common multipoles
against the sum of both propagated absolute uncertainties. A separate fixed
roundoff cutoff is inappropriate for different accepted discretizations.
Exact repeats retain their cached products exactly. The numerical workload
recorder's `--assess-only` mode preserves the original report and records a
fresh reader digest beside its input digest; it cannot relabel the producer
or accept measurements from a changed solver source.

Adaptive hierarchy evolution adds its mandatory early prefix to the requested
late-time sampling. Coarse and intermediate meshes remain separate from the
shared fine mesh. The planner measures opacity, expansion and visibility
interpolation on the actual background, retains rate-transition events, and
resolves the largest evolved Fourier phase. Selected native histories and
their compiled sources are compared before the rest of the modes run.
Resolved pilot arrays are production work and are reused; their convergence
certificates are not copied from a different trajectory. Automatic evolution
refinement preserves the accuracy thresholds, grows the unresolved control,
and reports measured stagnation rather than accepting it. An exact repeat
retains the original request's accepted result with its effective controls.

History-amplitude normalization applies independently to every state or
source. Its absolute allowance is also applied per state/sample, so a tiny
high moment cannot borrow another state's scale or cause a false rejection
by combining unrelated absolute and relative maxima. Local relative error,
the worst named history, and its physical eta remain available for diagnosis.
Source and final observable convergence checks remain separate obligations.
After tight coupling ends, split integration resolves the collision rate as
well as streaming and expansion. In the analytic forced-damping limit, exact
exponentials with a large optical step can be stable and still miss nearly
all of the driven equilibrium. The governed scalar and batch schedules now
resolve that optical phase without imposing it on an active fast manifold.
For a single unrelaxed mode with one state-independent affine exact block,
the inactive collision-dominated path may use a forced exponential midpoint
step on the same substeps. It includes the declared collision matrix, damping,
and the left-to-midpoint change in the operator. Active, unsupported and
underflowing steps retain the original split. The integration version is part
of source, native-history and checkpoint identities. Independent refinement
checks still determine numerical acceptance.

Source-grid states use a C1 shape-preserving cubic Hermite interpolant of
the native evolved states. Stable weighted harmonic slopes avoid reciprocal
overflow for tiny kinetic moments. Interleaved mapped histories are read in
bounded time windows with neighboring native nodes and full-history state
scales; the same spline and finite-value checks apply to every interval.
Metric source derivatives still belong to
the evolved histories; they are not replaced by an algebraic metric or a
reference engine. Smooth interpolation removes the artificial corners that
arise when a dense source grid differentiates a piecewise linear potential.
Independent evolution comparisons include the compiled source arrays.
Matching raw coarse/intermediate histories and their sources can be retained
within the request, while their comparison is evaluated afresh. Numerical
certificates are not stored in that raw-history owner.

Diagnostic source audits retain the same declared integration choice as
ordinary requests. Set the perturbation accuracy control
`continuous_collision_solver: true` to request coupled BDF collision
integration for supported declarations. The runtime envelope records the
resolved choice. BDF normalizes each state using its initial amplitude or
its initial drive over a local expansion/streaming time, and applies the
declared `ode_rtol` and `ode_atol` in those coordinates. This preserves tiny
regular shear and velocity seeds without a machine-specific absolute
tolerance. Initially zero states use their initial drive when available;
initially unseeded states inherit scales through their driving couplings.
Only states with no detected initial drive or coupling retain unit scale.
Centered Jacobian differences use normalized coordinates to resolve tiny
moments and constant states without vanishing raw-coordinate probes.
Small compatible batches retain their RK histories without an unconditional
scalar rerun.
An early-prefix regression compares refined RK and explicit BDF solutions
before paying for late evolution and projection.

The public CMB diagnostics helpers provide a sampler- and plot-independent
scientific evidence path. `discover_cmb_model_records()` enumerates every
`.yml` and `.yaml` declaration and retains a typed `ready`, `unavailable`,
`rejected`, or `engine_error` record. Unavailable is reserved for a theory
that explicitly declares no CMB output. Rejected means malformed or
incomplete mathematics. A valid declaration that the compiler or runtime
cannot execute is an implementation failure that blocks CCMBS closure;
unfamiliar physics is never itself a rejection.
`discover_cmb_plugins()` returns only
ready CMB plugins. `run_cmb_model_diagnostic`
then evaluates one model at its fixed initial-guess parameter vector and
returns the public TT, TE, and EE spectra together with the unscaled raw
spectra, raw transfer-component arrays, resolved runtime envelope, and source
history diagnostics. `run_bundled_cmb_diagnostics()` applies the same report
shape to the complete bundled corpus. LambdaCDM is an ordinary declaration
under these rules, and complete non-standard recombination equations are
compiled without importing LambdaCDM defaults.

The report optionally repeats the fixed request after doubling
`k_sample_count`. It records component-wise relative errors and tolerances;
non-convergence marks the report unsuccessful rather than being hidden.
This evidence is collected before plotting or likelihood construction and can
be serialized with `CMBModelDiagnostic.to_dict()`. The
`compare_cmb_spectra_to_reference()` helper applies explicit auto-spectrum
fractional and cross-spectrum RMS tolerances to an independent fixed-point
reference without importing that backend into production CCMBS. The
diagnostic harness does not turn a non-converged or reference-mismatched
spectrum into an accepted scientific result; CAMB parity and hierarchy
closure acceptance remain separate gates.

Full observable parity is provided by
`compare_full_cmb_observable_parity()` and `build_cmb_parity_report()`.
They accept direct, sector-nested, or structured fixture payloads and retain
one raw comparison row for every requested TT, TE, EE, BB, PP, TP, EP, and
lensed surface. Scalar, vector, tensor, and total sectors remain distinct.
The selected `C_ell` or `D_ell` representation is compared without
interpolation; when both are present, the declared conversion is checked
using `L/(2*pi)` for temperature/polarization power, `L**2/(2*pi)` for PP,
and `L**1.5/(2*pi)` for TP/EP. Reports also require finite physical power,
cross-spectrum sign agreement, independent base/refined evidence, fixture
digests, and optional fixed-parameter response points. A missing or
mismatched row is retained with typed issues and rejects the report.

The final certification surface is `build_cmb_certification_report()`. It
requires every requested public and raw spectrum, doubled-grid convergence,
finite physical-shape evidence, an independently recomputed source residual
audit, and (by default) a passing fixed-point reference comparison. Missing
evidence is recorded as a rejection, never as an unavailable-but-accepted
model. `write_cmb_certification_report()` preserves the full raw arrays in a
deterministic JSON record and adds a SHA-256 digest for provenance. The
test-owned CAMB fixture freezes the LCDM parameter point, multipole order,
unlensed scalar `D_ell` microkelvin-squared convention, tolerances, and
backend identity; production CCMBS never imports or falls back to it.

The final boundary is `build_final_cmb_certification_report()`. It adds
solver and dataset identities, independent fixture hashes, per-model raw
evidence digests, and explicit integrity decisions for fallback, surrogate,
timeout, alias, and declaration-bridge paths. It also requires a captured
BAO isolation record before reporting `certified`. The pure comparison helper
`assess_bao_cmb_isolation()` compares fixed-background values, covariance
metadata, and typed failures without importing or invoking a CMB solver.

The corpus baseline records pre-repair behavior before shared physics
changes. `CMB_CORPUS_BASELINE_REQUEST` freezes the initial-guess parameters,
ordered TT/TE/EE multipoles, k/eta node counts, source-anchor rule, and
doubled-k refinement. `run_bundled_cmb_corpus_baseline()` evaluates each
frozen `BUNDLED_CMB_MODEL_FILENAMES` row once, attaches contract and
source-graph audits, and preserves raw source histories, transfer components,
public and raw spectra, residual vectors, numerical metadata, cache
identities, and typed decisions before a plot is made.

USMF2 follows named finite node-count tiers rather than a wall-clock limit.
An incomplete progression is recorded as `unclassified` with its remaining
work and never relabelled `unavailable`. `build_cmb_corpus_baseline_report()`
and `write_cmb_corpus_baseline_report()` serialize the ten exact rows in a
canonical order with per-row and report SHA-256 digests. Rejected evidence is
therefore preserved as a scientific baseline rather than hidden as a pass.

The later strict bundled-model matrix uses `CMB_CERTIFICATION_TIER` for final
scientific acceptance. `run_bundled_cmb_matrix()` evaluates each filename
through CCMBS, while `build_bundled_cmb_matrix_report()` and
`write_bundled_cmb_matrix_report()` require explicit contract identity,
source residuals, doubled-grid evidence, and scalar/batch cache-isolation
evidence before counting a model as accepted. The exact ordered batch audit
is exposed by `assess_scalar_batch_cache_evidence()`; an unmeasured check
remains an explicit non-passing decision. A complete matrix exposes
`decision_complete: true` even when a model is explicitly rejected, while
`success` remains false until every row is scientifically accepted. The
opt-in matrix execution can also evaluate two bounded parameter points through
both public scalar and ordered batch paths, recording per-point equality and
cache identities; a model with no independently variable parameter remains
explicitly unavailable for that comparison.
The full-observable matrix enforces the universal declaration boundary.
`declared_cmb_spectrum_names()`
reads every angular-power observable from a compiled model, so a matrix
request cannot silently collapse to TT/TE/EE. `run_bundled_cmb_full_matrix()`
executes those per-model requests, including BB, PP, TP, EP, and any lensed
names a future contract declares. `build_bundled_cmb_full_matrix_report()`
requires an exact declared/requested match and records one classification per
model: accepted, rejected with typed evidence, or unavailable only when the
declaration explicitly disables CMB output. Raw spectra, transfer histories,
source residuals, doubled-grid evidence, scalar/batch comparisons, and cache
identities remain nested in each row; missing or unclassified models are never
promoted to a passing corpus result. `write_bundled_cmb_full_matrix_report()`
serializes the same hashable matrix without dropping any raw fields.
`CAMB_COMPARABLE_CMB_MODEL_FILENAMES` identifies the five bundled models with
a defensible CAMB counterpart. A reference-required row is rejected unless an
independent fixed-point comparison is present and converged; fixtures are
never manufactured or borrowed from another theory. Unknown reference rows
and dropped declared observables fail validation.
Tier-controlled parity uses the same declared numerical overrides and workload
for both paths. The cached scalar wrapper retains its typed result, raw
unscaled spectra, request metadata, solver identity, and phase provenance so
the audit compares solver products rather than plot output.
The production parity and graph boundary gives production consumers one
shared path: likelihood, diagnostic, and graph code share
`canonical_cmb_theory_spectra()`. It resolves aliases and array shapes once.
Independent CAMB fixtures retain complete raw `C_ell` and `D_ell` surfaces at
explicit fixed points, with physical-shape
metrics and deterministic artifact hashes. Cache evidence records cold, warm,
exact-repeat, cross-request, and spectrum-equality states. Graph artifacts
retain typed CMB execution and missing-surface failures instead of omitting a
failed theory.
The bounded external CAMB evidence boundary uses the
test-owned reference builder executes CAMB directly on one exact ell grid for
the five comparable bundled cosmologies and retains raw `C_ell`/`D_ell`
surfaces, contract and numerical-plan digests, and artifact hashes. The
fail-closed comparator rejects a changed raw surface. Canonical
CCMBS-versus-CAMB acceptance at the bounded scientific handoff remains
assigned to Slice Seven of the current `PLAN.md`; CAMB-only rows are never
reported as canonical parity.
The bounded parity tier uses the sparse ell grid `(2, 20, 100, 200, 500,
800, 1200, 1500, 2000, 2500)`. `build_cmb_parity_matrix_report()` retains
exact surface, fixture, tolerance, and refinement decisions and rejects
missing or extra rows instead of treating them as unavailable physics.
The explicit `run_cmb_parity_matrix()` command executes one ordinary public
CCMBS request per row, retains production convergence evidence, and records
typed execution failures. It is excluded from ordinary test discovery and
cannot report parity until the retained comparisons pass.
`write_cmb_parity_matrix_report()` persists the complete report, including raw
arrays and its integrity digest, for reload verification in another process.
Named fixed-point contracts and CAMB rows are supported for response points;
each point receives its own ordinary-route execution and parity decision.
`run_fixed_lcdm_cmb_parity()` is the historical sparse scientific handoff.
It defines fixed massless-neutrino LCDM TT/TE/EE on the canonical
sparse grid, rejects mismatched declared and resolved CAMB inputs, and
requires complete raw surfaces, source/evolution convergence, exact cache
identity, solver/backend provenance, and a quantitative decision. The
test-owned `build_fixed_lcdm_camb_parity_row()` supplies the independent CAMB
row. Run `python -m tests.project.lib.scientific_acceptance --output PATH` to
produce the durable report, then run the same module with `--verify PATH` in a
separate process. The verifier uses `read_cmb_parity_matrix_report()` and
neither command is part of ordinary test discovery.

The runtime keeps source-history caching separate from complete-spectrum
caching. A history is reusable only when its static contract, dynamic
parameters, CCMBS identity, source eta grid, and source-role set all match;
the runtime envelope records the hit and miss counts. Phase-aware k ladders
also retain their uncapped physical node requirement in `phase_grid_status`.
Background eta refinement likewise continues through a bounded measured
ladder when its first independent comparison remains unresolved. The accepted
finer solution becomes the production background. Every attempt measures the
physical endpoints, opacity and visibility features, ionization and sound
speed, drag quantities, and active massive-neutrino histories; a theoretical
node count alone is never reported as convergence.
Contracts that set `require_phase_resolution` reject a capped ladder before
evolution, while bounded diagnostic fixtures may retain the explicit
under-resolved status for evidence.

The fixed Planck-reference declaration maps its 0.06 eV neutrino mass to
`omnuh2` and subtracts that contribution from `omch2`. The generated mixed
hierarchy uses the residual massless-neutrino density for its massless source
terms, while pure-massless LCDM contracts retain the full `Omega_nu0` weight.
This bookkeeping prevents a massive species from being counted in both the
massless and massive perturbation sources.
The wCDM and w0waCDM declarations apply the same component accounting while
retaining their distinct dark-energy laws: constant `w0` for wCDM and the
CPL factor `a**(-3*(1+w0+wa))*exp(-3*wa*(1-a))` for w0waCDM. Their CMB
backgrounds normalize the dark-energy density at `a=1`, evolve the massive
neutrino transition explicitly, and preserve a continuous `w=-1` and
`wa=0` limit.
The declarations select a zero-shear PPF scalar closure and explicitly give
its component density, other-component enthalpy, transition and initial
Gamma. The generated graph includes Gamma and its density and momentum in
the Einstein system. Compatible batches integrate its linear relaxation with
exponential Runge-Kutta stages; the scalar fallback uses an implicit coupled
solve. No small-scale cutoff suppresses the PPF contribution.
The runtime checks the declared background density and pressure against the
analytic equation of state. PPF is an approximation, and the generated
closure uses the large-scale relative-momentum function f_zeta = 0 described
by Fang, Hu and Lewis, https://arxiv.org/abs/0808.3125. Other theories do not
acquire the closure unless they explicitly declare it.
`tests/project/fixtures/ccmbs_ppf_camb.json` retains stock-CAMB Newtonian
history samples for the PPF relations, including a phantom-divide crossing.
The focused graph test uses those frozen samples without a compiler; their
explicit generator is `python -m tests.project.lib.ppf_reference` and needs
a Fortran compiler. Component agreement is not full CCMBS spectral parity.
QAUC and QRSF expose their modified backgrounds through the same explicit
route: QAUC normalizes its oscillatory attractor envelope at `a=1`, while
QRSF normalizes baryon locking and relational release together. QRSF's
matter-density, matter-momentum, and baryon-Euler source closures remain
theory-specific, with no generic LCDM substitution.
TOG exposes a present-normalized volume-activation factor and the same
q-resolved neutrino split used by the declared hierarchy. TORG exposes its
present-normalized baryon-locked matter and temporal-response factors, keeps
residual radiation separate from massless and massive neutrinos, and retains
its explicit baryon density, momentum, and Euler source closures.
Pipeline summaries retain typed CMB failures, and CMB plot infoboxes expose
the failure category and message instead of silently rendering a data-only
theory panel.

Phase-aware k ladders use generalized Simpson integration on their actual
log-k coordinates, retaining physical anchors while removing the first-order
bias of a trapezoid rule. Material negative auto-spectrum lobes still fall
back to the positive trapezoid rule. Fixed-point reports
also include acoustic evidence: ordered TT peaks and troughs, the damping
tail, TE sign changes, and EE peak locations. These metrics are computed from
raw public arrays before plotting, and an incomplete or unresolved feature is
recorded as a scientific failure rather than being smoothed away.
Phase status records both the uncapped physical node requirement and the
largest radial and acoustic phase gaps. A grid is resolved only when its node
count and every phase gap satisfy the declared bound; a dense count with one
large gap is therefore still rejected.

Adaptive transfer refinement keeps this phase work separate from eta
quadrature. The base k modes are evolved once, and a nested projection ladder
preserves those modes while adding new phase nodes. Strict production
refinement evolves the declared hierarchy at every new node. Matching cached
source histories and background products remain reusable. Runtime envelopes
retain base/refined node counts, phase status, cold and warm mode counts,
refinement timing, measured work, and reuse flags.

Each fixed-point runtime envelope also stores compact raw source-history
samples at deterministic eta anchors. `audit_source_history_residuals()`
recomputes the metric Einstein, visibility, polarization, and ISW closures
from those terms rather than reading solver-owned aggregate diagnostics. A
model whose declaration does not expose the generated scalar source basis
reports an unavailable audit; that state is preserved and is never promoted
to scientific parity evidence. The runtime report records failed residuals
without blocking the raw projection slice; generated-hierarchy acceptance and
final certification still require those residuals to pass. Every audit records
both normalized and absolute tolerances. The normalized criterion is useful
when the source terms have a meaningful scale, while the explicit absolute
criterion prevents a near-zero sum of terms from turning a finite-difference
round-off floor into a false failure. Contracts may override the declared
defaults under `accuracy_controls.source_residual_audit`; the runtime records
the control provenance and which criterion accepted each residual. Initial
Einstein constraints are audited separately from evolved hierarchy equations,
so a finite initial state cannot mask a later source-history failure.

Generated histories also retain the fine and coarse eta arrays in
`source_history_refinement`. The `source_history_bundle_digest` binds those
arrays, raw source terms, hierarchy and initial-state residuals, derivative
provenance, audit controls, and the independent closure decision to one
deterministic SHA-256 value. Explicit model graphs report a typed
`not_applicable` digest instead of fabricating generated-history evidence.

For scientific debugging, an internal `_stage_diagnostic` request may select
specific wave numbers and named state/source fields. The runtime then retains
the native evolution and source eta grids together with the selected raw
histories and raw transfer components, and bypasses spectrum, transfer,
source-history, and initial-state result caches for that request. Test-owned
wave metrics compare the bounded histories with an independent CAMB
time-evolution reference on the same eta and k domains. This record is
intended for first-divergence comparisons; it is not production parity
evidence and does not alter numerical acceptance.

Generated scalar contracts are validated at compilation. CCMBS requires
explicit `Phi_tau`, `Psi_tau`, and evolved-history `Phi_history_tau` metadata,
compiler-backed source and closure expressions, and the declared monopole,
Doppler, ISW, polarization, and potential roles. `Psi_tau` and
`Phi_history_tau` are typed runtime history-gradient bindings; they cannot
fall back to a zero expression. The compiler permits the binding to refer to
the first derivative of an evolved state only when that binding is explicit.
The bundled inventory adds the generated initial-condition and
visibility-closure checks. Missing source derivatives therefore fail at the
contract boundary instead of becoming implicit zero histories.

Generated scalar manifests publish a source-closure summary with derivative
kind, conformal-time coordinate, binding, dependencies, source-role ownership,
closure names, and Einstein residual names. Runtime envelopes repeat that
provenance and require finite, eta-aligned raw source-history fields before
independent residual recomputation. Generated constraints use strict term
lookup, so an omitted term raises a typed failure instead of being normalized
against its own residual. Explicit model graphs are recorded as
`not_applicable` for this generated summary and are never silently rewritten.

Production contracts can declare `production_scalar_convergence`. CCMBS then
evaluates the required scalar spectra on the declared wave-number grid and on
a grid multiplied by `k_refinement_factor` (normally two). Per-spectrum
relative errors and the pass/fail decision are stored under
`production_scalar_k_convergence` in the raw runtime envelope. With
`fail_on_nonconvergence: true`, an unresolved doubled-grid comparison raises
the typed `ConvergenceError` before likelihood output is accepted. The
`audit_bundled_cmb_contracts()` helper performs a separate declaration-level
inventory across all bundled models; it checks structural consistency only,
not hierarchy physics or CAMB parity.
`audit_bundled_cmb_declarations()` then classifies the model-owned route. A
`ready` row has a complete enabled contract and source graph, `rejected` marks
an enabled declaration that is structurally incomplete, and `unavailable` is
reserved for a contract that explicitly disables CMB output. The row records
the shared generated-scalar versus explicit model-authored route, species,
source roles, theory-specific source equations, and validity notes. QRSF and
TORG therefore retain their baryon-locked density, momentum, and Euler source
closures, while USMF2 is explicitly classified as its own scalar graph with
no generated-hierarchy or LCDM fallback.

BAO evaluation remains independent of this path. Its fixed-background
regression exercises the BAO likelihood while the CCMBS entrypoint is made to
fail, proving that BAO distances and sound-horizon handling do not require a
CMB solver call. The generated model adapter keeps the CMB recombination
sound horizon (`get_sound_horizon_rs_rec_Mpc`) distinct from the BAO drag
sound horizon (`get_sound_horizon_rs_drag_Mpc`). BAO selects the drag helper,
records the fitted `z_drag` and source in likelihood metadata, and uses the
legacy `get_sound_horizon_rs_Mpc` only for external plugins that do not expose
the drag contract. Once a drag helper is present, BAO never evaluates the
recombination helper first; an invalid drag value is a typed BAO failure and
cannot be replaced by a recombination ruler.
Epoch diagnostics preserve the failed endpoint and typed integral category
for reproducible evidence. A model may declare
`bao_drag_redshift_expression` when its drag transition differs from the
standard Eisenstein--Hu fit. The compiler validates that expression against
the model parameters, replaces only the outer sound-horizon endpoint, and
keeps the declared recombination endpoint separate.
BAO also preserves typed metadata for missing helpers, invalid background
shapes or values, non-finite predictions, invalid drag endpoints, and invalid
datasets; those failures cannot masquerade as a finite likelihood.

## Declared Model Declarations
`copernican/models/model_lcdm.yml` is the canonical declared LambdaCDM
declaration. It defines the background and recombination inputs, scalar
species and hierarchy families, Thomson coupling, adiabatic initial data,
projection typing, and a bounded numerical envelope. The model compiles its
generated scalar hierarchy through the same declared runtime described below.

Its perturbation contract contains physical declarations only. Keys such as
`backend`, `standard`, and `backend_mapping` are rejected rather than used to
select another solver. Production output comes from the declared graph
and does not call CAMB or CLASS.

Available bundled CMB models use the same contract shape. Their model files
preserve theory-specific parameters, priors, distance equations, sound-
horizon expressions, and declared background functions. Each file declares a
scalar sector, its physical species, hierarchy families, Thomson coupling,
conservation rule, regular adiabatic initial family, projection typing, and
numerical controls. The compiler materializes the common scalar hierarchy
from this metadata, so model-specific background expressions feed one solver
without a backend branch. USMF declares its physical species and
declared contract and now carries a complete theory-facing shrinking-matter
closure specification. Its CMB output is enabled only through the declared
declared graph after the equations, limits, and runtime controls pass the
universal declaration acceptance tests.

The bundled ontology is explicit at the model boundary:

* LambdaCDM declares photons, baryons, cold dark matter, and massless
  neutrinos.
* LambdaCDM+Mnu and the Planck reference add a q-resolved massive-neutrino
  family.
* wCDM, w0waCDM, QAUC, and TOG retain their declared cold-matter and neutrino
  species while replacing only their theory-specific background expansion;
  QAUC also declares its smooth attractor dark-energy component.
* QRSF and TORG declare photons, baryons, and neutrinos without a CDM species.
  QRSF declares its smooth relational-release component, while the named
  matter-density, matter-momentum, and baryon-Euler closures provide its
  baryon-locked relational sources.
* USMF2 declares photons, baryons, and massless neutrinos plus one explicit
  shrink-field scalar degree of freedom. Its sourced equations, constraints,
  initial family, projections, and observables execute through the declared
  declared graph without importing LCDM matter or a reference backend.

The compiler materializes equations, common line-of-sight sources,
observables, and regular initial data only for those declared species and
hierarchy families. It does not create `omch2`, `Omega_c0`, `delta_c`, or
`theta_c` for a contract without CDM, and it does not create q-resolved
massive-neutrino states for a contract without that family.

## USMF2 Production Closure

`model_usmf2.yml` is the production closure record for the Unified Shrinking
Matter Framework version 2. It sets `valid_for_cmb: true` only because the
proposed equations are independently implemented and tested through the
declared graph. The contract does not invent missing physics or route
to a reference backend.

The graph declares one dimensionless `shrink_field` and its conformal-time
rate, baryon density and velocity, photon temperature moments, massless
neutrino moments, and the two conformal-Newtonian metric potentials. Its
`shrink_metric_constraint` is the only metric constraint target, while the
`zero_scalar_shear` closure supplies the lapse potential. Photon and neutrino
hierarchy tails are explicit closure nodes rather than implicit zeros.

Every USMF2 equation, constraint, closure, source, and initial condition has
a provenance note. Ma and Bertschinger (1995) is cited for the shared gauge,
fluid, collisionless hierarchy, and line-of-sight conventions; the
shrink-field response, metric normalization, and finite tails are marked as
USMF2 closure choices. The `accuracy_controls.analytic_limits` entries name
the homogeneous, no-shrink, and zero-shear limits covered by the production
contract tests. The declared runtime also checks finite source histories,
parameter response, declared conservation balance, and coarse-to-reference
history agreement. The USMF2 contract additionally enforces a doubled-k
production comparison for TT, TE, EE, and PP, and records its declared
shrinking-background normalization and radiation/matter closure in the raw
runtime envelope. Its scalar-only scope is explicit: vector, tensor, and
lensed requests are typed non-applicable rather than filled with another
model's values.

## Capability Audit
`copernican.lib.cmb_contract.audit_cmb_capabilities` is the authoritative
machine-readable audit for a compiled perturbation contract. It reports the
declared gauge, sectors, species, hierarchy families, collision operators,
interactions, closures, initial-condition families, projection typing, and
observable names. `build_cmb_capability_matrix` applies the same audit to the
bundled model corpus, keyed by the declared model name. Neither function uses
a theory name, model filename, model family, or assumed species to select a
route; the execution route is the universal declared graph recorded in
the compiled manifest. The audit also records background references, numerical
controls, and which standard hierarchies were legitimately materialized from
the declaration.

The public capability matrix has one row for each requested spectrum. The
minimum transfer roles are:

* `TT`: temperature with temperature.
* `TE`: temperature with even polarization.
* `EE`: even polarization with even polarization.
* `BB`: odd polarization with odd polarization.
* `PP`: scalar lensing potential with scalar lensing potential.
* `TP`: temperature with scalar lensing potential.
* `EP`: even polarization with scalar lensing potential.

The compiled angular-spectrum observable must bind those transfer roles, and
`PP`, `TP`, and `EP` must remain scalar-sector combinations. A missing
observable, transfer component, role, or compatible sector produces an
unavailable matrix row. `require_cmb_capability` rejects that row before
execution with the model name and the concrete missing declaration; unknown
public names receive the supported-spectrum list. These diagnostics define
the unsupported-combination boundary without substituting a standard model.
The solver invokes this audit before constructing the declared background, so
an unsupported request cannot spend work on background tables or mode
evolution before failing.

For a non-radiation-dominated early background, the generated regular scalar
series scales its leading time powers with the local conformal-Hubble time.
This keeps the declared Einstein constraints valid for theory-specific
expansion laws while retaining the same adiabatic mode contract.

## Scalar Runtime Authority
The production scalar runtime has one execution authority: the compiled
declared equation graph. Compilation materializes state slots from declared
equations, resolves derived values, constraints, closures, interactions, and
collision metadata in dependency order, and builds the validated equation
program used at every Runge-Kutta stage. The same program supplies scalar
state histories, declared source histories, transfer components, and spectra.

No scalar mode uses a second hand-written hierarchy, alternate scalar batch
equations, empirical output scale, injected reference spectrum, or hidden
damping term. Projection batching applies only to radial kernels and does not
alter scalar state evolution. Cache entries store compiled graph structure and
reusable numerical data; they never store or substitute observable results.

The runtime envelope accounts for requested state, grid, hierarchy, source,
and projection work before evolution begins. The `bounded` preset records
that accounting and enables deterministic chunking; it does not impose a
machine-local work or wall-clock ceiling. Explicit `maximum_*_work_units`
entries are retained as operator metadata and validated for shape and
positivity, but they do not reject a valid physical request. Scalar execution
remains declared and does not import or call CAMB or CLASS; those packages
appear only in independent scientific reference tests.

## Scalar Metric Convention
The canonical scalar convention is the conformal-Newtonian convention
used by Ma and Bertschinger for the physical meaning of the two scalar
metric potentials:

```text
ds^2 = a(tau)^2 [
  -(1 + 2 Psi) d tau^2
  + (1 - 2 Phi) delta_ij d x^i d x^j
]
```

`Psi` is the lapse or Newtonian potential.
`Phi` is the spatial-curvature potential.
Both are dimensionless.

The declared contract names and units are:

- `Phi`, `phi_aux`, `metric_potential_phi`
  Curvature potential `Phi`. Units: dimensionless.
- `Psi`, `psi_aux`, `metric_potential_psi`
  Newtonian potential `Psi`. Units: dimensionless.
- `Phi_gi`
  Gauge-invariant curvature potential used by the synchronous route as its
  stable physical metric state. Units: dimensionless.
- `Phi_tau`, `Psi_tau`
  Conformal-time derivatives of the corresponding potentials.
  Units: `1/Mpc`.
- `theta_s`
  Velocity divergence `theta_s = i k_j v_s^j`. Units: `1/Mpc`.
- `sigma_s`
  Scalar anisotropic stress or quadrupole shear variable. Units:
  dimensionless.

The synchronous convention used for internal history checks is the
Ma-Bertschinger synchronous form with `h` and `eta`:

```text
ds^2 = a(tau)^2 [
  -d tau^2
  + ((1 + h/3) delta_ij + D_ij eta) d x^i d x^j
]
```

The declared placeholder names are:

- `h_sync_metric`
  Synchronous trace perturbation `h`. Units: dimensionless.
- `eta_sync_metric`
  Synchronous shear perturbation `eta`. Units: dimensionless.

## Declared State Convention
The declared state meanings are fixed as follows.

### Photon Temperature
`theta_gamma0`, `theta_gamma1`, `theta_gamma2`, ... are the photon
temperature multipoles `Theta_gamma,l` from

```text
Theta_gamma(mu) = Sum_l (-i)^l (2l + 1) Theta_gamma,l P_l(mu)
```

All photon temperature multipoles are dimensionless.

### Photon Polarization
`e_gamma0`, `e_gamma1`, `e_gamma2`, ... are the even-parity polarization
multipoles `E_gamma,l`.
Vector and tensor sectors use the same dimensionless spin-2 polarization
convention and may carry odd-parity multipoles.

For the generated scalar hierarchy, `polarization_moment` means

```text
polarization_moment = Theta_gamma,2 + 6 E_gamma,2
```

CAMB's native `pi_photon` and `E_2` histories equal four times these
temperature multipoles. Consequently its scalar source moment is
`polter = 0.4 * polarization_moment`. Vector and tensor contracts may declare
their own sector-specific moment normalization.

`polarization_b_mode_seed` is the declared odd-parity transfer seed carried
through exact lensing when a model declares primordial or sourced `B`.
Units: dimensionless.

### Declared Matter Species
- `delta_b`, `theta_b`
  Baryon density contrast and velocity divergence. Units: dimensionless and
  `1/Mpc`.
- `delta_c`, `theta_c`
  CDM density contrast and velocity divergence. These states exist only when
  the model declares a `cdm` species; the compiler never adds them to satisfy
  a hierarchy requirement.

The scalar Einstein sources assemble only the declared matter terms. Models
without CDM must provide a theory-specific matter source closure when their
background adds relational or effective inertia. QRSF and TORG declare
baryon-locked density and momentum sources and baryon Euler closures. Their
source expressions use the model background factors rather than relabeling
those effects as CDM.

### Massless Neutrinos
- `delta_nu`
  Density contrast. Units: dimensionless.
- `theta_nu`
  Velocity divergence. Units: `1/Mpc`.
- `sigma_nu`
  Anisotropic stress. Units: dimensionless.
- `nu_l3`, `nu_l4`, ...
  Higher multipoles `F_nu,l`. Units: dimensionless.

The scalar anisotropic-stress state is `sigma_nu = F_nu,2 / 2`. Its hierarchy
therefore starts with
`sigma_nu' = 4 theta_nu / 15 - 3 k nu_l3 / 10` and
`nu_l3' = 6 k sigma_nu / 7 - 4 k nu_l4 / 7`. The same normalization is used
by the metric shear source and the generated initial series.

### Massive Neutrinos
The canonical massive-neutrino momentum variable is the dimensionless
comoving momentum label `q = p / T_nu0`, treated as one resolved
momentum-grid coordinate. For a photon temperature `Tcmb_K`, the present
neutrino temperature is `T_nu0 = (4/11)^(1/3) Tcmb_K` by default,
expressed in eV for the runtime mass conversion. An explicitly declared
`standard_neutrino_neff` multiplies that temperature by
`(standard_neutrino_neff/3)^(1/4)` and the available effective count by
`standard_neutrino_neff/3`. The Planck reference declares 3.044. The canonical
energy in the grid convention is

```text
epsilon(q, a) = sqrt(q^2 + (a m_nu / T_nu0)^2)
```

and the canonical background distribution is the thermal Fermi-Dirac shape.
When `sum_mnu` or `mnu` is declared, the q family uses the per-species mass
`sum_mnu / num_massive_neutrinos`. Its declared normalization determines the
total present density.

The declared background splits the neutrino density into the residual
massless fraction and the q-resolved massive fraction. A smooth transition
expression provides the model's algebraic baseline, then the background
runtime replaces that term with the same q-resolved Fermi-Dirac density
moment used by the hierarchy. An explicit `relativistic_density` normalizes
the q moments at all masses, including zero. Alternatively a declared
`density_parameter` specifies present total energy directly. For a massive
neutrino family without either option, the rest-mass normalization uses an
explicit `omnuh2` when provided, otherwise the mass-sum density convention;
an exactly massless family uses its radiation density. The Planck reference
declares
`omnuh2 = sum_mnu/94.06410581217612*(3.044/3)**0.75*(Tcmb_K/2.7255)**3`,
the Fermi-Dirac number-density integral with its explicit heating convention.
The available massive effective count includes that heating, and only its
nonnegative remainder contributes massless gravity. The total energy retains
its kinetic contribution: the present full energy moment is divided by
`(m/T_nu0)*integral(q**2*f(q), dq)` when converting rest-mass density.
Normalizing it to the full energy integral instead wrongly suppresses the
early radiation density. `Omega_c0` subtracts rest-mass density once. The q
owner retains its actual present normalization,
so scalar, permuted and subset epoch requests cannot redefine today's density.

Automatically supplied grid names resolve before scalar graph generation.
The evolved bin states are `Psi_0`, `v*Psi_1`, `Psi_2` and higher multipoles.
Their integrals obey `(rho+P)*theta = k*I_1` and
`(rho+P)*sigma = 2*I_2/3` (Ma and Bertschinger, 1995, equation 55).
In the relativistic limit they reduce to the massless velocity and shear.
The regular dipole and quadrupole seeds use coefficients 1/6 and 1/30
multiplying the logarithmic distribution derivative. Generated partial sums
respect the expression parser's size and depth limits without relaxing them.


The engine owns the background grid. It partitions one physical scale-factor
budget across the early radiation scaffold, the recombination visibility
feature, and the late reionization interval, then rebuilds the complete
history on a doubled budget. The accepted finer background retains relative
errors for its endpoints, conformal age, both sound horizons, opacity,
visibility, ionization, and sound speed. `runtime/background.py` finds the
BAO drag transition where the remaining integral of opacity divided by
`R = 3 rho_b/(4 rho_gamma)` reaches unity. It integrates backwards from
today, retaining the post-visibility recombination tail and avoiding
subtraction of large early optical depths. Separately evolved reionization
electrons are excluded from this recombination ruler. See
[Planck 2013 XVI, section 2.2](https://doi.org/10.1051/0004-6361/201321591).
Analytic constant-rate/loading tests distinguish the reciprocal-rate error
and a truncated tail; both bundled LCDM/Planck drag rulers are compared with
independent CAMB thermal backgrounds. Drag evidence retains the measured
remaining depth at the visibility peak and interpolated drag transition.
For massive neutrinos, the comparison and
background payload retain density and pressure histories from the same q
quadrature that supplies the perturbation weights.

The authoritative evolved states are the q-resolved hierarchy members:

- `delta_nu_massive_q<i>`
- `theta_nu_massive_q<i>`
- `sigma_nu_massive_q<i>`
- `nu_massive_q<i>_l<j>`

All q-resolved hierarchy amplitudes are dimensionless. The q-resolved
`theta_nu_massive_q<i>` members store the regularized physical dipoles
`v(q,a) Psi_1`. The physical velocity-divergence source appears after the
matching q-integrated momentum weight multiplies them by `k`; this keeps the
nonrelativistic limit finite instead of evolving a singular `1 / v` source
term.

The aggregate names
`delta_nu_massive`, `theta_nu_massive`, `sigma_nu_massive`,
and `nu_massive_l<j>` are reserved for strict q-integrated aliases built
from the same resolved hierarchy. They must not become an independently
drifting evolution path.

The runtime also exports physical density, pressure, momentum, and shear
fractions for each q family. These fractions follow the background
`Omega_nu(a)` scaling and feed the Einstein source with the required `a^2`
factor. Because the stored dipole includes `v(q,a)`, the momentum fraction
uses `q^4 f_0 / v(q,a)`; the momentum source still carries the relativistic
`4/3` inertial factor.
The declared q surface uses a second-order composite trapezoid rule in
`log(q)`. The runtime rejects non-finite or non-monotonic nodes, non-positive
weights, invalid bounds, and unsupported quadrature orders before caching the
grid. A momentum-grid declaration remains inert unless the contract declares
the massive-neutrino species and hierarchy family.

### Vector States
The canonical vector metric amplitude is `sigma_vector`, the transverse shear
variable propagated by the vector Einstein system. It is dimensionless.

The declared matter and radiation vector states are:

- `v_b_vector`, `v_c_vector`
  Baryon and optional CDM vorticity amplitudes. `v_c_vector` is present only
  when the model declares CDM. Units: dimensionless.
- `q_gamma_vector`, `q_nu_vector`
  Photon and massless-neutrino vector heat fluxes. Units: dimensionless.
- `pi_gamma_vector`, `pi_nu_vector`
  Photon and massless-neutrino vector anisotropic stress. Units:
  dimensionless.
- `theta_gamma_v3`, `theta_gamma_v4`, ...
  Higher photon vector temperature multipoles. Units: dimensionless.
- `e_gamma_v2`, `e_gamma_v3`, ...
  Vector even-parity polarization multipoles. Units: dimensionless.
- `b_gamma_v2`, `b_gamma_v3`, ...
  Vector odd-parity polarization multipoles. Units: dimensionless.
- `nu_v3`, `nu_v4`, ...
  Higher massless-neutrino vector multipoles. Units: dimensionless.

The generated vector route also carries the algebraic source moments
`vector_polarization_moment = pi_gamma_vector / 10 + 3 E_gamma,2 / 5`
and `vector_visibility_polarization_moment = g * vector_polarization_moment`.
Vector temperature uses the two flat-space radial families
`sqrt(l(l+1)/2) j_l(x)/x` and
`sqrt(3l(l+1)/2) (j_l'(x)/x - j_l(x)/x^2)`; vector E and B use
the corresponding spin-1 radial limits.
The generated scalar E-mode line-of-sight source is
`3/4 * visibility * polarization_moment` before the declared spin-2
projection. The scalar radial window carries the standard spin-2 factorial
prefactor and `j_l / x^2`.

### Vector Hierarchy Acceptance

The vector graph is a physical transverse Einstein-Boltzmann sector, not a
generic variable family. `sigma_vector` supplies the metric shear, while
matter vorticity, photon heat flux and anisotropic stress, massless-neutrino
moments, and photon E/B multipoles provide the declared state roles. Thomson
vector drag carries the momentum exchange between photons and baryons, and
each vector hierarchy uses its declared free-streaming terminal closure.

The generated graph applies vector Thomson drag as an exact, always-active
collision block. A second exact block couples `pi_gamma_vector` and
`e_gamma_v2` with matrix `[[-0.9, 0.6], [0.1, -0.4]]` times the collision
rate. The same block damps higher photon temperature and E/B moments, including
`b_gamma_v2`, exponentially. Those damping terms are omitted from explicit
streaming equations so they act once. Collision eigenmode and conserved
momentum tests check these blocks against analytic solutions at large optical
depth; a halved streaming phase must keep vector TT/EE/BB within 0.5 percent.

The compiled manifest identifies these roles through `vector_hierarchy`. It
records the metric state, vector hierarchy state groups, even/odd parity, the
free-streaming closure, and the four radial kernels
`vector_temperature_1`, `vector_temperature_2`, `vector_e`, and `vector_b`.
The vector transfer payload exposes temperature, E, and B components, and
the public vector `TT`, `TE`, `EE`, and `BB` surfaces are formed from those
components without scalar source substitution.

Vector acceptance uses independent flat-space radial-kernel limits, finite
transfer and spectrum checks, and exact-remapper checks for primordial
odd-parity `BB`. The manifest test also compiles a scalar-only contract and
requires its vector role summary, state names, source names, and radial
kernels to remain empty.

### Tensor States
The canonical tensor metric amplitude is `h_tensor`, with the explicit
conformal-time derivative `h_tensor_tau = d h_tensor / d eta`.
`h_tensor` is dimensionless and `h_tensor_tau` has units `1/Mpc`.

The declared tensor radiation states are:

- `pi_gamma_tensor`, `pi_nu_tensor`
  Photon and massless-neutrino tensor temperature quadrupoles. Units:
  dimensionless.
- `theta_gamma_t3`, `theta_gamma_t4`, ...
  Higher photon tensor temperature multipoles. Units: dimensionless.
- `e_gamma_t2`, `e_gamma_t3`, ...
  Tensor even-parity polarization multipoles. Units: dimensionless.
- `b_gamma_t2`, `b_gamma_t3`, ...
  Tensor odd-parity polarization multipoles. Units: dimensionless.
- `nu_t3`, `nu_t4`, ...
  Higher massless-neutrino tensor multipoles. Units: dimensionless.

Tensor intensity and polarization are spin-2 hierarchies, so no tensor
temperature monopole or dipole and no tensor E-polarization `l = 0` or
`l = 1` state exists. The metric wave obeys

```text
h_tensor' = h_tensor_tau
h_tensor_tau' = -2 Hconf h_tensor_tau - k^2 h_tensor
                + 3 (H0/c)^2 tensor_total_shear_source / a^2
```

Photon and massless-neutrino temperature moments use the spin-2 free-streaming
recurrence. Photon E/B moments use the coupled spin-2 polarization recurrence,
with Thomson scattering supplied by the declared exact collision operator.
The final temperature and neutrino moments use the flat-space outgoing-wave
closure. The final E/B moments set the unavailable `l + 1` moment to zero
while retaining their parity coupling.

The regular superhorizon series uses

```text
R_nu = Omega_nu0 / (Omega_gamma0 + Omega_nu0)
D_tensor = 15 + 4 R_nu
h_tensor_tau = -5 k^2 eta h_tensor / D_tensor
pi_nu_tensor = 4 k^2 eta^2 h_tensor / (3 D_tensor)
collision_rate pi_gamma_tensor = -(32/45) h_tensor_tau
```

These three relations are declared as named initial constraints and are
evaluated before each generated tensor mode enters the integrator. The tensor
Thomson source moment is
`tensor_polarization_moment = 0.1 pi_gamma_tensor + 0.6 e_gamma_t2`.
The line-of-sight sources are

```text
S_T = -exp(-tau) h_tensor_tau
      + (15/8) visibility tensor_polarization_moment
S_E = (15/2) sqrt(3/8) visibility tensor_polarization_moment
S_B = (15/2) sqrt(3/8) visibility tensor_polarization_moment
```

Temperature, E, and B sources use their tensor radial kernels rather than
scalar or vector windows. Signed-kernel parity and zero-argument limits are
finite and independently tested. Increasing the generated photon,
polarization, and neutrino hierarchy depths from the working depth changes
accepted tensor source histories by less than one percent.

## Optical Depth And Visibility
The declared optical-depth convention is:

```text
tau(tau_obs) = integral from tau_obs to eta0 of a n_e sigma_T d tau
tau_dot = d tau / d eta = -a n_e sigma_T
g = visibility = -tau_dot exp(-tau)
```

`tau` is dimensionless.
`tau_dot` has units `1/Mpc`.
`visibility` has units `1/Mpc` and must stay non-negative for physical
histories.

## Gauge Transformations
The canonical scalar gauge bridge between synchronous variables and the
observable Newtonian basis is the standard first-order scalar transformation
with shift generator `alpha`:

```text
alpha = (h' + 6 eta') / (2 k^2)
Phi = eta - Hconf alpha
Psi = alpha' + Hconf alpha
delta_N = delta_S + 3 (1 + w) Hconf alpha
theta_N = theta_S + k^2 alpha
```

Gauge-invariant observable construction uses the Newtonian-basis `Phi`,
`Psi`, and their matching matter and radiation combinations after those
transformations.

The generated synchronous route evolves `gauge_shift_alpha`,
`h_sync_metric`, and `eta_sync_metric` as explicit synchronous histories and
also evolves the declared `Phi_gi` physical curvature state. `Phi_gi` uses
the same declared Einstein equation as the observable curvature state, which
prevents numerical synchronous gauge modes from contaminating the physical
source history. The `Phi` and `Psi` closures use `Phi_gi` and the declared
shear correction. `Phi_from_synchronous` and `Psi_from_synchronous` remain
explicit diagnostics of the synchronous metric transform.

The generated gauge-invariant route compiles through dedicated
`Phi_gi` and `Psi_gi` variables together with observable-basis aliases,
instead of reaching the observable construction surface only by relabeling
the Newtonian branch.

Custom declared graphs may supply their own gauge bridge when the
standard first-order transform above does not apply, but gauge labels
alone do not satisfy this contract.

### Gauge Equivalence Acceptance

The compiled perturbation manifest records `gauge_equivalence` for every
scalar route. Its `observable_basis` is the Newtonian observable basis, and
its `transformation` identifies one of the explicit bridges:

- `observable_identity` for the conformal-Newtonian route;
- `scalar_first_order` for synchronous `h`, `eta`, and `alpha` states;
- `bardeen_invariant` for the gauge-invariant `Phi_gi` and `Psi_gi` states.

The manifest also names the metric and derived transformation nodes, so a
gauge label cannot claim equivalence without a corresponding compiled graph.
The fixed scalar acceptance surface uses one cosmology, grid, regular
adiabatic mode, and source-role set for all three routes. Visible source
histories and `TT`, `TE`, `EE`, `BB`, `PP`, `TP`, `EP`, and lensed scalar
surfaces must agree to `0.1%`. The synchronous route is checked through
the explicit first-order transformation, while the invariant route is
checked through its Bardeen states. The test surface rejects agreement that
comes only from shared aliases or gauge labels.

## Regular Scalar Initial Modes
The generated scalar route materializes the following regular scalar
families with explicit leading super-horizon series:

- `adiabatic_scalar`
- `baryon_isocurvature`
- `cdm_isocurvature`
- `neutrino_density_isocurvature`
- `neutrino_velocity_isocurvature`

The generated series seed every affected scalar state through the same
declared graph surface used during evolution.
Density-like states keep the documented adiabatic and isocurvature
amplitudes, velocity-like states use the matching leading `k` or `k^2
tau` scaling, and the generated synchronous bridge seeds `h`, `eta`,
`alpha`, and `Phi_gi` from the same observable-basis metric constraint
surface.

One metadata-only contract selects exactly one auto-generated scalar family.
Declaring multiple automatic families is rejected rather than silently
choosing one. A contract may provide explicit start expressions alongside
the family declaration; those expressions override generated seeds for the
named state while the remaining hierarchy seeds are materialized normally.
Massive-neutrino momentum bins use the thermal distribution derivative for
the adiabatic family and the selected isocurvature series for each
isocurvature family, so q-resolved states do not inherit an unrelated
adiabatic seed.

Before integrating one generated scalar mode, the declared runtime
evaluates the starting Einstein energy, momentum, and shear residuals and
the declared fast-manifold collision expressions. It also evaluates the
declared conservation rules at the start surface. Non-finite or
out-of-tolerance initial data are rejected before evolution.
The declared regular metric seed remains authoritative on this early-time
surface. The runtime validates the nearly singular energy constraint but does
not replace the seed with an algebraic low-`k` solve, which would amplify a
small truncation residual into a spurious zero potential.

## Regular Tensor Initial Mode
The generated tensor route materializes the regular `tensor_mode` family.
It seeds `h_tensor` from the declared primordial tensor amplitude, seeds
`h_tensor_tau` from the leading `k^2 tau` super-horizon series corrected by
the free-streaming neutrino fraction, and seeds the neutrino tensor quadrupole
from the matching `k^2 tau^2` term. Photon shear and all polarization
multipoles begin on the regular tight-coupling surface.

## Canonical Scalar Equations
The standard generated scalar hierarchy must use the following physical
equation families in this convention.

### Einstein System

```text
k^2 Phi + 3 Hconf (Phi' + Hconf Psi)
  = -4 pi G a^2 delta rho

k^2 (Phi' + Hconf Psi)
  = 4 pi G a^2 (rho + p) theta

k^2 (Phi - Psi)
  = 12 pi G a^2 (rho + p) sigma
```

### Generated Einstein Inputs
`copernican/lib/perturbation_contract.py` materializes the scalar
Einstein inputs as named derived quantities so runtime checks and evolution
components share one source surface:

- `matter_density_source = (Omega_c0 delta_c + Omega_b0 delta_b) / a`
- `radiation_density_source = (4 Omega_gamma0 Theta_gamma,0
  + Omega_nu,massless delta_nu) / a^2`
- `total_density_source` is the sum of the matter and radiation pieces
  plus `massive_neutrino_density_source` when the massive hierarchy is
  active.
- `photon_velocity_divergence = 3 k Theta_gamma,1`
- `total_momentum_source` combines CDM and baryon velocities with
  photon and neutrino inertial terms using the same `/a` and `/a^2`
  scaling.
- `total_shear_source` carries photon anisotropic stress and twice the
  massless or massive neutrino hierarchy shear, matching the CAMB
  `pi_gamma` and `pi_nu` normalization.
- `einstein_energy_residual`, `einstein_momentum_residual`, and
  `einstein_shear_residual` are the runtime diagnostics for the three
  Einstein equations above.

When the massive hierarchy is active, the generated scalar graph feeds
the metric system through `massive_neutrino_density_source`,
`massive_neutrino_momentum_source`, and
`massive_neutrino_shear_source`. Those source slots consume the
thermally weighted physical `q` integrals, including their time-dependent
background fractions, without renaming the public Einstein-input surface.

The generated hierarchy evolves `Phi` using a conditioning-weighted
combination of the Einstein energy and momentum equations, and reconstructs
`Psi` from the shear constraint:

```text
Phi' = -Hconf*Psi +
       [1.5*G*total_momentum_source
        - Hconf*(k^2*Phi + 1.5*G*total_density_source)/3]
       / (Hconf^2 + k^2)
G = (H0/c)^2
```

The energy and momentum weights are respectively `Hconf^2/(Hconf^2+k^2)`
and `k^2/(Hconf^2+k^2)`. Both equations give the same derivative on
constraint-satisfying data. The combined expression avoids `1/k^2`
velocity amplification at superhorizon scales and the energy equation's
stiff `k^2/(3*Hconf)` damping at large wave number. This changes numerical
conditioning without adding a physical scale or fitting parameter.
`metric_constraint_scale = k^2` remains the exact shear scale, with no
low-k bridge. The momentum residual remains an independent physical check;
both residuals check the actual combined evolution. Finite-difference
history audits additionally check that evolution follows the declared RHS.
The initial photon-density correction evaluates 00 using the independent
0i source, then validates both constraints while retaining the metric seed.
A manufactured wrong-velocity control rejects through the 0i residual.
The shear diagnostic evaluates the equivalent declared
`metric_constraint_scale * metric_shear_correction` term rather than
subtracting nearly equal `Phi` and `Psi` values, so the constraint check does
not lose its physical significance to floating-point cancellation.

Conformal time retains its physical radiation-era origin. The background
adds the analytic integral below `a_min` to both `eta` and the sound horizon,
so superhorizon initial conditions and hierarchy closures use the same clock.
The generated scalar initial state obtains `Theta_gamma,2` and
`E_gamma,2` from declared regular-series expressions that use the compiled
collision rate. The generated hierarchy therefore starts from the same
declared quadrupole collision block used during evolution. The regular
adiabatic seed converts primordial curvature into the radiation-era curvature
and lapse potentials using the declared relativistic-neutrino fraction; the
runtime preserves that declared `Phi` seed while validating the initial
Einstein surface.
The default hydrogen recombination quantities use the photon temperature
before Compton decoupling and the adiabatically cooled matter temperature
afterward. The declared case-B coefficient includes the standard RECFAST
multilevel-atom correction, while declared recombination quantity hooks
remain authoritative.
The hydrogen/Peebles path is an adapter rather than a solver prerequisite.
A scalar Radau variant retains the pinned SciPy 1.12.0 adaptive method and
the existing relative and absolute tolerances. It evaluates the complex
collocation product using scalar arithmetic so NumPy array alignment does not
change that product between solves. Checkpoints still bind the exact resulting
background grids; the change does not relax identity checks.
A theory with another recombination ontology may declare arbitrary named
quantities and map `electron_fraction`, `opacity`, and `visibility` through
`background.recombination.roles`; optional state, rate,
`matter_temperature`, and `drag_transition` roles are retained in the
runtime manifest. The shared background evaluates those histories directly,
with opacity interpreted as the positive magnitude of `d tau/d eta` in
inverse Mpc, and never substitutes a LambdaCDM quantity name.
Helium Saha fractions are iterated to convergence so neutral helium does not
leave a numerical free-electron floor in the post-recombination tail.

### Photon Temperature Hierarchy

```text
Theta_gamma,0' = -k Theta_gamma,1 + Phi'
Theta_gamma,1' = k (Theta_gamma,0 + Psi - 2 Theta_gamma,2) / 3
                 - tau_dot (Theta_gamma,1 - v_b / 3)
Theta_gamma,2' = 2 k Theta_gamma,1 / 5
                 - 3 k Theta_gamma,3 / 5
                 + photon_quadrupole_collision

[Theta_gamma,2', E_gamma,2']_collision = tau_dot *
    [[-9/10, 3/5], [1/10, -2/5]]
    [Theta_gamma,2, E_gamma,2]
```

Higher photon multipoles use the standard free-streaming recurrence with a
physical terminal closure and the Thomson damping that survives above the
quadrupole:

```text
Theta_gamma,l' = k [l Theta_gamma,l-1 - (l + 1) Theta_gamma,l+1] / (2 l + 1)
                 - tau_dot Theta_gamma,l
for 3 <= l < l_max

Theta_gamma,l_max' = k Theta_gamma,l_max-1
                     - k (l_max + 1) Theta_gamma,l_max
                       / sqrt[(k eta)^2 + (l_max + 1)^2]
                     - tau_dot Theta_gamma,l_max
```

That terminal form approaches `k Theta_gamma,l_max-1 - k Theta_gamma,l_max`
outside the horizon and the standard `-(l_max + 1) Theta_gamma,l_max / eta`
free-streaming limit once `k eta` is large.

### Polarization Hierarchy

```text
E_gamma,2' = - k E_gamma,3 / 3
             - tau_dot (E_gamma,2 - polarization_moment)
```

Higher `E` multipoles use the spin-2 free-streaming recurrence and retain
the corresponding `- tau_dot E_gamma,l` damping:

```text
E_gamma,l' = k l E_gamma,l-1 / (2 l + 1)
             - k (l + 3) (l - 1) E_gamma,l+1
               / ((l + 1) (2 l + 1))
             - tau_dot E_gamma,l
for 3 <= l < l_max

E_gamma,l_max' = k l_max E_gamma,l_max-1 / (l_max - 2)
                 - k (l_max + 3) E_gamma,l_max
                   / sqrt[(k eta)^2 + (l_max + 3)^2]
                 - tau_dot E_gamma,l_max
```

The terminal coefficient is the CAMB spin-2 truncation factor, while the
horizon-aware denominator regularizes the closure before horizon entry.

### Matter And Neutrinos
The baryon, CDM, massless-neutrino, and massive-neutrino continuity, Euler,
and hierarchy equations follow the same Ma-Bertschinger sign convention.
The generated baryon Euler equation uses the thermodynamic baryon sound
speed, while the photon-baryon acoustic sound speed remains a separate
background quantity for the tightly coupled radiation-baryon system.
Massless-neutrino higher multipoles use the same horizon-aware terminal
closure family as the photon and polarization ladders. Massive-neutrino
density, pressure, momentum, and shear are fixed to thermal physical
`q` integrals with the matching `epsilon` factors and background-moment
normalization.

### Tight Coupling And Collision Splitting
The declared scalar integrator compiles every declared collision operator
into one runtime block before evolution begins.
Each block resolves its target state slots, `rate_expression`, linear
coefficients or matrix entries, counterpart bookkeeping, and the declared
integration strategy.
The generated `thomson_drag` operator is an always-active exact block. Its
compiled matrix contains the declared photon-baryon dipole block and the
declared photon temperature/E-polarization quadrupole block, so the
Thomson collision history is advanced analytically rather than placed in an
explicit Runge-Kutta stage. The generated scalar equations omit those
collision terms, preventing direct and split updates from being counted
twice. The tight-coupling threshold controls the declaration-driven
fast-manifold projection:

```text
collision_rate >= max(abs(k), abs(Hconf)) * tight_coupling_ratio
```

with hysteretic exit at
`collision_rate <= max(abs(k), abs(Hconf)) * tight_coupling_ratio
* tight_coupling_exit_ratio`. Expansion and collision rates use conformal
inverse-Mpc units. Streaming alone would keep very small-k polarization
on an instantaneous equilibrium after collisions become slow relative to
expansion. Scalar, batch and diagnostic regime checks use the same rule.

The entry and exit multipliers are selected by the engine planner from the
collision-rate and wave-number histories. They are recorded in runtime
telemetry, but are never supplied by a model declaration.

Before evolution, CCMBS compiles a deterministic schedule descriptor from the
declared hierarchy families, collision matrices, and initial-condition graph.
The descriptor partitions scalar, vector, tensor, and q-resolved modes by
compatible eta grids and phase schedules. Initial states and per-mode phase
schedules are retained in bounded caches keyed by the complete physical and
grid identity. A warm or partial request therefore reuses compiled programs,
initial data, and source-independent histories without re-evolving modes; the
runtime envelope records the schedule digest and every cache hit or miss.

Within and outside the fast-manifold regime,
`copernican/lib/perturbation_contract.py`,
`copernican/lib/likelihoods/cmb/runtime/mode_evolution.py`, and
`runtime/collisions.py` advance the exact Thomson block from the compiled
`exact_form`.
While the threshold is active, the runtime derives first-order fast states
from the declared collision matrix and the forcing produced by the same
compiled equation program. Singular blocks preserve their declared
conserved left-null combinations; full-rank blocks and declared damping
targets use the compiled linear operator directly. No photon, baryon,
polarization, or multipole name is special-cased by the runtime. The same
exact split damps the generated `l >= 3` temperature and polarization
multipoles throughout the collision history.
The generated tensor hierarchy declares its photon quadrupole Thomson block
as a second exact operator, coupling `pi_gamma_tensor` and `e_gamma_t2` and
damping the higher temperature and polarization ladders. This keeps the
early-time tensor hierarchy from treating the large Thomson rate as an
explicit Runge-Kutta term.
Outside the scalar tight-coupling regime, the scalar operator falls back to
its ordinary declared expression in the explicit RHS; the tensor photon
block remains exact over its full collision history.

The batched CPU collision path groups repeated dense operator matrices by
their raw identity and reuses one well-conditioned eigensystem. Analytic
one- and two-state blocks remain the first path, while structured or unsafe
matrices retain the scalar exact action. Runtime envelopes record kernel
timings, mode and fallback counts, result-array allocation events, cache
evidence, and shape-aware raw input/output digests. This optimization changes
neither the declared operator nor the scalar CPU correctness reference.

Other declared operators may remain `explicit`, or they may opt into one
compiled split block with `integration_strategy: exact` and a declared
`exact_form`, or with `integration_strategy: implicit` and a declared
`linear_block`.
Several compiled collision blocks may run in the same evolution interval, and
the declared solver suppresses only the selected split-operator outputs
instead of zeroing shared symbols such as `collision_rate`.
After every exact, implicit, or fast-manifold update, the runtime evaluates
the conservation rules attached to that collision block. A non-finite or
out-of-tolerance invariant aborts the mode before the updated state can
reach projection.
Unsupported exact or implicit declarations therefore fail before evolution
instead of being silently ignored.

Generated scalar hierarchy families must declare
`closure: free_streaming_scalar`. The materializer uses that declaration for
the horizon-aware terminal temperature, polarization, massless-neutrino, and
q-resolved massive-neutrino closures; an unknown closure name fails during
contract preparation rather than selecting a hidden fallback.

## Line-Of-Sight Source Convention
The generated scalar source decomposition is:

```text
Delta_T = integral d eta [
    g (Theta_gamma,0 + Psi) j_l
    + g Pi j_l / 4 + 3 g Pi j_l'' / 4
    + g v_b j_l'
    + exp(-tau) (Phi' + Psi') j_l ]

S_E = 3 g polarization_moment / 4

S_B = 0 for scalar modes

S_phi = Phi + Psi
```

The declared photon multipoles use the same temperature and polarization
normalization as the generated hierarchy. The generated scalar source uses
the factors above, and the photon contribution to the Einstein shear source
is `4 Omega_gamma0 Theta_gamma,2 / a^2`.
Radial primes on `j_l` differentiate its argument `k chi`; potential primes
differentiate conformal time. Equivalently, integrating the quadrupole by
parts gives `g Pi/4 + 3 (g Pi)''/(4 k^2)` with the ordinary Bessel kernel.
The runtime evaluates the angular Thomson source directly through radial
kernels, so sampling irregularities do not become amplified second time
derivatives. Its equivalence to the time-derivative form requires vanishing
boundary terms. The direct angular form retains endpoint contributions even
when a declaration's initial visibility is nonzero.

The source-role contract is the authoritative dispatch table for these
terms. Monopole, ISW, additive, and quadrupole_derivative roles use the
ordinary spherical-Bessel window. An explicit graph can use
`quadrupole_derivative` for an already differentiated source history.
Generated scalar temperature instead binds its undifferentiated quadrupole
to `additive_derivative`, selecting the second radial-derivative window.
Doppler uses the first
radial derivative. The temperature projection does not infer a role from a
source name and does not combine unbound source histories. E polarization
uses the declared spin-2 E kernel, while a potential role uses the signed
lensing-potential geometry. This keeps source normalization and radial-kernel
selection separate from the evolution code.

## Independent Projection Kernels

The radial projection layer evaluates each declared kernel independently of
source evolution. Its bounded batches expose ordinary spherical-Bessel
values, first and second radial derivatives, scalar spin-2 E/B windows,
vector temperature and spin-2 windows, tensor temperature and spin-2
windows, and the signed lensing-potential geometry. A batch shares the
spherical-Bessel recurrence for fixed ell and radial inputs, then derives
the sector kernels from those values without re-evolving a mode.

The kernel acceptance surface includes SciPy comparisons for nonzero values,
analytic zero-argument limits, signed-argument parity, and equality between
mode-batched and scalar radial evaluations. Projection declarations carry
allowed sector metadata. The compiler and runtime reject an incompatible
sector or radial kernel before line-of-sight integration rather than
silently using a scalar window for a vector or tensor source.

Before projection, CCMBS compiles a model-independent source graph from the
immutable perturbation contract. Each source node retains its expression,
role, dependencies, units, and domain; each transfer route retains its
sector, projection, kernel kind, source-to-kernel bindings, parity, and
active spectrum edges. The graph is digest-addressed and stored in the raw
runtime envelope, so renamed theories and warm cache requests can be checked
against identical physical routing without relying on model names.

Every transfer component must bind a non-empty set of declared source terms.
The runtime resolves those bindings before projection and raises an
availability error when a referenced history is absent. It never replaces a
missing source with zero or evaluates an unrelated sector. The runtime
envelope records the resolved component-role set, source-grid sample count,
number of evolved modes, finite-history status, per-role maximum magnitude,
and the source-history convergence estimate. Source-grid refinement therefore
audits the histories that feed projection rather than only the final power
arrays.

The generated scalar Doppler source uses the baryon velocity
`v_b = theta_b / k` and projects `g v_b` through the derivative spherical-
Bessel kernel. The polarization contribution is carried once in the
temperature transfer as `g Pi / 4` with the ordinary kernel and
`3 g Pi / 4` with the second radial derivative, where `Pi` is the declared
`polarization_moment`. The same CAMB-normalized moment is used by the
`3 g Pi / 4` E source. The two declared bindings distinguish the ordinary
and second radial kernels, preventing duplicate polarization contributions.

During tight coupling, the declared hierarchy evolves one photon-baryon
velocity by the declared momentum-weighted combination of the photon and
baryon Euler equations. The closure then restores `theta_b = 3 k
theta_gamma,1` and the declared first-order quadrupole relations. This keeps
the constrained evolution independent of the arbitrary transition threshold.

The canonical vector source decomposition is:

```text
P_V = pi_gamma_vector / 10 + 3 E_gamma,2 / 5
x = k chi

S_T^V = 4 g (v_b_vector + sigma_vector)
       + 15 d/d eta (g P_V) / (2 k)
       + 4 exp(-tau) sigma_vector'

S_E^V = 15 g P_V + 15 d/d eta (g P_V) / (2 k)

S_B^V = -15 g P_V / 2
```

`copernican/lib/perturbation_contract.py` materializes these as
`vector_temperature_source`, `vector_polarization_e_source`, and
`vector_polarization_b_source`; the radial factors are applied by the
sector-specific projection kernels. The vector temperature route selects the
`T1` family, while the vector `E` and `B` routes select their dedicated
spin-2 families. The declared line-of-sight projector keeps the same sign and
parity convention across sectors: temperature sources are even, `E` is even,
`B` is odd, and lensing uses the Weyl-potential sum `Phi + Psi`.

The canonical tensor source decomposition is written in the CAMB tensor
transfer convention. The generated hierarchy evolves the tensor metric
wave and uses the physical photon polarization moment
`P_T = 0.1 pi_gamma_tensor + 0.6 E_gamma,2`. The tensor source
normalizations below also include the declared primordial-power conversion
(`P_h = P_T/6`) and the tensor radial-kernel normalization:

```text
S_T^T = -exp(-tau) h_tensor' + (15/8) g P_T

S_E^T = (15/2) sqrt(3/8) g P_T

S_B^T = (15/2) sqrt(3/8) g P_T
```

`copernican/lib/perturbation_contract.py` materializes these as
`tensor_temperature_source`, `tensor_polarization_e_source`, and
`tensor_polarization_b_source`. The tensor temperature radial kernel carries
the complementary `sqrt(3/8)` and spin-2 factorial factor. The `15/8`
temperature coefficient is the declared tensor polarization-moment conversion
used by the transfer convention. The photon quadrupole and E/B hierarchy
coefficients follow the tensor equations used by CAMB, including the exact
two-state Thomson block for `pi_gamma_tensor` and `E_gamma,2`. The terminal
tensor temperature recurrence uses the physical `l/(l-2)` closure, while
terminal tensor polarization multipoles omit the unavailable `l + 1` term
as in the reference
hierarchy.

## Public Spectrum Convention
The declared projection layer integrates raw transfer functions into raw
`C_ell` values. The public solver then applies the declared output convention.

For `TT`, `TE`, `EE`, `BB`, and the exact lensed temperature-like spectra:

```text
D_ell^XY = ell (ell + 1) C_ell^XY Tcmb^2 / (2 pi)
```

with units `muK^2`.

For `TP` and `EP`:

```text
Declared TP or EP = ell (ell + 1) C_ell^{X phi} / (2 pi)
```

These cross-surfaces are dimensionless, matching the independent
lensing-potential reference returned without a CMB-unit conversion.

When exact lensing is requested, any declared unlensed `BB` input remains in
the remapping basis. The vector `polarization_b` transfer therefore survives
through `lensed_BB` instead of being dropped before the remapper runs.
If no odd-parity transfer is declared, the remapper uses a zero unlensed `BB`
baseline and still generates lensing-induced `lensed_BB` from the declared
E-mode and lensing-potential spectra.

For `PP`, the public solver returns the exact `clpp` normalization consumed
by the declared curved-sky remapper:

```text
PP = clpp = [ell (ell + 1)]^2 C_ell^{phiphi} / (2 pi)
```

`PP` is dimensionless.

`lensed_TT`, `lensed_TE`, `lensed_EE`, and `lensed_BB` stay in the same
`muK^2` `D_ell` convention as their unlensed counterparts.

Lensed public requests are expanded to one contiguous zero-based analysis
surface before remapping. The exact lensed assembler passes only declared
unlensed `TT`, `TE`, `EE`, optional `BB`, and declared `PP` into the remapper;
it then selects the requested multipoles. Sparse requests therefore cannot
change the remapping calculation or bypass declared odd-parity input.

The remapper consumes a finite four-column unlensed surface in the order
`TT`, `EE`, `BB`, `TE`, together with `clpp` in the declared `PP` convention.
It rejects incomplete or non-finite surfaces and requires ordered interior
Gauss-Legendre nodes. Its `sampling_factor` is a declared quadrature control;
raising it refines interpolation without changing spectrum normalization or
injecting a reference output.

Declared projection quadrature starts from the declared numerical ell range and
reference multipoles rather than from the subset requested by one caller.
This keeps a spectrum's k integration stable when callers request a sparse
surface such as `TT` at selected multipoles or request the complete lensed
family. Contracts that need a controlled accuracy tier can enable the
adaptive transfer, source, and line-of-sight projection surfaces described
below.

For final scalar requests, the engine enables
`phase_aware_k_quadrature` and requires its physical phase resolution. The
quadrature helper uses declared multipole anchors, conformal distance, and
sound-horizon scales; it promotes the engine-owned node budget when the
nominal floor cannot resolve the radial or acoustic phase. Reference-ell
anchors remain explicit inputs to the grid. Bounded diagnostic contracts may
retain a capped ladder, but its runtime evidence remains under-resolved and
it cannot be accepted as production output.
Coarsened projection batches preserve zero-width optional vector and tensor
sectors without indexing absent kernels, so scalar refinement remains warning
free under NumPy's strict empty-axis rules.

For generated scalar requests at the `final` tier, Fourier sampling resolves
actual radial/acoustic phase and is checked against a distinct nested finer
calculation. No fixed 512-mode floor replaces that measurement. Production
LOS planning resolves the measured visibility profile and Fourier phase;
the allowed search size does not force every interval to subdivide. The fine
projection mesh halves the actual coarse intervals. Evolution separately
samples the physical background's opacity, expansion and visibility, so
projection thinning cannot erase a native dynamical feature. Independently
evolved sources and projected spectra must still satisfy their unchanged
accuracy thresholds. Runtime evidence retains actual counts, spacings,
operator bounds and all automatically promoted controls.

Single-sector declared routes also expose matching component aliases such as
`scalar_TT`, `vector_BB`, `tensor_BB`, and `total_TT`.
The tensor route reads `r` as the tensor-to-scalar amplitude ratio and `nt`
as the tensor spectral index when constructing the primordial tensor power
law.

Public names use the canonical
`[lensed_][scalar_|vector_|tensor_|total_]SPECTRUM` form. Exact component
observables declared by a graph retain that name; they are not collapsed into
an unprefixed surface. A component alias is valid only when the matching
sector owns the underlying observable. A `total_` alias can refer to a
single-sector output, an explicit total observable, or an observable whose
metadata identifies a mixed surface. It cannot relabel one sector of a
multi-sector graph as the total.

Every internal spectrum payload records one availability state for each
relevant name. `computed` identifies a requested declared result,
`unrequested` identifies a declared result outside the request dependency
closure, and `physical_zero` identifies the absent primordial `BB` baseline
accepted by the exact remapper. A name outside the declared graph is
unavailable and raises an error. Accessors never convert any of these states
into an empty array, and cached arrays are read-only.

Long-form CMB data uses the columns `ell`, `spectrum`, and `Dl_obs`.
Likelihood evaluation preserves the original table and covariance order,
including repeated and noncontiguous multipoles. Plot, diagnostic, and CSV
surfaces use the same canonical metadata, so scalar, vector, tensor, total,
lensed, unlensed, lensing-potential, and diagnostic outputs remain separate.

## Declared Execution Pipeline

The declared route is a declared-graph execution path with five physical
stages:

1. `copernican/lib/likelihoods/cmb/cmb.py` accepts only a prepared declared
   runtime or a route-neutral declared contract and validates it before any
   spectrum is built.
2. `runtime/background.py` resolves the expansion, conformal-time, optical-
   depth, visibility, recombination, and sound-horizon tables. The table
   carries interpolation functions for the quantities sampled by evolution
   and projection.
3. `runtime/evolution.py` compiles hierarchy families, declared collision
   blocks, initial modes, gauge roles, and q-resolved momentum grids. Each
   wave number is evolved through the declared state surface; production
   execution does not call an external Boltzmann backend.
4. `runtime/mode_evolution.py` evolves declared histories, while
   `runtime/line_of_sight.py` builds physical grids and
   `runtime/spectrum_projection.py` applies scalar, vector, or tensor kernels
   and integrates transfer products into raw angular spectra. The source
   history and radial-kernel conventions in this document determine the sign,
   parity, and normalization of each transfer.
5. `runtime/execution.py` composes those physical products with numerical
   controls and cache identity. `orchestrators/ccmbs.py` converts raw spectra
   to public units, resolves requested-spectrum dependencies, and sends the
   four-component temperature/polarization surface through `lensing.py` when
   lensed outputs are requested. `runtime/postprocessing.py` validates every
   surface dependency; `runtime/evidence.py` hashes retained identities; and
   `runtime/cache.py` owns bounded structural, parameter-dependent, and
   result caches with explicit invalidation rules.

The runtime has three cache classes. Structural work contains the compiled
expression and equation plans, dependency closure, state-slot and hierarchy
layouts, collision plan, and momentum-grid topology. Parameter-dependent
work contains the background, recombination, visibility, coordinate-rate,
collision, q-mass, and projection-kernel data for one bound cosmology. Result
work contains transfer matrices and public spectrum surfaces for one exact
request. `DeclaredRuntimeCacheIdentity` records contract-static,
cosmology-static, and request-specific key portions separately, so a new
multipole request does not invalidate structural entries.

The spectrum cache identity freezes the full execution-relevant contract view:
graph structure, bound `param_map` and model-parameter values, declared grids,
numerical and accuracy controls, background-provider identity, requested
canonical spectra, and the ordered multipole sequence. Repeated multipoles
remain part of that sequence. Changing any one of these inputs produces a
different request identity, while an identical request returns the same
read-only payload.

The model label is evidence metadata, not physical structure. Structural
compilation, graph schedules, background caches, and spectrum caches exclude
that label, so renamed declarations retain the same runtime signature and
reuse compatible work while their reports continue to show the requested
theory name. Diagnostic numerical overrides are applied at the request edge
to both public and private planner views, preventing a prepared runtime from
executing stale controls.

Primordial-only parameter rebounds use a separate bounded transfer cache.
Changes to the scalar amplitude, scalar tilt, tensor ratio, or tensor tilt
reuse the bound background, evolution, and projection products, then rerun
only the declared primordial power integration. The transfer identity retains
all non-primordial parameter values, multipoles, sectors, and requested
spectra, so a changed cosmology cannot inherit stale transfer functions.
Adaptive refinement controls disable this reuse and retain their complete
convergence path. Transfer-cache hits report zero evolution and projection
work while preserving the source-history and numerical provenance from the
cached product.

Each scalar mode uses the compiled equation program. A graph without split
collision operators uses one implicit BDF solve on the declared continuous
evolution grid, so stiff declared terms do not require an unbounded explicit
substep count. Graphs with split operators use an explicit Runge-Kutta
schedule for the remaining declared RHS together with the compiled exact or
implicit collision blocks. Both routes execute the same equation program;
neither introduces alternate scalar physics. Background values,
tight-coupling masks, collision updates, and source dependencies are resolved
from the declared graph at every stage. Compatible modes may share a batched
scalar RHS and schedule without introducing an alternate scalar hierarchy.
Projection kernels may also use radial work batches.
q-resolved momentum states and declared vector or tensor states retain their
declared state-slot layouts.

Generic native evolution and generated fallback grids use the resolved
`evolution_eta_sample_count`; independent references use their requested
overrides. Source-history identities exclude histories saved before that
grid selection was honored. For explicit `eta` subexpressions whose other
inputs are immutable parameters or the actual mode `k`, `time_features.py`
uses interval second-derivative bounds to add local nodes independently of
the original samples. It supports arithmetic, integer powers, `exp`, `sin`,
`cos`, and `sqrt` when their interval evaluation is well defined. Time-only
derived aliases and collision coefficients use the same check. Source and
angular grids retain source-feature nodes for the requested and refined
waves. BDF constrains its internal steps at the selected native boundaries;
its checkpoint identity includes those boundaries and the stepping method.
Generated modes sharing a wave cohort reuse its sampled physical background
grid; each mode still resolves and retains its own time-feature boundaries.
Forced collision midpoint steps reuse validation of identical state-index
layouts, with a bounded cache; changed or oversized layouts are revalidated.
RK checkpoint-only retention checks for retired prefixes when a write is due,
then keeps the existing atomic publication and identity checks. On a new
attempt the retained RK or BDF prefix is protected until a matching restore
has validated it completely. Earlier writes are deferred during replay, so
an interruption before that restore preserves the old prefix but loses the
recomputed work. Completion reports include restart and deferral status.

This check bounds selected expression interpolation against an interval
amplitude envelope. It is not a bound for the complete coupled evolution,
source or observable, and it cannot discover features carried only by state
or background values. The runtime envelope records unsupported explicit
time expressions under `unresolved_explicit_time_features`. Independent
convergence remains required, including for expressions not covered by this
check. Unresolved explicit expressions prevent acceptance of a parity row.
Result, source-history and native-checkpoint identities include the time
feature algorithm version. When adaptive evolution is enabled,
CCMBS compares states and sources with a same-grid solve at tenfold tighter
relative and absolute ODE tolerances. The measured source difference enters
the observable budget as a separate contribution. An unresolved comparison
can promote those solver tolerances without increasing the output grid, and
checkpoint identities include the exact controls. If floating-point limits
prevent an independent comparison, the diagnostic is marked unresolved.
Each selected mode needs an extra solve. When ODE tolerances are promoted,
one scalar BDF reference may become the retried primary history if its full
native identity and freshly validated initial state match exactly. It retains
at most one existing temporary trajectory, limited to 16 MiB of resident
arrays or an existing mapping; it creates no new persistent history. Other
modes, boundary shooting, diagnostic requests and nonmatching trajectories
are recomputed. The new attempt still performs its own convergence checks.
These sampled comparisons are numerical evidence, not scientific acceptance.

The continuous BDF implementation still converts scaled state operands to
ordinary floating-point values during production evolution. Very small
states can therefore underflow before a declared expression amplifies them.
Retained-exponent arithmetic, normalized history storage and scaled source
resolution are being integrated; they are not yet the production BDF route.
Normalized initial-scale propagation retains exponents below binary64 range,
including in native-history storage and checkpoint identities. The normalized
states and derivatives themselves remain binary64, so this does not resolve
later underflow, unbounded growth or end-to-end numerical convergence.
Scalar and broadcast retained arithmetic promotes extreme exponent operations
before they can wrap machine integers. Ordinary scalar products and quotients
use the same mantissa arithmetic without allocating NumPy scalar operations.
The retained scaled solver can also restart from an extended-range physical
state, re-evaluating scales and newly activated drives without rounding that
state to binary64 first. Its BDF checkpoint identity binds both the retained
mantissas and exponents. Event detection and routing are not yet enabled by
this capability.
A bounded generated-hierarchy check covers source and Einstein-constraint
diagnostics, and an end-boundary check exercises normalized shooting. Source
contexts release converted base histories after each read and discard
intermediate graph results after their last declared consumer. They still
resolve the complete graph. A 16 MiB cache holds computed graph rows and
recomputes evicted dependencies when requested; native diagnostics expose
individual converted histories lazily. Active dependencies, expression
temporaries and input or output histories are outside that cache budget.
Normalized history convergence retains exponents while comparing one state
at a time, reusing interpolation positions and weights across states.
Floating-point report magnitudes can round to zero even when the retained
comparison detects a nonzero error. A disabled-by-default normalized BDF
version binds the selected representation to spectrum, transfer, source,
native-history and checkpoint identities. Normalized BDF trajectories above
16 million state cells use a temporary state-major mapping. Dense-output
sampling, checkpoint hashing and checkpoint readback process bounded blocks;
the mapping is released after its final consumer. Its disk size and the
retained checkpoint still grow with the trajectory. Affine normalized BDF
Jacobian probes are grouped only when the declared dependency graph supplies
a conservative sparse structure. Unknown inputs, unsupported coordinates,
state-dependent collision coefficients and dense structures retain the full
probe path. Grouping preserves the existing unit-probe method; cancellation
can still erase coefficients in that method. Operating-system
file cache is outside the working-array budget. Full source-window processing
and current-source WCDM verification remain required before production
enablement. Source-grid interpolation and indexed selections use bounded
working blocks. Large raw and normalized sampled matrices and independent raw
sink copies use temporary mappings. Raw source graphs retain computed rows in
a separate 16 MiB cache and recompute evicted dependencies. Conservation
validation reads those rows without first copying the whole graph. Native and
target coordinate arrays, active histories, expression temporaries and the
operating-system file cache remain outside those budgets. Explicit raw native
diagnostic snapshots still retain their full histories.

For a singleton compatible batch, `runtime/mode_evolution.py` prepares the
direct equation-name order and state bindings once. It still checks the actual
operand shapes at each stage and falls back to the grouped executor when
they differ from the compiled row program's shape signature. Built-in floats
are scalar without inspecting their shape; other operand types retain their
shape and sequence checks.

The envelope records wall time for `compilation`, `background`,
`initial_data`, `evolution`, `projection`, `lensing`, and
`likelihood_assembly`. Every successful or failed request retains all phase
slots, governed work units, workload identity, cache state, stop phase, and
structured failure context. `declared_cmb_performance_stats()` exposes bounded
recent records and aggregate phase totals. An identical request returns the
bounded spectrum cache directly with zero evolution and projection work.

### Runtime Lifecycle And Failure Semantics

`model_coder.py` owns structural compilation. A `DeclaredCMBRuntime` carries
recursively read-only model declarations, compiled perturbation data,
background expression plans, and a complete runtime signature. Binding one
proposal creates only fresh parameter mappings; it reuses the immutable
structure without deep-copying or recompiling it.

Spawn-based MCMC pools install one active posterior in each worker through a
worker initializer. The initializer prepares each enabled model's process-
local runtime assets once. Proposal tasks call the installed posterior rather
than serializing the model bundle per task. Structural assets are keyed by
process and runtime signature. Parameter changes retain expression plans,
graph topology, hierarchy metadata, state indexes, and q-grid nodes while
recomputing every affected background, source, transfer, and spectrum value.

The cache inventory classifies each bounded family:

* Structural caches hold declared symbol plans, graph execution plans,
  process-local runtime assets, and momentum quadrature topology.
* Parameter caches hold bound momentum metadata, backgrounds, and radial-
  kernel inputs and values.
* The result cache holds complete spectrum payloads under full model,
  parameter, gauge, sector, observable, numerical, multipole, and requested-
  spectrum identity.

Declared failures cross the likelihood boundary as typed errors. A sampled
point outside a scientifically valid parameter domain returns negative
infinity and contributes to rate-limited rejection diagnostics. Unsupported
capabilities, invalid contracts, convergence failures, non-finite evolution,
constraint violations, and implementation faults abort execution. Their
diagnostics retain model and parameter values,
gauge, numerical tier, requested spectra, workload, and k or conformal-time
location when available. The nominal model point is evaluated before walker
creation or multiprocessing startup, so an invalid initial state cannot
become an ensemble of rejected proposals.

The pipeline distinguishes declared transfer components from derived angular
spectra. A transfer component supplies a source role and a projection kernel;
an angular spectrum combines two compatible transfers. Thus `PP` is a
lensing-potential spectrum, `TP` and `EP` are cross-surfaces, and lensed
spectra depend on both the unlensed CMB surface and `PP`. A request for one
component does not authorize a substitute source or an external-reference
result.

## Numerical Controls And Runtime Envelope

The declared numerical defaults are `ell_min = 2`, `ell_max = 2500`,
`k_min = 1.0e-5`, `k_max = 0.4`, `k_sample_count = 64`, and
`eta_sample_count = 1024`. The photon and massless-neutrino hierarchy caps
default to eight multipoles. Generated scalar evolution uses deterministic
explicit Runge-Kutta substeps shared by every supported scalar gauge. The
substep count follows the declared wave-number phase history, while exact
symmetric collision half-steps absorb collision stiffness without redundant
microsteps after the declared tight-coupling transition. The engine planner
selects the entry and exit ratios, phase step, source-grid density, evolution
samples, and ODE tolerances from collision rates and request shape. Those
decisions are recorded in telemetry; model declarations contain no numerical
control sections.

Rank-deficient fast collision projections use the right null space for slow
forcing and preserve the declared left-null invariants. If those null spaces
cannot define independent conserved modes, the solver rejects the projection
instead of returning an inconsistent state.

Generated tensor projections reserve a wider fixed k envelope than scalar
requests because spin-2 radial kernels retain an oscillatory high-k tail.
This reserves quadrature coverage without rescaling or replacing a declared
tensor source.

The planner records deterministic evolution, projection, momentum, and total
work estimates in the runtime envelope. A large request is split into ordered
mode and projection chunks without clipping its requested resolution. Physical
momentum declarations supply the q weighting for a massive or other
momentum-resolved hierarchy; the engine chooses nodes and weights before the
grid enters the cache.

Split collision operators use the declaration-driven staged integrator by
default. A contract may opt into the continuous stiff collision integrator
with `continuous_collision_solver: true` when all declared collision blocks
are exact or implicit and the hierarchy has no momentum-resolved massive
neutrino family. The option is an explicit numerical control, not a change
to the equations or collision declarations; contracts that omit it retain
the staged route and its gauge-equivalent trajectory behavior.

The `bounded` runtime envelope governs declared numerical work-unit coverage;
it does not impose a wall-clock limit. Production CMB likelihood calls still
classify requests as `cold`, `warm`, or `exact` for cache provenance, while
phase timings and work-unit counts remain diagnostic only. A valid spectrum is
returned even when its CPU evaluation is slow.

Projection quadrature is owned by the declared numerical surface rather than
by the particular likelihood rows in one request. Consequently, sparse or
late-start multipole requests reuse the same low- and high-ell boundaries as a
contiguous request. This keeps a low-ell result invariant when a caller adds
other multipoles later. The bounded Bessel-input cache is an implementation
detail: an active projection supplies its mode-local x-grid directly when an
older cached grid has been evicted, so cache pressure cannot turn a valid
projection into a missing-grid failure.

### Ensemble acceptance and resource envelope

The MCMC sampler records an `ensemble_performance` payload for every fit,
including failed fits. It reports total elapsed time, initialization,
burn-in, and production timings, the requested and effective pool sizes,
the CPU-derived worker limit, nominal proposal evaluations, and failed
proposal requests. The effective pool is bounded by
`min(requested_pool, max(cpu_count - 1, 0), n_walkers)`; an unset or unit pool
runs in the parent process. Spawned workers request one numerical thread so
process and BLAS/OpenMP parallelism cannot multiply into host oversubscription.
The payload marks `oversubscribed` explicitly and records elapsed time without
an end-to-end acceptance budget.

The governed reference manifest is deterministic: it compares LambdaCDM with
TORG using Union3, compound BAO, and Planck 2018 Lite, seed 0, five burn-in
steps, ten production steps, 32 walkers, and a three-worker pool. The copied
manifest and parameter summary retain this workload identity and its timing
record. Rejected stiff collision rows suppress expected floating-point
overflow warnings; finite-result checks still determine whether a request is
accepted or fails with typed declared diagnostics.

Generated scalar contracts first audit the requested k grid against the
declared numerical limits, then preflight every sorted k mode before any ODE
work. The preflight solves the coupled energy, momentum, and shear metric
system and binds its curvature solution into the declared gauge state. Each
initial residual records every signed equation term and uses the sum of their
absolute magnitudes as its dimensionally matched normalization scale. The
initial normalized tolerance is fixed at `0.01` for every supported gauge;
the solver cannot relax it per mode or skip a high-k request. Runtime envelopes
expose this evidence as `scalar_initial_constraint_preflight`, including the
ordered k values, maximum residuals, normalization terms, and provenance.

Generated scalar contracts also validate Einstein energy, momentum, and shear
residuals across the accepted evolution history.
`scalar_constraint_anchors` maps names such as `early`, `recombination`, and
`late` to normalized evolution-grid positions for diagnostics;
`scalar_constraint_normalization` is fixed to
`sum_abs_declared_einstein_terms`. At every eta point, a generated residual
uses the dimensionless measure
`abs(sum(term_i)) / sum(abs(term_i))`; every denominator term has the same
units as its residual. `scalar_constraint_tolerances` therefore sets
normalized residual tolerances by residual name. An explicitly declared
conservation rule retains its own absolute-tolerance semantics, and the
runtime records that distinction as `tolerance_kind` and `tolerance_source`.

Set `scalar_constraint_reference_eta_samples` to the eta-grid size associated
with the normalized tolerances. Under-resolved grids report their residuals
as deferred rather than claiming a physical acceptance verdict, while
explicitly declared conservation rules remain enforced. Production
line-of-sight sources retain the evolved metric histories. Algebraic source
history reconstruction is diagnostic-only unless a contract explicitly opts
in through `source_history_reconstruction`; this avoids amplifying ordinary
early-time super-horizon truncation error by dividing by `k**2`. The runtime
records the reconstruction count, diagnostic-only status, and largest
relative metric correction in `scalar_constraint_projection`.

Runtime envelopes expose `scalar_constraint_diagnostics` with the full-history
absolute and normalized maxima, eta location, grid fraction, physical regime,
signed normalization terms, normalization scale and source, tolerance
provenance, anchor values, and source-grid and evolution refinement evidence.
Generated state and residual units are checked before projection.

Adaptive refinement is driven by the engine planner. The canonical runtime
stages are transfer, source, projection, and evolution:

Production selects `independent_source_interpolation`: native wave modes
resolve the acoustic source phase over the full proposed k domain. Two
distinct nested source meshes receive actual mode evolution. Their sources
are interpolated onto the same independently resolved angular-k mesh;
radial kernels are evaluated at each angular node. No transfer interpolation
or frozen reference enters the physical solve. Native-k and angular-k errors
are measured separately, and the outer doubled-k check retains the larger
measured source-k error instead of replacing it. This establishes separate
quadrature checks, not a proof of the physical k-domain tail.
Evolution refinement runs coarse,
intermediate, and reference state and source histories for the same cosmology.
Those independently evolved histories are compared at every shared node and
interval midpoint, with named coordinates taken from visibility onset, peak,
tail, interaction transition, and integration endpoints.
The dense history comparison retains each state's scale for anchor checks
without holding the earlier states' sampled vectors; its nodes, tolerances,
normalizations and reported errors are unchanged. Each anchor interpolation
uses the same two neighboring native nodes as the complete grid, avoiding
repeated full reads when histories are strided.

Source refinement separately measures representation and interpolation error
on a nested eta grid while holding the accepted evolution fixed. It adapts the
coarse representation up to 87.5% of the fine grid, reports global
per-product L-infinity errors for acceptance, and retains local near-zero
relative errors as diagnostics. Projection refinement builds genuinely
distinct nested phase-aware eta plans and compares the resulting requested
spectra per product. Production radial projection uses Simpson weights on
its actual dense grid. Saved source times are separate: their cubic
representation is checked against sources freshly evaluated on the native
evolution grid. Interval error maxima survive positive envelope resampling
onto the radial grid, including signals absent from the sparse samples.
For representations within the bounded working-memory budget, the runtime
applies linear cubic source-time interpolation to each native history once,
then interpolates the resulting values in k. For larger representations it
streams time interpolation at each angular node. The operations commute;
both routes retain the same independently evolved histories, radial kernels,
quadrature grids and uncertainty propagation.
The completion runner records the numerical spectrum returned after the
independent refinements and links its source and projection products to named
quadrature operators. The captured projection includes its actual radial time,
distance and integration weights separately from the source-time grid.
Readback requires the same radial weights, wave grid, transfer components,
primordial weighting and integrated spectrum. Prior unbound product chains
cannot establish this relationship and are rejected.
For each measured completion axis, the assessor reopens the base and refined
arrays, checks their actual grid identities and requested multipoles and
surfaces, and recomputes the reported spectral discrepancy. Metadata alone
does not establish a measured refinement.
Background density does not determine native or source sample counts.
The runtime envelope retains both adjacent evolution comparisons,
source and projection product errors, grid identities, feature values, actual
sample counts, and refinement levels for all enabled surfaces.
Scheduled background and momentum samples use compact column storage;
evicting transient stage dictionaries preserves all future physical samples.
The RK schedule, collision equations and saved native states are unchanged
by that storage choice.

The declared projection request resolves the dependency closure of the selected
`requested_spectra`. It evaluates only the transfer components and source
terms needed by those spectra. An unavailable requested spectrum raises an
explicit availability error before evolution rather than returning an empty
surface or borrowing another sector. The bounded ordinary final-tier test runs
a multi-spectrum request and its TT subset through the production planner,
requires measured acceptance on every active axis, and compares the shared TT
surface directly.

The planner requires an evolution sample plan and a declared scalar evolution
graph. Its node bounds apply to the declared fine history, and the runtime
envelope charges the coarse, intermediate, and reference integrations. A
strict request raises a typed under-resolution error with the failed products
when the dense history surface misses its declared absolute or relative
tolerance; it never substitutes a grid-size response or an empirical spectrum
correction.

The planner's convergence guards are not output corrections. Each enabled
surface compares successive physical approximations and raises a named
under-resolution error when its engine tolerance cannot be met. Adaptive work
remains bounded by engine accounting and never replaces unavailable observables
or introduces an empirical spectrum scale.

### Final Convergence Tier

The planner selects the bounded cross-sector acceptance envelope from the
request and physical graph. The resolved envelope records active sectors,
background and projection controls, hierarchy depths, momentum-grid
definitions, runtime limits, and acceptance thresholds. Model declarations
cannot select a tier or supply an incomplete envelope.

When an explicit graph omits a sector registry, the resolved envelope infers
its active sectors from the compiler's observable-sector and variable
tensor-character metadata. This preserves the executed graph identity in
runtime and manifest records without adding undeclared hierarchy families.

The final scalar floor uses photon temperature and polarization depths of
ten and a massless-neutrino depth of seven. The vector floor uses depths
eight, eight, and five. The tensor floor uses depths twelve, twelve, and
nine. An active massive-neutrino hierarchy uses at least seven multipoles
and a q grid with at least 16 nodes over `0.05 <= q <= 15`, using the declared
second-order quadrature. A contract containing more than one sector receives
the strongest applicable floor for each shared hierarchy.

The bounded numerical floor also requires `ell_max >= 2000`, `k_max >= 0.3`,
at least 18 k nodes, at least 192 background eta samples, at least 128
evolution eta samples, a source-grid multiplier of at least two, and a
lensing sampling factor of at least `1.4`. The initial redshift is at least
`2e4`; integration tolerances, phase steps, lower bounds, and tight-coupling
exit controls have explicit upper bounds. These checks reject a request that
labels reduced work as final.

Final refinement uses relative L-infinity errors for auto-spectra and the
correlation coefficient `TE / sqrt(abs(TT * EE))` for normalized `TE`.
Successive refinements must change `TT` and `EE` by less than 1%, normalized
`TE` by less than 2%, `PP` by less than 3%, and lensed `BB` by less than 5%.
Massive-neutrino q refinement must remain below 2%, and every accepted
hierarchy bound must remain below 1%. The q check doubles the node count,
extends both thermal tails independently, and compares density, pressure,
shear, momentum, and streaming-speed moments across the active mass domain.
Hierarchy validation records a free-streaming spherical-tail bound with its
closure assumptions, visibility-phase domain, and terminal multipole.
Configured q and hierarchy floors alone cannot produce `validated_bound`.
Zero crossings remain finite because dense history metrics retain local and
absolute scales.

The acceptance ladder varies background resolution, source-grid density,
fixed k anchors, scalar/vector/tensor hierarchy depths, massive-neutrino q
nodes, and curved-sky lensing sampling independently. Physical k anchors are
retained across production-sized refinements, vector and tensor polarization
terminals use their flat-space free-streaming closures, and clustered
line-of-sight anchors use positive local trapezoid panels when generalized
Simpson weights would become negative.

Run manifests expose the complete result as
`declared_cmb_numerical_envelope` and repeat it under the declared runtime
summary as `numerical_envelope`. Runtime spectrum payloads carry the same
resolved envelope, the selected tier, and the lensing sampling factor. This
keeps validation output tied to the controls that produced it.

The declared LCDM absolute-parity contract uses
`tight_coupling_ratio: 1600.0`. This value keeps the generated scalar route
on the exact split Thomson evolution and declaration-driven fast-manifold
projection for the reference surface. Lower values are
valid for exploratory runs, but they are not sufficient evidence for the
absolute scalar thresholds in `PLAN.md`.

Numerical controls define a reproducible execution envelope, and adaptive
surfaces provide local convergence evidence for k, source histories, and
line-of-sight quadrature. Cross-sector acceptance independently refines the
background, hierarchies, q grid, and lensing quadrature. The
massive-neutrino acceptance surface compares absolute density, pressure,
momentum, and shear source spectra at fixed relativistic and
nonrelativistic cosmologies against direct log-q quadrature; it does not use
a mass response ratio.

## Scalar Absolute Parity

The absolute reference contract uses one fixed declared LCDM-family cosmology
and an independently constructed CAMB reference. The declared call is made
through the production declared-graph route; the reference helper is confined
to the scientific test module and never calls the production solver. The
comparison is absolute over the declared multipole surfaces rather than a
response ratio or an externally calibrated output.

The acceptance surface includes declared `TT`, `TE`, and `EE`, the lensing
potential `PP`, and the declared `TP` and `EP` cross-surfaces. The acceptance
contract also defines acoustic peak locations and `TE` zero crossings.
Auto-spectra use fractional median and 90th-percentile errors with a
reference-relative floor; cross-spectra use RMS errors normalized by the
independent reference RMS so their sign changes and zero crossings remain
well-defined.

The generated scalar source uses the independent-reference coefficients
`1 / 4` and `3 / 4` for the integrated polarization-quadrupole terms and
`3 / 4` for the E source. The declared `polarization_moment` uses the same
normalization as the generated hierarchy, so no post-projection conversion is
applied.

Declared projection preparation reuses bounded Bessel and projection-kernel
caches. Projection kernels are evaluated in ell batches so a high-multipole
request does not allocate one unbounded ell-by-time work array. The cache
budget is part of runtime behavior, while the absolute parity thresholds
remain the scientific acceptance boundary. Missing radial kernels for
compatible Fourier modes share one batched spherical-Bessel recurrence before
line-of-sight projection. The runtime envelope reports the number of radial
work batches and the number of modes covered by them.

Scalar-only high-ell requests use a streaming projection path. It materializes
one bounded mode batch, projects it, and releases its radial kernels before
the next batch. Vector and tensor kernels are not allocated for a scalar-only
request, while mixed-sector requests retain the complete sector kernel set.
This keeps projection memory proportional to the active mode batch rather
than to every sector and every Fourier mode in the request.

## Tensor Absolute Parity

The tensor acceptance surface uses the fixed reference cosmology with
`r = 0.1`, `nt = 0`, and massless neutrinos. Declared tensor evolution and
projection run through the production declared graph with 96 k nodes on the
contiguous `ell = 0..70` remapping surface. Absolute comparisons use the
declared reference multipoles `ell = 40, 50, 70`; they are not tensor-amplitude
responses or synthetic source probes.

The independent test helper constructs CAMB directly and reads unlensed
tensor `TT`, `EE`, and `BB` from `get_tensor_cls`. CAMB 1.6 defines its total
CMB surface as lensed scalar plus tensor. The tensor contribution to that
lensed total is therefore isolated as
`get_total_cls - get_lensed_scalar_cls`. The helper neither imports the
declared
projection layer nor calls the production CMB facade.

The declared lensed comparison remaps tensor-only `TT`, `TE`, `EE`, and `BB`
with the independently evolved declared scalar `PP` surface. Every declared
unlensed and lensed tensor auto-spectrum has a median fractional error at or
below ten percent against its independent CAMB surface. The accepted
`lensed_BB` remains finite and positive, so exact remapping cannot discard the
declared primordial tensor B-mode.


## Reference Cosmology And Acceptance Boundary

The declared absolute-reference checks use a route-neutral declared contract
with the following cosmological inputs: `H0 = 67.4`, `ombh2 = 0.02237`,
`omch2 = 0.12`, `Tcmb = 2.7255 K`, `YHe = 0.245`, `Neff = 3.046`,
`As = 2.1e-9`, `ns = 0.965`, and `tau = 0.054`. CAMB is constructed only
inside the scientific tests; production declared modules do not import or call
it.

The accepted background-reference limits are conformal age and sound-horizon
relative error at `0.2%`, visibility-peak redshift error at `0.5%`, visibility
width error at `3%`, recombination median and 90th-percentile electron-fraction
errors at `2%` and `5%`, and reionization optical-depth error at `1%`.
The reference surface also contains independent CAMB fixtures,
projection-kernel limits, and exact-remapper normalization checks. The tensor
fixture establishes the declared unlensed and lensed `TT`, `EE`, and `BB`
ten-percent median boundary. Scalar, lensing-potential, massive-neutrino,
gauge, and vector acceptance use their own declared surfaces and thresholds
in `PLAN.md`.

## Development Checks

The explicit completion-matrix preflight uses the same runner:

```bash
source .venv/bin/activate
python -m tests.project.lib.scientific_acceptance --completion-preflight
```

It validates frozen reference identities and physical inputs before any
CCMBS evolution. Each attempt remains under `preflight/` in the configured
evidence root; `completion-preflight.json` identifies the latest attempt.
A successful preflight is a prerequisite, never scientific acceptance.
Completion-point attempts record their outcome and actual spectra when
available. Unsuccessful attempts remove their observation files and identify
the unavailable artifacts; a later attempt also cleans abandoned files after
checking the producer's lease. `--retain-failed-diagnostics` explicitly keeps
unsuccessful diagnostic observations. Observation arrays share a default
1024 MiB uncompressed budget, configurable with `--observation-limit-mib`;
omitted products cannot count as evidence. Compact native refinement keeps
the three grids, source histories and controls without full state histories.
`read_compact_native_refinement` recomputes its source comparisons but cannot
certify the omitted states. `--retain-native-histories` opts into full state
histories within the same budget. `--retain-work-cache` independently enables
one identity-bound restart checkpoint. A later matching attempt restores its
validated prefix and recomputes other work. An incompatible identity is not
silently reused. Without a checkpoint an interrupted attempt cannot resume.
The observation budget excludes the checkpoint, temporary writer copies and
the ordinary solver's potentially large temporary native-state mappings.
For an oversized singleton with neither durable work retention nor callbacks,
the batched evolution owner finishes applicable stage diagnostics and then
transfers the existing mapping to its returned native-history sink. Its file is
released when the last sink view is released. Shared batches, callback paths
and durable retention keep independent copied sinks. The runtime records the
number of transfers as `evolution_mapped_history_transfers`; the native grid,
state values, source calculations and convergence checks remain unchanged.
With explicitly enabled full durable work caching,
`runtime/mode_evolution.py` and
`runtime/execution.py` retain each completed source-probe mode as its source
histories are evaluated. Batched modes can share an integration schedule.
Each mode's independent native history and sources retain their own identity
and numerical controls.
The same execution owner retains each completed ordinary validation pilot's
native history and sources before the enclosing batch returns. Completed
ordinary primary sources and independently refined source probes are also
retained before their batches finish. Batched RK4 evolution checkpoints
completed intervals and accumulated work in incremental,
identity-bound chunks. Matching groups resume from a validated prefix;
changed schedules or inputs do not reuse it. Scalar split trajectories also
retain their projected state, coupling hysteresis and work counters at native
interval boundaries. Restored work is reported separately from full logical
integration counts. `runtime/bdf_checkpoint.py` preserves continuous BDF
adaptive state, sampled output, work counters and the matrix behind any
reusable factorization. Restoration verifies the reconstructed LU factors
exactly and rejects changed solver code or numerical identity. This depends
on the pinned SciPy implementation; sampled states alone cannot restart the
trajectory. Fresh checkpointed and uncheckpointed solves initialize the
unused SciPy difference rows before the first step, so an uninitialized
workspace cannot trigger invalid operations. Restored differences still come
from the validated checkpoint, and its solver identity binds the initializer.
Diagnostic stage audits do not reuse partial checkpoints.
`runtime/background.py` shares a background across k-only refinements,
while retaining the actual momentum quadrature, its parameters and the
diagnostic grid mode in the background identity.
The conformal-time mapping integrates the declared expansion in log scale
factor and inverts that integral for stage values. Its first two derivatives
and `H_of_eta` come from the same mapping. Durable raw tables reconstruct
and validate the mapping before reuse, so an older time grid cannot be
mistaken for the current one.
`runtime/numerical_controls.py` preserves measured refinement errors and
does not report an unmeasured aggregate absolute error as zero. Individual
source errors remain available by mode and product.
Changed physical parameters require a reviewed independent-reference update;
the runner rejects a mismatch instead of quietly replacing a frozen hash.
Affected nonstandard models use separately identified experimental CAMB
references, with original stock arrays retained for history. Each new row
retains independent recombination and reionization tables, complete coarse
and refined spectra, and source/build identities. The difference between
the retained calculations consumes the physical comparison allowance.
The temporary CAMB modifications are not shipped as a Copernican solver.
It also rejects a corrupt retained reference instead of silently regenerating
it. Frozen compact requirements and historical full-materialization hashes
remain distinct from current declaration bindings in the schema-2 contract.
Each named completion point also screens sampled late electron-fraction
histories against CAMB before a full perturbation solve. It retains both
background resolutions and their samples, and rejects a discrepancy beyond
the physical-matching budget plus the observed resolution difference. Passing
this preliminary screen does not certify physical matching. A separate screen
first compares the declared photon density to the reference background and
rejects an input mismatch before calculating the reionization histories.
The background resolver honors an explicitly declared `Omega_gamma0`
independently of `Tcmb_K`; it derives a blackbody density only when no
photon density is declared.
Completion assessment also rejects a declared numerical bound until an
independent verifier can check its derivation and inputs.

The `evidence_assets` owner saves typed arrays in immutable content-addressed
compressed archives and publishes their manifests atomically. Readers verify
contained paths, binary bytes, array inventory, dtype, shape, finite values
and content digests after producer exit. Completion diagnostics additionally
check source/transfer dimensions against actual k/eta/ell grids and weights.
Original producer provenance is separate from physical, numerical, reference
and assessment dependencies; a rendering change alone does not change the
forward dependency identity. For repeated native-refinement observations,
the completion runner matches the full typed product and forward identities
against a shared archive. It verifies the binary and every array before reuse,
then writes a separate manifest for the current attempt. Previous records keep
their original provenance and paths. These storage tests and preflight checks
do not replace actual ordinary-route numerical and CAMB comparisons.

`RequestSourceHistoryStore` checks complete mapped native rows in bounded
blocks only after verifying every selected view and column. When a completed
blocked companion is available, the store checks each finite original value
against it bit for bit before `DurableHistories` reads its column tiles.
For a sorted, complete mapped row with float coordinates and at most two
million rows, `DurableHistories` hashes and compresses at most sixteen state
columns per tile, preserving the existing content digests, array descriptions,
archive format and atomic publication order. Its temporary archive is synced
and atomically renamed into place, avoiding a second complete archive copy.
Without a companion, that path reads the original mapping; other layouts retain
the general serializer.
For a live verified mirror, `DurableHistories` may reuse matching array bytes
within the same request, identity and producer. It verifies the first manifest,
the typed array hashes and the existing binary before atomically publishing a
separate archive hard link and key-specific manifest. Removing one archive
link does not remove another. Unsupported hard links use normal serialization;
the sharing cache holds mirrors weakly and cannot reuse a released mirror.
When a matching native-history key already exists, a complete verified mirror
also permits bounded comparison: the reader checks the archive and each saved
array, then compares typed array digests against mirror tiles. Different byte
encodings fall back to the original numeric equality check, preserving its
handling of signed zeros and dtype differences. The existing producer and
identity links remain mandatory.
Eligible singleton completion callbacks first publish read-only views while
the mirror remains available. The runtime then releases the mirror and owns
the callback history, including when publication is interrupted. Other batch
shapes and overridden sample grids keep their existing callback order.
The one-time `verified_migration`
operation is restricted to the reviewed WCDM validation, writer and blocked
history changes: it checks the exact source transition, frozen inputs,
numerical identity, producer records and retained arrays before publishing a
new durable scope.
Migrated reads verify the linked proof and original artifacts; they depend
on those original archives remaining available. This does not grant a general
source identity exception or establish scientific acceptance.
The reviewed singleton retention transition additionally binds exact writer,
mode and execution sources to their historical snapshots and validates the
recorded archive readback and callback comparisons before accepting its
source refresh receipt. Unrelated source changes remain rejected.

`scale_retention_migration.py` provides a second, specifically pinned WCDM
transition for the history sample storage change. It validates the previous
proof, recorded checkpoint and pointer inventory, unchanged frozen bindings,
producer identities and array contents before publishing a chained scope.
Each migrated read checks both provenance links against the proof's pinned
preflight and source transition. Historical reads do not depend on the current
checkout matching that source snapshot. Publishing a new migration still
requires the current source identity and unchanged frozen bindings. Earlier
archives and shared native manifests remain immutable and retain their
identity-bound keys. This transition does not establish scientific acceptance
or permit unreviewed migration-source changes. The scope marker may link
source-provenance refresh receipts for later producer records. Each receipt
must match the original proof and checkpoint, the exact source delta, and the
unchanged 23-case frozen contract; it authorizes only its recorded producer
source identity and does not change scientific acceptance. The reviewed
anchor-interpolation source change also requires the pinned adaptive source
and its historical snapshot and differential evidence; arbitrary adaptive
changes are rejected. The reviewed archive-sharing refresh also requires the
previous validated storage receipt and writer snapshot, together with the
full-scale synthetic-tail replay, bounded execution and migration controls.
Only the verifier and the pinned sharing writer may differ from that receipt.
The subsequent comparison refresh requires that sharing receipt, the prior
writer snapshot, both verified checkpoint appends and the full-scale
real-history comparison. Other source changes remain outside the receipt.

Slice Four's development loop separates independently derived equation and
application tests from bounded real solver execution. Neither workload
certifies complete CAMB parity. Run from the repository checkout in its
managed environment:

```bash
source .venv/bin/activate
python -m tests.project.lib.scientific_acceptance \
  --development-checks focused
python -m tests.project.lib.scientific_acceptance \
  --development-checks bounded
```

The existing runner selects explicit unittest modules/methods and writes
`development-focused.json` and `development-bounded.json`, with sibling
test logs, under the configured output root's
`ccmbs-acceptance/completion-evidence/` directory. `--evidence-root PATH`
overrides that destination. Reports retain each test's wall time, outcome,
source revision/content identity, compact reference digest, numerical-library
versions, hardware/thread settings, process peak RSS, and observed
parent-process request telemetry. Workers remain covered by their owning
tests; their internal phase counters are not separately instrumented here.
Raw executor phase counters can overlap or exceed request wall time; use
the measured workload/test wall clocks for cost reporting.
Resolving that counter attribution belongs to the production profiling work
in Slice Six. A test failure, skip, expected failure or empty selection fails
the development command. The historical 60/300-second targets remain in
`cost_target_seconds` and `within_cost_target`; exceeding them does not
change test correctness or the CLI exit code. Slow recurring work still
requires profiling without weakening coverage or physical acceptance.
The runner's regression executes both a real passing test over its timing
target and an actual faulty negative control to verify their distinct exits.

### Independent Equations And Negative Controls

With `delta_gamma = 4 Theta_0` and `theta_gamma = 3 k Theta_1`, the
Newtonian continuity equations give
`Theta_0' = -theta_gamma/3 + Phi'` and
`delta_b' = -theta_b + 3 Phi'`. Therefore
`(delta_b - 3 Theta_0)' = theta_gamma - theta_b` for arbitrary `Phi'`.
Equal velocities preserve adiabatic entropy. A negative photon metric term
instead introduces `6 Phi'`, which the independent numerical regression
reproduced before the materializer repair. The convention follows
[Ma and Bertschinger, equations 64, 67 and 98](https://arxiv.org/html/astro-ph/9506072v1).
The leading regular initial series checks the common photon, baryon, and
neutrino density ratios and velocities without copying generated strings.

At every generated scalar integration stage, `Hconf = a H(a)/c` now uses
the declared expansion evaluated at that same scale factor. Mixing it
with a separately differentiated interpolation of `a(eta)` produced a
0.564% disagreement and an artificial superhorizon metric mode. The
stage-identity regression and unchanged ordinary superhorizon metric bound
both pass after the repair. An explicitly declared `Hconf` stays authoritative.

The polarization checks fix the temperature-multipole scale independently:
native CAMB `pi_photon = 4 Theta_2`, `E_2 = 4 e_2`, and hence
`polter = 0.4 Pi` for `Pi = Theta_2 + 6 e_2`.
[CAMB 1.6.0's scalar source](https://github.com/cmbant/CAMB/blob/1.6.0/fortran/equations.f90)
gives `E_source = 3 g Pi / (4 (k chi)^2)`. The frozen native source
agrees at three post-recombination epochs for both selected modes. The
previous generated E source was a factor of four too small. Independently
integrating the angular Thomson term `-g Pi P_2(mu)/2` gives the temperature
terms `g Pi/4 + 3 (g Pi)''/(4 k^2)` when boundary terms vanish. A numerical
Gauss-Legendre angular integral tests that result against the actual compiled
source and radial projection, without reading their coefficients.

The complete workflow exposed two further numerical issues in this surface.
The generated momentum combination substitutes its declared energy
expression before evaluation; subtracting and then adding large metric terms
would erase a small combination at large dynamic range. The independent
momentum source remains separate from this algebraic combination. A large
dynamic-range control detects that
loss without widening the constraint tolerance. The scalar exact-collision
phase ceiling is now 0.1 radians: half-radian Strang steps contaminated the
hierarchy-depth comparison after the E-source normalization repair. A real
split oscillator is compared with its independent coupled matrix exponential,
and the unchanged 1% depth-refinement regression remains in the bounded
workload. These ceilings do not replace independent convergence evidence.

The focused checks also cover exact photon-baryon momentum conservation,
exponential velocity-slip damping, both polarization collision eigenmodes,
spin-2 radial normalization, analytic sine-integral projection and logarithmic
power integration, manufactured RK4 trajectories, and dimensional C/D
conversions. Wrong collision/source signs, phase shifts, localized spikes,
truncated support, wrong covariance permutations, missing spectra, and stale
cache identities have rejecting controls alongside passing controls.

### Compact Independent CAMB Data

`tests/project/fixtures/camb_lcdm_histories.json` freezes CAMB 1.6.0 at
`k = (0.0001, 0.02) Mpc^-1` and
`eta = (1,2,5,10,50,100,200,300,500,1000) Mpc`. The test-owned builder calls
`get_background` and `get_time_evolution` with `lAccuracyBoost=4`, without
computing angular spectra. It records `a`, conformal H, physical H and
redshift, ionization/opacity/visibility, native density/quadrupole/source
histories, exact physical/resolved inputs, gauge and unit maps, and SHA-256.
The massless point has H0=75, ombh2=0.0309375, omch2=0.18, Neff=3,
As=2.1e-9, ns=0.965, YHe=0.245 and tau=0.054. Explicit metadata records
the CAMB temperature, Recfast and tanh reionization defaults. This is the
massless development point, not the fixed massive Planck2018 point.

Named CAMB densities remain in the CDM-comoving synchronous gauge;
`get_time_evolution(frame=...)` transforms symbolic expressions, not those
native named outputs. The fixture compares gauge-invariant baryon/photon
entropy and quadrupoles. Absolute density comparison with Newtonian CCMBS
uses `camb_histories_in_newtonian_gauge` in the test-owned reference helper.
It derives the gauge shift from native CDM velocity, reconstructs both
metric potentials from curvature and Weyl data, and converts velocities and
quadrupoles to the documented state convention. The curvature sign is fixed
by the initial-mode convention, with no amplitude fitting.
A controlled scalar/batch polarization regression supplies independent CAMB
opacity to isolate the collision transition. It retains the same 2%
E-polarization moment bound and rejects the old streaming-only equilibrium
rule. This controlled
thermal input does not certify CCMBS recombination or full native histories.

The two standard reference declarations now explicitly specify tanh
reionization and temperature-derived blackbody photon densities. Independent
background checks compare the complete redshift 0--25 ionization transition
and opacity as well as the drag ruler at both physical points. Equal tau
alone remains insufficient. Other declarations retain their own rate laws.
Selected mode/epoch values are compared directly with frozen data, while
the independent source test evaluates CCMBS expressions on native quadrupoles.
Neither test claims that full CCMBS histories already match CAMB.

Regenerate compact data only by explicit request:

```bash
source .venv/bin/activate
python -m tests.project.lib.scientific_acceptance \
  --freeze-development-reference
```

The recurring reference tests load digest-verified frozen angular spectra
for integrity, unit, and comparator checks. Live angular-reference builder
checks retain their assertions in an explicit non-discovery owner:

```bash
source .venv/bin/activate
python -m unittest tests.project.lib.camb_reference_acceptance -v
```

Other existing physical solver/reference regressions remain in ordinary
discovery. No engine cold-path proof is replaced by fixture integrity.

### Actual Application Composition

The bounded application fixture supplies independently chosen long-form
TE/TT/EE rows, duplicate ells, signed cross power, and a dense covariance
with cross terms. Its hand-computable chi-square is 45.4. The actual
likelihood preserves row/covariance ordering and rejects incomplete requested
spectra or typed numerical failure. A real small free/fixed MCMC pipeline
then consumes those values in summaries, CSV, and a real CMB figure. Its
SNe inputs are small and independent; posterior and Hubble figures are
outside this focused CMB behavior check. The manifest executor calls that
same pipeline and persists model roles and completed sampling provenance;
an early numerical failure produces no successful sampling provenance.
These are controlled application checks, separate from statistical or
scientific acceptance. The shipped Planck wide-table parser/covariance,
reference-manifest mismatch, complete/incomplete lifecycle, GUI/CLI, and
final sampler integration remain open application obligations.

## References
The canonical meanings and target equations above follow the standard
first-order CMB perturbation literature used by CAMB and CLASS:

- Ma and Bertschinger (1995) for scalar Newtonian and synchronous
  perturbation conventions;
- Seljak and Zaldarriaga (1996) for line-of-sight source decomposition;
- Lewis and Challinor (2006) and the CAMB correlation-remapping convention
  for exact curved-sky lensing normalization.

### Explicit Reference Reionization And Radiation

`model_lcdm.yml` and `model_ref_planck2018.yml` declare a smooth tanh
transition in `(1+z)**1.5`, hydrogen redshift width 0.5 and a second helium
transition at redshift 3.5 with width 0.4. The calibrated midpoint is a
physical declaration parameter; calibration solves its declared optical
depth target and retains the resulting value. These assumptions match the
standard Planck reference convention; they do not imply that tanh is a
unique astrophysical prediction of LambdaCDM. See
[Planck 2018 VI](https://doi.org/10.1051/0004-6361/201833910).

The generic `background.reionization.quantities.electron_fraction`
expression declares total electrons per hydrogen nucleus, including the
provided `x_e_floor`. It must stay between that recombination floor and
full hydrogen/helium ionization. It is mutually exclusive with ionization
rates. Rate-based collapse-source models continue through their physical
rate equations. CCMBS never chooses between these laws from a model label
or agreement with reference spectra.

The standard models remove the independent photon-density parameter and
fix `Tcmb_K=2.7255`. Their shared distance, sound-horizon and CMB backgrounds
all derive `Omega_gamma` using the same blackbody coefficient:
`Omega_gamma*h**2 = 2.472975328714087e-5*(Tcmb_K/2.7255)**4`.
The coefficient follows from Planck's law and SI constants:
`rho_gamma = pi**2*k_B**4*T**4/(15*hbar**3*c**5)` and
`rho_crit = 3*H0_SI**2/(8*pi*G)`. The reference helper accepts an explicit
CAMB temperature so alternative temperatures cannot silently use its default.
Both models select `geometry: cmb.background`; `model_coder.py` binds their
H(z), distances, recombination ruler, drag ruler and drag redshift to the same
native background. Independent recombination-redshift fit parameters and
separate approximate distance/sound-horizon formulas are removed.

### Native Coupled Atomic And Thermal Histories

`background.recombination.prescription: effective_three_level` selects a
native H/He effective atom with coupled gas-temperature evolution. Its
case-B rates, line escape, hydrogen continuum absorption, helium triplet
channel and Compton heat exchange follow the effective prescriptions of
[Seager, Sasselov and Scott (1999)](https://doi.org/10.1086/312250) and
[Wong, Moss and Scott (2008)](https://arxiv.org/abs/0711.1357), including
the RECFAST 1.5.2 hydrogen escape corrections. This is an explicit physical
approximation, not a model-name dispatch or an external solver call.
Hydrogen number density uses the atomic hydrogen mass; the helium number
ratio includes the helium/hydrogen mass ratio. A temperature-defined early
surface joins Saha helium to coupled neutral/singly-ionized evolution.
The ODE retains matter temperature and rejects nonfinite or unphysical
solutions. Generic roles and explicit custom-rate prescriptions remain
supported and cannot be mixed ambiguously with this prescription.

The two native reference backgrounds are independently checked against CAMB
for expansion, conformal time, ionization, opacity, visibility, matter
temperature and rulers, including a doubled native background grid.
Gas-temperature controls separately test Compton equilibrium and exact
adiabatic cooling, with a zero-scattering negative control.

### Bounded Native Component Acceptance

Generated velocity-isocurvature density seeds use the independently measured
Einstein momentum source. The evolved metric equation cannot supply this
initial density without a circular dependency. Initial-state controls check
all five scalar families in Newtonian, synchronous and invariant gauges,
with and without massive neutrinos, starting without provisional states.
`contracts_audit.py` calls the same generated source-graph validator as the
runtime; missing energy inputs are rejected by both. Massive-neutrino
velocity and shear regressions independently integrate the q stress tensor
and normalize by rho plus pressure across relativistic and cold epochs.

Run the actual hierarchy/source boundary with matched native atomic and
expansion histories for LCDM and Planck, without angular spectra:

```bash
source .venv/bin/activate
python -m tests.project.lib.native_history_acceptance \
  --refine --output ../ccmbs-native-components.json
```

Choose an output path outside the checkout. The sample sibling path is
explicit; no machine-specific output location is assumed. This command
compares both metric potentials, baryon/CDM density and velocity, photon
monopole/quadrupole, E quadrupole, the physically active neutrino density,
E and Weyl sources, and native temperature monopole, quadrupole, Doppler
and ISW terms. CAMB's massive density is transformed with its independent
background equation of state; inactive massless density is not certified.
The curvature sign is fixed, with no fitted amplitude. Weyl derivatives
and native E-source normalization supply independent source checks.

Comparison uses k=0.0001 and 0.02 Mpc^-1 at 105 epochs through eta=1100 Mpc.
The real solver integrates its regular early prefix and continues past the
last comparison epoch; only this test's late-time domain ends at 1250 Mpc.
Its equations, collision operators and metric histories remain native.
A 2% peak-normalized component bound and 0.5% measured refinement bound
are fixed; costs are telemetry. Finer temporal and hierarchy controls are
checked against the same physical inputs. Both source identity and runner
hash are retained, and source changes during the measurement reject it.
Missing arrays, nonfinite values, narrow spikes and forged error summaries
have independent rejecting controls. Component acceptance is explicitly
separate from full scientific acceptance and remains outside discovery.
