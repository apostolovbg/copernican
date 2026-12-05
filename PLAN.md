# Development Plan
**Doc ID:** PLAN
**Doc Type:** plan
**Project Version:** 12.0.26
**Project Stage:** stable
**Maintenance Stance:** active
**Compatibility Policy:** forward-only
**Versioning Mode:** versioned
**Last Updated:** 2026-12-05
**DevCovenant Version:** 1.0.1b6

<!-- DEVCOV:BEGIN -->
This opening section is managed by DevCovenant.
Use `PLAN.md` to track active implementation work below this block.
<!-- DEVCOV:END -->

## Overview

**Goal:** Complete CCMBS as Copernican's ordinary production CMB engine:
complete theories expressible by the declaration grammar execute their own
physics, numerical resolution is selected and justified by the engine, and
independent comparisons demonstrate correctness. Deliver the surrounding
application with consistent SNe/BAO/CMB likelihoods, model comparisons,
samplers, GUI/CLI behavior, plots, exports, and reproducible evidence.

The final demonstration compares the free LCDM control with the fixed
Planck2018 reference using **5 burn-in and 10 production steps**. CAMB parity
means comparing each CCMBS physical point with its own matched independent
CAMB calculation. It does not mean forcing the free and fixed models to have
identical spectra. The human's later scientific campaigns and posterior
convergence studies remain separate from bounded engine acceptance.

This roadmap replaces the preceding nine-slice plan. Completed Slices One,
Two, and Three are preserved, including the human's confirmation that Slice
Three is complete. Their useful code, numerical regressions, and ownership
boundaries remain the starting point. They do not establish CAMB parity.
Historical plans and evidence remain in Git and CHANGELOG.md. Unpushed
experiments on another machine are not part of this accepted baseline.

**Current state:** Slices One through Five are complete. Their closure
records identify the successful human workflows and tested states. The
repaired Slice Six full workflow passed on 2026-11-08 (1144 tests; 5978.307
seconds), and the human confirmed gate closure. Its ordinary angular
acceptance cost remains unresolved. Slice Seven is in progress. Its Planck
reference mismatch has been independently checked and explicitly repaired;
actual angular parity and the complete durable case matrix remain open.
Slices Eight through Eleven remain pending. Implementation proceeds one
explicitly authorized slice at a time. A green policy gate, a generated report,
or a successful mock cannot close a physical acceptance requirement.

## Execution principles

1. One public production solver, `ccmbs`, evaluates the declared graph. CAMB
   is an independent test reference only. No reference spectra, empirical
   amplitude/phase fits, smoothing, clipping, or surrogate theories repair
   production output.
2. Universality means every complete declaration within the supported grammar
   follows the same engine contract. No model-name dispatch, privileged LCDM
   path, hidden standard-cosmology physics, or numerical recipes in YAML.
   Missing compiler/runtime capability for valid mathematics is engine work;
   malformed mathematics and a theory that explicitly declares no observable
   remain distinct cases.
3. Models own equations, species/distributions, interactions, gauges, initial
   and boundary data, physical domains, and observables. The engine owns
   grids, hierarchy depths, integration starts, step sizes, tolerances,
   quadrature, refinement, and hardware choice. Initial heuristic estimates
   must earn acceptance through measurements or validated bounds.
4. Preserve the completed numerical safeguards: distinct nested refinement,
   measured phase spacing, independently evolved histories, explicit neutrino
   inputs, typed numerical failures, and incomplete sampler timeout semantics.
   A numerical algorithm may change only with direct equivalence/refinement
   tests and fresh affected acceptance evidence.
5. Repair the earliest failing physical or numerical owner. Background errors
   are not projection corrections; equation errors are not tolerance changes.
   Derive sign, gauge, unit, and normalization expectations independently of
   the implementation under test.
6. Keep Slice Three's one-way boundaries. Physics owns physical evolution and
   sources; numerical execution owns planning, quadrature, reuse, and work;
   diagnostics measure completed products; evidence serializes and verifies
   them. Public orchestration composes these owners. Do not restart the
   architecture, grow another monolith, or add a certification framework.
7. A production result contains every requested accepted surface or a typed
   failure with usable context and failed products. Finite arrays, physical
   zeros, unsupported labels, and status strings are not substitutes for
   mathematical or numerical evidence.
8. Ordinary explicit ell requests use production planning. Bounded diagnostic
   overrides are useful component probes, visibly classified as diagnostic.
   They cannot certify the ordinary route or enter likelihoods unnoticed.
9. Preserve the scalar CPU correctness reference. Optimize measured kernels,
   schedules, memory, and compatible work before adding devices or
   dependencies. No accelerator is required by this roadmap.
10. Keep the scope of each slice explicit. No unrelated cleanup, version
    bumps, dependency changes, CI workarounds, blanket test suppression, or
    metadata changes to obtain a pass. Keep forward-only contracts and repair
    generated artifacts through their owning sources.

## Starting findings and regression obligations

These are concrete investigation inputs, not claims that every root cause is
already understood. Reproduce against the current source before repairing.

* **Physics identity (reproduced and repaired in Slice Four):** the starting
  generated photon monopole RHS used `-Phi_tau`,
  while baryon and neutrino continuity use positive metric derivatives.
  With the documented variables and equal photon/baryon velocities, the
  declared equations give `(delta_b - 3*Theta_gamma0)' = 6*Phi'`. Establish
  the independent continuity/entropy invariant and repair the owning
  materializer, comments, documentation, and regression together.
* **Reference matching:** the starting LCDM declarations specified a
  collapse-source reionization history; CAMB 1.6.0 uses tanh. Slice Five now
  explicitly declares tanh for the two standard reference models and tests
  their full late ionization histories. Equal `tau` alone is insufficient.
* **Parameter consistency:** audit distance/sound-horizon and CMB background
  uses of shared parameters, including photon density, temperature, matter,
  neutrino bookkeeping, and recombination versus drag endpoints. Preserve
  intended theory semantics and make accidental inconsistencies explicit.
* **Work growth:** the radial-phase rule at ell 2500 implies approximately
  9,600 base k nodes before production doubling. Sparse output ell values do
  not remove those evolution modes. This is a formula-derived estimate, not
  a measured runtime or a justified minimum for every future algorithm.
* **Repeated work:** outer k refinement re-enters execution with internal
  checks. Adaptive production controls disable transfer-cache reuse, and
  source histories have a 1,024-entry/128 MiB cache. Measure actual reuse and
  recomputation; do not assume matching nodes survived or remained reusable.
* **Diagnostic fidelity (reproduced and repaired in Slice Four):** diagnostic
  collection implicitly selected a different integration method. Integration
  choice is now explicit, and independent refined RK/BDF prefixes exercise
  the small-state error control. Preserve ordinary-route regressions beside
  diagnostic comparisons; neither alone establishes full physical parity.
* **Acceptance coverage:** the existing fixed-LCDM `--output` command targets
  the historical sparse-only request. The graph regression stops at ell 100,
  supplies numerical overrides, compares a model with itself, and deletes
  its outer artifact directory. Neither closes the new acceptance contract.
* **Application coverage:** the shipped Planck parser keeps the TT covariance
  block, and the wide-table CMB likelihood selects TT while post-processing
  also discovers TE/EE. The manifest named `reference_planck2018.yml` selects
  TORG. Fix these inconsistencies in the owning application slice; a graph
  label or filename is not proof of the underlying likelihood or model pair.
* **Behavioral coverage:** direct run-pipeline tests check imports/callables,
  while executor tests mock that pipeline. Add bounded behavioral coverage
  for the actual shared application path, with independently controlled data.
* **Evidence freshness:** completion identity currently includes broad app
  and test sources. Record which changes invalidate physical products,
  comparisons, or rendering; whole-repository provenance must remain honest
  without forcing unrelated consumers to repeat identical physical work.

The preceding plan records an ordinary low-ell LCDM rejection in 252.256
seconds and a bounded graph test in 691.749 seconds. Its full-suite baseline
was about 56 minutes. These are historical observations, not current
benchmarks, accepted spectra, or acceptable development-loop targets.

### Bundled-model and convention investigation (2026-11-10)

A read-only initial-point screen compared the distance-route expansion with
CCMBS for every bundled model. The table reports
`100 * (H_CMB / H_distance - 1)` in percent at the stated redshifts:

| Model | z = 2 | z = 1100 |
| --- | ---: | ---: |
| LCDM | 0.000 | 0.000 |
| Planck2018ref | 0.000 | 0.000 |
| LCDM+Mnu | -0.014 | -1.293 |
| wCDM | -0.013 | -0.955 |
| w0wa | -0.013 | -0.955 |
| QAUC | -0.197 | -31.657 |
| QRSF | -0.025 | -14.063 |
| TOG | -0.021 | +0.357 |
| TORG | +0.813 | +0.130 |
| USMF2 | 0.000 | 0.000 |

These are diagnostic values at selected points, not an independent proof of
any model or a completed parameter-space or perturbation-equation audit.
LCDM and Planck2018ref partly share the background route, so agreement there
is not independent evidence. Trace every discrepancy to its intended theory
before choosing an owner or prescribing a correction.

Additional bounded checks identified the following obligations:

* QAUC's sampled total radiation changes its distance expansion but not its
  CMB expansion. Changing its declared recombination redshift changed its BAO
  sound horizon but not the CMB visibility peak. A bounded background check
  also found different sound horizons at the same recombination endpoint;
  establish intended parameter semantics and convergence before correction.
* TORG permits a total radiation density below its photon contribution, while
  its CMB residual is clipped to zero. One allowed point differed by about
  35% in expansion at z=1100. Its BAO and CMB sound-speed equations also use
  different radiation inputs. Establish the theory and valid domain rather
  than silently clipping or applying an arbitrary universal constraint.
* wCDM and w0wa allow curvature, but their generated BAO and luminosity
  distances use a radial integral as the transverse distance. At z=2 and
  Omega_k=0.1 the diagnostic discrepancy was about 2%; verify the intended
  geometry independently and repair the owning distance route.
* LCDM+Mnu's zero and 1e-8 eV neutrino mass cases differed in expansion by
  about 0.84% at z=1100. Audit the shared massive and massless normalization
  paths and the other declarations using them. A finite-result test alone
  does not establish continuity.
* Consistently renaming QRSF normalization symbols changed the q-resolved
  background. Replace name-dependent physics with declared dependencies.
  A valid phase-space temperature symbol in `model_parameters` compiled but
  was unavailable during background evaluation; propagate it consistently.
* The observable path currently uses a power-law primordial spectrum. Review
  what the convention can express without assuming this suffices for every
  intended theory. A necessary convention change requires the human's explicit
  decision before implementation.

Do not infer that independent photon density and temperature are always wrong
or replace each theory's physics with LCDM. Slice Seven repairs the affecting
comparable-case prerequisites; Slice Eight owns the full corpus and
convention review before the universal execution work in Slice Nine.

## Test workloads and practical cost contract

The deterministic forward solver and the stochastic sampler need different
proofs. A full chain is unnecessary to detect a continuity error, a bad
collision block, an incorrect likelihood vector, or a stale numerical cache.
Use the following workloads, each with an explicit claim and reproducible
command. Extend existing test owners and the existing acceptance runner.

| Workload | Required evidence | Historical cost target |
| --- | --- | --- |
| Focused development | Independent math and app behavior | 60 s |
| Bounded real physics | Histories, kernels, refinement | 5 min |
| Ordinary discovery | Broad tests and production smoke | 15 min |
| Cold LCDM acceptance | Full frozen physical parity request | 15 min |
| Cold Planck acceptance | Matched massive-neutrino point | 30 min |

The human has relaxed fixed time limits while retaining the requirement for
reasonable execution times. The numbers above preserve the original
reference-machine optimization targets, not active deadlines or scientific
validity cutoffs. Record hardware, interpreter, numerical libraries, thread
settings, cold/warm state, per-test and per-phase timings, peak memory when
material, and actual evolved/projected work. Estimate remaining cases from
measured component work before launching them; identify the estimate's scope
and uncertainty instead of promising an unmeasured total runtime.

Correctness and performance have separate outcomes. Passing a clock cannot
excuse a failed assertion; exceeding an old target cannot reject valid
physics or alone prevent slice closure. Unreasonable recurring cost still
requires profiling and a repair in its owning slice. Do not repeatedly
launch a multi-hour matrix to discover the same early defect. Preserve
negative controls, independent cold/refinement work, and all physical and
numerical thresholds while removing demonstrated duplicate work.

Slice Five removed the development runner's time-only failure: passing tests
return success even above the historical 60/300-second targets. Actual
failures, skips, empty selections and rejecting controls retain their
semantics, while timing remains telemetry. Its tests and documentation now
agree with that behavior.
Slice Six owns measured solver/suite performance improvements; Slice Ten
verifies final application and suite cost. A completed Slice Four does not
claim that the full discovery suite is already reasonably fast on Intel.

Ordinary discovery must keep real solver composition and adversarial coverage.
Scientific acceptance remains explicit and outside `devcovenant run` and
ordinary unittest discovery. Keep expensive exact cases in their explicit
execution owners, retaining assertions, commands and actual current evidence.
Do not hide
hard cases with skip flags or replace every physical test with mocks. Freeze
independently generated, versioned, digest-verified CAMB products for recurring
comparisons; regenerate them explicitly when their physical/reference inputs
change, not on every test run.

Use small independent synthetic observations and the existing synthetic solver
for application dispatch, row ordering, failures, and output tests. Such tests
prove application behavior, never physical parity. Analytic/manufactured
solutions and frozen independent histories supply physical truth for bounded
component tests. Include negative controls that expose wrong signs, shifted
phases, source spikes, missed tails, and invalid reuse.

## Scientific acceptance contract

### Required physical cases

Retain the existing 23-case inventory: 17 bundled physical points and six
auxiliary declarations. The tracked
`tests/project/fixtures/ccmbs_completion_contract.json` owns the frozen exact
requests, reference identities, windows, surfaces, and applicability. Extend
existing diagnostics and readers to execute that contract; do not add a
parallel report system or silently rebaseline its hashes.

| Declaration | Required points and proof |
| --- | --- |
| `model_lcdm.yml` | Initial, As multiplied by 1.1; CAMB and real graph |
| `model_ref_planck2018.yml` | Fixed initial point; CAMB and real graph |
| `model_lcdm_mnu.yml` | Initial 0.25 eV; 0, 0.06, 0.50 eV; CAMB and q |
| `model_wcdm.yml` | Initial and w=-0.9; CAMB and common limits |
| `model_w0wa.yml` | Initial, (-0.9,0), (-1,0.2); CAMB and common limits |
| `model_qauc.yml` | Declared attractor/normalization invariants |
| `model_qrsf.yml` | Declared baryon-locked density/momentum/Euler laws |
| `model_tog.yml` | Declared temporal normalization and early limits |
| `model_torg.yml` | Declared relational sources and photon drag |
| `model_usmf2.yml` | Shrink-field dynamics, constraints, physical limits |

The six auxiliary cases cover an unrelated name, changed recombination and
opacity, an extra fluid/interaction, and nonzero vector, tensor, and lensing
paths. A rename alone proves name independence. An extra-fluid test must
actually change the physical state/equations. Scalar zeros cannot certify
nonzero sectors. Malformed, singular, contradictory, and non-finite inputs
need separate negative tests and cannot substitute for valid execution.

Enumerate every declaration's sectors and observables before execution.
Retain TT, TE, EE, BB, PP, TP, EP, lensed products, and sector totals wherever
applicable. No undeclared surface is invented; no required surface silently
disappears. Preserve exact ell ordering, duplicates, units, signs, physical
zeros, and non-applicability reasons through all consumers.

### Matched independent physics and metrics

Freeze complete reference identities before inspecting residuals: parameters
and resolved defaults, density closure, mass counts and distributions,
primordial conventions, recombination, reionization, gauge transformations,
source definitions, temperature, units, sectors, and lensing. Assert resolved
massless CAMB defaults for the massless LCDM point. Compare physical histories
quantitatively, not only parameter maps or class names.

If a standard reference and a declaration describe different physical
histories, locate and resolve the difference explicitly. Match the reference
to the declared physics where supported, or correct a demonstrated declaration
error with its derivation. Do not silently replace a theory's law, use an
unmatched reference, relax the metric, or call an engine defect unavailable.

Preserve the per-surface ceilings below, in both raw C_ell and public D_ell.
Use the existing independent dimensional conversion; never fit amplitudes or
phases before deciding parity.

| Surface | Relative ceiling |
| --- | --- |
| TT, EE, BB, lensed TT, lensed EE | 2% |
| TE, PP, lensed TE | 3% |
| TP, EP, lensed BB | 5% |

Cross absolute allowances remain 0.001 times the square root of the matching
reference auto-spectrum product plus 64 binary64 epsilons of that surface.
Auto floors use that surface's scale; exactly zero BB keeps a zero floor.
Retain sign/zero-crossing checks separately. Independent C/D conversion must
agree within 1e-10 relative error. No unlisted applicable surface has an
implicit pass; define its independent metric before viewing its residuals.

Keep sparse anchors `(2,20,100,200,500,800,1200,1500,2000,2500)` plus the
reference-selected unit-spaced windows within eight multipoles of the first
three TT peaks/troughs, EE peaks, and TE zero crossings above ell 50. Retain
damping windows 1988-2012 and 2480-2500 and a maximum feature displacement of
two multipoles. Assess locations, amplitudes, damping, and unexplained spikes
from raw arrays before plotting. Sparse anchors alone do not prove shape.

### Numerical acceptance and reuse

Preserve the combined 0.5% observable numerical-error budget. Allocate it
across applicable background, q/support, hierarchy, evolution/start/coupling,
source representation, k/projection, endpoint, and lensing axes. Do not add
unrelated dimensionless history errors and call the sum an observable bound.
Different local tolerances require a validated propagation bound or an
independent comparison showing their combined observable effect.

Each axis needs independent measured refinement or a validated bound with
assumptions, applicability domain, and negative controls. Counts, floors,
finite values, and metadata labels alone cannot establish acceptance. Resolve
between-anchor features and near-zero behavior, actual background/interaction
features, thermal tails, and physical integration endpoints.

Independently evolve histories when measuring evolution error. Measure source
interpolation with that evolution held fixed. Refine k and eta calculations
materially after all floors; changing a nominal count is insufficient. Keep
both products, grids, weights, identities, errors, and actual new work.
Finer quadrature on a fixed interval does not prove adequate interval support.

Separate the resolution needed for physical source evolution from the
resolution needed for oscillatory projection if measurements justify that
algorithm. Every interpolated/approximated product needs its own error check,
new independent physical samples where necessary, and ordinary-route parity.
Never cap a phase grid or reuse interpolation as independent evolution proof.

Reuse only products with matching actual dependencies: declaration, physical
point, parameter dependencies, request, resolved numerical contract, grids,
solver/backend, and source implementation. Structural compilation, background,
source histories, transfers, complete spectra, and acceptance decisions have
different dependency sets. A nearby parameter point cannot borrow a numerical
certificate. Primordial-only changes may reuse evolution only when the
compiled dependencies prove independence; their spectra and decisions remain
point-specific.

Keep cold, valid-warm, invalid-reuse, exact-repeat, request-subset, and ordered
scalar/batch tests. Independent refinement must retain new work; a verified
exact hit reports no new evolution/projection. Keep a demonstrated cold solve
for every required physical execution path and regenerate affected evidence
after relevant changes. Do not require a new cold solve for each plot panel.

### Persistent evidence and selective revalidation

Use the existing diagnostics, acceptance runner, writers/readers, and one
persistent location under the configured output root:
`ccmbs-acceptance/completion-evidence/`. Retain compact reference fixtures
under the existing test-fixture conventions. Manifests use relative artifact
paths; tracked files contain no machine-local absolute paths.

Each attempt records its source and physical identity, request, outcome and
actual spectra when available. Unsuccessful attempts normally remove their
observation payloads and mark those artifacts unavailable. Explicit diagnostic
retention is bounded; an integrity hash without its payload is not retained
scientific evidence. A subsequent attempt finishes cleanup for abandoned
producers without touching a live producer.

An ordinary completion-point attempt limits retained observation arrays to
1024 MiB by default. Compact native observations keep three evolution grids,
source histories and controls, but cannot independently verify omitted native
states. Full native diagnostic histories and one checkpoint-only restart are
separate opt-ins. The checkpoint retains its exact trajectory prefix; other
work is recomputed. Its identity must match, and temporary full-state mappings
or checkpoint payloads can still be large. Accepted scientific evidence must
still satisfy every existing requirement above; an omitted observation or
matching digest does not replace it.

The 2026-12-03 cleanup removed superseded unsuccessful-attempt payloads and
retained their reports and per-attempt removal records. It preserved three
full diagnostic captures, the latest WCDM restart prefix, and the historical
files required by its existing provenance checks. The prefix has 124515 of
747587 weighted work units and was restored after cleanup. Resuming it under
later source changes requires a reviewed continuity transition. The retained
reports and checks do not establish numerical or scientific acceptance.

Record whole-checkout provenance and the dependency identity of each product.
A rendering-only change requires fresh consumer verification; it does not
justify repeating unchanged physical evolution. A changed equation, plan,
background, reference, or metric invalidates all dependent products/decisions.
Implement and test that dependency distinction before relying on it. Never
rewrite an old artifact's identity to claim execution on changed physics.

Persist one completed case at a time with explicit missing/failed/stale
states. Resume only validated unaffected work. After producer exit and normal
test cleanup, reload actual graphs and numerical payloads in a separate
process; reject missing files, tampering, escaped paths, and disconnected
hashes. Successful report generation or verification is distinct from an
accepted scientific result.

## Workflow and closure

Follow AGENTS.md and the active slice. Use the existing branch and managed
`.venv`; do not recreate or upgrade it. Read current repository instructions
again after a repository switch. Inspect a dirty worktree once, preserve
existing work, and keep changes scoped to the authorized slice. Review any
imported staged experiment against its actual diff and evidence first.

Open before edits:

```bash
source .venv/bin/activate && python -m devcovenant gate --open
```

Run the focused tests and actual calculations required by that slice, inspect
summary/tail/log artifacts, and repair blockers in their owning source. Then:

```bash
source .venv/bin/activate && python -m devcovenant gate --verify
```

Stage all completed slice changes and hand off with the gate open. In this
working arrangement the human runs `devcovenant run`; do not run or close it
on the human's behalf without instruction. A subsequent close requires the
fresh successful workflow evidence. Never commit, push, run
`devcovenant check --nofix`, or launch the final demonstration without explicit
instruction for that action.

Record exact focused commands, measured results/costs, artifact identities,
and outstanding human workflow confirmation under the active slice. A slice
may be implementation-complete while awaiting that confirmation. Close it
only when its stated behavioral/scientific conditions and workflow evidence
are satisfied. Do not close an expensive physical obligation with command
wiring or transfer it to the human's later scientific campaign.

A new blocker belongs to the earliest unmet obligation it violates. Later
changes reopen affected earlier evidence rather than repeating unrelated
work. No automated stage may quietly expand to the entire observational
campaign. The 2026-10-21 amendment records the already tested Slice Four
implementation and reconciles the remaining roadmap. It changes no engine,
test, reference, metric, or acceptance payload; its policy verification is
separate from the successful implementation workflow recorded below.

## Preserved completed foundation

### Slice One - executable completion contract

**Status:** complete, carried forward.

Keep the frozen 23-case inventory, independent reference conventions, exact
windows/metrics, persistent-evidence contract, and rejection of missing,
synthetic, stale, or tampered evidence. The recorded low-ell rejection is a
baseline, not accepted physics. Reuse current independent references when
their identities still match.

### Slice Two - automatic numerical acceptance

**Status:** complete, carried forward.

Preserve independently evolved history comparisons, source sign/spike
controls, q and hierarchy checks, endpoint coverage, meaningful nested grids,
measured work, and request-subset regressions. New algorithms must satisfy
those behaviors and the combined observable-error budget; do not restart the
slice or assume a passing regression certifies all unseen declarations.

### Slice Three - solver and test ownership

**Status:** complete, as confirmed by the human.

Keep the extracted physics, numerical, diagnostics, and evidence owners,
behavior-named tests, public composition boundary, and identity-safe reuse.
Its ordinary graph evidence preserves behavior but is not quantitative CAMB
parity. Further changes repair measured defects in those owners, without a
second architecture rewrite.

## Slice Four - establish independent, practical development checks

**Status:** complete, closed on 2026-10-21 after the human's successful
full workflow and gate close. **Entry:** the completed foundation above.
Slice Five has not started. The dated follow-ups retain rejected attempts,
their repairs, focused evidence, and the final successful closure record.

**Owners:** `perturbation_contract.py`, direct runtime test owners,
`tests/project/lib/camb_reference.py`, the existing synthetic fixture,
application tests, and the existing scientific acceptance runner.

**Work:**

1. Map every starting finding and acceptance obligation to a behavior-named
   test and source owner. Inspect other-machine staged work if supplied;
   preserve useful repairs only after reproducing their intended behavior.
2. Establish independently derived continuity/adiabatic-entropy, gauge/sign,
   initial-series, collision conservation/damping, polarization-normalization,
   and unit-conversion regressions. Reproduce the photon metric inconsistency
   and repair its source plus aligned comments/docstrings/docs. Expectations
   must not simply copy strings or formulas from the implementation.
3. Add analytic/manufactured small real evolution and projection cases, with
   corrupted-sign, shifted-phase, spike, tail, and cache negative controls.
   Keep equation correctness distinct from the solver's own residual checks.
4. Freeze compact independent CAMB background/history data with explicit
   gauge, variable, normalization, version, physical-input, and digest maps.
   Compare selected k modes and epochs directly; recurring tests do not
   regenerate full CAMB spectra. Retain an explicit regeneration path.
5. Add actual bounded application behavior tests using independent small
   observations and controlled solver outputs: model roles, covariance row
   order/cross terms, complete requested spectra, typed failures, fixed/free
   dispatch, summary/CSV/plot consumption, and manifest outcome. Keep parser
   trust/hash tests separate from large covariance inversions and sampling.
   Use supported explicit spectrum tables for this initial application
   surface; reproduce and repair the shipped wide-table defect together in
   Slice Ten. Do not leave intentionally failing discovery tests between
   slices.
6. Give each workload above an exact reproducible test command by selecting
   existing modules/methods and moving expensive assertions to their owning
   focused modules where necessary. Measure per-test costs before and after;
   remove demonstrated duplicate work without dropping physical coverage.

**Focused owners:** `test_perturbation_contract`, `test_cmb_output`,
`runtime.test_collisions`, `runtime.test_evolution`,
`runtime.test_mode_evolution`, `runtime.test_spectrum_projection`,
`test_run_pipeline`, `test_run_executor`, `test_likelihoods`,
`test_sampler_mcmc`, and `tests.project.lib.test_camb_reference`.
Select methods explicitly when a broad module still includes costly solves.

**Closure:** independent negative controls detect the named defects; their
resolved controls pass; the photon inconsistency has a derived repair; actual
application composition is covered; and focused/bounded commands retain
their passing behavioral evidence and measured hardware-specific costs.
The successful full-suite run and gate close are recorded below. Historical
time targets are no longer hard closure limits. This slice establishes the
development checks; final CAMB parity and production/suite performance remain
explicit later obligations.

### Slice Four findings, source owners, and acceptance mapping

No other-machine staged experiments were supplied. Changes were derived
from the current checkout and independently reproduced failures. The named
tests below exist in their indicated owners; pending scientific execution
remains assigned to its original later slice.

1. **Continuity, initial data, and gauge/sign.**
   `perturbation_contract.py` owns the repaired photon monopole sign.
   `test_perturbation_contract` checks
   `test_photon_baryon_adiabatic_entropy_has_no_metric_source` and
   `test_adiabatic_initial_series_has_common_density_and_velocity` against
   independent continuity/regular-series expectations. The wrong sign
   generates `6 Phi'` in adiabatic entropy. Real manufactured RK4 evolution
   in `runtime.test_evolution` rejects a flipped metric drive and shifted
   oscillator phase. `runtime.test_mode_evolution` checks
   `test_generated_stage_hubble_rate_matches_declared_expansion`.
   The generated stage background mixed declared H(a) with a different
   interpolated Hconf; its 0.00563949 inconsistency is now below 1e-12.
   The ordinary superhorizon bound and
   `test_declared_scalar_hierarchy_synchronous_matches_newtonian` pass
   unchanged. `runtime/mode_evolution.py` owns that stage repair.
2. **Collision conservation, damping, and polarization normalization.**
   `runtime.test_collisions` checks
   `test_scalar_thomson_action_conserves_momentum_and_damps_slip` against
   analytic total momentum, exponential slip, and both quadrupole
   eigenmodes, with a reversed-sign negative control. Existing vector
   momentum/damping controls remain in `test_perturbation_contract`.
   `test_polarization_source_matches_frozen_camb_normalization` and
   `runtime.test_spectrum_projection`'s
   `test_integrated_temperature_quadrupole_matches_angular_thomson_source`
   independently reproduced a factor-of-four source deficit. The owning
   materializer now uses 1/4 and 3/4 for temperature and 3/4 for E with
   temperature-normalized Pi. `diagnostics.py`'s closure audit and its
   regression use the same corrected convention. The angular integral,
   native CAMB source, spin-2 kernel, and dimensional checks are independent
   of that audit. Derivations and primary references are in
   `copernican/docs/cmb_solver.md`, under Development Checks.
3. **Reference matching and shared physical parameters.**
   `tests/project/lib/camb_reference.py` owns the new compact fixture's
   exact massless inputs, native gauge/normalization, thermal histories,
   and digest.
   `test_selected_modes_match_frozen_histories_without_angular_spectra`
   compares selected modes/epochs directly, while the source test above
   evaluates actual CCMBS expressions on frozen native quadrupoles.
   `test_fixed_lcdm_parity_rejects_mismatched_physical_inputs` and
   `test_fixed_lcdm_parity_rejects_massive_camb_defaults` reject mismatched
   parameter/default controls. They do not prove matched thermal histories.
   Collapse-source versus tanh reionization, absolute common-gauge histories,
   and temperature/density/neutrino consistency remain Slice Five work in
   model declarations, adapter/compiler, and `runtime/background.py`.
   Existing owner regressions include
   `test_lcdm_declared_cmb_uses_derived_photon_density`,
   `test_planck_reference_separates_cdm_and_massive_neutrinos`,
   `test_sound_horizon_uses_supplied_hubble_curve`, and
   `test_bao_sound_horizon_uses_drag_epoch_helper`. Slice Five must add
   physically matched quantitative comparisons, including drag endpoints;
   these contract tests do not close that obligation.
4. **Analytic projection, source features, support, and units.**
   `runtime/spectrum_projection.py`, `background.py`, and the generated
   sources are exercised by `runtime.test_spectrum_projection`: the
   sine-integral j0 projection, direct angular Thomson integral, spin-2
   origin limit, and constant-transfer logarithmic support integral.
   Wrong signs, a localized spike, and a missing integration tail reject.
   `test_cmb_output`'s
   `test_public_units_follow_temperature_and_potential_dimensions` uses
   independently dimensional TT/TE/EE/BB, PP and TP/EP C/D factors,
   preserving duplicates/order. No amplitude or phase fit decides parity.
5. **Automatic resolution, work growth, and numerical error.**
   The adaptive/convergence owners remain responsible for the 0.5%
   observable budget, physical tails, hierarchy, evolution/start/coupling,
   source representation, k/eta grids, endpoints, and lensing.
   `runtime.test_adaptive` checks
   `test_nested_phase_grid_refines_measured_spacing_after_count_floor`,
   `test_phase_requirements_report_uncapped_physical_resolution`,
   `test_history_convergence_rejects_spikes_between_named_anchors`, and
   `test_history_convergence_rejects_resolved_sign_reversal`.
   `runtime.test_convergence` checks
   `test_q_bound_measures_count_and_both_thermal_tails`,
   `test_q_bound_rejects_insufficient_support`, and
   `test_hierarchy_bound_requires_assumptions_domain_and_error`.
   These now run in the cheap focused command. Actual combined observable
   bounds, radial work growth, and practical cold production resolution
   remain Slice Six work, with real parity evidence in Slice Seven.
6. **Repeated work, exact identities, and diagnostic fidelity.**
   `runtime.test_cache` checks dependency separation, parameter invalidation,
   request accounting, and deterministic warm metrics. The bounded command
   runs `test_declared_spectrum_cache_identity_covers_runtime_inputs`,
   `test_runtime_cache_state_requires_matching_request_shape`, and
   `test_batched_declared_evolution_matches_scalar_modes` in `test_cmb`.
   Its real scalar gauge, metric, and vector refinement cases preserve
   ordinary-route coverage alongside analytic probes. Production histories,
   planner and cache owners still owe measured cold/warm/subset reuse,
   independent new refinement work, and pressure/chunking behavior in
   Slice Six. The October 20-21 follow-up also covers explicit diagnostic
   integration, tiny-state scaling, batch damping writeback, compatible
   schedules, once-only evolution, and refined RK/BDF physical prefixes.
   Reports retain raw executor counters; some projection phase
   counters exceed request wall time. Correct counter attribution belongs
   to Slice Six profiling. Measure workload/test wall costs independently;
   raw counters alone cannot establish either practical cost or correctness.
7. **Exact inventory, surfaces, metrics, and sparse/dense acceptance.**
   `test_diagnostics.CompletionContractTestCase` checks
   `test_frozen_case_inventory_includes_physical_response_points`,
   `test_completion_rejects_synthetic_missing_stale_and_unresolved_rows`,
   `test_surface_metric_rejects_sign_spikes_and_bad_conversion`, and
   `test_raw_units_convert_potential_and_mixed_correlations`.
   `test_camb_reference.CompletionReferenceWindowTestCase` checks dense
   feature-window selection and all frozen physical points. They preserve
   the 23-case/12-comparable-point contract, all eleven applicable angular
   surfaces, raw/public units, signs/zeros, two-ell feature displacement,
   damping windows, and the unchanged 2/3/5% ceilings. The actual dense
   ordinary-route executions, accepted LCDM/Planck graphs, and complete
   payloads remain Slice Seven; the historical sparse handoff is not proof.
8. **Universal equations and active sectors.**
   Compiler/validator, generic background/evolution and projection own
   declaration capability. Existing behavior tests in
   `test_perturbation_contract` and `test_cmb` retain gauge-role validation,
   source/kernel routing, real modified equations/interactions, scalar
   versus batch ordering, nonzero vector/tensor/lensing, and malformed
   contract rejection. The bounded vector refinement test remains real.
   Theory-faithful execution of the five non-CAMB theories and six auxiliary
   cases, including extra physical state and intended initial/boundary laws,
   remains Slice Nine. Neither renaming nor manufactured scalar data
   certifies the unexecuted 23-case scientific matrix.
9. **Application covariance, roles, dispatch, and complete outputs.**
   The existing synthetic solver fixture supplies controlled signed
   TE/TT/EE predictions; independently chosen long-form observations and
   cross-covariance give chi-square 45.4. `test_likelihoods` verifies row
   permutations/cross terms, rejects wrong ordering/missing EE, and
   propagates a typed numerical failure. The actual
   `test_real_pipeline_preserves_free_fixed_roles_and_cmb_outputs` checks
   real free/fixed MCMC, summaries, CSV values/order and CMB plotted curves.
   `test_manifest_runs_real_pipeline_and_separates_failure_provenance`
   invokes the same pipeline from the actual manifest executor and checks
   successful artifacts/provenance versus early numerical failure.
   Sampler fixed-bound, ordered-batch and timeout/incomplete controls remain
   in `test_sampler_mcmc`. Application source owners remain likelihoods,
   samplers, `run_pipeline`, `run_executor`, plotting and CSV/summary writers.
10. **Shipped data and application completion.**
    Slice Four deliberately uses supported explicit spectrum tables.
    Shipped Planck TT-only covariance/wide-table selection and the
    reference-manifest TORG selection remain Slice Ten owner repairs,
    together with parser trust/hash separation, complete/incomplete
    lifecycle, both samplers, GUI/CLI and complete consumer alignment.
    Existing parser/hash and dispatcher tests remain in discovery; the new
    explicit-row application checks give an independent consumer control
    for the later shipped-data regression. No known broken shipped path
    has been relabeled as passing scientific acceptance here.
11. **Persistent evidence, tampering, and freshness.**
    Diagnostics/readers and the existing acceptance runner own artifacts.
    `test_retained_artifacts_reject_tampering_missing_and_escape`,
    `test_stale_reference_and_metadata_only_axes_are_rejected`, and
    `CompletionPersistenceTestCase` reject stale/missing/forged evidence,
    escaped paths and source changes. They run in the focused command.
    Development reports explicitly set `scientific_acceptance: false`.
    Dependency validation, safe resume and persistent physical/graph
    payloads are prerequisites within Slice Seven, before relying on reused
    acceptance cases. Slice Ten extends that distinction to final consumer
    and rendering invalidation. Whole-checkout identity alone does not yet
    implement selective reuse.
12. **Broader review and final handoff.**
    Slice Ten retains the whole-project code/docs/comments/docstrings/tests/
    configuration/assets/mirror/performance/architecture review. Slice Eleven
    prepares the ordinary LCDM/Planck2018ref 5-burn/10-production handoff.
    The application behavior test above checks the actual free/fixed roles;
    it does not
    replace the final accepted forward-engine inputs or launch a scientific
    campaign. The later physical thresholds and case inventory remain intact.

### Slice Four reproducible commands and measured cost

From the checkout, run sequentially in the managed CPU environment:

```bash
source .venv/bin/activate
python -m tests.project.lib.scientific_acceptance \
  --development-checks focused
python -m tests.project.lib.scientific_acceptance \
  --development-checks bounded
python -m unittest tests.project.lib.camb_reference_acceptance -v
```

The first command covers independent equations, all named negative controls,
compact selected CAMB histories, numerical/contract controls and bounded
actual application behavior. The second selects real scalar stage/gauge/
metric and vector refinement plus cache/batch checks. The third explicitly
rebuilds angular references; it is outside recurring discovery and its six
original builder/array assertions are preserved. Compact regeneration is:

```bash
source .venv/bin/activate
python -m tests.project.lib.scientific_acceptance \
  --freeze-development-reference
```

Per-test before/after costs and logs are retained under the configured
output root's `ccmbs-acceptance/completion-evidence/`:
`development-before.json`, `development-before.log`,
`development-before.py`, `development-focused.json`,
`development-bounded.json`, their sibling logs, and
`development-cost-comparison.json`. Per-test costs for the explicit six-test
reference rebuild are in `development-reference.json` and its sibling log;
`development-reference-costs.py` reproduces that measurement from the checkout.
The original profiling script preserves
the initial exact unittest module selections. That 183-test timing sample
was recorded after the isolated photon repair, before the remaining new
behavior tests; it is not an unchanged pre-slice scientific baseline.
The runner's explicit selections make each workload
reproducible without running the expensive matrix.

Historical implementation measurements on 2026-10-18 used the reference
machine (Apple M5, macOS 26.3 arm64, ten CPU cores,
Python 3.11.14, NumPy 1.26.4, SciPy 1.12.0, CAMB 1.6.0; recorded numerical
thread variables unset):

| Measurement | Tests | Wall seconds | Historical target seconds |
| --- | --- | --- | --- |
| Initial selected-owner timing sample | 183 | 9.397 | Comparison only |
| Initial implementation focused development | 255 | 9.194 | 60 |
| Initial implementation bounded real physics | 10 | 48.300 | 300 |
| Explicit angular reference rebuild | 6 | 0.886 | Explicit maintenance |

All tests in those measured workloads passed at their recorded source state.
Those reports are not new measurements of the October 21 implementation.
Reports record per-test costs, peak process RSS, environment,
source/reference identities, and actual
parent-process request contexts/work counters. Caches are cleared at each
workload's entry; individual tests exercise and may clear their own cold,
warm and invalid states. Cold execution remains present. Moving six angular
reference builder/rebuild checks out of recurring reference discovery and
using a frozen array for the comparator negative control removes measured
duplicate reference work without discarding its assertions. The common-test
cost comparison and moved-test timings are in the retained comparison JSON;
the two different suite totals are not an overall speedup measurement.
The six moved checks accounted for 1.018 seconds in the initial timing
sample. Peak process RSS was 408.69 MiB focused and
1230.41 MiB bounded.
The compact history fixture's SHA-256 is:

```text
4addcd1d844590c9b95f495a5705275c113ef5b2b0f64a57d9ce8e008ad97aad
```

Reproductions retain the original rejected metric-stage and polarization
logs alongside resolved controls under `development-reproductions/`.
The affected broad CMB module also passed all 224 tests in 388.230 seconds
after the metric-stage repair; subsequent polarization changes are covered
by the final focused/bounded checks and source-audit regression. This is
distinct from a fresh complete discovery run.

**Historical implementation handoff, 2026-10-18:** the slice was staged
after policy verification and handed to the human for a fresh full workflow.
The dated follow-ups below supersede that pending state. No Slice Five work
or cold full-parity campaign was included in that handoff.

### Full-workflow follow-up, 2026-10-18

The human's run `20261018T143051672415Z-run` executed 896 tests in
1257.919 seconds and reported three errors: scalar hierarchy EE refinement,
QRSF diagnostic Einstein reconstruction, and production projection TT
refinement. Its original logs remain under `devcovenant/logs/`; no accepted
workflow result is inferred from the previous focused checks.

The repairs preserve the existing numerical acceptance thresholds:

* The generated momentum combination substitutes its declared Phi'
  relation before evaluation, avoiding subtraction/addition cancellation
  of much larger metric terms. An independent large-dynamic-range test
  reproduced the lost source and now preserves it. QRSF's original small
  declared-surface request then succeeds without widening its constraint
  tolerance or changing the theory.
* Generated scalar temperature projects the angular Thomson quadrupole
  through the existing ordinary and second radial Bessel kernels. It no
  longer twice differentiates sampled visibility/moment histories. The
  direct angular integral now tests the actual compiled source-role dispatch,
  including nonzero endpoint moments. Production coarse/fine projection
  and adaptive transfer projection use the existing positive Simpson rule.
  Source audits, source-role validation, comments, and docs use that same
  direct angular representation.
* Generated scalar exact-collision splitting now caps its phase step at
  0.1 radians. Exact collision exponentials had masked a streaming/splitting
  error at the former 0.5-radian ceiling. A coupled oscillator benchmark
  checks the actual Strang/RK4 integrator against an independent matrix
  exponential, rejects coarse steps, and verifies second-order refinement.
  The original 10/12 hierarchy-depth regression keeps its unchanged 1%
  bound and now also runs in the bounded development selection. No hierarchy
  closure, reference spectrum, source amplitude, or acceptance bound was
  adjusted to obtain that pass.

The broader CMB/source-audit sweep passed 229 checks and found an older
prefix test's invalid minimum-amplitude proxy. That test required at least
a 5% monopole displacement, although no adiabatic law requires such a
minimum. The corrected solution's displacement is 0.0226566. The test now
observes real RHS evaluations before the visible source grid and requires
their initial `k eta < 0.1`; it no longer rewards numerical amplitude drift.
The separate early-start history comparison retains both its 5% median and
maximum error ceilings. Both prefix tests pass together after this correction.

Exact commands used for affected coverage and the original failing owners:

```bash
source .venv/bin/activate
python -m unittest \
  tests.copernican.lib.likelihoods.cmb.test_cmb \
  tests.copernican.lib.likelihoods.cmb.test_contracts_audit -v
cmb_owner=tests.copernican.lib.likelihoods.cmb.test_cmb
cmb_owner+=.CMBCustomRuntimeBehaviorTestCase
prefix_name=test_declared_scalar_adiabatic_
python -m unittest \
  "$cmb_owner.${prefix_name}sources_use_hidden_superhorizon_prefix" \
  "$cmb_owner.${prefix_name}hidden_prefix_tracks_early_start" -v
adapter_owner=tests.copernican.lib.test_model_adapter.ModelInterfaceTestCase
adapter_case=test_declared_cmb_models_execute_finite_declared_surfaces
python -m unittest "$adapter_owner.$adapter_case" \
  tests.project.lib.test_ccmbs_production_graph -v
python -m tests.project.lib.scientific_acceptance \
  --development-checks focused
python -m tests.project.lib.scientific_acceptance \
  --development-checks bounded
```

Follow-up results: the broader sweep ran 230 tests in 787.016 seconds;
229 passed before correcting the prefix proxy described above. The two
prefix regressions then passed together in 8.110 seconds. The original
model-corpus and production-graph regressions passed together in 257.723
seconds. Final focused checks passed all 257 tests in 15.501 seconds against
their 60-second target; bounded checks passed all 11 tests in 110.581
seconds against their 300-second target. Both development reports match
their October 18 tested source identity, not the later October 21 repairs.
The then-current focused/bounded JSON reports
and sibling logs retain per-test costs, request work, and environment
metadata at the same configured evidence root.
Pre-fix reproducers and the affected-owner logs are retained under
`development-reproductions/`. Earlier timings above remain historical
observations; these follow-up measurements use the repaired source.

At that follow-up's handoff the slice remained staged with a green policy
verify and an open gate for a fresh human workflow run. That historical
state did not claim a full-suite pass or gate close. The closure record below
supersedes it; Slice Five remains unstarted.

### Intel numerical and workflow follow-up, 2026-10-20 and 2026-10-21

Run `20261020T140907362173Z-run` exposed a regular-mode failure on the Intel
checkout: the early scalar metric Phi was -0.3903786167, violating the
existing positive regular-mode bound. The previously passing M5 checks did
not establish portability of that numerical path. Reproduction identified
an implicit diagnostic switch to BDF and raw absolute error control that
under-resolved tiny shear/velocity states with significant metric coupling.

The owning `runtime/mode_evolution.py` repairs preserve the declared graph:

* Diagnostic collection no longer changes integration selection. The
  explicit `continuous_collision_solver` accuracy control selects supported
  coupled BDF integration; scalar and batch capability checks agree on it.
* BDF evolves normalized coordinates derived from initial amplitudes and
  physical drives. Scale propagation includes initially zero, indirectly
  driven moments; a centered numerical Jacobian uses the same normalized
  coordinates. Histories return in physical units. There is no Intel-only
  branch or fixed replacement tolerance chosen for this one request.
* Batched high-moment collision damping writes the updated selected moments
  back into the accepted state array. An independent exponential-law test
  checks selected moments and preservation of all other entries.
* Schedules include both streaming and conformal-expansion requirements.
  Small generated batches retain identical scalar schedules, including
  one-row batches; larger requests retain bounded schedule compatibility.
  Cache identity covers the full evolution grid and expansion history.
* Batch interval-boundary projections match the scalar implementation.
  Accepted batch histories are retained without unconditional scalar replay.
  Independently computed scalar/batch spectra retain their existing
  comparison tolerances; neither result is replaced just to obtain a pass.

Run `20261021T034248903198Z-run` then passed all other tests and exposed a
stale assertion requiring exactly one batch. Its request now correctly
partitions 18 modes into 17 compatible batches. The corrected regression
does not hardcode that partition count: it requires one contract/model/
request preparation, positive bounded batch count equal to schedule groups,
complete once-only mode evolution, zero small-request schedule inflation,
zero corrective scalar replay, finite spectra, and exact cached repetition.

Direct regression ownership is `runtime.test_mode_evolution` and the public
`test_cmb.CMBCustomRuntimeBehaviorTestCase`. The analytic tests verify unit
changes across 42 orders of magnitude, zero and indirectly driven states,
the normalized RHS/Jacobian, and exact damping. The real physical prefix
test runs the compiled hierarchy and collision operators through the first
visible source epoch, independently refines RK phase steps and BDF error
tolerances, and checks their regular-mode agreement. It stops after that
measured prefix, before unnecessary late evolution and projection. This
does not replace the full ordinary-route regular-mode regression, whose
positive sign and minimum-amplitude assertions remain unchanged.

Reproduce the affected checks without launching full discovery:

```bash
source .venv/bin/activate
runtime_owner=tests.copernican.lib.likelihoods.cmb.runtime
mode_owner=$runtime_owner.test_mode_evolution.ModeEvolutionTestCase
cmb_owner=tests.copernican.lib.likelihoods.cmb.test_cmb
cmb_owner+=.CMBCustomRuntimeBehaviorTestCase
python -m unittest -v \
  "$mode_owner.test_batched_damping_updates_selected_accepted_moments" \
  "$mode_owner.test_scalar_early_metric_agrees_between_refined_rk_and_bdf" \
  "$runtime_owner.test_execution" \
  "$cmb_owner.test_generated_scalar_superhorizon_metric_seed_stays_regular"
callback_case=test_continuous_callbacks_match_independent_normalized_generator
python -m unittest -v \
  "$mode_owner.test_continuous_history_is_invariant_under_state_unit_changes" \
  "$mode_owner.$callback_case" \
  "$mode_owner.test_continuous_history_scales_initially_zero_driven_states" \
  "$mode_owner.test_continuous_history_resolves_indirectly_driven_tiny_states"
python -m unittest -v \
  "$cmb_owner.test_batched_declared_evolution_matches_scalar_modes" \
  "$cmb_owner.test_declared_generated_modes_use_declared_graph_evolution"
```

The ordinary bounded development selection already includes the direct
`runtime.test_mode_evolution` module, the full regular-mode test and the
scalar/batch spectrum comparison. The explicit commands above also isolate
the updated generated-mode accounting test. Do not rerun them merely to
rewrite this closure record; the successful full workflow below includes
all of their test owners.

Recorded local environment: macOS 26.2 x86_64, Python 3.11.14,
NumPy 1.26.4 and SciPy 1.12.0 with OpenBLAS. The following measurements
overlap; they must not be summed or compared with M5 totals as a speedup:

| Measurement | Tests | Wall seconds | Outcome |
| --- | --- | --- | --- |
| Damping, RK/BDF prefix, execution and ordinary metric | 8 | 159.706 | Pass |
| Scalar/batch spectrum equivalence | 1 | 141.956 | Pass |
| Generated-mode accounting and exact-repeat cache | 1 | 79.453 | Pass |
| Final ordinary discovery | 897 | 8360.995 | Pass |

The complete workflow command wall time was 8366.539 seconds. Full discovery
is still about two hours nineteen minutes on this machine. Slice Four's
closure records its behavioral success, not a claim that this recurring
cost is satisfactory. Slice Six must profile the measured test/solver work
and remove duplication while preserving coverage; Slice Ten verifies the
final suite cost. Earlier M5 workload reports remain historical evidence
for their own source identities; no new current-source M5 run is claimed.

### Slice Four closure evidence, 2026-10-21

The human confirmed the successful full workflow and gate close. Their
repository-relative artifact paths are:

* Policy verification:
  `devcovenant/logs/20261021T144013477213Z-gate/summary.txt`.
* Full workflow, exit code 0:
  `devcovenant/logs/20261021T144348665452Z-run/summary.txt`.
  Its `tail.txt` records all 897 tests passing in 8360.995 seconds;
  `workflow_profile.txt` records the full command wall time.
* Gate close, exit code 0:
  `devcovenant/logs/20261021T174128595777Z-gate/summary.txt`.

These records describe the implementation tested before this documentation
amendment, including its then-uncommitted runtime/test/doc changes. Preserve
that provenance; do not relabel old reports as executions of a later source
state. The amendment's new policy verification records only its own checks.
Local logs are evidence references, not a promise that ignored artifacts are
available in every clone. Retain the measured outcomes here independently of
local runtime-registry availability; do not fabricate replacement workflow
or scientific records.

Slice Four is closed for independent development checks, repaired numerical
regressions and bounded application composition. At that handoff Slice Five
was in progress; its closure below supersedes that checkpoint. Slices Six
through Ten remain pending. Full matched CCMBS/CAMB histories and
dense spectra, the 23-case accepted scientific matrix, automatic production
performance and the final application/demo handoff have not been certified
by this run.

## Slice Five - align physical inputs and locate first disagreement

**Status:** closed (2026-10-25). **Entry:** Slice Four is closed and its
independent development checks pass. No new full discovery run is required
merely to begin bounded diagnosis from the recorded successful
implementation state.

**Owners:** model declarations, adapter/compiler, `runtime/background.py`,
initial data, hierarchy/source owners, independent reference helpers, and
the existing development runner and its direct tests/documentation.

**Work:**

The development runner's legacy time-only failure is removed. Passing tests
return success even above historical cost targets; actual failures, skips,
empty selections and negative controls retain their semantics. Timing and
performance-target telemetry remain in reports. Scientific acceptance stays
outside ordinary discovery and `devcovenant run`.

1. Resolve the exact LCDM and fixed Planck reference points, including
   massless versus massive species/distributions, temperatures/densities,
   primordial amplitudes, recombination/reionization, and physical units.
   Audit the corresponding distance and drag-ruler definitions as well.
2. Compare H(a), conformal time, thermal moments, sound horizons, ionization,
   opacity, visibility shape/normalization, and the full reionization history
   against physically matched independent references. Resolve the
   collapse-source/tanh mismatch explicitly. No tau-only matching claim.
3. Follow selected modes from regular initial conditions through horizon
   entry and recombination into metric/species histories and source terms.
   Compare with independent histories in a common gauge and normalization.
   Repair the earliest mismatch before downstream projection or amplitude.
   Preserve the tiny-state scaling and independently refined regular-prefix
   controls. Check actual state histories before an expensive spectrum solve.
4. Test source decomposition, derivatives, collision transitions, and radial
   kernels independently. Exercise the same repaired behavior through the
   ordinary executor so diagnostic integration differences cannot mask it.
   Collecting diagnostics must retain the selected integration method;
   explicit alternative methods need separate refined physical comparisons.
5. Derive and record each correction and its observable consequence using
   bounded reference points and negative controls. Preserve theories' intended
   equations and parameter semantics; do not turn physics into labels that
   select reference-like behavior.

**Focused owners:** `test_model_coder`, `test_model_adapter`,
`test_perturbation_contract`, runtime background/evolution/collision/constraint
and projection tests, and `tests.project.lib.test_camb_reference`.
Include `tests.project.lib.test_scientific_acceptance` for runner outcomes.

**Closure:** matched physical histories and selected mode/source comparisons
pass their independent bounds for both starting reference models. Remaining
full-spectrum questions are identified by stage and metric, not hidden by
finer grids. Exact physical inputs and fresh affected regressions are retained.
Development command correctness is independent of elapsed time, with costs
reported separately. No later physical ceiling is relaxed to obtain closure.

### Implementation evidence retained so far

The human approved explicit tanh histories for `model_lcdm.yml` and
`model_ref_planck2018.yml`, with temperature as the authoritative blackbody
input. Both declarations now fix 2.7255 K and derive photon density from
Planck's law and H0. Their independent photon-density parameters are removed.
Distance, sound-horizon and CMB helpers now consume the same native
background through `geometry: cmb.background`. Alternative theories retain
their declared radiation and rate laws;
there is no model-label selection or hidden reference substitution.

The tanh hydrogen width is 0.5 in redshift, with second helium midpoint
3.5 and width 0.4. The declared midpoint is calibrated to tau=0.054 and
retained in background evidence. A generic total-electron-fraction
expression supports this prescription; simultaneous rate/fraction inputs
and unphysical fractions are rejected. Rate-based collapse histories remain
supported. Independent CAMB checks compare the complete late ionization
and opacity histories over redshifts 0--25 for both actual physical points,
not merely their integrated optical depths. Electron fractions have a 0.01
absolute bound; opacity has a 1% relative bound where reference x_e>0.02.
These checks do not certify precise residual-ionization thermal histories.

The drag owner now integrates opacity/R, with R=3*rho_b/(4*rho_gamma),
through the complete remaining recombination tail. The former inverse
loading and visibility-peak truncation were both wrong. Independent drag
rulers are checked within 0.2% and drag redshifts within 0.5% at both points.
Equivalent scale-factor/redshift ionization laws now agree because endpoint
and midpoint evaluations receive their actual stage redshifts.

The tight-coupling regime now compares opacity with both streaming and
expansion rates. A streaming-only decision kept long wavelength E
polarization on instantaneous equilibrium after decoupling. Direct regime
checks and an independent-opacity scalar/batch polarization control isolate
this repair. The latter retains a 2% E-quadrupole bound and rejects the old
criterion; its supplied reference opacity is explicit test input, not
production evidence or a certification of native recombination.

The independent helper converts CAMB's native synchronous densities and
velocities to the Newtonian state convention, with an explicit fixed
curvature sign and no fitted amplitude. No frozen reference was regenerated.

The initial physical-input checkpoint did not close this slice. Its
exploratory native long-wavelength quadrupoles still differed by roughly
3.6%/2.3%, and the controlled-opacity test did not certify native thermal
physics. The following native closure work supersedes that pending state;
no historical report is relabeled as a later source execution.

### Focused verification of the physical-input changes

The 80-test focused physics/reference/background/evolution suite passed in
687.883 seconds on this checkout, including the prior scalar-seed and
scalar/batch/accounting regressions with their existing assertions.
The 27 prior, contract and automatic-planner consumer checks passed in
4.447 seconds. Subsequent owning checks passed for reference temperature
(7 tests), history/provenance (17 tests), and independent photon inputs
(1 test). Repeated owner checks are not additional scientific cases.

Logs and a source-hashed development manifest are retained under the
configured output root at
`ccmbs-acceptance/completion-evidence/physical-inputs-20261023/`.
The manifest records actual unittest IDs and per-group counts/times. These
are focused development results, with `scientific_acceptance=false`.
No full discovery or scientific acceptance was launched for this handoff.


### Native closure repairs and acceptance, 2026-10-23

The remaining work was executed against the actual LCDM and Planck model
files, not the reduced synthetic declaration or supplied reference opacity.

1. **One expansion and ruler source.** `model_coder.py` supports the explicit
   `geometry: cmb.background` declaration. Both standard models use it for
   H(z), distances, recombination/drag rulers and drag redshift. Their
   duplicate approximate H(z)/sound-horizon expressions and independent
   recombination-redshift parameters are removed. Scalar, ordered, permuted
   and parameter-rebound expansion calls retain the same native density
   normalization; the final requested epoch cannot stand in for today.
   Pickling and both physical ruler endpoints are covered by owner tests.
2. **Native atomic and gas evolution.** `runtime/recombination.py` implements
   an explicitly selected effective three-level H/He prescription, including
   helium escape/continuum/triplet channels, hydrogen escape corrections and
   coupled Compton gas-temperature evolution. It uses the declared H(a),
   atomic hydrogen mass and helium/hydrogen number ratio. Published effective
   atomic coefficients are physical prescription inputs, not fitted spectrum
   corrections. Custom rate/role declarations retain their separate routes.
   Native matter temperature is retained and used in baryon pressure.
3. **Actual kinetic Planck neutrinos.** Automatic momentum-grid naming now
   resolves before scalar graph materialization. Previously the planner
   supplied a grid while the graph silently omitted its kinetic states.
   Generated quadrature sums obey the existing parser size/depth limits.
   Physical velocity, anisotropic stress, Einstein weights and regular q-bin
   seeds obey the relativistic moment identities. The explicit 3.044 heating
   convention matches the reference's three degenerate masses totaling
   0.06 eV. The Fermi-Dirac density keeps kinetic energy in addition to the
   declared rest-mass density; treating rest density as total energy had
   suppressed early radiation. Independent quadrature expectations now
   normalize to rest energy, including the very light-mass anchor.
4. **Stable metric evolution with independent constraints.** The generated
   scalar graph advances Phi using Einstein 00, avoiding the 0i velocity
   division by k squared. The momentum equation remains an independent
   diagnostic. The initial photon-density correction forms 00 using that
   independent momentum source, so it closes both constraints while retaining
   the declared metric seed. Source graph validation, source derivative
   audits, comments and cancellation controls follow this equation choice.
   Wrong velocity data still reject through the momentum residual. No
   post-processed metric or reference histories decide native parity.
5. **Fresh selected histories and sources.** The explicit test-owned
   `native_history_acceptance` runner exercises the actual executor before
   angular projection, with ordinary collision integration and source
   reconstruction disabled. It compares two k values at 105 epochs from
   eta=10 through 1100 Mpc, integrating the early prefix and continuing to the
   test's eta<=1250 Mpc boundary. Both metric potentials, baryon/CDM density
   and velocity, photon monopole/quadrupole, E quadrupole and active neutrino
   density are compared in one gauge and fixed curvature normalization.
   Native E/Weyl and temperature monopole, quadrupole, Doppler and ISW sources
   have independent comparisons. Massive density uses CAMB's own background
   equation of state for the gauge shift. No amplitude or phase is fitted.

The independent native background checks cover H(a), conformal time,
ionization, opacity, visibility, gas temperature, late tanh reionization and
rulers at both points, with a doubled background grid. Fixed bounds include
0.02% expansion, 0.05% conformal time, 0.1% recombination electron fraction,
0.5% gas temperature/visibility, and the previously retained late-ionization
and drag bounds. Native modes/sources retain a fixed 2% peak-normalized bound;
independent finer temporal/hierarchy controls must change each measured
component by <=0.5%. Time is recorded as telemetry.

The fresh native component command passed with `accepted=true`,
`refinement_accepted=true`, and `unchanged_sources=true`, in 360.838 seconds.
Its actual scalar state counts grew from 89 to 169 for LCDM and from 1145 to
2249 for Planck, demonstrating that the finer graphs were executed.

| Native comparison | LCDM | Planck2018 reference |
| --- | --- | --- |
| Largest finer component error | 1.218% E2 | 0.417% E2 |
| Largest finer source discrepancy | 0.132% Weyl | 0.141% Doppler |
| Largest coarse/fine change | 0.187% massless density | 0.218% Doppler |

These are selected component measurements; dense angular spectra and the
full 23-case scientific matrix remain Slices Seven through Nine work. Passing
the component check does not certify late-time free streaming, full support,
lensing remapping or combined production error budgets.
Slice Six must establish those numerical/performance obligations using the
repaired physical graph, before the unchanged later angular ceilings apply.

The native command is reproducible from the checkout:

```bash
source .venv/bin/activate
python -m tests.project.lib.native_history_acceptance \
  --refine --output ../ccmbs-native-components.json
```

Choose a report destination outside the checkout. Scientific/component
acceptance stays outside ordinary discovery and `devcovenant run`. Its cheap
verdict tests reject incomplete/nonfinite arrays, spikes, forged zero-error
claims, changed physical inputs and insufficient refinement agreement.
The actual native report, with full sampled arrays, physical inputs,
refinement results, source identity and runner digest, is retained under the
configured output root at
`ccmbs-acceptance/completion-evidence/native-components/` as
`native-components-20261023.json`. Kernel source identity is
`afac36a692ff58cea87f2e8f55d22fe2dca89c13a38a30c572210e45bc3ed876`.
The preceding 354.445-second accepted measurement is preserved as
`native-components-20261023-before-policy.json`; it is not relabeled with
the final source identity. Earlier diagnostic probes are not closure evidence.

Affected verification also passed: 157 focused compiler, geometry, atomic,
evolution, collision, constraint, background, verdict and physical-binding
checks in 94.507 seconds; 30 native reference, runner, refined RK/BDF-prefix
and preserved-metric controls in 197.033 seconds; and the corrected
scalar/batch regression in 158.660 seconds. Nine spawn/callback/binding
follow-ups and two ruler/verdict checks also passed. The massive-density
regression now checks the kinetic correction against an independent
Fermi-Dirac integral rather than incorrectly equating total and rest energy.
An earlier runtime-owner selection exposed the initial
projection's dependence on the old metric equation; that defect was fixed
and the unchanged failing regression then passed. Repeated tests and
counterfactual diagnostic probes are not additional scientific cases.
The final `verification-20261023.json` manifest records retained logs and
reproducible commands without claiming a new full discovery or DevCovenant
workflow run.

### 2026-10-24 full-run regression repairs

The first subsequent human workflow ran 908 tests and failed with four
failures and three errors. A focused local reproduction retained exactly
those seven failures in 547.847 seconds. The October 23 focused evidence
above did not cover these failing assertions and did not establish a green
full workflow.

Velocity-isocurvature initialization had become circular after the metric
energy-equation change: its photon density seed depended on the density it
was calculating. It now uses the independent momentum source. A state-free
initialization matrix checks all five scalar families in all three gauges,
with and without massive neutrinos. A direct compiler regression checks
that this seed retains the independent source.

The bundled graph audit now uses the runtime's generated graph validator
instead of requiring the old momentum-driven metric equation. Six missing
energy-input controls must fail in both audit and runtime validation. The
repository integrity audit therefore retains its declaration checks.
Massive-neutrino regressions independently integrate density, pressure,
momentum and shear across four epochs; public velocity and shear normalize
by rho plus pressure, distinct from normalized q moments. BOSS comparisons
use the native baryon drag ruler, retaining the original chi-square and
residual bounds and checking the covariance quadratic form independently.

The refreshed native component and refinement command passed in 383.069
seconds with unchanged sources. Its report is
`native-components-20261024.json` in the same configured evidence directory.
The accepted kernel identity is
`1020ff5d1144144d9f652eab2bdea2280201ace67cdf940ba36c77214ac30fd9`.
The previous dated reports remain intact. This is bounded native component
evidence, separate from full angular scientific acceptance.

The affected regression selection ran 124 tests in 763.465 seconds: 123
passed, while a further obsolete dipole-seed assertion was exposed behind
the original q-materializer failure. That assertion now evaluates the
regular Fermi-Dirac dipole numerically across momenta and both potential
signs; its complete regression passed on rerun in 0.088 seconds. The final
state-free matrix and rejecting audit controls also passed after policy
formatting. All seven originally failing cases therefore have passing
results. Import-only discovery collected 909 tests without errors.
`verification-20261024.json` retains the failed selection, successful
reruns, latest per-test verdict, current component evidence and gate result;
it does not relabel the selection as a single green full workflow.

### 2026-10-25 final closure after the successful full workflow

The human's subsequent `devcovenant run` passed with exit code 0. Ordinary
discovery executed 909 tests in 12,740.633 seconds and reported `OK`.
The complete workflow took 12,754.66 seconds; its successful result was
recorded on 2026-10-24 at 20:25 UTC. The retained run directory is
`devcovenant/logs/20261024T165231254579Z-run/`, containing `summary.txt`,
`summary.json`, `tail.txt`, full logs and workflow profiling artifacts.

Final Slice Five closure is confirmed on 2026-10-25 using that passing full
workflow together with the source-bound native component and refinement
acceptance recorded above. The October 23 focused handoff, October 24 failed
workflow and subsequent repairs remain historical evidence; none is
relabeled as the successful full run. The closure date at this slice's
heading supersedes the premature October 23 status.

The measured full-suite cost is approximately 3.5 hours on this machine.
Correctness passed, but that cost is the repaired-graph baseline for Slice
Six profiling and reuse work. No physical or test threshold is relaxed.
Dense angular spectra, the full scientific matrix and later production
obligations remain in their existing slices; this workflow pass does not
claim that those later tasks are complete.

## Slice Six - make automatic production planning accurate and practical

**Status:** open for ordinary angular acceptance cost; repaired full workflow
passed on 2026-11-08. The earlier closure claim below is superseded.
**Entry:** matched component
physics and the repaired full-discovery workflow both pass.

**Storage note, 2026-12-02:** The human-approved cleanup removed the
`resume/` caches under `resume-ordinary-ell2-bounded-20261115/`,
`ordinary-pilot-fixed-600-20261116/`, and
`ordinary-bounded-stage-cache-20261120/`, plus two superseded WCDM scopes.
Their earlier measurements and reports remain historical records, but raw
histories in those five caches are no longer available for local replay.
The audit lists every removed file and its hash; see the storage results in
the measured work below. The current WCDM checkpoint and proof were checked
after cleanup. Scientific acceptance remains incomplete.

Use the accepted native component report above as the physical baseline.
Profile the restored q-resolved Planck graph and coupled atomic background;
old Planck timings from the omitted kinetic graph are not a valid cold-cost
baseline. Include shared distance/ruler background reuse, scalar/batch
execution and compilation costs. Keep the independent momentum constraint
and native source histories intact while optimizing. The bounded component
command is available for early failure diagnosis before angular work.

Use the successful Slice Five run above as the current full-suite cost
baseline: 909 tests in 12,740.633 seconds on this machine. Its retained
workflow profiles supplement the earlier Slice Four timing evidence.
Measure solver work and test orchestration separately before removing
duplication; retain necessary independent cold and refinement checks.

**Owners:** planner, adaptive/convergence controls, background, mode evolution,
projection, caches, numerical work accounting, and their direct tests.

**Work:**

1. Profile representative actual production work before another full matrix:
   compilation, background/calibration, initial data, evolution, projection,
   internal/outer refinements, diagnostics, serialization, memory, and reuse.
   Account for every repeated cold mode and distinguish counts from timings.
   Include schedule fragmentation, repeated graph preparation, collision
   work, diagnostic overhead and duplicate test solves. Profile the Intel
   discovery baselines recorded under Slices Four and Five as well as forward
   requests.
2. Resolve scales from the declared background, interaction rates, source
   features, sectors, kernels, and physical support. Fixed standard-cosmology
   estimates may initialize the search; measurements must correct them.
   Use declared roles/distributions, not species-name substrings, to determine
   momentum support and numerical requirements for novel declarations.
3. Allocate the combined observable-error budget and validate its propagation.
   Refine the failing axis/material region, with informative independently
   evolved samples and explicit endpoints. Test oscillatory aliasing,
   localized features, near-zero crossings, and insufficient support.
4. Remove measured duplication between internal checks and outer refinement.
   Retain compatible base histories during their own refinement lifetime,
   rather than relying on global cache capacity. Preserve independent new
   work and every necessary cold/invalid-reuse test; do not merely enlarge
   caches or borrow certificates from different physical/numerical points.
5. Optimize the measured owning kernels and schedule partitions. Where
   justified, separate source-evolution and oscillatory projection grids with
   independently tested interpolation/phase errors and fresh physical
   samples. Preserve full effective projection resolution and the declared
   equations; do not introduce a hidden reduced production path.
   Preserve scaled-state and collision-damping controls, boundary projection
   semantics and scalar/batch parity. A fixed batch count is not acceptance;
   compatible grouping must justify its accuracy and measured work savings.
6. Measure ordinary cold, compatible warm, exact-repeat, changed-parameter,
   changed-request, subset, and batch behavior. Verify useful work survives
   chunking/cache pressure without changing ordering, failures, or acceptance.
7. Demonstrate reasonable measured workload costs on each recorded machine;
   historical targets guide optimization without imposing time-only failure.
   Plan and run individual exact reference cases as needed to validate cost
   and numerical closure; retain results instead of duplicating acceptance.
8. Repair heartbeat attribution and remaining-time estimates. Distinguish
   phase, subtask and request elapsed time; count actual scheduled work once
   and update denominators when adaptive work grows. Base estimates on
   measured weighted work for the stated scope, not RK interval count or a
   previous phase's elapsed time. Mark unresolved future adaptive work as
   unknown instead of presenting a phase estimate as total request time.
   Test changing totals, unequal interval costs, batching, cache hits and
   phase transitions; completed work must not exceed its stated total.

### Practical solver recovery sequence, 2026-11-14

Execute this sequence before another completion-matrix attempt. The ordinary
LCDM TT request at ell 2 was interrupted without a spectrum after 17,600.7
seconds of measured execution and about 15 hours 16 minutes of elapsed wall
time. Its log records repeated evolution and hierarchy promotions, including
later evolution values 2.1979 and 1.37375.
Retain the stopped attempt's log and report under the configured output
root's `ccmbs-acceptance/completion-evidence/` directory in
`ordinary-bounded-interpolation-20261113/`.

A bounded single-model reproduction captured the first low-k failure as a
source-history relative error of 0.01000830254 against 0.01, for
`temperature_isw` at k=1e-6 Mpc^-1 and eta=271.6259 Mpc. The capture
stopped the request deliberately after retaining the failure; it is not a
completed solve. At the reported common source node, the ISW source's own
absolute difference was 1.7184906e-6 and its history-amplitude scale was
1.7170650e-4; the separately reported 5.1527132e-6 absolute maximum belongs
to the whole source collection. The comparison grids are identical at that
node, so the reported difference is not a comparison-grid interpolation
artifact. New history failures retain the source-specific absolute value and
scale separately from the collection-wide absolute maximum. The source
comparison covered eta=4.5917143 to 11879.968803 Mpc on 7,017 common nodes;
the coarse, intermediate and base native grids had 410, 582 and 745 nodes.
A separate
cold-repeat investigation found that a
projection-chunk regression fails its 5e-14 comparison; identical settings
also produced differences already in source histories before projection.
Retain these investigations under
`completion-evidence/refinement-evidence-bounded-20261114/` and
`completion-evidence/projection-repeat-bounded-20261114/` respectively.

The next evolution failure at k=0.3 Mpc^-1 was `theta_gamma26` at
eta=345.7911 Mpc: its own absolute difference was 2.6672831e-5 against a
history-amplitude scale of 0.0025593261, yielding 0.0104218183 against
0.01. The logged absolute maximum 20.1707822 covered all state histories and
was not the error in that moment. An independent next refinement reduced the
reported state error to 0.00606284. At a shared native node, the earlier
comparison still differed by 0.0103770, exceeding 0.01 without interpolation.
The state comparison covered eta=0.0046492764 to 11879.968803 Mpc; its
three native grids had 30,248, 75,058 and 119,816 nodes. Both checks used a
0.01 relative and 1e-12 absolute threshold with history-amplitude scaling.
The original first two errors are thus
identified resolution failures, not evidence of an observable-spectrum pass.

The exact source files recorded by the interrupted run were recovered from
Git objects and matched against its SHA-256 provenance. Their controller and
the recorded phase order identify the later 2.1979 and 1.37375 values as
ratios to the then-applicable combined observable tolerance, with evolution
selected as the next axis. They are not raw evolution-history errors. The
historical request was unlensed TT at ell 2. Its hash-matched orchestrator,
planner, execution owner and budget code establish that TT was the sole
budget product and ell 2 its sole multipole. Its then-applicable tolerance
was 0.01. The logged ratios therefore correspond approximately to combined
relative bounds 0.021979 and 0.0137375, normalized by
`max(abs(C_TT(2)), 1e-30)`; they inherit the log's rounding and are bounds,
not measured spectrum differences. These TT bounds integrate k=1e-6 to
0.3 Mpc^-1 rather than identifying one wave; each logged angular projection
used 18,217 k nodes. Both failures occurred before the
independent production k-grid solve, although the base budgets included
their own source-k and angular-k contributions. The first budget failure
selected evolution as its largest estimated axis contribution. The
massless request had seven nonnegative axis contributions, so that first
evolution bound was between approximately 0.00314 and 0.021979 of the TT
normalization; this is a bound on the propagated uncertainty, not the
actual spectrum error. The later selection also considered the first
budget trial, but evolution must still have been a largest contributor:
otherwise an eligible competing axis would have been selected. Its second
relative bound was between approximately 0.0019625 and 0.0137375. The old
log did not retain individual axis bounds or the absolute spectrum value.
The source-hash,
request and phase-order trace is retained under
`completion-evidence/historical-observable-inference-20261115/`. The
first and second TT budget events used nominal evolution controls 512 and
1024 respectively; their normalized combined bounds fell by approximately
37.5% after that promotion. Each used its own computed TT normalization,
so this does not establish an actual spectrum error or convergence. The
earlier hierarchy values 0.04492, 0.0472409 and 0.0127818 are measured
native-source relative errors against the 0.01 axis tolerance; their modes,
products and locations were not retained. The recovered files and their
hashes are under `completion-evidence/historical-source-priority-20261114/`.
New physical-axis failures retain every sampled source's worst conformal
time, both tolerances, normalization, mode and failing product names.

A bounded independent LCDM endpoint probe at k=0.3 Mpc^-1 compared the
actual post-evolution hierarchy depths 28 and 42. It rebuilt the retained
base sources identically, performed one new deeper-hierarchy evolution and
measured a 0.044920735 relative difference in `temperature_isw` at
eta=325.7515 Mpc. The source grids were identical, and interpolation at
that node reproduced the deeper source exactly. This closely reproduces the
first logged 0.04492 hierarchy error but does not prove the original
limiting mode because the original batch and per-product data were not
retained. It does not establish physical acceptance. The source arrays,
controls, provenance and node analysis are retained under
`completion-evidence/hierarchy-isolated-20261114/`.

The resumed ordinary seven-mode comparison subsequently recorded its actual
first hierarchy failure. `temperature_isw` at k=0.3 Mpc^-1 and
eta=325.751509 Mpc differed by 1.3212983e-6, or 0.0449199519 of the
2.9414509e-5 native source peak, against relative and absolute thresholds
0.01 and 1e-12. The base and refined source grids were identical at 7,017
nodes, so the difference exists directly at a shared native source node.
The same product at k=0.16701075 Mpc^-1 also exceeded the relative
threshold, at 0.01821718. The first value rounds to the historical 0.04492
but the old log alone did not retain its individual limiting mode. The new
raw arrays and analysis are under
`completion-evidence/resume-ordinary-ell2-bounded-20261115/`.

A second independent endpoint probe compared hierarchy depths 42 and 63 at
the same k and evolution setting. `temperature_isw` differed by 0.04724085
at eta=324.4036 Mpc, exceeding the 0.01 source-history tolerance. Its
reference required a new evolution, and selected native histories were
retained. The result closely reproduces the logged 0.0472409, but the old
batch's limiting product and mode remain unavailable. Neither endpoint
probe proves that the corresponding complete observable budget converges.
The resumed ordinary seven-mode comparison measured 0.0472409472 for
`temperature_isw` at k=0.3 Mpc^-1 and eta=324.403588 Mpc, with absolute
difference 1.3800173e-6 and native peak 2.9212313e-5. Its 7,017 source
nodes were identical between the base and refined grids. The thresholds
were 0.01 relative and 1e-12 absolute. This rounds to the historical
0.0472409 without proving the unavailable original per-product record.
The retained attempt and analysis are under
`completion-evidence/resume-ordinary-ell2-bounded-20261115/`.

The third endpoint probe compared hierarchy depths 63 and 95. Its
`temperature_isw` error was 0.0127817609 at eta=468.6799 Mpc against 0.01;
the logged third hierarchy value was 0.0127818. The two probes' native grids
were identical across 239,059 samples. On those nodes, `delta_nu` differed
by up to 0.0967392 of its peak and `theta_gamma26` by 0.399593, so this is
not a source-grid interpolation difference. These are isolated, independently
evolved endpoints, not a full-surface convergence or CAMB comparison.
All three isolated source comparisons sampled eta from 4.5917143 to
11879.968803 Mpc on 7,017 common nodes. Their respective absolute ISW
differences were 1.3213214e-6, 1.3800161e-6 and 3.7646892e-7, against
the 1e-12 absolute threshold. The relative normalization is the base ISW
source peak: 2.9414509e-5, 2.9212348e-5 and 2.9453604e-5, respectively.
The hashed array-level detail is retained in
`completion-evidence/hierarchy-isolated-20261114/` as
`recorded-axis-detail-20261115.json`.
The resumed ordinary comparison also recorded the third hierarchy failure:
`temperature_isw` at k=0.3 Mpc^-1 and eta=468.679917 Mpc differed by
3.7646919e-7, or 0.0127817859 of its 2.9453568e-5 native peak. Both
source grids had the same 7,017 nodes; the thresholds were 0.01 relative
and 1e-12 absolute. This rounds to the historical 0.0127818, although the
old log did not retain its limiting mode. Its raw arrays and analysis are
under `completion-evidence/resume-ordinary-ell2-bounded-20261115/`.
The old promotion record inserted a zero aggregate absolute error even
when no aggregate was measured. That placeholder has been removed; the
measured per-mode, per-source errors remain in the evidence. This corrects
reporting and does not change the convergence decision.
An additional one-family probe raised only the massless-neutrino hierarchy
from 63 to 95 while retaining both photon hierarchies at 63. Its ISW peak
difference was also 0.0127817609 at eta=468.6799 Mpc. Compared with the
all-family depth-95 result, the two ISW histories differed by up to
0.0005098 of their peak, so the photon changes were not identically zero.
These measurements isolate the dominant response for this one LCDM mode;
they do not establish the same ordering for other declared models.
For this request, the initial hierarchy candidate used a phase domain ending
at 8 and depth 28, while the actual endpoint wave times the measured
visibility-peak conformal time is about 76. The candidate was explicitly
marked unvalidated; its phase domain did not cover this measured endpoint.

That source review also exposed a separate numerical-budget mismatch: the
joint observable check used the looser spectrum k-refinement tolerances
instead of the frozen 0.5% combined budget for TT, TE, EE and PP. The runtime
now applies the 0.5% ceiling, or a stricter declared spectrum tolerance,
while retaining the independent k-refinement tolerances. The old ratios use
the old TT tolerance and do not establish a result for the revised solver.
New budget failures retain
per-axis and combined peak multipoles, normalization scales and the sampled
multipole interval.

A follow-up bounded investigation traced one cold-repeat discrepancy to
the synthetic fixture's recombination and continuous evolution. Independent
Radau recombination solves produced a maximum hydrogen-fraction difference
of 3.6e-17 after their first 1,058 recorded RHS evaluations matched. With
the same recombination result, fresh evolution and different projection
chunk sizes produced identical spectra in the controlled check. Changing
the recombination result by one floating-point step changed the adaptive
work in all 12 modes and produced native-history differences; the fixture's
continuous ODE controls are 1e-5 relative and 1e-8 absolute. Tightening
those controls in a separate diagnostic reduced the largest measured source
difference, but did not establish scientific acceptance. The 5e-14 test was
introduced to verify projection chunk equivalence. It now builds one actual
background, clears the numerical caches and independently re-evolves both
requests against that background, retaining the same spectrum and transfer
thresholds. Independent cold-run sensitivity and its numerical acceptance
remain open; holding the background fixed does not resolve them. Retain the
controlled evidence in
`completion-evidence/repeat-root-20261114/`.

Two fresh-process ordinary LCDM low-k pilot investigations, each limited to
45 seconds and stopped at the first failed refinement, retained identical
values in all 300 recorded arrays at k=1e-6 Mpc^-1. Their common evolution
failure was 0.01000830254 against 0.01. These isolated pilots do not prove
full-request repeatability or acceptance; their comparison is retained under
`completion-evidence/cold-real-low-k-repeat-20261114/`.

1. **Diagnose the actual refinements.** Record each failure label, numerical
   axis, product, mode, physical interval, threshold, normalization and value.
   Distinguish raw errors from ratios to a budget. Use retained independent
   histories and bounded reproductions to identify whether each evolution or
   hierarchy failure arises from the physical equations, numerical
   resolution, interpolation, or error accounting. Fix demonstrated causes
   in their owners; do not weaken or bypass a failing check.
2. **Make useful work resumable.** Persist completed histories, grids, source
   and transfer products, and refinement results through the existing
   evidence owners. Use atomic manifests, payload validation and identities
   covering actual physics, declarations, grids, numerical controls, backend
   and relevant source dependencies. Resume matching products after producer
   exit or interruption; invalidate changed dependencies. Do not reuse an
   old certificate for a different request or replace an independent
   refinement with a cached base trajectory. Test cold, valid-warm, exact
   repeat, interrupted-resume, changed-dependency and invalid-reuse paths.
   Completion attempts now persist actual background tables at each solved
   resolution, selected native histories, source histories, and direct and
   independent-angular projection chunks using identity-bound atomic
   manifests. Background interpolators are rebuilt from verified arrays and
   the distinct background and numerical refinements are reassessed. A
   bounded ordinary LCDM low-k probe stopped after saving a native history;
   a fresh process reloaded five background products and one native history,
   then reproduced the 0.01000830254 source-history failure against 0.01.
   The interrupted and resumed portions took 5.69 and 5.91 seconds, each
   with a 120-second limit. This selected-pilot probe did not complete the
   frozen case or establish scientific acceptance. Its original provenance,
   identities, scripts and products are under
   `completion-evidence/resume-lcdm-bounded-v2-20261115/`.
   Focused tests also exercise changed dependencies, corruption, atomic
   interruption, both projection routes, and independent finer-grid reuse.
   Full frozen-case cold, warm and interrupted-resume evidence remains.

   Two subsequent ordinary LCDM ell=2 attempts each had a 120-second limit.
   The first retained 36 histories and 10 background products. The second
   verified and reused 24 histories and all 10 background products, but
   finished no additional history before its limit: its active high-k mode
   was still evolving. That implementation did not resume work within a
   partially integrated mode. Both attempts reproduced the low-k failure;
   neither reached the historical observable-budget failures or scientific
   acceptance. Their identities and partial results are retained in
   `completion-evidence/resume-ordinary-ell2-bounded-20261115/`.

   A third attempt, limited to 240 seconds, reused 24 histories and 10
   background products and retained three more histories after one high-k
   mode completed. Another mode remained incomplete at the limit. A
   subsequent 60-second instrumented run attributed 15.7 seconds to scalar
   nonuniform derivatives in background-grid sampling and 39.3 cumulative
   seconds to the active batched RK integrator; profiling adds overhead and
   these times must not be treated as end-to-end estimates. The derivative
   owner now evaluates its existing interior stencil using array operations.
   Three actual LCDM background-grid samples took 0.364 seconds with the
   original stencil and 0.00903 seconds with the revised stencil; every
   sampled output array was bitwise identical. Independently evolved low-k
   LCDM tiers on the same physical background retained 393 matching arrays
   and reproduced the same failure with both stencils. These are bounded
   component checks, not numerical or scientific acceptance. The kernel
   change invalidates prior physical-product identities, so those earlier
   retained histories cannot be silently relabeled as current work. Profile,
   scripts and comparison results are retained under
   `completion-evidence/resume-ordinary-ell2-bounded-20261115/` and
   `completion-evidence/gradient-benchmark-20261115/`.

   A fresh 240-second ordinary attempt under the revised source identity
   retained 39 history products and 10 background products. It reproduced
   the low-k evolution failure and completed a high-k trajectory, but was
   still integrating another trajectory at its limit. The recorded history
   count includes separate representations and is not a count of distinct
   physical modes. No new observable-budget failure was reached; future
   adaptive work is unknown, so this measurement alone cannot predict the
   time to the missing product and multipole evidence.

   Four subsequent attempts had 600-second limits. Their history writes
   were 30, 23, 14 and zero, respectively. The third reached the seven-mode
   hierarchy probe; the fourth stopped before its final mode completed and
   discarded every intermediate probe mode. The source-probe execution
   owner now persists each completed mode and its native history as its
   sources are evaluated. Modes may share an integration schedule.
   Interrupted-resume tests check independently
   evolved hierarchy sources and fresh-process reuse. The source change
   invalidates earlier product identities; prior attempts remain historical
   evidence and are not relabeled. The new retention does not establish
   numerical or scientific acceptance.

   A fresh 900-second ordinary attempt under the new identity reproduced
   both evolution failures and retained 69 histories and 15 background
   products. It did not yet reach the hierarchy comparison. Focused tests
   and the gate ran concurrently, so its elapsed time is not a benchmark.
   The attempt and its original identity remain under
   `completion-evidence/resume-ordinary-ell2-bounded-20261115/`.
   A second 900-second attempt reused 47 histories and 15 background
   products, retained 35 histories and two background products, and reached
   the final mode of the independent background probe. That mode was still
   evolving at the limit. The gate ran concurrently with this attempt.
   A third attempt, limited to 2,400 seconds, reused 76 histories and 17
   background products and retained 12 histories and five background
   products. It completed the independent background comparison and
   retained its raw arrays, then reached the sixth hierarchy mode before
   the limit. Paging slowed the active mode; the incomplete trajectory
   itself could not resume in that implementation. Further hierarchy
   assessments remained pending.
   The retained background comparison's largest sampled relative source
   difference was 0.00170019 against 0.01: `temperature_isw` at
   k=0.0061865464 Mpc^-1 and eta=545.2016 Mpc. Its absolute difference
   was 5.63617e-7 against a native source peak of 0.000331503. The base
   and refined source grids contained 7,017 and 25,011 nodes, and the
   absolute tolerance was 1e-12. This sampled axis check does not establish
   convergence of the complete spectrum or scientific acceptance.
   A fourth bounded attempt reused 82 histories and 22 background products,
   retained four histories, and captured the first hierarchy failure after
   712 seconds. Its per-mode source evidence is recorded above.
   A fifth attempt reused 91 histories and 22 background products,
   retained 54 histories and seven background products, and captured the
   second hierarchy failure after 1,817 seconds. Its per-mode source
   evidence is recorded above.
   A sixth attempt reused 132 histories and 29 background products,
   retained 54 histories and seven background products, and captured the
   third hierarchy failure after 2,281 seconds. The reporting correction
   changes the source identity, so earlier retained products remain tied
   to their original identity and are not relabeled.

   Ordinary and independently refined source batches previously saved their
   results only after a batch returned, losing completed modes if a later
   mode was interrupted. The execution owner now saves each finished source
   mode as it becomes available. Focused generated-hierarchy tests interrupt
   an ordinary batch, reload its completed source in another process, check
   exact repeated spectra and transfers, and reject a changed numerical
   identity. At that point partially evolved trajectories were not resumable;
   full frozen-case cold, warm and interruption evidence remains open.

   A nested-k regression exposed another reuse blocker: background cache
   keys included k-only sampling settings, causing independent background
   solves and small differences that invalidated matching source histories.
   The background owner now shares tables across k-only refinements while
   distinguishing the actual massive-neutrino momentum quadrature, its
   parameters, background resolution and diagnostic grid mode. A generated
   massive-neutrino test checks both reuse and distinct q-grid results.

   Three fresh-identity ordinary LCDM ell=2 attempts were each bounded to
   600 seconds. The first retained 63 histories and 15 background products;
   the second reused 42 histories and 15 background products and retained
   12 histories; the third reused 49 histories and 15 background products
   and retained 29 histories and two background products. All reproduced
   both evolution failures. They remained in the early refinement probes and
   did not exercise ordinary-batch checkpoints. Their unmodified physical
   request, identities and partial evidence remain under
   `completion-evidence/resume-ordinary-ell2-bounded-20261115/`. These
   bounded attempts do not establish frozen-case or scientific acceptance.

   Batched RK4 checkpoints completed time intervals as incremental, atomic
   history chunks. Its identity includes the actual mode group,
   initial state, native grids, schedule, active intervals and solver inputs.
   Resume validates every chunk and restores the logical work counters.
   Restored intervals and RK stages are reported separately. Focused tests
   compare interrupted and uninterrupted split schedules and generated
   hierarchy sources, including fresh-process and changed-identity checks.

   A bounded real LCDM k=0.3 Mpc^-1 source probe interrupted after 32.38
   seconds and resumed in 82.04 seconds; a separate cold probe took 113.94
   seconds. The resumed run restored 654 completed intervals and 272,984 of
   944,088 logical RK stages. All 94 arrays in the native-history product
   and six in the source product matched exactly; the native grid had 60,118
   nodes.
   Peak process RSS was approximately 593 MiB for interruption, 554 MiB
   for resume and 555 MiB for cold execution. The interrupted and resumed
   times start after model binding and identity construction and include
   checkpoint and artifact costs. This single measurement does not establish
   a speedup, a frozen-case result or scientific acceptance. Identities,
   bounded scripts and raw evidence are retained in
   `completion-evidence/rk-midmode-20261115/`.

   Scalar split evolution now also retains completed projected native
   boundaries, coupling hysteresis and logical work counters. A resumed
   massive-neutrino scalar test matches its uninterrupted native histories
   and sources exactly; fresh-process tests cover changed physical identities
   and numerical schedules. Batched PPF with massive neutrinos also matches
   after interruption. At that checkpoint, continuous BDF retained completed
   histories only: its internal adaptive state cannot be reconstructed from
   sampled output without changing the trajectory. Stage audits do not resume
   partial checkpoints. Full frozen-case evidence remains open.

   A bounded wCDM PPF probe at w=-0.9, sum_mnu=0.06 eV and
   k=0.02 Mpc^-1 used a five-second checkpoint cadence for this experiment.
   Interruption took 16.17 seconds, resume took 51.05 seconds, and a
   separate cold probe took 65.42 seconds. The resumed run restored 467
   intervals and 5,960 of 55,020 logical RK stages. All 1,023 arrays in the
   native-history product and six in the source product matched exactly;
   the native grid had 4,406 nodes. Peak process RSS was approximately
   831 MiB for interruption, 818 MiB for resume and 826 MiB for cold
   execution. Timings start after model binding and identity construction.
   This selected-mode check does not establish a speedup, full frozen-case
   convergence or scientific acceptance. Inputs, identities and raw evidence
   are retained in
   `completion-evidence/ppf-midmode-20261115/`.

   Continuous BDF now checkpoints accepted adaptive steps, the sampled
   prefix, multistep differences, Jacobian, counters and the matrix behind
   any retained LU factorization. Restart is bound to the actual native
   inputs and pinned SciPy implementation and rejects a factorization whose
   reconstructed factors differ. Dense and sparse tests cover orders one
   through five and interrupted checkpoint publication.

   A bounded scalar BDF wCDM PPF probe at w=-0.9, sum_mnu=0.06 eV and
   k=0.001 Mpc^-1 forced the scalar route for this diagnostic. With a
   five-second experimental checkpoint cadence, interruption took 13.39
   seconds and fresh-process resume took 11.53 seconds, restoring 1,289
   accepted steps, 4,021 RHS evaluations and 248 sampled nodes. With the
   same retained background, resumed, uninterrupted checkpointed and
   original SciPy trajectories matched all 1,023 native arrays and six
   source arrays bit for bit. The independently cold checkpointed run took
   23.16 seconds; independently cold original SciPy took 23.00 seconds.
   These selected-mode timings include different background reuse and do
   not establish a general speedup or scientific acceptance.

   Independently generated cold background products differed in six
   recombination-related arrays, and the cold checkpointed source differed
   from the resumed source. The largest source-relative difference using
   each source's maximum magnitude was about 1.04e-6 for temperature ISW.
   The cause and effect of those background differences remain unproven;
   matched-background runs establish trajectory parity only for the same
   input. Raw products and scripts are retained in
   `completion-evidence/bdf-production-v2-20261116/`.

   Bounded selected-mode timing with and without RK checkpoint writes
   measured integration at 106.58/110.80 seconds for LCDM k=0.3, and
   53.36/52.07 seconds for massive-neutrino k=0.02. Checkpoint writes
   accounted for 0.49 and 0.10 seconds respectively in those runs. A PPF
   k=0.02 comparison with the same retained background measured
   53.73/53.85 seconds in integration and 0.10 seconds in checkpoint writes;
   its 1,023 native and six source arrays matched exactly. These single
   observations locate the major measured cost in integration, but do not
   identify an inner kernel or establish full-case performance. Evidence is
   retained in `completion-evidence/mode-profile-20261115/`.

   A bounded follow-up reproduced cold-background variation with the same
   Python hash seed. Independent hydrogen Radau integrations had identical
   recorded initial values, grids, interpolation coefficients and fixed
   derivative probes, but their evolved histories differed. In two observed
   collocation solves, the recorded numerical inputs and all six derivative
   calls matched bit for bit while the returned convergence rate differed;
   one also had a stage difference of about 4.34e-19. Differences persisted
   in a separate single-BLAS-thread diagnostic. This localizes the observed
   variation to the pinned SciPy Radau collocation computation for those
   inputs, but does not identify the internal operation or establish its
   scientific effect. No tolerance or background result has been changed.
   Scripts and products are in
   `completion-evidence/background-repro-20261116/`.

   The retained independently cold wCDM PPF k=0.001 source histories
   have the same 7,017-node grid. The existing native-axis comparator,
   applied in both directions with its 0.01 relative and 1e-12 absolute
   thresholds, found no failing source; the largest relative error was
   1.03641e-6 for temperature ISW, with a 2.05686e-10 absolute difference.
   The dense history-amplitude comparator also passed at that tolerance.
   These are the earlier forced-scalar diagnostic products under their
   original source identity, not a full-window or observable-budget result.
   The analysis is retained as `cold-source-axis-analysis-20261116.json`
   alongside the original `bdf-production-v2-20261116` evidence.

   In separately bounded 20-second prefixes of actual single-mode batched
   integrations, timed RHS callbacks accounted for 10.23 seconds in LCDM
   k=0.3, 15.83 seconds in massive-neutrino k=0.02 and 14.59 seconds in
   wCDM PPF k=0.02. LCDM collision pre- and post-steps accounted for another
   8.84 seconds. These partial, instrumented prefixes are not full-run
   timings. Sampling one in 100 callbacks with cProfile identified repeated
   sorting and classification of direct equation names in the singleton
   RHS, alongside the compiled equation and collision programs. A candidate
   was to precompute the invariant ordering and direct state bindings while
   retaining per-call shape checks. The partial profiler stops intentionally
   and exits with code 1; its recorded status identifies the bounded stop.
   Evidence is in `completion-evidence/integration-split-20261116/` and
   `completion-evidence/integration-callback-profile-20261116/`.

   The singleton RHS now prepares that ordering and those bindings once;
   dynamic operand-shape checks still select the grouped executor when
   needed. A focused test changes a stage operand from a scalar to a
   one-element array and back, checking both the fallback and exact RHS
   values. For bounded real-mode comparisons, a preserved pre-change runtime
   and the updated runtime used identical numerical controls and verified
   background products. Their RK work counts, every native-history array and
   every source array matched bit for bit: 94 and six arrays for LCDM,
   1,022 and six for massive neutrinos, and 1,023 and six for wCDM PPF.

   Single paired observations of integration time changed from 108.55 to
   103.84 seconds for LCDM k=0.3, from 53.82 to 43.44 seconds for the
   massive-neutrino case at k=0.02, and from 54.94 to 46.78 seconds for
   wCDM PPF at k=0.02. The control generated its background and the updated
   run loaded the same verified raw background; the quoted integration
   times exclude that background work. These selected-mode results are not
   full-case timing or scientific acceptance. Retained scripts, source
   fingerprints and raw products are in
   `completion-evidence/row-precompute-20261116/`.

   A fresh-identity ordinary LCDM ell=2 TT attempt used the updated runtime
   with no numerical overrides. It stopped at 595.23 seconds within its
   600-second hard limit, leaving five seconds for orderly shutdown. Peak
   RSS was 641,761,280 bytes and CPU time was 518.29 seconds. It recorded
   63 history writes and 15 background product writes; those history writes
   are not a count of distinct physical modes. Three RK checkpoint indexes
   retained 15 chunks, and no completed primary mode was captured. This
   attempt has not yet been resumed or reached physical-axis comparisons.

   Its first evolution failure was temperature ISW at k=1e-6 Mpc^-1 and
   eta=271.62588 Mpc: relative error 0.01000830254 against 0.01, with
   absolute difference 1.71849e-6 against 1e-12. A second evolution failure
   was theta_gamma26 at k=0.3 Mpc^-1 and eta=345.79106 Mpc: relative error
   0.01042181830 against 0.01, with absolute difference 2.66728e-5 against
   1e-12. These failures reproduce the earlier measured values under the
   new identity. The attempt did not establish scientific acceptance;
   its request, hashes, detailed failures and retained work are in
   `completion-evidence/ordinary-current-600-20261116/`.

   A fresh-process continuation verified the same physical and numerical
   identities. It reported 42 history hits, 15 background product hits,
   six new history writes and no new background products. Individual hit
   keys were not recorded, so those hits cannot be counted as distinct
   modes. No earlier RK or BDF checkpoint was restored; three new RK
   checkpoint indexes retained 16 chunks. The two recorded evolution
   failure payloads matched the first attempt exactly. No completed primary
   mode or physical-axis comparison was recorded.

   The continuation recorded its time-limit report at 595.30 seconds,
   with 533.12 CPU seconds and peak RSS of 885,440,512 bytes. It did not
   exit before the supervisor's 600-second hard limit, which terminated the
   process after the atomic report was written. The prior checkpoints'
   lack of reuse and the new checkpoints' fresh-process reuse remain to be
   investigated; this is not scientific acceptance. Its report, request
   identity, logs and artifacts remain beside the first attempt.

   A third, instrumented fresh-process continuation verified the same
   identities and stopped normally after 115.03 seconds under a 120-second
   hard limit. Its 47 history reads covered 46 distinct keys: 24 native
   histories, 15 independent-reference sources and eight ordinary sources.
   Forty-two reads came from the first attempt and five from the second;
   all 15 background product reads came from the first. The recorded
   histories include k=1e-6, 0.00927932 and 0.3 Mpc^-1.

   The active RK checkpoint from the second attempt restored 85,442
   completed intervals and 1,025,736 logical RK stages, then advanced to a
   later group. The instrumented run recorded six history writes, a peak
   RSS of 1,331,838,976 bytes and the same two evolution failure payloads.
   No completed primary mode or physical-axis comparison was recorded.
   The first attempt's checkpoint keys were not requested in this short
   run; the exact reason each went unused remains unproven. The hit keys,
   producers, checkpoint attempts and raw work remain in the same
   `completion-evidence/ordinary-current-600-20261116/` directory. This
   is a resume check, not scientific acceptance.

   A read-only replay assessed the retained histories with the production
   evolution comparator and the actual feature anchors. It read 49 history
   and 15 background products, wrote none, and recorded 32 state/source
   comparisons before stopping at the first missing integration. For
   k=1e-6 Mpc^-1, the intermediate-to-base source error fell from
   0.01000830 at nominal tier 128 to 0.00632623 at tier 256. For
   k=0.3 Mpc^-1, the tier-256 state and source errors were 0.01042182 and
   0.01117624; at tier 512 they fell to 0.00606284 and 0.00650428. The
   unchanged relative threshold is 0.01 and the absolute threshold is 1e-12.
   These latest-pair checks pass for those modes; some coarse-to-intermediate
   comparisons still exceed 0.01, and the complete observable budget and
   independent physical axes have not been accepted.

   The first missing base history was k=0.0030937732 Mpc^-1: its requested
   schedule contains 3,338 eta nodes and 18,236 RK stages, with no matching
   checkpoint. The same checkpoint key was attempted in the preceding
   short continuation, which proceeded to later groups. The audited
   four-mode ordinary pilot batch supplied history sinks but no completed-mode
   callback, so its fresh histories are published only after the whole batch
   returns. This explains why an earlier completed group can be needed again
   after interruption. The replay stopped before new integration; its
   comparisons, hit identities and boundary are retained as
   `history-audit-v3.json` in the same evidence directory.

   The ordinary pilot path now publishes each completed native history and
   source before its batch returns. A generated-hierarchy test uses actual
   adaptive pilot checks, exits its producer after the first completed mode
   in a multi-mode pilot batch, and reloads matching native and source arrays
   in a fresh process. The resumed TT and transfer arrays also match a
   fresh-process repeat exactly. A changed physical identity misses both
   retained products. The pre-change runtime did not reach that interruption
   callback. This source change invalidates prior forward-work identities;
   earlier evidence remains historical, and the test does not establish
   scientific acceptance.

   One fresh-identity ordinary LCDM ell=2 TT attempt then ran without
   numerical overrides. Its physical source identity changed while its
   numerical request identity matched the earlier attempt. It stopped
   normally at 595.12 seconds under a 600-second limit, with 595.18 CPU
   seconds and peak RSS of 1,495,482,368 bytes. It recorded 66 history
   writes, 15 background product writes and four RK checkpoint indexes.
   These history writes are not a count of distinct physical modes.

   Eight completed-pilot publication events covered the central and endpoint
   waves across several refinement attempts; all eight were singleton
   batches. The run did not reach the multi-mode pilot batch or an independent
   physical-axis comparison. It reproduced the low-k temperature ISW error
   0.01000830 and the k=0.3 theta_gamma26 error 0.01042182 against 0.01.
   This bounded execution does not establish scientific acceptance. Its
   identity, request, events and retained products are in
   `completion-evidence/ordinary-pilot-fixed-600-20261116/`.

   One matching-identity continuation stopped at the first completed pilot
   in a four-mode batch, after 267.53 seconds and 268.72 CPU seconds, with
   peak RSS of 1,665,449,984 bytes. It reused 45 histories and 15 products,
   wrote nine histories, and restored no RK checkpoints. A fresh process
   verified the saved pilot at k=0.003093773195876289: all 94 native arrays
   and five source arrays matched their saved hashes, and the native cache
   API returned the retained history. Both artifacts record the second
   attempt as producer. The same two evolution refinement failures remained;
   this pilot readback is not scientific acceptance. The continuation and
   readback records are alongside the first attempt in the directory above.

   A further matching-identity continuation stopped at the 595-second
   shutdown signal under the 600-second limit. It used 594.62 CPU seconds,
   peaked at 1,904,066,560 bytes RSS, reused 52 histories and 15 products,
   and wrote 29 histories and two products. The saved pilot source was read
   once; its native history was not requested in this continuation. Three
   remaining primary pilots completed. The independent background probe then
   completed six of seven pilot modes, but the last mode and the comparison
   did not complete within the limit. Six RK checkpoint indexes were written;
   none was restored in this attempt.

   The two recorded evolution failures were refinement triggers: the source
   temperature ISW comparison at k=1e-6 promoted 128 to 256 nodes, then the
   state theta_gamma26 comparison at k=0.3 promoted 256 to 512 nodes. Their
   relative errors use each history's amplitude and exceeded the unchanged
   0.01 tolerance; neither is a completed final acceptance result. The third
   attempt's records are in the same evidence directory.

   A fourth matching-identity continuation restored 2,801 RK intervals,
   completed the remaining background-probe mode and measured all seven
   source comparisons in 232.91 seconds, with 233.92 CPU seconds and
   2,134,851,584 bytes peak RSS. It read 76 histories and 17 products and
   wrote two histories. The maximum per-source relative error was
   0.00170018724 against 0.01, with no failed products; the largest error was
   temperature ISW at k=0.006186546391752578. A fresh process verified the
   retained arrays and independently reproduced all seven comparison rows.
   Instrumentation stopped immediately after the last measurement, before
   normal production bookkeeping could register the comparison, so this is
   measured component evidence, not a completed production certificate or
   scientific acceptance. Records are in the same evidence directory.

   A fifth continuation let production complete the background comparison
   before starting hierarchy-depth refinement. Background reuse required no
   new probe modes and reproduced its 0.00170018724 maximum relative error.
   The independent hierarchy probe increased the state count from 93 to 135
   and measured all seven modes. Its maximum source relative error was
   0.04491995193 against 0.01: temperature ISW at k=0.3 and eta=325.7515.
   Fresh-process readback reproduced both seven-mode comparisons and checked
   their retained arrays. Instrumentation stopped after the hierarchy
   measurements, before production could handle their failure and promote
   the resolution; no hierarchy or scientific acceptance is established.
   The attempt took 531.55 seconds, with 528.37 CPU seconds and peak RSS of
   1,820,884,992 bytes. It read 77 histories and 17 products and wrote 14
   histories and five products. Its records are in the evidence directory.

   A sixth matching-identity continuation reproduced the hierarchy failure
   and let production handle it. Automatic refinement promoted each photon,
   polarization, massless-neutrino and massive-neutrino hierarchy limit from
   28 to 42, without changing tolerances. The promoted calculation reached
   its new background probe and completed four of seven probe modes before
   the 595-second shutdown signal; its background comparison and the
   promoted hierarchy recheck remain unfinished. The run used 591.93 CPU
   seconds, peaked at 2,132,082,688 bytes RSS, read 91 histories and 22
   products, and wrote 34 histories and two products. Four RK checkpoint
   indexes were written; none was restored during this attempt. Its records
   are in the same evidence directory. No hierarchy or scientific acceptance
   follows from this partial continuation.

   A seventh matching-identity continuation completed the promoted
   background probe. Its seven-mode maximum relative error was again
   0.00170018724 against 0.01, with no failed products; a fresh process
   independently reproduced all seven rows from the retained arrays.
   Production then started the promoted hierarchy recheck and completed
   four of its seven probe modes before the 595-second shutdown signal.
   The recheck result remains unknown. The attempt used 593.68 CPU seconds,
   peaked at 2,169,749,504 bytes RSS, read 115 histories and 24 products,
   and wrote 14 histories and five products. Four RK checkpoint indexes
   were written; none was restored. Its records are in the same evidence
   directory. This progress does not establish scientific acceptance.

   An eighth continuation restored 20,552 RK intervals and completed the
   promoted hierarchy comparison in 562.65 seconds, using 560.58 CPU seconds
   and 2,705,326,080 bytes peak RSS. It read 122 histories and 29 products
   and wrote six histories. The independent reference increased state slots
   from 135 to 198. The seven-mode maximum source relative error was
   0.04724094724 against 0.01, for temperature ISW at k=0.3 and eta=324.4036;
   the previous hierarchy comparison was 0.04491995193. A fresh process
   verified the retained arrays and reproduced all seven comparison rows.
   Instrumentation stopped before production handled this second failure.
   The measured increase does not identify its cause, and neither hierarchy
   nor scientific acceptance is established. The attempt and readback are
   in the same evidence directory.

   A read-only diagnosis reconstructed the k=0.3 ISW source from retained
   native Phi, photon quadrupole and neutrino shear for hierarchy limits
   28, 42 and 63, matching each saved source within 6.1e-11 of its peak.
   The 42-tier source is identical across the two comparisons. Over
   eta <= 1000, the successive ISW differences have correlation -0.842 and
   an L2 norm ratio of 0.909. At each discrepancy peak, the Phi-gradient
   term accounts for about 76% to 78% of the signed difference, the direct
   neutrino-shear term about 22% to 24%, and the photon-shear term less than
   0.01%. This decomposition does not assign the cause of the Phi change.

   Applying the existing neutrino terminal closure to the retained higher
   tier's moments gives an RHS difference with L2 norm 0.408 and 0.869 times
   the higher-tier RHS norm, respectively for l=28 and l=42 over eta 250 to
   400. This identifies substantial boundary sensitivity, but does not by
   itself prove that the closure is defective or isolate its effect from
   other hierarchy changes. The two diagnosis records and their scripts are
   retained in the same evidence directory. A sector-isolated comparison is
   needed before selecting a root fix; tolerances remain unchanged.

   A bounded single-mode sector isolation reconstructed the ordinary
   production plan and both earlier evolution promotions. Its retained
   k=0.3 base and jointly refined source arrays exactly matched production.
   Raising only massless-neutrino depth from 28 to 42 produced a maximum ISW
   relative difference of 0.04492073504; raising only photon temperature and
   polarization depths produced 0.00420709495. At the joint comparison's
   worst eta, the neutrino-only change was 1.000017 times the joint change;
   across the source grid their differences had correlation 0.99734. A
   fresh process verified all four saved cases and comparison metrics.
   The run took 446.80 seconds, used 444.01 CPU seconds and peaked at
   1,135,181,824 bytes RSS. This isolates the dominant sensitivity to the
   massless-neutrino hierarchy for this mode; it does not by itself prove a
   terminal-closure defect or establish scientific acceptance. Records are
   under `sector-isolation/` in the evidence directory above.

   A retained-history trace of the sector-isolated k=0.3 comparison
   reconstructed both ISW sources from their own native states to better
   than 3.5e-11 of the source peak. Using 5% of each difference's peak over
   eta 100 to 600 as a diagnostic threshold, the discrepancy reaches l=28
   by eta 100.1, l=20 at 121.8, l=8 at 160.7, neutrino shear at 181.3,
   Phi at 185.9 and ISW at 233.9. Interior hierarchy RHS checks agree with
   sampled-history derivatives to better than 0.00027 in relative L2 over
   eta 250 to 400. The retained higher-tier trajectory therefore shows a
   boundary-to-metric propagation pattern, not proof of a unique cause.

   On those fixed higher-tier trajectories over eta 250 to 400, replacing
   the regularized terminal RHS with its unregularized asymptotic form gives
   relative RHS errors 0.406 versus 0.408 at l=28 and 0.893 versus 0.869 at
   l=42. This local comparison does not establish integration stability or
   justify substituting that formula. A controlled boundary intervention
   should test the massless-neutrino closure before choosing a replacement.
   The retained trace and formula-comparison records are in the same
   `sector-isolation/` directory.

   A controlled subsystem intervention integrated neutrino shear through
   l=28 from eta 50 to 400, using the retained l=42 initial states and
   theta_nu history in both runs. Replacing only the terminal equation with
   the retained l=29 drive reproduced the l=42 shear to 4.65e-6 of its peak
   over eta 100 to 400; the existing terminal closure differed by 1.507 of
   that peak. A tighter integration repeated the oracle result within
   7.73e-8 of the maximum reference state. The diagnostic took 3.73 seconds.
   It establishes strong boundary sensitivity under prescribed forcing; the
   metric feedback was not evolved, so it is not a full coupled validation
   or scientific acceptance. The intervention record and script are in the
   same `sector-isolation/` directory.

   A second controlled subsystem benchmark tested the existing closure with
   neutrino-only depth padding against retained l=63 histories, using the
   same prescribed theta_nu and higher-tier initial states at eta 50. Over
   eta 100 to 400, maximum shear errors normalized by the reference peak
   were 3.373 at l=28, 2.848 at l=42, 2.555 at l=56 and 0.1034 at l=62.
   Oracle l=29 forcing reconstructed the reference shear to 1.04e-5, and
   a tighter l=63 repeat agreed within 4.55e-8 of the maximum reference
   state. The diagnostic took 6.29 seconds. Extra moments with the current
   local closure did not provide a demonstrated compact remedy on this
   interval. The l=63 trajectory is itself a finite reference, metric
   feedback was prescribed, and no scientific acceptance follows. The
   benchmark record is in the same `sector-isolation/` directory.

   A causal angular-streaming diagnostic used retained l<=63 initial
   moments at eta 50, zero higher initial moments and the same prescribed
   theta_nu history. Independent l=192 and l=256 hierarchy depths agreed
   to 6.06e-7 of the peak shear over eta 100 to 400; a tighter integration
   check agreed to 4.71e-7. The retained l=63 shear differed from the deeper
   result by 0.02234 of the deeper peak. With 80 Gauss-Legendre angles, the
   angular transport agreed with the deeper shear to 1.02e-6 of its peak and
   with nu_l3 to 6.92e-7; 64 angles gave errors 0.02484 and 0.02499. A
   tighter 80-angle repeat agreed within 8.01e-7 for shear. The controlled
   diagnostic took 4.97 seconds, but that timing is not a production solver
   budget. It establishes a candidate only for this forcing and interval;
   metric feedback, other modes, long times, angular convergence and full
   scientific acceptance remain to be tested. The record is in the same
   `sector-isolation/` directory.

   Prescribed-forcing angular scaling used three retained waves, k=0.0371,
   0.1670 and 0.3, through eta 400 and 1000. At eta 1000, 32, 104 and 167
   angles respectively gave peak-normalized shear and l=3 errors below
   1e-5 against independently refined deep hierarchies. For k=0.3, 159
   angles gave errors 0.00146 and 0.00224. These are measured diagnostic
   points, not a general angular-count rule or full-window performance
   budget. The scaling run took 22.76 seconds.

   A separate controlled subsystem coupled neutrino density, velocity and
   shear to the Newtonian metric while prescribing photon, baryon and other
   spectator driving from the retained trajectory. For k=0.3 over eta 100
   to 400, 77 angles agreed with the l=256 reference to 6.47e-8 in shear
   and 3.68e-9 in the diagnostic-grid ISW source, each normalized by its
   reference peak. The l=192 and l=256 references agreed within 1.76e-8
   across the four measured outputs; the l=63 reconstruction agreed with
   retained states within 9.64e-6. The successful linear-deviation form
   took 25.46 seconds; an earlier direct formulation reached its 120-second
   limit. This partial feedback test is not a full coupled solve, practical
   runtime demonstration or scientific acceptance. Both records are in the
   same `sector-isolation/` directory.


   A bounded cost assessment evolved the retained k=0.3 prescribed-forcing
   subsystem from eta 50 through 11879.97 and sampled 6,660 source-grid
   points. The initial 1,799-angle estimate differed from 1,879 angles by
   0.01624 of the latter's peak shear. The 1,879 versus 1,959 and 1,959
   versus 2,039 comparisons gave 6.97e-7 and 6.85e-7 respectively; a fresh
   process verified all four saved arrays and comparison metrics. The
   1,879-angle diagnostic took 13.98 wall seconds and 103.39 CPU seconds;
   its two-case process peaked at 868,663,296 bytes RSS, including retained
   inputs and output sampling. These are not coupled-solver or full-matrix
   costs, and adjacent angular agreement is not scientific acceptance.

   The frozen LCDM initial point has 231 requested multipoles up to 2500;
   its ordinary full-surface plan starts with 256 k nodes through 0.40714.
   This single k=0.3 measurement therefore exposes a material scaling risk
   without establishing full-window practicality or a general angle rule.
   The full-support diagnostic and readback records are in the same
   `sector-isolation/` directory.


   A compressed prescribed-forcing experiment expressed the collisionless
   neutrino response as a spectral memory kernel and evaluated its causal
   convolution offline with FFTs. Over eta 50 to 11879.875 at k=0.3, its
   0.125-step shear differed from the retained 2,039-angle result by
   2.54e-6 of the reference peak on 6,659 source-grid nodes. The 2,048 and
   2,304 moment tails agreed to 4.93e-13 of peak shear; a fresh process
   verified the saved arrays and both comparisons. The experiment omitted
   the final 0.094 eta of retained support. The 2,048-tail process took
   3.04 wall seconds and 6.21 CPU seconds, peaking at 1,024,114,688 bytes
   RSS, including input readback and three sampled resolutions. Its step
   0.25 and 0.5 errors were 2.04e-5 and 1.65e-4 respectively.

   This measured offline convolution assumes the full theta_nu history is
   already available. It neither implements causal online feedback nor
   establishes coupled solver performance or scientific acceptance. The
   spectral experiment and readback are in the same `sector-isolation/`
   directory. A blocked online convolution with coupled feedback and
   independent error controls was tested on the shorter coupled subsystem:
   a dyadic online FFT convolution and implicit trapezoidal metric feedback
   used only already-computed history. Halving the step from 0.5 to 0.0625
   reduced peak-normalized shear error from 0.0022825 to 3.59e-5 and the
   diagnostic ISW error from 3.16e-6 to 4.76e-8 against the independently
   refined l=256 reference. A future-forcing change left the prefix exactly
   unchanged, while changing the later shear. Blocked and direct convolution
   agreed within 6.9e-16; a fresh process verified saved comparison arrays.
   The four-case diagnostic took 10.74 seconds including reference work;
   the finest online loop took 0.074 seconds, excluding setup. Prescribed
   spectators, finite kernel, short interval and diagnostic grids still limit
   the result. Full-support online cost, general contracts, and scientific
   acceptance remain to be established before production integration.

   A bounded full-support extension of the online subsystem reached eta
   11879.9375, 0.0314 before the retained endpoint. Independent 2,048 and
   2,304 moment kernels agreed within 4.24e-14 in absolute kernel value.
   With prescribed forcing, step 0.0625 differed from the retained
   2,039-angle shear by 1.87e-5 of its peak. With neutrino-metric feedback,
   step 0.125 versus 0.0625 differed by 1.08e-4 in shear, 1.05e-4 in
   velocity and 2.69e-7 in diagnostic-grid ISW, each peak-normalized. The
   finest coupled loop took 2.57 seconds; the four-case process, including
   two kernel constructions and input readback, took 12.68 wall seconds and
   17.91 CPU seconds, with 1,040,056,320 bytes peak RSS.

   A separate 1,879-angle coupled subsystem completed in 34.61 wall seconds
   and 245.60 CPU seconds. On six comparison chunks through eta 11878.97,
   its maximum per-chunk peak-normalized shear and velocity differences from
   the online 0.0625 result were 2.99e-4 and 3.44e-4. A fresh process
   verified the prescribed comparison and all six chunk arrays and metrics.
   Photon, baryon and other spectators were prescribed; neither this test nor
   its timings establish a full coupled solver, all-model applicability or
   scientific acceptance. Records are in the same evidence directory.


   Two more massless-neutrino feedback probes used retained k=0.03711 and
   0.16701 modes over eta 100 to 400. At step 0.0625, peak-normalized shear
   errors against independently refined hierarchies were 1.66e-7 and
   7.65e-6; diagnostic ISW errors were 2.48e-8 and 3.05e-8. Both causal
   prefix controls passed, and a fresh process verified the saved metrics.
   Spectator forcing remained prescribed.

   For each frozen 0.06 and 0.50 eV massive-neutrino point, a separate
   streaming-distance experiment used the model background and all 32
   declared Fermi-Dirac q nodes with a synthetic prescribed dipole. The
   q-weighted shear agreed with independently refined q hierarchies to
   1.02e-6 of peak over common support through eta 999.5 and 995.0,
   respectively; a fresh process reconstructed both weighted comparisons.
   These tests used neither physical q perturbations nor metric feedback.
   At 0.50 eV and q=0.02, the finest sampled bin still had 1.72e-4
   peak-normalized error and stopped at eta 998.55: slow streaming makes a
   uniform streaming-distance step coarse in physical time. Error controls
   and endpoint handling must cover both coordinates before a coupled
   implementation. The distribution runs took 22.98 and 19.84 seconds;
   these timings are diagnostic, not production budgets. All records are in
   the same evidence directory and do not establish scientific acceptance.


   A controlled 0.50 eV, q=0.02 endpoint test capped physical-time steps
   while retaining a uniform streaming-distance grid. It reached eta 1000
   exactly; reducing the maximum eta step from 0.50 to 0.125 reduced the
   synthetic shear error from 2.74e-7 to 4.05e-8 of peak. The finer case used
   51,273 nodes, so its cost is not evidence of practical full-distribution
   performance. A fresh process verified endpoint and error readback.

   A separate 0.06 eV test used the retained physical k=0.02 trajectory and
   q=0.61795, with a one-percent initial shear perturbation. The selected q
   bin and Newtonian metric responded to each other while the other q bins
   and species were prescribed. At maximum eta step 0.0588, the largest
   peak-normalized difference across density, dipole, metric and shear was
   2.67e-6 against an independently refined hierarchy. Its coefficient
   interpolation check was 8.25e-7 and its tighter-reference check stayed
   below 4.00e-7. A fresh process verified the saved comparisons. The
   retained trajectory has a historical execution identity and was used as
   prescribed evidence, not as current cached work. This single-bin test
   took 16.96 seconds and does not establish all-q coupled behavior or
   scientific acceptance.

   A further controlled 0.06 eV experiment coupled all 32 retained q bins
   simultaneously to the metric at k=0.02 over eta 50 to 400, with a
   one-percent initial shear perturbation per bin and other species
   prescribed. At eta step 0.125, the maximum per-bin shear difference was
   3.08e-7 of that bin's peak, the q-weighted shear difference was 1.93e-7,
   and the metric-deviation difference was 7.20e-6 of peak against a
   depth-refined reference. Halving the step reduced the measured errors;
   depth and tighter-integrator controls agreed within 1.57e-7. A future
   forcing change left the earlier prefix unchanged, disabling metric
   feedback changed weighted shear, and selected reduced linear solves
   matched dense solves within 6.9e-16. A fresh process reproduced the
   saved reference and comparison metrics.

   The direct nonuniform-history prototype took 0.53, 1.45 and 4.67 seconds
   for 701, 1,401 and 2,801 nodes respectively, excluding reference and setup;
   the complete diagnostic took 27.48 wall seconds and 90.28 CPU seconds.
   Its pairwise history work grows quadratically with time nodes, and the
   retained physical trajectory has a historical source identity. Neither
   this partial coupled test nor its timing establishes practical full-window
   performance or scientific acceptance. Records are in the same evidence
   directory.


   A causal running-spectral-moment prototype synchronized the same 32 q
   bins without pairwise history scans. On the sampled k=0.02 interval, a
   12-moment kernel approximation had maximum sampled absolute kernel error
   1.27e-11 against a 128-moment kernel. At eta step 0.125, the maximum
   per-bin shear difference from direct history summation was 1.06e-12 of
   that bin's peak; the q-weighted shear error against the deep reference
   remained 1.93e-7. The online loop took 0.172 seconds versus 4.67 seconds
   for direct summation, excluding their respective setup and reference work.
   A lower-order kernel, direct-history checks, future-forcing causality test
   and fresh-process array readback were retained as controls.

   This compression is phase-limited. In a separate sampled kernel study,
   the first tested candidate below 1e-10 absolute residual required six
   positive spectral modes at phase 7, 43 at phase 105 and 920 at phase
   3548.99; these are sampled candidates, not proven minima or observable
   error bounds. The short controlled trajectory uses historical physical
   data with prescribed other species. Full-support coupled cost, general
   applicability and scientific acceptance remain unestablished. The records
   are in the same evidence directory.

   A full retained-support diagnostic advanced all 32 massive q bins with
   metric feedback from eta 50 to 11863.672 at k=0.02, retaining the same
   historical physical inputs and prescribed other species. The sampled
   kernel residual was 1.06e-14 with 55 positive modes; this is not an
   observable error bound. The 0.125-step run used 94513 nodes and 8.16
   seconds in its online loop; the complete process took 32.83 seconds and
   peaked at 1.58 GB. Halving the step from 0.25 changed peak-normalized
   maximum-bin shear by 2.61e-7, weighted shear by 4.83e-9 and metric
   deviation by 2.16e-5. Direct-history spot checks agreed within 1.33e-15.
   Against the independent deep reference available only through eta 400,
   the finest run's respective errors were 3.07e-7, 1.92e-7 and 7.19e-6.
   A fresh-process readback confirmed these results and sampled coefficient
   interpolation errors below 8.30e-7 after refining the early coefficient
   grid; the coarser grid had reached 2.22e-5. The records are
   `sector-isolation/compressed-q-full-refined.json` and
   `sector-isolation/compressed-q-full-refined-readback.json` in the same
   evidence directory. Time refinement is not an independent full-support
   reference, and the prescribed species, single wave and sampled kernel do
   not establish production applicability or scientific acceptance.

   Adding responding cold dark matter (CDM) density and velocity to that
   controlled q-and-metric subsystem changed the peak-normalized metric
   deviation by 0.301 at k=0.02 compared with the CDM-prescribed control.
   At eta step 0.125, the full-support online loop took 8.66 seconds. Against
   an independently integrated hierarchy through eta 400, peak-normalized
   weighted shear, metric, CDM density and CDM velocity errors were
   2.07e-7, 9.08e-6, 2.73e-5 and 1.52e-5. The 64-to-96-depth and tighter
   integration controls differed by at most 1.38e-6 across these quantities
   and maximum-bin shear. Over full support, halving the step from 0.25 to
   0.125 changed those quantities by 1.66e-8, 2.71e-5, 1.53e-4 and 1.53e-4.

   A higher-wave k=0.04 candidate trajectory completed in 104.37 seconds,
   including 91.67 seconds of evolution. With 32 q bins, CDM and metric
   responding, the corresponding full-support diagnostic used 94 positive
   kernel modes and took 11.35 seconds in its finest online loop. Its
   eta-400 weighted shear, metric, CDM density and velocity errors against
   the independent depth-96 reference were 6.93e-7, 4.26e-5, 5.88e-5 and
   5.23e-5; reference controls differed by at most 1.13e-6. Full-support
   0.25-to-0.125 differences were 3.27e-8, 1.28e-4, 1.93e-4 and 1.93e-4.
   Fresh-process readbacks reproduced the comparisons and sampled physical
   coefficient interpolation errors below 8.37e-7. Both diagnostics use
   the one-percent initial q-shear perturbation and prescribe remaining
   species. The independent hierarchy covers only the early interval and the
   kernel residuals are sampled; these results are not scientific acceptance.
   Under `sector-isolation/` in the same evidence directory, the diagnostic
   and readback records are `compressed-q-cdm-full*.json` and
   `compressed-q-cdm-k004-full*.json`. A k=0.1 massive source attempt
   reached its 180-second limit without a retained trajectory; its record is
   `higher-k-massive-20261116/massive/candidate.json` under the completion
   evidence root. No higher-wave full-subsystem result is claimed for it.

   A later bounded k=0.1 source run completed in 231.02 seconds, with
   214.51 seconds and 309812 RK stages in evolution. Its controlled 32-q,
   CDM and metric diagnostic ran through retained eta 11863.672 with 225
   positive kernel modes. The 0.125-step online loop took 19.10 seconds;
   its eta-400 weighted-shear, metric, CDM-density and CDM-velocity errors
   against the depth-96 reference were 5.10e-6, 5.15e-4, 5.57e-4 and
   5.73e-4. Across full support, halving the step from 0.25 to 0.125 changed
   those values by 1.08e-6, 1.53e-3, 1.46e-3 and 1.46e-3 respectively.
   Readback confirmed these comparisons. At k=0.04, a separate depth-96
   versus depth-128 reference extended from eta 50 through 1000; depth and
   tolerance controls agreed within 6.22e-7. The 0.125-step weighted-shear,
   metric, CDM-density and CDM-velocity errors over this interval were
   6.87e-7, 4.27e-5, 6.35e-5 and 6.51e-5, confirmed by fresh readback.
   Other species remain prescribed and these are not acceptance results.
   The k=0.1 source record is under `higher-k010-bounded-20261116/` and
   the controlled diagnostics and readbacks are in the same earlier
   `sector-isolation/` directory.

   A 20-second sampled k=0.1 evolution profile attributed 15.25 seconds to
   RHS calls, with repeated singleton operand classification visible beside
   the equation program. Built-in floats are now identified directly as
   scalars while all other types retain per-stage shape and sequence checks.
   A separately bounded k=0.04 source comparison retained identical physical
   inputs and RK work; all 1022 native arrays and six source arrays matched
   bit for bit. Its integration times were 91.67 seconds before and 80.57
   seconds after, single observations on separate cold backgrounds. Source
   identities differ because the runtime changed. This is
   not a full-request speedup or acceptance measurement. The profile and
   comparison are retained under `high-k-rhs-profile-20261117/` and
   `high-k-shape-final-20261117/` in the completion evidence root.

   The k=0.1 controlled q, CDM and metric calculation was refined to a
   maximum eta step of 0.0625 across the same retained support. Its 189025
   nodes took 37.00 seconds in the online loop. Relative to the 0.125-step
   result, peak-normalized weighted shear, metric deviation, CDM density
   and CDM velocity changed by 2.67e-7, 3.86e-4, 3.70e-4 and 3.70e-4.
   Direct-history spot checks agreed within 1.58e-15. A separate hierarchy
   reference covered eta 50 through 1000 with depths 160 and 192; its depth
   and tighter-integrator controls agreed within 9.04e-7 across all reported
   quantities. Against depth 192, the finest result's respective errors were
   1.28e-6, 1.29e-4, 1.26e-4 and 1.20e-4. Fresh-process readbacks confirmed
   both comparisons. The prescribed source trajectory is from the earlier
   runtime identity, not a current cache entry; spectator species remain
   prescribed. The independent reference does not cover the full retained
   support, and these results do not establish scientific acceptance. The
   refined and extended reference records and their readbacks are named
   `compressed-q-cdm-k010-refined*.json` and
   `compressed-q-cdm-k010-extended*.json` in `sector-isolation/`.

   A controlled k=0.02 experiment over eta 200 to 400 coupled all 32
   massive q bins, CDM, baryons, photon temperature and polarization, and
   the metric. It used the physical Thomson drag and quadrupole collision
   block and a one-percent initial q-shear perturbation; massless neutrinos
   remained prescribed. At eta step 0.125, peak-normalized errors against
   a separately integrated hierarchy were 1.73e-7 for weighted shear,
   1.43e-5 for metric deviation, 1.80e-5 for baryon velocity, 1.59e-5 for
   the photon quadrupole and 5.01e-6 for the polarization quadrupole.
   Refining the q and photon hierarchy depths from 96 and 24 to 128 and 32,
   and tightening the integrator, changed reported reference quantities by
   less than 7.05e-7. Disabling photon and baryon metric feedback changed
   the metric deviation by 0.145 of its peak. A future-forcing control left
   the earlier prefix unchanged and changed later photon and q responses;
   fresh-process readback confirmed the comparisons and causality control.

   A multithreaded dense-solve attempt was stopped after 109 seconds without
   completing its first step grid. Reusing its retained reference, the
   single-threaded diagnostic took 0.43 seconds in the finest online loop;
   that excludes reference generation and setup and is not a production
   speedup. The source trajectory belongs to an earlier runtime identity.
   This bounded test does not cover the full window or all coupled species
   and does not establish scientific acceptance. Its records are
   `compressed-q-cdm-photon-baryon*.json` in `sector-isolation/`.

   The same controlled sectors were tested earlier, over eta 50 to 200,
   where the maximum photon-baryon drag rate was 374.06 per eta. An exact
   frozen-collision split was stable but its photon quadrupole error remained
   9.46e-3 at step 0.125; its separate collision exponential and momentum
   conservation checks agreed within 3.60e-15. A two-stage L-stable SDIRK
   experiment instead coupled each implicit stage to causal q-history
   quadrature. At step 0.125, peak-normalized weighted-shear, metric,
   baryon-velocity, photon-quadrupole and polarization-quadrupole errors
   against the independently integrated hierarchy were 1.52e-7, 3.62e-6,
   6.85e-6, 1.38e-5 and 1.34e-5. Step halving reduced these errors. The
   depth and tighter-integrator controls differed by at most 4.37e-7 and
   9.06e-8 respectively; sampled midpoint coefficient errors were at most
   1.12e-6. Direct q-history and stage-equation checks, future-forcing
   causality and fresh-process readback also passed.

   The SDIRK online loop took 1.15 seconds with one BLAS thread at the
   finest step, excluding physical setup and reference work. These are
   diagnostic algorithms, not changes to the production integrator. The
   source trajectory has an earlier runtime identity, massless neutrinos
   remain prescribed, and the bounded result is not scientific acceptance.
   The two experiments, coefficient check and readback are recorded as
   `compressed-q-cdm-photon-baryon-early-*.json` in `sector-isolation/`.

   A single continuous SDIRK diagnostic then advanced the same controlled
   sectors from eta 50 through 400 at k=0.02. At step 0.125, peak-normalized
   weighted-shear, metric-deviation, baryon-velocity, photon-quadrupole and
   polarization-quadrupole errors against a separately integrated hierarchy
   were 7.64e-8, 3.62e-6, 6.85e-6, 5.70e-6 and 1.60e-5. Each decreased on
   step halving. Reference depth and tighter-integration controls differed
   by at most 7.03e-8 and 5.34e-8 across the reported quantities. The
   independent early reference agreed on common nodes within 1.90e-9;
   direct q-history, stage-equation and future-forcing causality checks and
   fresh-process readback also passed. Midpoint physical-coefficient checks
   reached 1.12e-6 of peak, and the opacity pointwise relative error reached
   4.30e-6; these samples do not bound historical source interpolation.

   The finest online loop took 2.12 seconds with one BLAS thread, excluding
   physical setup and reference generation. The photon-baryon feedback-off
   control changed peak-normalized metric deviation by 0.369. This remains
   an experimental perturbation from an earlier source identity, with
   massless neutrinos prescribed; it is not the production integrator or
   scientific acceptance. The diagnostic, reference, coefficient check and
   readback are `compressed-q-cdm-photon-baryon-continuous-*.json` in the
   same `sector-isolation/` directory.

   A separate non-frozen diagnostic used the same total neutrino mass of
   0.06 eV with one massive species and Neff=3, leaving a nonzero massless
   component. Its physical source trajectory completed in 45.58 seconds,
   including 35.28 seconds of evolution. Over eta 50 to 400 at k=0.02,
   the controlled SDIRK experiment evolved massless-neutrino density,
   velocity, shear and hierarchy alongside the previous responding sectors.
   At step 0.125, peak-normalized massless density, velocity and shear errors
   against an independently integrated hierarchy were 3.60e-6, 5.64e-6 and
   7.66e-6; metric deviation and q-weighted shear errors were 3.71e-6 and
   7.22e-8. Refining the step reduced each error. Reference depth and tighter
   integration controls differed by at most 2.43e-7 and 2.62e-7 across all
   reported quantities. Disabling massless-neutrino metric feedback changed
   the peak-normalized metric deviation by 0.135. Direct history and stage
   checks, future-forcing causality and fresh-process readback passed.

   Midpoint physical-coefficient errors were at most 1.34e-6 of peak; the
   opacity pointwise relative error reached 3.25e-6. The finest online loop
   took 2.57 seconds with one BLAS thread, excluding physical setup and
   reference generation. The massless hierarchy was evolved explicitly in
   this diagnostic. Its non-frozen physical case and bounded perturbation
   do not establish production or scientific acceptance. The source record
   is under `coupled-mixed-neutrino-20261117/` in the completion evidence
   root; reference, diagnostic, coefficient and readback records are
   `compressed-q-mixed-neutrino-continuous-*.json` in `sector-isolation/`.

   A follow-up replaced the responding massless-neutrino hierarchy above
   density and velocity with a causal spectral shear history in the same
   non-frozen coupled test. Six positive modes gave a sampled kernel
   residual of 1.27e-11 against independently refined tails; this is not an
   observable error bound. At step 0.125, the peak-normalized massless
   density, velocity and shear errors against the independent hierarchy were
   3.55e-6, 5.59e-6 and 7.75e-6; metric and q-weighted shear errors were
   3.74e-6 and 7.22e-8. Step halving reduced the errors. Compared with the
   explicit-hierarchy SDIRK diagnostic at the same step, massless shear
   differed by 2.22e-7 of the reference peak. Direct-history, stage-equation,
   causality and fresh-process readback checks passed. The reduced solve had
   119 variables and the finest online loop took 2.35 seconds on one BLAS
   thread, excluding setup and reference generation.

   An initial experimental implementation omitted spectral mode weights;
   the independent massless-history control detected a normalized mismatch
   of 17.45 and that attempt was rejected. Restoring the weights reduced the
   corresponding direct-history discrepancies below 9.18e-15. The test
   starts with zero massless-neutrino perturbations and uses one physical
   case and bounded interval. It does not establish general initial-state
   support, production applicability or scientific acceptance. The
   diagnostic, rejected control and readback are recorded under the same
   `compressed-q-mixed-neutrino-continuous-compressed*.json` prefix.

   The same non-frozen test was repeated with massless density, velocity,
   shear and multipoles through l=24 initialized to one percent of their
   retained physical values; higher initial multipoles were set to zero.
   The compressed shear included the propagated nonzero initial hierarchy.
   Its homogeneous response agreed with an independently integrated tail
   to 8.06e-12 of peak, and omitting it changed massless shear by 0.135 of
   the reference peak in a negative control. At eta step 0.0625, errors
   against the independently integrated coupled hierarchy were 2.52e-7 for
   massless shear, 7.91e-7 for metric deviation and 7.31e-5 for polarization
   quadrupole, each normalized to the respective reference peak. Errors
   decreased under step refinement. Reference depth and tighter-integrator
   controls differed by at most 9.69e-8 across the reported quantities.
   Direct history, stage, causality and fresh-process readback checks passed.

   The finest online loop took 5.03 seconds with one BLAS thread, excluding
   setup and reference generation, while the explicit comparison ran
   concurrently. The compressed output does not reconstruct higher massless
   multipoles; their padded output slots are not physical results. This
   isolated initial perturbation was not checked as a constraint-consistent
   cosmological initial state. The one-case bounded diagnostic is neither a
   production implementation nor scientific acceptance. Its reference,
   experiments and readback are `compressed-q-mixed-neutrino-nonzero-*.json`
   in `sector-isolation/`.

   A further non-frozen mixed-neutrino diagnostic scaled the retained
   species perturbations by one percent and projected the initial metric onto
   the Einstein energy and momentum constraints. Initial normalized energy,
   momentum and shear residuals were below 1.43e-16; a deliberately altered
   metric produced residuals above 5.91e-3. At 701 sampled times from eta 50
   to 400, the reconstructed run's maximum normalized energy, momentum and
   shear residuals were 1.26e-7, 1.85e-7 and 7.67e-13. These local residuals
   do not establish the full scientific acceptance criteria.

   The compressed massless shear used six positive modes, while a separate
   128-moment spectral reconstruction recovered multipoles l=3 through 24.
   At step 0.0625, each reconstructed multipole differed from the deeper
   coupled hierarchy by at most 4.73e-6 of its own peak, with the largest
   error at l=24. That reference peak was 4.90e-13 and the maximum absolute
   difference was 2.32e-18. The l=24 relative error did not consistently
   decrease with step refinement; compensated summation and a 160-moment
   reconstruction did not remove it. This numerical limitation remains
   unresolved. The reference's depth and tighter-integrator controls, direct
   histories, causality and fresh-process readback were also checked.

   The finest online loop took 5.08 seconds on one BLAS thread, excluding
   setup and reference generation. This is a bounded diagnostic, not a
   production implementation or scientific acceptance. The reference,
   reconstruction variants, constraint series and readback are recorded
   under `compressed-q-mixed-neutrino-constrained-*.json` in the same
   `sector-isolation/` directory.

   An offline reconstruction test isolated the l=24 limit using a dense
   independently integrated reference. The 128-moment tail eigensystem,
   driven by reference neutrino velocity, retained a 4.97e-6 peak-normalized
   l=24 error at step 0.0625. A full-hierarchy spherical-Bessel and Gaunt
   reconstruction, driven by reference metric sources, reduced that error
   to 1.29e-7; its errors decreased under step refinement. Across l=2 to 24,
   the largest finest-step error was 1.60e-7 of the respective reference
   peak. This comparison supports a numerical limitation in the modal
   reconstruction, but does not prove a unique root cause.

   The full-hierarchy quadrupole kernel is not the truncated-tail kernel:
   their sampled maximum difference reached 0.663. Including the lower
   moments and metric sources gave agreement with an independent full
   eigensystem within 3.92e-15. The Gaunt coefficient, dense-reference,
   offline future-forcing and fresh-process readback checks also passed.
   The finest Bessel reconstruction took 0.17 seconds with one BLAS thread,
   excluding reference and source generation. FFT evaluation used complete
   reference histories, so this is neither an online coupled algorithm nor
   scientific acceptance. The reference, sources, boundary comparison and
   readback are recorded as `mixed-neutrino-constrained-bessel-*.json` and
   `compressed-q-mixed-neutrino-constrained-dense-reference.json` in the
   same evidence directory.

   A causal coupled SDIRK diagnostic now reconstructs the full massless
   hierarchy through multipole 24 from past stage sources and feeds its
   shear back into the metric and all species. On the same bounded,
   non-frozen mixed-neutrino case, halving the step from 0.5 to 0.0625
   reduced the peak-normalized multipole 24 error from 3.68e-6 to 5.78e-8;
   at the finest step the largest error among multipoles 3 through 24 was
   3.01e-7. Altering future forcing left both earlier states and stage
   sources unchanged. Independent direct stage-history reconstruction and
   fresh-process artifact readback passed. Sampled normalized energy,
   momentum and shear constraint residuals reached 1.25e-7, 1.85e-7 and
   8.03e-13 respectively. The finest online solve took 11.75 seconds with
   one BLAS thread, excluding setup and reference generation. Its direct
   history calculation has quadratic cost, so it is not yet a practical
   full-window method or scientific acceptance. The evidence is recorded
   as `mixed-neutrino-constrained-bessel-online*.json` in the same
   directory, with stage histories in its `attempts` subdirectory.

   A fixed-step causal dyadic FFT diagnostic handles the two staggered
   SDIRK stage sequences and feeds the reconstructed shear into the same
   coupled system. At all four tested steps its state histories agreed
   with the direct-history solve to within 4.80e-14 of each component's
   peak; the independent stage reconstruction and future-forcing controls
   also passed. At step 0.0625 the blocked coupled solve took 7.43 seconds,
   compared with 11.75 seconds for the direct solve on this machine, both
   excluding setup and reference generation. In a separate synthetic
   history check, blocked evaluation took 0.064, 0.124 and 0.237 seconds
   for 2048, 4096 and 8192 nodes per stage sequence, excluding kernel
   setup. Offline FFT and sampled direct sums agreed within 3.09e-14 of
   each moment's peak, and future-source changes left the prefix unchanged.
   These results are fixed-step, bounded diagnostics; adaptive stepping,
   other cases and full-window scientific acceptance remain open. Results,
   controls and readback are recorded as
   `mixed-neutrino-constrained-bessel-blocked*.json` in the same directory.

   The fixed-step coupled diagnostic was extended to eta 50 through 800
   for k=0.01 and 0.04, using separate retained mixed-neutrino histories
   for each wave. Each history generation had a 150-second limit; each
   reference and blocked investigation had a 230-second alarm within a
   240-second budget. At step 0.0625 the blocked solves took 15.71 and
   17.00 seconds respectively with one BLAS thread, excluding setup,
   retained-history generation and independent references. Against the
   refined references, the largest peak-normalized errors over massless
   multipoles 3 through 24 were 6.85e-8 and 1.73e-7. The largest error
   among the other reported fields was 7.42e-8 and 1.32e-6 respectively;
   both cases improved under step refinement. Direct stage-history,
   future-forcing and fresh-process readback checks passed.

   For k=0.04 the first depth comparison differed by 4.38e-4 at
   multipole 24, so a deeper reference was required. Increasing the
   q and photon/massless hierarchy depths from 128/48 to 160/64 reduced
   the largest reported reference-depth difference to 4.08e-8; the
   tolerance comparison differed by at most 8.72e-9. The separate retained
   histories took 29.64 and 93.89 seconds to generate for k=0.01 and 0.04.
   These controlled, non-frozen perturbations do not establish full-window
   scientific acceptance. The evidence and readback are recorded under
   `mixed-neutrino-long-*-bessel-blocked*.json` and
   `compressed-q-mixed-neutrino-long-*-reference.json` in the same
   directory, including the superseded shallower reference.

   A separate nonuniform-step diagnostic exercised causal history and
   rejected-step rollback on the earlier k=0.02, eta 50 through 400 case.
   It uses SDIRK step doubling, reference-derived peak scales for the
   low states and q shear, and direct Bessel history; higher massless
   moments are reconstructed but are not included in the error estimator.
   Tightening the local control from 2e-4 to 2e-8 reduced the reported
   polarization-quadrupole error from 5.51e-4 to 3.57e-6. At 2e-8 the
   largest peak-normalized error among massless multipoles 3 through 24
   was 2.11e-6. The solve used 1151 accepted steps and 160 rejections and
   took 17.96 seconds with one BLAS thread, excluding setup and reference
   generation. This local control is not a global error guarantee.

   Rejected histories restored exactly, a repeated trial reproduced its
   original result, and a future-forcing change left the adaptive prefix
   unchanged. Fresh-process readback independently reconstructed sampled
   Bessel and q histories within 2.89e-15 of their respective scales.
   The initial attempt exposed a floating-point endpoint mismatch; sharing
   the final endpoint between the full and half-step paths resolved it,
   and the failed result remains recorded. The bounded runs used 230- and
   150-second alarms within 240- and 160-second budgets. The adaptive test
   still uses quadratic direct history and reference-derived scales; it is
   neither a production algorithm nor scientific acceptance. Results and
   readback are under `mixed-neutrino-adaptive-bessel*.json` in the same
   evidence directory.

   A nonuniform running-memory diagnostic replaced direct massless shear
   history at each adaptive stage with 24-node angular quadrature and
   causal accumulators. On the same k=0.02 interval, its sampled kernels
   differed from direct Bessel values by at most 6.06e-15; a four-node
   negative control differed by up to 0.241. At local control 1e-6, the
   running solve and a direct-history replay on the identical stage grid
   agreed within 1.83e-14 of each state or q-shear reference peak, with
   a 1e-25 denominator floor. The running solve spent 0.074 seconds in
   stage shear history over 513 trials; an independently adapting direct
   solve spent 0.872 seconds over 525 trials. These timings exclude setup
   and do not cover the full
   history cost: all-multipole output still uses quadratic direct sums.

   The controller now scales its local estimate with the current and
   proposed states plus a floor of 1e-4 times the initial maximum state
   or q shear; it does not use reference peaks for its decisions. Changing
   the comparison reference left the recorded adaptive trajectory exactly
   unchanged. At control 1e-7, the largest reported field error against
   the independent reference was 1.26e-5, and the largest massless
   multipole 3 through 24 error was 6.75e-6. This floor and local estimate
   are diagnostic choices, not a demonstrated global error bound.

   Independent direct and running adaptive trajectories chose different
   grids despite agreeing closely when replayed on the same stages. Their
   largest state difference was 6.88e-5 of its reference peak for the
   polarization multipole 24, whose peak was 3.68e-22; among the reported
   low fields and massless multipoles the largest difference was 1.36e-7.
   Causality, rollback, reference-independence and fresh-process readback
   checks passed. Both earlier comparison failures remain recorded. The
   run had a 230-second alarm within a 240-second budget. This bounded
   investigation is neither production implementation nor scientific
   acceptance; evidence is under `mixed-neutrino-running-history*.json`
   in the same directory.

   On that bounded case, a factored 25-term Bessel power series reduced
   the multipole output reconstruction time from 0.957 to 0.283 seconds
   on the identical 380-step adaptive trajectory; the corresponding
   solve times were 2.669 and 1.989 seconds, excluding setup and reference
   generation. Output moments agreed within 2.43e-15 of their reference
   peak or a 1e-25 floor. Over the tested phase range 0 through 7, the
   series kernels agreed with direct Bessel values within 1.09e-14 of
   each kernel's peak; a five-term negative control failed this check.
   The series is explicitly limited to this phase range and the history
   sums remain quadratic.

   The continuous controller's direct and running variants first
   differed in an accepted time by 4.06e-11; their initially matching
   trial decisions diverged later, after the grids had drifted. A bounded
   diagnostic controller using halving and doubling chose identical grids
   and decisions for the two history variants at controls 1e-6 and 1e-7.
   Their largest state differences were 5.02e-14 and 6.27e-14 of the
   corresponding reference peak or floor. At 1e-7 the largest reported
   field error was 5.41e-6, and the largest massless multipole 3 through
   24 error was 2.91e-6. The dyadic controller is not a general stability
   or global accuracy guarantee. Causality, rollback and independent
   Bessel and q-history readback checks passed. The run used a 230-second
   alarm within a 240-second budget. These are non-frozen diagnostics,
   not scientific acceptance; results are recorded as
   `mixed-neutrino-series*.json` in the same evidence directory.

   The k=0.04, eta 50 through 800 diagnostic extended reconstruction to
   phase 30 using the series through phase 7 and piecewise Chebyshev
   interpolation thereafter. Across sampled intervals, the largest
   local peak-normalized kernel error was 3.41e-14; a lower-order
   interpolation failed its negative control. On 10385 retained lags,
   the hybrid and direct Bessel kernels took median times of 0.0082 and
   0.0631 seconds respectively, excluding coefficient setup. This is a
   bounded kernel measurement, and the history sums remain quadratic.

   The previous 24-node angular rule was inadequate over the longer
   phase range: its sampled kernel error reached 3.13e-6. The 40-node
   rule used here differed by at most 8.80e-15 on the sampled interval.
   At adaptive control 1e-7 the solve took 78.15 seconds, including
   57.13 seconds of output-history reconstruction but excluding setup
   and reference generation. Its largest reported field error was
   2.81e-6; the largest massless multipole 3 through 24 error was
   5.66e-7. The deeper reference's largest depth and tolerance
   differences were 4.08e-8 and 8.72e-9 respectively.

   The main investigation reached its 230-second alarm within the
   240-second budget before a full direct-output replay completed.
   Separate bounded controls completed: direct stage replay at 1e-5
   agreed within 1.41e-14 of reference peaks or the 1e-25 floor, while
   sampled independent Bessel and q histories agreed within 1.30e-15
   and 4.01e-13 of their respective scales. Same-process future forcing
   left the earlier trajectory unchanged. An initial comparison across
   separate processes differed at 2.23e-16 absolute and is preserved
   alongside the other diagnostic attempts. These controlled results do
   not establish scientific acceptance. Evidence is recorded under
   `mixed-neutrino-hybrid-*.json` and `hybrid-bessel-kernel-probe.json` in
   the same directory.

   A causal binary-block output history was then tested on the same
   k=0.04 coupled diagnostic. Completed stage sources are committed only
   after an adaptive trial succeeds; rejected trials leave the committed
   blocks unchanged. Each eligible block stores 24 Chebyshev source
   moments, while nearby sources are summed directly. At control 1e-7,
   output-history time fell from 57.13 to 5.58 seconds and total solve
   time from 78.15 to 25.09 seconds in separate runs, excluding setup
   and reference generation. The adaptive grid matched the prior direct
   sum, and all stored states and q shears agreed within 1.05e-14 of
   their reference peak or a 1e-25 denominator floor.

   An independent replay compared every stored output against the prior
   direct sum at controls 1e-5, 1e-6 and 1e-7. On the 1e-5 trajectory,
   increasing block order from 24 to 32 changed outputs by at most
   3.53e-14 of the reference peak or floor; a six-moment negative control
   differed by 0.0187. Independent sampled Bessel and q-history readback
   agreed within 1.89e-15 and 4.01e-13 of their respective scales.
   Future forcing left the coupled prefix unchanged, and rejected-trial
   rollback checks passed. The replay and coupled runs used 170- and
   230-second alarms within 180- and 240-second budgets. These bounded
   checks do not establish an interpolation error bound for arbitrary
   models or scientific acceptance. Results are recorded as
   `block-bessel-*.json` in the same evidence directory.

   A subsequent replay added an exact-arithmetic interpolation remainder
   bound for each source block. For order p, width w, wave k, and L1
   source weights A0 and A1, the bound is `(k*w)^p / (p!*2^(2*p-1))`
   times `(A0/(p+1) + 3*A1/(p+2))`. It follows from the angular integral
   for the spherical Bessel kernel and `|P_l(mu)| <= 1`; A0 and A1 include
   the respective metric-source and trapezoid weights. Blocks are split
   when this bound exceeds 1e-10 times their combined source weight. This
   is a diagnostic interpolation budget, not a global solver tolerance.

   Replays of the retained mixed-neutrino trajectories at k=0.01, 0.02
   and 0.04 respected that bound budget at every output. The largest
   accumulated bound was 3.77e-4 of its source-scaled budget; the k=0.04
   replay opened 1463 blocks. Their outputs differed from the retained
   direct sums by at most 7.82e-15 of the reference peak or floor, and
   order 32 refinement differed by at most 8.18e-15. A gated six-moment
   control made 8734 block-opening decisions; disabling the gate produced
   an error about 9.97e5 times the source-scaled budget. Future-forcing
   controls at k=0.02 and 0.04 preserved the earlier output prefix.

   The bound applies to exact Bessel kernels and exact arithmetic. Kernel
   approximation and floating-point error remain separate: an independent
   200-case probe found a maximum 7.66e-15 excess over the ideal bound,
   and sampled exact-kernel sums passed with an explicitly empirical
   floating-point allowance. The implementation rejects phases outside
   0 through 30 apart from a roundoff-sized endpoint allowance. These are
   replays of one non-frozen mixed-neutrino model,
   not a bound for the full solver or scientific acceptance. Each case
   had a 110-second alarm within a 120-second budget; evidence and
   readback are recorded as `block-bessel-bound-*.json` in the same
   directory.

   A bounded non-frozen wCDM diagnostic at w=-0.9, k=0.02 and eta 50
   through 400 coupled the declared PPF perturbation to the metric,
   photons, baryons and both neutrino sectors. At local control 1e-7,
   its largest reported field error against the deeper hierarchy reference
   was 5.47e-6, and the PPF correction error was 8.71e-7 of its reference
   peak. The solve took 5.17 seconds with one BLAS thread, excluding the
   retained-history and reference generation. The reference depth and
   tolerance controls differed by at most 3.59e-8 and 4.00e-8 respectively.

   The usual 24-moment block rule did not need to split on this interval.
   A six-moment test with a 1e-14 source-scaled budget triggered 7008
   splitting decisions; its outputs agreed with the baseline within
   8.10e-15 of the reference peak or a 1e-25 floor. The PPF algebra agreed
   with independently evaluated repository-compiled expressions within
   4.96e-16. Independent sampled Bessel and q-history readback, rollback
   and future-forcing prefix checks passed. Removing PPF feedback changed
   the largest reported field by 3.91e-8, comparable to the reference
   refinement differences, so this interval does not resolve its physical
   feedback effect. The runs used 230-second alarms within 240-second
   budgets. They do not establish full-window scientific acceptance;
   evidence is recorded as `ppf-block-*.json` in the same directory.

   A later non-frozen wCDM diagnostic used k=0.02 and eta 9000 through
   9750, where dark energy is more significant. With the PPF contribution
   to the metric evolution disabled after the common initial state, the
   metric changed by 2.27e-6 of its reference peak. Independent depth
   and tolerance refinements changed that metric by at most 2.18e-11 and
   1.97e-11 respectively. These comparisons resolve a numerical response,
   but do not establish a physically accepted PPF result.

   The initial diagnostic used retained massive-neutrino forcing; a
   separate closed perturbation evolved its own q hierarchy without that
   forcing and gave a similar response. Both diagnostics showed sampled
   energy and momentum constraint residuals up to 1.66e-6 and 6.44e-7.
   The closed diagnostic's residuals persisted under depth and tolerance
   refinement, so their cause remains unresolved and is comparable in
   scale to the metric response. The initial float64 shear residual was
   2.69e-11, below its 5.81e-10 roundoff estimate; a separate 50-digit
   calculation checked the cancellation. Initial moments above the retained
   hierarchy depths were set to zero. The reference runs used 230-second
   alarms within 240-second budgets. Readback passed; evidence is recorded
   as `ppf-late-*.json` in the same directory. Investigate the constraint
   drift before interpreting this response as physical acceptance.

   Background interpolation is a major source of that bounded diagnostic's
   constraint drift. Its independently interpolated `a(eta)` and `H(eta)`
   differed from the relation `da/deta = a*a*H/c` by up to 2.00e-3
   relative on the sampled window. A control retained the same initial
   scale factor and interpolated H(a), but integrated that relation for
   a(eta). Its energy residual fell from 1.65e-6 to 2.59e-9 and its
   momentum residual from 6.44e-7 to 1.00e-9. Tightening the control's
   background and perturbation integration changed the metric by
   3.96e-11 of its peak. An independent finite difference of the stored
   control scale factor checked the time-derivative relation.

   Increasing the requested background seed from 192 to 24576 nodes
   selected 53102 background nodes instead of 3796 and reduced the energy
   residual to 2.07e-8, although intermediate refinements were not
   monotonic. The control changes the diagnostic background interpolation;
   it is not a production repair or a full-model error bound. Its
   remaining energy residual and other sources still need investigation,
   and scientific acceptance remains open. Each bounded investigation used
   a 230-second alarm within a 240-second budget. Results and independent
   readback are recorded as `ppf-background-refine-*.json` in the same
   directory.

   `runtime/background.py` now integrates conformal time in log scale
   factor and derives the inverse scale factor, its first two derivatives,
   and H from that same mapping. Durable background tables rebuild and
   validate the mapping, and their cache identity distinguishes the new
   time calculation. The bounded late-time wCDM diagnostic using this
   implementation reached sampled energy and momentum residual maxima of
   5.29e-10 and 2.17e-10; the PPF feedback-off metric difference was
   2.28e-6 of its reference peak. This diagnostic remains separate from
   the frozen full-window scientific acceptance.

   Focused background tests compare the time mapping and expansion against
   analytic histories and independent integration for LCDM, massive
   neutrinos, wCDM, curved wCDM and w0wa. A bounded wCDM single-mode
   production probe completed in 49.36 seconds, compared with 48.61
   seconds for the previous single run on this machine; these timings are
   not a full-request budget. One broader focused test run was interrupted
   after 85 tests passed, before the run completed. The native diagnostic
   evidence is under `ppf-background-final-*.json` and the production probe
   under `coupled-mixed-neutrino-20261117/ppf-mapping-final/` in the
   completion evidence directory. Scientific acceptance remains open.

   After that mapping correction, the 23-case completion preflight passed
   in 72.56 seconds; it did not solve or accept spectra. A bounded LCDM
   native-history comparison with matched stock CAMB used the existing
   eta 10--1100 Mpc and k=0.0001, 0.02 per Mpc component test. Both the
   original and doubled temporal/hierarchy runs passed the 2% component
   bound; their largest CAMB discrepancies were 1.249% and 1.234%, and
   their largest difference was 0.208%, within the 0.5% refinement bound.
   These runs took 17.29 and 35.06 seconds, respectively. Full reference
   input contracts and the preflight source identity matched. The analogous
   initial Planck run reached its 180-second limit without a completed
   comparison. Evidence and attempt logs are in
   `completion-evidence/mapping-reassessment-20261120/`. These bounded
   component results do not establish full-window scientific acceptance.

   A 60-second profile of the Planck k=0.02 mode identified duplicate
   momentum-grid context construction in the scalar background and hierarchy.
   They now reuse one stage's q moments only when all declared parameters
   and physical inputs agree exactly. The same 60-second partial profile
   advanced from 29,794 to 37,048 RHS calls; these instrumented counts are
   not full-request speedup measurements. Focused tests check matching and
   mismatched cache owners. With the unchanged component contract, a new
   matched Planck comparison completed in 198.31 seconds wall time; its
   largest peak-normalized difference was 0.4244%, within the 2% bound.
   The full CAMB input contract matched the frozen point. The first
   complete retry exposed a scratch-report serialization failure; the
   corrected retry and source hashes are retained under
   `completion-evidence/planck-momentum-reuse-20261120/`.

   An independent doubled temporal/hierarchy run retained both Planck mode
   histories before its 360-second limit, but the producer did not return.
   The unchanged-source retained histories pass the 2% reference-component
   test and the existing 0.5% refinement comparator; their worst refinement
   difference is 0.2182%. The result is partial because the producer did
   not finish. Its snapshots and assessment are under
   `completion-evidence/planck-refinement-20261120/`. Neither these bounded
   component results nor their runtimes establish scientific closure.

   A source-identical repeat with a 480-second limit again retained both
   histories, identical to the first snapshots, but did not return. Repeated
   stack samples after the second snapshot located the delay at the native
   measurement function's return; they do not establish its underlying
   cause. The repeat and samples are under
   `completion-evidence/planck-refinement-completion-20261120/`. The
   completed producer and full scientific acceptance remain outstanding.

   Two shorter, source-identical high-k Planck diagnostics stopped after
   25 and 45 seconds of refined mode evolution. The momentum cache held
   12,336 and 23,362 entries, respectively; scalar-base caches held 13,919
   and 24,987. Sampled momentum and scalar-base entry dictionaries each
   occupied 26,032 bytes shallow, excluding their referenced objects.
   Peak resident measurements were 1.33 and 1.36 GB, and explicitly
   clearing the three sampled caches took 0.78 and 1.55 seconds. These
   partial measurements expose growing request-local state but do not prove
   that cache cleanup caused the full producer's delayed return. Results
   and limits are in `completion-evidence/planck-cache-diagnostic-20261120/`
   and `completion-evidence/planck-cache-diagnostic-45s-20261120/`.

   Scalar background, scalar base and momentum stage contexts now retain
   at most 512 recent entries per cache, evicting the least recently used;
   evicted coordinates are recomputed. A repeated 25-second Planck mode
   diagnostic measured 512 entries in each cache and 1.03 GB peak resident
   memory. A matched Planck
   native component run completed in 110.65 seconds and reproduced every
   previously retained history and source value bit for bit. Its independent
   before/after single-run times are telemetry, not a general speed claim.
   A kinetic regression also forces eviction in all three caches and checks
   all evolved histories and source arrays exactly. Evidence is under
   `completion-evidence/planck-bounded-stage-final-20261120/` and
   `completion-evidence/planck-bounded-stage-cache-20261120/`.

   The unmodified refined Planck native producer then returned within a
   360-second limit, completing in 294.80 seconds wall time. Both coarse
   and refined component comparisons pass their 2% bound, and the existing
   refinement comparator passes its 0.5% bound with a worst difference of
   0.2182%. The refined report exactly matches the earlier retained snapshot.
   Source identity remained unchanged. The returned report and assessment
   are under `completion-evidence/planck-refined-bounded-cache-20261120/`.
   This is bounded native component evidence; full-window scientific
   acceptance remains outstanding.

   A fresh ordinary LCDM ell=2 TT request, with no numerical overrides,
   stopped at 235.03 seconds under a 240-second limit. Peak RSS was
   958,152,704 bytes. It wrote 39 histories and 10 background products,
   and recorded five pilot publications but no completed primary mode.
   Its first evolution comparison found a 0.010008286 relative error in
   the temperature ISW history at k=1e-6 per Mpc against the unchanged
   0.01 bound. The request matches the earlier ordinary probe, but its
   physical and numerical dependency identities both differ; the older
   products were not reused. The attempt retained its current identities,
   failures and durable work under
   `completion-evidence/ordinary-bounded-stage-cache-20261120/`. It did
   not return a spectrum or establish scientific acceptance.

   A matching-identity continuation stopped at 235.05 seconds under the
   same limit. It recorded 26 history hits, 10 product hits and restored
   one RK checkpoint with 678 intervals and 654,136 stages. The promoted
   256-to-512 evolution comparison also failed: `theta_gamma26` at
   k=0.3 per Mpc had relative error 0.01042236 against 0.01. It wrote
   further products but returned no spectrum. Those hit counts are not
   counts of distinct physical modes. The continuation and its unchanged
   identities are recorded in `second.json` in the same evidence directory.
   The automatic convergence search and scientific acceptance remain open.

   Two further matching-identity continuations each stopped at the same
   235-second signal. The first restored an RK checkpoint with 2,428
   intervals and 623,428 stages and completed the k=0.3 pilot. The second
   restored a different checkpoint with 986 intervals and 631,648 stages,
   and published two histories from a four-mode pilot batch. They recorded
   42 and 45 history hits, respectively; these are not distinct mode counts.
   Neither returned a spectrum or completed the next refinement comparison.
   Their retained work and observations are in `third.json` and `fourth.json`
   in the same evidence directory. Scientific acceptance remains open.

   A read-only, matching-identity replay reached the next uncached work in
   11.82 seconds, with 53 history hits, 15 product hits and no writes. At
   the 512-sample tier, the selected central and endpoint intermediate-to-
   base state and source comparisons all passed their 0.01 bound; their
   largest relative error was 0.00650415 for the k=0.3 temperature monopole.
   This is selected-pilot evidence, not full-request convergence. The first
   uncached integration is k=0.03711427835 per Mpc, with 31,178 time nodes,
   194,920 scheduled RK stages and no matching checkpoint. Its surrounding
   pilot batch also contains k=0.16701075258 per Mpc. Later work remains
   unmeasured. The replay, identities and observations are recorded in
   `retained-audit-20261120.json` in the same evidence directory.

   A matching-identity continuation published the two remaining native
   pilot histories at k=0.03711427835 and 0.16701075258 per Mpc, then
   stopped at 235.04 seconds. It recorded 53 history hits, 15 product hits
   and 10 history writes, with no completed primary mode or spectrum. A
   subsequent read-only replay made no writes and reached the next uncached
   independent evolution: k=0.00309377320 per Mpc in the four-mode pilot,
   with the 320-sample override, 2,345 actual time nodes and 15,020
   scheduled RK stages. No matching checkpoint exists for that work.
   Further independent comparisons remain; these publications alone do not
   establish convergence. The continuation and replay are `fifth.json` and
   `retained-audit-after-fifth.json` in the same evidence directory.

   The next matching continuation completed the independent pilot work and
   stopped at 235.03 seconds after publishing five further native histories.
   A read-only replay checked all seven selected pilot modes at the
   512-sample evolution tier: every intermediate-to-base state and source
   comparison passed the 0.01 bound, with a largest relative error of
   0.00650415. The request has not returned a spectrum. The next uncached
   integration is k=0.16701075258 per Mpc on a 121,690-node grid; its
   matching RK checkpoint retains 2,361 intervals and 196,952 stages out
   of 844,712 scheduled stages. Further numerical and physical checks remain.
   The continuation and replay are `sixth.json` and
   `retained-audit-after-sixth.json` in the same evidence directory.

   The matching continuation restored that checkpoint and published the
   k=0.16701075258 native history before stopping at 235.08 seconds. A
   read-only replay made no writes and found the next work at k=0.3 per
   Mpc on a 240,486-node grid. Its matching checkpoint contains 3,701
   intervals and 645,536 of 1,655,724 scheduled RK stages. The request
   has not returned a spectrum; later checks remain unmeasured. Details
   are in `seventh.json` and `retained-audit-after-seventh.json` in the
   same evidence directory.

   The next matching continuation restored 645,536 RK stages, published
   the k=0.3 native history and retained an independent background-axis
   source comparison. It stopped at 235.01 seconds without a spectrum.
   A read-only replay passed that background-axis check and reached the
   next uncached integration at k=0.00927931959 per Mpc: 8,906 time nodes,
   44,684 scheduled RK stages and no matching checkpoint. This check and
   the retained histories do not establish full-request convergence or
   scientific acceptance. Details are in `eighth.json` and
   `retained-audit-after-eighth.json` in the same evidence directory.

   A matching continuation published three of the four next independent
   pilot histories, including k=0.00927931959, before the 235.06-second
   stop. It returned no spectrum. A read-only replay made no durable
   history or product writes and identified the remaining k=0.3 per Mpc
   integration: 239,067 time nodes and 1,647,652 scheduled RK stages,
   with no matching checkpoint yet. Further comparisons remain unmeasured.
   The continuation and replay are `ninth.json` and
   `retained-audit-after-ninth.json` in the same evidence directory.

   The next matching continuation stopped at 235.19 seconds while evolving
   that k=0.3 mode. Its new checkpoint retains 98,524 completed intervals
   and 1,085,484 of 1,647,652 scheduled RK stages. It returned no spectrum
   or additional completed pilot history. The bounded attempt and exact
   identities are recorded in `tenth.json` in the same evidence directory.

   A matching continuation restored 1,085,484 RK stages and completed that
   k=0.3 history. The independent hierarchy-depth comparison failed: its
   temperature ISW source at k=0.3 differed by 0.04491976 against the 0.01
   bound. At k=0.16701075258 the same source differed by 0.01821715. The
   solver promoted its controls and stopped at 235.03 seconds, without a
   spectrum. A read-only replay found the next k=0.3 independent evolution
   with a 128-sample override; its matching checkpoint retains 591,200 of
   945,956 scheduled RK stages. The comparison arrays, continuation and
   replay are retained in `eleventh.json` and
   `retained-audit-after-eleventh.json` in the same evidence directory.
   These comparisons do not establish full-window scientific acceptance.

   A current-identity diagnosis reconstructed both retained k=0.3 ISW
   sources from their native states to within 9.18e-8 of their source peaks.
   At the difference peak, the Phi-gradient and neutrino-shear terms account
   for 75.54% and 24.46% of the signed change; photon shear contributes
   -0.00385%. The current and historical discrepancy curves have correlation
   0.999999999997 over eta 100--1000 after interpolation. The historical
   sector isolation identified dominant massless-neutrino sensitivity, but
   that isolation was not rerun under the current identity.

   On the current retained higher-tier trajectory, the l=28 terminal RHS
   differs from the higher-tier recurrence by 0.40784 in relative L2 over
   eta 250--400. A controlled subsystem using the retained l=29 drive
   reproduces higher-tier shear to 4.63e-6 of its peak over eta 100--400;
   the existing terminal closure differs by 1.507. Both use the same retained
   theta_nu and initial states. A tighter oracle repeat differs by 5.09e-8
   of peak, and fresh-process readback reproduces the results. The forcing
   and metric feedback are prescribed, so this establishes boundary
   sensitivity in that subsystem, not a validated coupled replacement or
   scientific acceptance. Records are under
   `completion-evidence/hierarchy-current-diagnosis-20261120/` and
   `completion-evidence/hierarchy-current-readback-20261120/`.

   A current-identity causal angular-transport diagnostic coupled massless
   neutrino density, velocity and shear to the Newtonian metric at k=0.3
   over eta 50--400; photon, baryon and other spectator histories remained
   prescribed. The 77-angle result differed from a depth-256 hierarchy by
   at most 5.43e-7 of the respective output peaks over eta 100--400; the
   depth-192 comparison and its tighter repeat differed from that reference
   by at most 7.10e-7 and 6.51e-7. Increasing from 77 to 93 angles changed
   the measured outputs by at most 1.20e-6. A 64-angle control differed by
   0.0178 and failed the predeclared 1e-4 diagnostic bound. Changing the
   forcing after eta 300 left the prefix through eta 250 unchanged and
   changed later outputs. Fresh-process array readback reproduced the
   metrics. The calculation took 23.74 seconds under a 120-second limit.

   The first scratch report compared internal perturbation coordinates with
   differently ordered physical-output scales. Its angle and future-response
   metrics were invalid; the corrected report compares physical outputs and
   retains both attempts. Evidence is under
   `completion-evidence/hierarchy-current-coupled-20261120/` and
   `completion-evidence/hierarchy-current-coupled-v2-20261120/`. This is one
   controlled LCDM subsystem over a shortened interval, not a production
   replacement, full-window test or scientific acceptance.

   A current-identity mixed-neutrino diagnostic extended causal angular
   transport to eta 50--800 at k=0.04. It used a non-frozen 0.06 eV point
   with one massive species and 32 q bins; neutrinos, photons, baryons, CDM
   and metric perturbations responded around a retained physical trajectory.
   The initial metric was projected onto the Einstein constraints. A fresh
   physical history and independent depth/tolerance references were generated
   under fixed limits; neither the point nor this interval replaces a frozen
   scientific case.

   The first candidate kept photon and polarization depths at 24. Although
   selected low moments agreed, independent readback exposed peak-normalized
   l=24 errors of 0.537 and 0.418, respectively. Those results are retained.
   With both depths raised to 48, all 142 retained perturbation states at
   40 angles differed from the reference by at most 6.59e-8 of their own
   peaks; all 32 q-bin shears differed by at most 1.05e-9. Increasing to
   56 angles changed any retained state by at most 9.57e-8. The independent
   reference depth and tolerance controls differed by at most 9.78e-8 and
   6.67e-8 across retained states. A 24-angle control failed the predeclared
   1e-4 bound. Altering the prescribed q forcing after eta 600 left the
   prefix through eta 500 unchanged and affected later outputs.

   At 1,501 sampled times the candidate's maximum normalized energy,
   momentum and shear residuals were 2.62e-8, 3.73e-8 and 2.04e-11.
   Fresh-process readback reproduced the comparisons and residuals. The
   history, reference and corrected candidate took 101.44, 74.41 and 73.29
   seconds wall time respectively; each had a fixed limit. These controlled
   linear perturbations and their prescribed retained trajectory do not
   establish a production replacement or scientific acceptance. Evidence is
   under `completion-evidence/hierarchy-current-mixed-20261120/`.

   A current-identity late-time PPF diagnostic tested the same causal angular
   treatment at k=0.02 and eta 9000--9750 in non-frozen wCDM, w=-0.9, with
   0.06 eV in one massive species and 32 q bins. Its constraint-projected
   initial perturbations are one percent of the retained physical history;
   q moments above 28 and other moments above 24 start at zero. PPF, massive
   and massless neutrinos, CDM, photons, baryons and metric perturbations
   respond with closed q evolution around the retained background. The
   40-angle result agreed with a deeper hierarchy to 1.62e-7 across all 143
   retained state components and to 4.88e-12 across individual q shears,
   using each component's maximum reference magnitude as its scale. The
   maximum 40-versus-56-angle difference was 3.94e-7; depth and tolerance
   reference controls were 1.57e-7 and 1.59e-7. A 24-angle negative control
   differed by 1.0. Each is assessed against the diagnostic bound 1e-4.
   Suppressing PPF feedback changed the metric by 2.27e-6. A one-percent
   artificial angular driving change after eta 9500 left the prefix through
   eta 9400 unchanged and produced a later response of 6.14e-3. Sampled
   energy, momentum and shear constraint residual maxima for the candidate
   were 5.27e-10, 2.16e-10 and 6.20e-11. Saved arrays and controls were
   independently read back. The physical history, deep reference and angular
   candidate took 57.00, 17.64 and 15.99 seconds respectively. Evidence is
   under `completion-evidence/hierarchy-current-ppf-20261120/`. This is one
   controlled, shortened-interval diagnostic; it does not establish a
   production replacement, full-window agreement or scientific acceptance.

   Two additional non-frozen wCDM PPF diagnostics used the same one-species,
   32-bin setup and constraint-projected, truncated initial perturbations.
   At k=0.02 and eta 5000--5750, the 40-angle result differed from its deeper
   reference by at most 4.13e-8 across all retained states and 3.67e-11 in
   individual q shears; 40 versus 56 angles differed by at most 5.73e-9.
   At k=0.04 and eta 10700--11450, 40 angles failed the same 1e-4 diagnostic
   bound: the maximum relative error was 4.995e-2 in massless l=24. Increasing
   to 56 angles reduced the maximum error over all 143 states to 2.11e-6 and
   over individual q shears to 7.95e-13; 56 versus 72 angles differed by at
   most 2.13e-6. Deeper and tighter reference controls were at most 4.49e-8
   in the earlier case and 1.38e-6 in the higher-k case. The failing 40-angle
   result remains a negative control for the latter; 24 angles similarly
   failed the earlier case. A one-percent artificial future angular driving
   change left both prefixes unchanged and produced later responses of
   6.28e-3 and 9.81e-3. PPF feedback suppression changed the metric by
   5.80e-7 and 8.77e-7. Candidate energy, momentum and shear residual maxima
   were respectively 4.49e-10, 1.52e-10 and 1.49e-11 in the earlier case,
   and 1.83e-10, 9.28e-11 and 3.18e-10 in the higher-k case. Saved arrays and
   controls were independently read back. Evidence is under
   `completion-evidence/hierarchy-ppf-sweep-20261120/`. These examples expose
   a need to choose angular resolution with the propagation range; they do
   not establish an adaptive rule, production replacement or scientific
   acceptance across the full windows.

   A bounded angular-count sweep explored that dependence for the same
   truncated l=24 initial states and 750-unit intervals. For each requested
   prefix, u=k*(eta-eta_start), it chose a fixed count for the entire prefix:
   N=4*ceil((30+u/2)/4). This empirical rule was fitted to the higher-k wCDM
   diagnostic, not derived as a general bound. At each of its 1501 sampled
   prefixes through u=30, the maximum per-component, prefix-scaled error
   across all retained states and q shears was 1.70e-5. The two wCDM holdout
   intervals through u=15 gave maxima 7.96e-8 and 4.06e-7. Replacing 30 by
   26 made the same check fail, with respective maxima 1.38e-2, 3.77e-3 and
   5.36e-3. The corresponding depth and tolerance controls remained below
   1.78e-6. These comparisons independently read back the saved arrays; each
   prefix uses its own maximum reference magnitude for each component.

   A separate non-frozen mixed-neutrino LCDM holdout sampled u through 30.
   Its full-interval-scaled maximum under the same selection was 1.43e-7,
   but strict prefix-relative comparison failed near the initial time:
   its l=24 reference starts at 3.30e-27 while the angle reconstruction's
   initial absolute difference is 5.10e-18. Its initial relative error is
   therefore about 1.55e9; the full-interval scale uses later values and
   cannot establish relative accuracy for that initial prefix. The empirical
   rule is evidence for further investigation, not a universally validated
   bound, a demonstrated changing-count solver or scientific acceptance.
   Sweep and readback evidence is under
   `completion-evidence/hierarchy-ppf-sweep-20261120/` and
   `completion-evidence/hierarchy-current-mixed-20261120/`.

   A high-precision initial-projection investigation isolated this near-zero
   l=24 failure. For the 32-angle mixed-neutrino initial state, 80- and
   120-digit Gauss projections reproduced the 3.30e-27 input moment with
   errors below 4.29e-83 and 8.56e-124. The saved double-precision projection
   differed by 5.10e-18. An a posteriori initial-only bound adds half the
   sum of the absolute differences between each computed double-precision
   weighted term and its high-precision ideal, plus the standard dot-product
   rounding bound with gamma_(2N+4). It gave 1.11e-17 for N=32, exceeding
   the observed error; a deliberate node perturbation produced 2.90e-14 and
   exceeded that bound. The saved projections for N=28, 40 and 48 also fell
   within their independently evaluated bounds. Weight representation was
   the largest of the separately bounded input contributions for N=32.
   These bounds use a high-precision ideal and apply to this initial
   projection, not later evolution or an arbitrary model. The allowed absolute
   error for 1e-4 relative accuracy on this moment is only 3.30e-31, so the
   measured double-precision bound cannot establish that accuracy.

   As an offline diagnostic, subtracting each initial projection offset made
   the initial moment exact but left a prefix-relative error of 3.65e6 by
   u=0.02. This did not rerun coupled feedback and is not an implementation.
   Independently read-back evidence is under
   `completion-evidence/angular-roundoff-20261120/`. The strict near-zero
   condition remains unresolved; no observable acceptance tolerance changed.

   An isolated short-range experiment evolved the mixed-neutrino initial
   massless moments directly with a component-wise compensated Taylor series
   of the streaming hierarchy. It tested free streaming and a manufactured
   exponential l=2 source, without coupled feedback, at 11 values from u=0
   to u=2. Against independent analytic angular solutions projected with
   80-digit, 64-point and 120-digit, 96-point quadrature, the depth-64,
   order-100 double-precision series had maximum relative errors of
   3.62e-15 and 4.18e-16 over nonzero reference moments through l=24; the
   exact initial zero moments were checked separately. The two reference
   projections differed by at most 9.61e-57, and a depth-96, order-140
   series control differed by at most 1.08e-16. At u=0.02 the 32-angle
   double projection's l=24 relative error was 1.21e9; a second-order series
   negative control erred by 1.67e-3. Omitting the manufactured source gave
   a 0.907 maximum relative error at u=2. Saved arrays were independently
   read back. This demonstrates a stable short-range candidate for these
   sampled, prescribed-source examples, not a bound for all initial states,
   a feedback-coupled method, a production replacement or scientific
   acceptance. Evidence is under
   `completion-evidence/angular-stable-short-20261120/`.

   A frozen-coefficient coupled diagnostic then used the non-frozen mixed
   neutrino point at k=0.04 and eta=50. The 2230-state system included 32 q
   bins, massless neutrinos, photons, polarization, baryons, CDM and metric
   feedback; coefficients and retained q drivers were held at their initial
   values through eta=50.025, or u=0.001. The assembled matrix agreed with
   the direct coupled derivative to 1.96e-16 in a scaled check. At four
   sampled times, the order-100 double series differed by at most 1.87e-15
   over 246 selected state components, including individual q shears and
   moments through l=48, from an 80/120-digit matrix-series reference. Its
   precision/order reference control was below 1.50e-80. Turning off massless
   shear feedback changed the final metric by 2.40e-5; a second-order
   negative control failed. A DOP853 comparison retained l<=24 to 1.74e-10
   and its l=24 moment to 6.71e-17, although its worst selected l<=48
   component had a large relative error near zero. Over nine repeats, median
   series and DOP853 times were 15.67 ms and 1.77 ms, excluding setup; the
   latter used 83 right-hand-side evaluations. Saved arrays and the matrix
   were read back independently. This is one short, frozen-coefficient
   arithmetic and cost comparison, not a time-varying coupled integration,
   production performance result or scientific acceptance. Evidence is under
   `completion-evidence/hierarchy-current-mixed-20261120/coupled/`.

   Two subsequent time-varying coupled comparisons tested DOP853 against
   independently stepped, midpoint-frozen order-30 moment series, using
   32--256 steps and Richardson extrapolation. They used nine sampled times:
   the mixed-neutrino point at k=0.04 over eta 50--51 and the non-frozen
   wCDM PPF point at k=0.02 over eta 9000--9020. In each case, 32 q bins,
   photons, polarization, baryons, CDM and metric responded; the PPF case
   also included dark-energy feedback. Relative to the extrapolated series,
   DOP853's maximum window-scaled error over all selected l<=24 states and
   individual q shears was 9.24e-9 and 4.61e-7, respectively. Pointwise
   l=24 relative errors were at most 6.16e-16 and 6.08e-12. The last two
   extrapolated references differed by at most 2.17e-8 and 1.58e-11; deeper
   hierarchy controls differed from tighter DOP853 solves by at most
   1.04e-9 and 2.75e-14. These double-precision controls share the prescribed
   physical coefficients; they are not high-precision full-system references.

   Freezing coefficients instead changed a selected component by 0.115 and
   4.33e-3, respectively. Suppressing massless shear feedback in the first
   case or PPF feedback in the second changed the metric by 3.37e-3 and
   6.16e-8. Single-run DOP853 times were 0.114 s and 0.017 s, with 737 and
   86 right-hand-side evaluations. The 64-step series took 0.060 s and
   0.066 s and differed from the extrapolated reference by 2.42e-5 and
   5.77e-7. These bounded timings exclude setup and do not establish a
   general performance ranking. DOP853 satisfies this diagnostic bound in
   both examples; longer intervals, other models and full-window acceptance
   remain untested. Arrays and controls were independently read back under
   `completion-evidence/hierarchy-current-mixed-20261120/coupled/` and
   `completion-evidence/hierarchy-current-ppf-20261120/coupled/`.

   Longer bounded comparisons reused the source-identical deeper references
   with physical time-varying coefficients. They covered the mixed-neutrino
   case at k=0.04 over eta 50--125 and the wCDM PPF case at k=0.02 over eta
   9000--9250. DOP853 differed from the references by at most 3.73e-8 and
   1.58e-5 across selected l<=24 states and 32 individual q shears, against
   the 1e-4 diagnostic bound. Their depth and tolerance controls were below
   6.89e-8. The midpoint series initially missed the mixed-case bound at
   1.29e-4; refining it to 5144 steps reduced the error to 3.23e-5, with a
   9.62e-5 difference from the preceding refinement. The 1000-step PPF
   series differed by 4.08e-7. Suppressing the respective massless or PPF
   feedback changed the metric by 3.48e-2 and 7.63e-7.

   In single runs including the respective shared setup, the bounded mixed
   DOP853 and refined series took 16.45 s and 18.75 s; the PPF DOP853 and
   series took 13.95 s and 14.87 s. These include model, history and
   coefficient preparation but are coupled-mode diagnostics, not complete
   spectrum requests. DOP853 used 17087 and 344 right-hand-side evaluations.
   Both series and DOP853 met this limited diagnostic bound after refinement;
   these timings do not select a production algorithm. Saved arrays and
   references were independently read back under
   `completion-evidence/hierarchy-current-mixed-20261120/coupled/` and
   `completion-evidence/hierarchy-current-ppf-20261120/coupled/`.

   Existing cold and resumed ordinary LCDM ell=2 TT request records were
   checked against all 122 recorded source hashes, which still match. Both
   stopped at their 235-second limits without a completed primary mode or
   spectrum; the resumed attempt had 85 history hits and a 2.15 GB peak RSS.
   They give no completed end-to-end timing. The initial evolution failure
   at k=1e-6 was followed by passing promoted tiers, as recorded above;
   higher-k hierarchy convergence and full-request cost remain unresolved.
   Evidence is under
   `completion-evidence/ordinary-bounded-stage-cache-20261120/`.

   A fresh read-only, source-identical replay reached the same retained-work
   boundary in 26.80 seconds, with 95 history hits, 22 product hits and no
   history or product writes. At k=1e-6 the intermediate-to-base ISW error
   was 0.010008286 at the 128 tier, then 0.006326176 and 0.003142953 at the
   promoted 256 and 512 tiers, both below the unchanged 0.01 bound. The
   initial discrepancy's physical cause is not established, but that pilot
   passed after promotion; it is not the latest retained blocker.

   Independent readback of the hierarchy-depth source arrays reproduced ISW
   errors of 0.044919760 at k=0.3 and 0.018217147 at k=0.16701075258, both
   above 0.01. The earlier current-identity sector diagnosis attributes the
   k=0.3 difference peak to the metric derivative and neutrino shear and
   exposes terminal-boundary sensitivity under prescribed forcing; it does
   not prove a coupled repair. After the hierarchy promotion, the replay
   reached the uncached k=0.3 integration with 945956 scheduled RK stages.
   Its retained checkpoint report records 591200 stages and two chunk
   manifests; their hashes were verified, but restoration was not rerun.
   The previous attempts stopped at their explicit limits while advancing
   work; this evidence does not establish a deadlock. The replay and array
   readback are `retained-audit-verification-20261121.json` and
   `failure-readback-20261121.json` in the same evidence directory. Neither
   a complete request nor scientific acceptance has been established.

   A controlled high-k LCDM comparison then coupled massless-neutrino,
   photon, polarization, baryon, CDM and metric perturbations at k=0.3 over
   eta 50--400. The initial state used one percent of the retained high-tier
   trajectory through l=42, with higher moments initially zero and the
   metric projected onto the energy and momentum constraints. Unlike the
   earlier spectator test, all listed sectors responded. A direct-equation
   check agreed with the assembled evolution matrix to 5.44e-16.

   A 96-angle boundary with photon and polarization depths 128 differed from
   a depth-256 reference by at most 4.30e-7 across all 78 retained states and
   7.53e-8 in the derived ISW source, each normalized by its reference peak.
   Increasing to 112 angles changed retained states by at most 1.22e-7;
   raising photon and polarization depths to 160 changed them by 1.21e-7.
   The independent depth-192 and tighter-reference controls differed by at
   most 7.99e-8 and 3.91e-7. The 64-angle control failed, with a 0.646
   maximum retained-state error. Suppressing neutrino shear feedback changed
   the reference metric by 9.39e-4. A one-percent artificial angular drive
   after eta 300 left the prefix through eta 250 unchanged and produced a
   later response of 1.24e-2. Sampled angular energy, momentum and shear
   constraint residual maxima were 1.05e-9, 4.92e-8 and 5.30e-10. Saved
   arrays and controls were independently read back.

   The deep-reference, angular-comparison and future-control processes took
   63.86, 72.97 and 19.89 seconds; each had a 140-second signal limit. These
   controlled, shortened-interval LCDM perturbations use the same assembled
   physical coefficients and BDF family in the reference and candidate. They
   do not prove general scalability, a production replacement, a universal
   solver error bound or scientific acceptance. Evidence is under
   `completion-evidence/hierarchy-highk-full-coupled-20261121/`.

   A further high-k diagnostic used wCDM with w=-0.9, one 0.06 eV massive
   species, 32 q bins and PPF at k=0.3 over eta 9000--9100. Its initial
   perturbations were transferred from a k=0.04 history and the metric was
   projected onto the initial constraints; this is a controlled initial-value
   problem, not a physical high-k trajectory. All listed species, the metric
   and PPF responded. The 64-angle result differed from the tighter reference
   by at most 7.17e-6 across 143 retained states, 7.70e-13 across individual
   q shears and 4.22e-7 in the derived ISW source. The 64-versus-80-angle
   difference was 8.10e-7; a 32-angle control failed at 0.0696. Reference
   depth and tolerance controls were 4.20e-8 and 7.34e-6. Suppressing PPF
   feedback changed the metric by 7.20e-8; suppressing massive shear feedback
   changed it by 3.80e-5. Candidate energy, momentum and shear constraint
   residual maxima were 2.22e-12, 8.47e-13 and 1.39e-10.

   The unsegmented future-driving control changed the earlier prefix by
   2.64e-8, above its 1e-8 diagnostic bound. Separately integrating both
   branches with a boundary at the forcing change gave zero sampled prefix
   difference and a later response of 1.82e-2. An unshifted stricter BDF
   reference failed because its requested step fell below time-coordinate
   spacing; integrating the same equations from elapsed eta succeeded.
   At the shared looser tolerance, the two coordinates differed by at most
   2.56e-7 across retained states. These are diagnostic controls, not a
   production implementation or permission to change tolerances. Each
   diagnostic process had a 75-second signal limit. The arrays, negative
   controls and failures
   were independently read back under
   `completion-evidence/hierarchy-highk-mixed-ppf-20261121/`. This test does
   not establish a high-k physical history, universal applicability or
   scientific acceptance.

   A source-identical native RK prefix was subsequently generated at the
   actual k=0.3 wCDM point with one 0.06 eV massive species and 32 q bins.
   Seven checkpointed, bounded processes took 756.58 seconds in total and
   reached eta 9000.54 after 923724 RK stages; an earlier uncheckpointed
   attempt also hit its 110-second limit. The captured prefix precedes the
   normal completed-mode validation and is not an accepted full history.
   The controlled comparisons below retained available initial moments
   through l=28, set higher moments to zero and projected the metric onto
   the initial constraints. At eta 50 the projection changed the retained
   metric by 6.73e-7 of its magnitude; at eta 9000 it changed it by 1.18e-7.

   Over eta 50--150, the 64-angle result differed from the deeper reference
   by at most 9.85e-8 across retained states and 7.30e-8 across individual q
   shears. The depth and tolerance controls were at most 5.02e-8 and
   9.94e-8. A 32-angle control failed at 0.537. PPF's metric effect was below
   the numerical-control difference in this early interval, so it was not
   resolved there. In the eta 9000--9100 comparison, where the background
   dark-energy fraction rose from 0.224 to 0.235, the 64-angle error was
   9.90e-6 across retained states and 1.97e-14 across q shears; the derived
   ISW source differed by 6.17e-10 of its reference peak. The 64-versus-80
   angle, depth and tolerance controls were at most 1.27e-5, 6.11e-7 and
   9.07e-6. The 32-angle control failed at 0.558. Suppressing PPF feedback
   changed the metric by 1.36e-9, above the metric control differences;
   suppressing massive shear feedback changed it by 3.79e-7. An event-split
   future-driving control left the sampled prefix unchanged and produced a
   later response of 1.26e-2. Candidate energy, momentum and shear residual
   maxima were 2.18e-12, 8.45e-13 and 2.05e-8. Array readback passed.

   The stricter diagnostic BDF solve at absolute eta 9000 again failed at
   the time-spacing limit; the elapsed-eta formulation completed with the
   same diagnostic tolerances. Its largest initially scaled drive was an
   initially zero q30 l=29 moment driven by l=28. A constant-derivative
   scalar control reproduced the absolute-time failure and elapsed-time
   success, including through the repository's scaled-continuous helper.
   That helper passed both time origins at planner-default tolerances, so
   the control does not establish a production failure. No tolerance or
   production code changed. Records are under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`. These
   bounded tests do not establish complete physical-mode convergence,
   universal applicability or scientific acceptance.
   The native k=0.3 mode was then resumed from its matching durable
   checkpoint at eta 8691.14 and completed to eta 11716.90 in 100.96
   seconds, including retained native and source products. It used 978088
   RK stages in total, including 917532 restored stages. An earlier
   110-second attempt used different thread settings and therefore started
   a separate checkpoint identity; it did not contribute to this result.
   Readback verified finite, hashed arrays and the current physical and
   numerical identity: the complete native history has 59307 nodes and
   the source product has 7017 nodes. All 1022 retained state slots at
   both previously captured prefixes match the complete history exactly.
   This validates artifact continuity, not full-history convergence or
   matched CCMBS--CAMB scientific acceptance.

   Full-history phase convergence is not yet established. A finer native
   run with an evolution phase step of 0.05 reached a durable checkpoint
   at eta 39.86 before its 290-second limit. Its first 593 native nodes
   were retained and independently verified. Additional native runs at
   0.025 and 0.0125 completed through eta 35.06. These were compared with
   the ordinary run, whose exact-collision scalar phase cap is 0.1, on the
   same 562 nodes. Physical identities matched and all 1022 state arrays
   passed finite and digest checks. Differences below are maximum absolute
   differences divided by the finest run's peak for each state.

   For baryon density, successive differences were 1.88e-2, 1.67e-2 and
   9.48e-3; for the photon monopole they were 9.34e-3, 6.93e-3 and
   4.00e-3. For Phi they were 3.39e-4, 2.52e-4 and 5.47e-4. The last
   difference is not smaller for every state, so this prefix does not
   demonstrate phase convergence or identify the cause. These state
   differences alone are not an observable error-budget assessment. The
   bounded finer run is checkpointed, but no refined full history or
   full-window comparison has been completed. Readback and run records are
   under `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   A controlled investigation isolated a major contributor to that early
   phase sensitivity. On the active fast-collision manifold, the current
   batched path projects at step boundaries but evaluates intermediate
   RK stages without projecting their trial states. In one physical stage
   at eta 20.08, restoring the trial state's fast constraint changed
   theta_b by -1.59e-3 and the baryon-density derivative by 1.61e-3;
   direct equation readback accounted for the derivative change. Four
   common-state local intervals at eta 10, 20, 30 and 34 showed nearly
   first-order one-to-two-substep differences in baryon density. An
   experimental stage-projection intervention reduced those differences
   by factors of 1.17e4 to 8.08e4; forced-inactive controls were exactly
   unchanged.

   In separate experimental full-prefix runs through eta 35.06, the
   0.05-versus-0.025 baryon-density difference fell from 1.67e-2 to
   1.15e-4 of the experimental finer peak, and the photon-monopole
   difference fell from 6.92e-3 to 1.16e-4. Phi fell from 2.52e-4 to
   1.35e-5, while the photon quadrupole still differed by 8.33e-4.
   All retained arrays and common grids passed readback. This intervention
   is diagnostic, not a validated solver change: its constrained evolution,
   inactive and transition behavior, generality, performance and full
   histories still require independent verification. No production code
   or scientific tolerance changed. Evidence is retained under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   Independent checks now cover two active intervals and the first physical
   fast-manifold exit at eta 35.06 for this one wCDM mode. A segmented
   DOP853 solve repeatedly converged the same declared projection and
   served as an independent time-integrator control. At eta 20, one
   experimental projected stage reduced the baryon-density error from
   4.07e-5 to 7.45e-10 relative to that reference. Near eta 34, the
   projected-stage baryon-density error was also smaller, but the
   baryon-velocity error at one substep was 2.41e-4 versus 8.66e-5 for
   the current method. The 64-versus-128-segment reference difference
   for that velocity was 1.87e-6. These normalized local comparisons do
   not establish an independently validated physical fast-manifold model.

   At the actual exit, a BDF solve of the declared streaming and collision
   equations agreed with the 4096-substep split result to 3.34e-8 across
   41 selected states, each scaled by its initial or final magnitude.
   Its tolerance control was below 2.50e-9; successive split refinements
   reduced the maximum discrepancy by approximately four. The collision
   generator and array readback were checked separately. An analytically
   solvable three-state model also exercised entry and exit: four active
   substeps gave maximum errors of 1.79e-2 for the current method and
   5.41e-7 with experimental stage projection, with inactive step-size
   controls and an exact inactive negative control. These bounded checks
   do not validate all fast variables, declarations or transitions, so
   the stage-projection intervention is not yet an implementation decision.
   Evidence is under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   The near-exit fast-state discrepancy was traced further with an
   extrapolated segmented DOP853 control. Repeating the existing projection
   to its fixed point at stage and step boundaries did not remove the
   first-order fast-variable error. A separate experimental tangent
   evolution instead differentiated the converged constraint map with
   respect to state and time. At eta 34, its one-substep maximum error
   across the 41 selected states was 1.05e-8, versus 2.67e-4 for stage
   projection alone; the independent reference extrapolation control was
   6.55e-11. At eta 20, the tangent result was within 1.28e-12 on the
   same selected states. Three finite-difference spacings agreed on these
   local probes. Removing the state-tangent term restored the fast-state
   discrepancy; the explicitly bypassed inactive case was exactly equal.

   A mixed active/inactive manufactured system with a time-dependent
   constraint independently checked the tangent condition and inactive
   row isolation. A physical two-interval probe crossed the actual exit:
   the tangent experiment with four active and 4096 inactive substeps
   agreed with a constrained-DOP853 plus full-equation BDF reference to
   3.88e-8 across 41 states; BDF tolerance control was 2.02e-8. The local
   finite-difference prototype took 17.85 seconds versus 1.59 seconds
   for the current method over the same seven active substep counts.
   These are bounded diagnostic timings, not full-mode budgets. The
   tangent formulation is not yet a production change: efficient,
   declaration-general derivatives and broader physical, transition,
   convergence and performance validation remain necessary. No scientific
   tolerance changed. Readback and controls are retained under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   A subsequent directional prototype differentiates the converged
   projection along the state and time direction together. This does not
   assume a linear projection map. A nonlinear manufactured constraint
   exposed the earlier linear-map shortcut: its constraint-derivative
   residual was 7.31e-2, versus 3.60e-11 for the centered directional
   calculation. A mixed active/inactive row control was exactly unchanged.
   In local physical probes, the centered calculation agreed with the
   independently stepped, extrapolated constraint reference to at most
   1.05e-8 over 41 selected states at the previous wCDM point; at a
   mixed-neutrino LCDM point, maxima at eta 20 and 34 were 2.55e-10 and
   6.11e-12. A massless-neutrino LCDM point gave maxima of 1.76e-12 and
   1.04e-8 over nine selected states. These are local constrained-state
   comparisons, not complete histories or scientific acceptance.

   Scaling the linear wCDM state by 1e-12 exposed an absolute projection
   stopping rule in the diagnostic prototype: the selected-state maximum
   discrepancy rose to 6.82e-9. A relative stopping rule gave at most
   2.01e-11 for scales from 1e-12 through 1e12 on that probe. A one-sided
   directional experiment reduced local evaluation cost but introduced
   step-size-dependent error; at the wCDM point its 1e-5 spacing gave
   4.39e-9 at four substeps. It took 7.10 seconds over seven substep
   counts versus 1.53 seconds for the current method. These measurements
   do not justify a production shortcut or change to the error budget.

   A symbolic implicit-tangent prototype solved one- and two-variable
   nonlinear constraints with nonsingular fast Jacobians, passed
   directional and singular-Jacobian controls, and evaluated 1000
   tangents in 0.007 and 0.010 seconds respectively on this machine.
   These timings exclude constructing constraints and finding the projected
   state. Mapping general collision declarations and their conserved
   nullspaces to such constraints, differentiating the complete graph,
   and validating actual solver cost remain open. No production code or
   scientific tolerance changed. All arrays and identities passed
   readback under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   A further prototype maps one compiled exact fast-collision block into
   implicit tangent equations. It derives the collision matrix's left-null
   invariants, combines them with the fast projection's fixed-point
   equations, and differentiates the resulting local system numerically.
   The three physical probes each had four block targets of rank three,
   one conserved combination and 52 damping targets. Across all 56 fast
   states at eta 20 and 34, the mapped derivatives differed from converged
   directional controls by at most 4.71e-9 under the recorded scaling;
   one finer-spacing reference control differed by 1.12e-7, limiting that
   comparison's precision. Componentwise convergence was necessary to
   resolve tiny high multipoles. Nonlinear manufactured full-rank and
   rank-deficient blocks with up to two invariants passed independent
   directional controls; a time-varying rank-one case also matched
   symbolically differentiated equations. A defective invariant/nullspace
   pairing was explicitly rejected.

   The numerical Jacobian prototype is not a practical solver path. On
   the wCDM eta 34 interval, four active substeps took 6.76 seconds
   versus 0.024 seconds for the warmed current method; its 41-state
   maximum difference from the independent constrained reference was
   1.92e-11, with a 6.55e-11 reference control. A reused factorization was
   cheap in isolation, but reusing a middle-stage matrix at neighboring
   stages produced up to 2.26e-2 normalized fast-state difference and
   8.15e-6 absolute invariant-derivative error. It is not safe to reuse
   blindly. An absolute Jacobian perturbation failed the invariant guard
   after scaling the physical state by 1e12. Scaling perturbations to the
   overall state restored agreement on this linear probe over 1e-12 to
   1e12, but does not establish correctness for heterogeneous units or
   general nonlinear declarations.

   These are bounded single-block diagnostics. Multiple or overlapping
   operators, changing rank, general scale selection, efficient graph
   derivatives, whole-solver cost and full scientific comparisons remain
   open. No production code or scientific tolerance changed. Evidence and
   readback are under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   A bounded sparse-derivative prototype traced the declared equation and
   value dependencies into a conservative fast-projection pattern. For the
   three physical probes above, 128 of 3136 entries were structurally
   retained; six colors reduced centered projection evaluations from 112
   to 12. At eta 20 and 34 the colored and dense numerical Jacobians and
   mapped tangent solutions agreed exactly on all 56 fast states. The
   collision matrix was recomputed at three neighboring stages as its
   entries changed; the colored results retained the invariant there. A
   nonlinear manufactured block also preserved its invariant and exposed
   an intentionally omitted dependency. Its time-varying dependency was
   structurally retained even when numerically zero at the first epoch.

   On the wCDM eta 34 local interval, four substeps took 2.02 seconds
   with colored derivatives versus 6.76 seconds with dense derivatives;
   the retained 1022-state results were identical. An experimental
   invariant-preserving sparse Newton projection took 1.32 seconds and
   differed from the iterated projection by at most 9.15e-16 under the
   recorded per-state scaling. Its nonlinear manufactured controls also
   converged to the iterated projection. The warmed current method took
   0.026 seconds on that interval. These timings are local measurements
   from separate runs, not full-solver budgets or scientific acceptance.

   The prototypes cover one exact fast block, state-independent collision
   metadata and conformal-time equations. General coordinate rates,
   multiple or overlapping blocks, state-dependent operators, changing
   rank, scale-aware differencing and production performance remain open.
   The structural coloring must not be inferred from numerical zeros, and
   changing numerical operators must not reuse stale factorizations. No
   production code or scientific tolerance changed. Source identities and
   arrays passed readback under
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`.

   Follow-up pruning retained exact physical graph behavior in 36 forcing and
   36 conservation controls per point across PPF wCDM, massless LCDM and
   massive-neutrino LCDM. Twelve deliberately violated or nonfinite
   conservation controls per point preserved the original failures. For 100
   evaluations, median full/pruned forcing times were 0.0457/0.0023 seconds
   for PPF, 0.0034/0.0013 for LCDM, and 0.0326/0.0022 for massive LCDM.
   The retained conservation graph used two of 1,089 PPF value steps and two
   of 1,085 massive-LCDM steps; its median 100-validation time fell from
   0.0984 to 0.0018 seconds for PPF and 0.0960 to 0.0018 for massive LCDM.
   Original conservation rules and tolerances remained active.

   Declaration controls used a renamed compiled graph with nonlinear
   feedback: 24 scalar/vector forcing comparisons were exact, 24 two-rule
   conservation cases retained the original outcomes, and an omitted
   dependency was detected. Twelve manufactured collision cases covered
   full-rank and rank-deficient blocks with up to two invariants. A changing
   rank was identified as unsupported. These are compiled graph and
   manufactured controls, not scalar-solver coverage.

   A response-Jacobian prototype used the declared block's linear response
   to forcing, `T + K @ F_z`. Across two stages per physical point, it
   matched centered differences of the full projection to at most
   2.72e-12 for massless LCDM, 8.45e-13 for massive LCDM and 1.93e-12 for
   PPF. Its invariant-Jacobian residual stayed below 1.4e-16. Six paired
   single-threaded four-substep runs measured these local medians:

   | Point | Current (s) | Response prototype (s) | Ratio |
   | --- | ---: | ---: | ---: |
   | PPF wCDM | 0.01996 | 0.05464 | 2.7x |
   | Massless LCDM | 0.00222 | 0.03993 | 18.0x |
   | Massive LCDM | 0.01729 | 0.05147 | 3.0x |

   The prototype's selected-state errors were below their independent local
   reference controls, but it remained slower on all three paired probes.
   These local measurements do not support production integration. The run
   used the current arm64 macOS host, Python 3.11.14, NumPy 1.26.4,
   SciPy 1.12.0, and one OpenMP/BLAS thread. Exact arrays, source hashes and
   independent calculations are retained in
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/`, including
   `fast-projection-readback.json`.

   A per-stage PPF profile found 34 response-Jacobian calls repeating 272
   declared collision-target solves. Reusing the target response only when
   the exact stage, blend and coefficient bytes matched cut this to 72 solves
   per local interval; all retained state arrays stayed exactly equal. Six
   paired runs reduced the response prototype median from 0.05464 to 0.04953
   seconds, a 9.3% gain, but it remained 2.32 times slower than the current
   path at 0.02136 seconds. This bounded cache is not a production candidate.

   The same PPF probe exposed a larger measured cost: 630 calls to
   `_declared_momentum_grid_context` took 28.88 seconds in an unprofiled
   run, with 609 calls from `_resolve_declared_background_context`. A
   separate cProfile run attributed 709 of 735 calls to that resolver.
   These counts vary across attempts; both runs used local source probes,
   not full-history or matched-spectrum acceptance. The call and time record
   is retained under the output root in
   `completion-evidence/hierarchy-physical-highk-ppf-20261121/` as
   `fast-projection-overhead-readback.json`.

   A background-only q-context path now computes the same exact density
   fraction, present density, and rest density consumed by background
   closure, then skips hierarchy-only velocity, pressure, momentum, shear,
   and per-bin context materialization. Full hierarchy calls retain their
   detailed q outputs. Scalar and vector contexts matched the full producer
   exactly for PPF wCDM, massive-neutrino LCDM, and massless LCDM; the full
   resolved background graph also matched exactly on scalar points and
   vectors of 6 and 256 scale factors. The first scratch projection failed
   PPF parity because it omitted the declared `relativistic_density`
   normalization. Adding that branch restored exact parity and informed the
   production path.

   In 20 local repetitions over 512 scale factors, full versus
   background-only q-context time was 9.38/2.05 ms for PPF and 9.32/2.24 ms
   for massive LCDM. Three full background-resolver calls over 512 points
   took 1.78/0.60 ms for PPF and 1.68/0.56 ms for massive LCDM. These
   bounded measurements show 4.2-4.6x less q-context time and 2.9-3.0x less
   resolver time on those probes; the massless case has no active q runtime.
   They are local microbenchmarks, not full-history timings or acceptance.

   The bounded PPF four-substep profile captured scale-array sizes. Of 631
   q-context calls, 609 came from background resolution; 490 handled
   4,096-element vectors and one handled the 2,011,021-element background
   grid. The measured q-context time was 19.86 seconds, versus the earlier
   28.88 seconds across 630 calls, a 31% reduction in these local runs. The
   profile finished its bounded local projection diagnostic in 29.81
   seconds. Its serialized physical inputs matched the retained historical
   seed and reference, but their source identities did not; those arrays
   were used only for this timing probe. This is not physical acceptance
   or matched full-window evidence. Multiple or overlapping operators,
   state-dependent collision matrices, changing rank, other coordinate
   rates, whole-history cost, and matched full-window comparisons remain
   open. No tolerance or scientific acceptance criterion changed.

   A follow-up generated a PPF interval reference with the current physical
   and numerical source identities (`6da97f5414b4` and `6353dd3bd2e7`). The
   121.4-second DOP853 run covered eta 34.059443–34.259441 with 32, 64, and
   128 segments; the largest selected-state difference from the 128-segment
   result fell from 5.58e-6 at 32 segments to 1.86e-6 at 64. Its frozen
   starting prefix came from source identity `aac245f9d081`, with identical
   serialized physical inputs. The subsequent local timing profile verified
   both current reference identities and made six alternating four-substep
   timing pairs on that same prefix. Median times were 34.85 ms for the
   current path and 138.95 ms for the implicit prototype; the median paired
   ratio was 3.84x, with the prototype slower in all six pairs. Across nine
   selected state variables, the current path's largest relative error was
   1.40e-4 and the prototype's was 1.92e-11; the reference refinement control
   was at most 6.55e-11. That first local interval was not an
   independently evolved current-source history, a full-window comparison,
   or scientific acceptance. The reference arrays and paired timings are
   retained in `completion-evidence/hierarchy-physical-highk-ppf-20261121/`
   under
   `ppf-active-dop853-fine/` and
   `ppf-response-context-current-reference/`.

   A fresh current-source history prefix now replaces that historical seed.
   The bounded production-path evolution captured 558 eta nodes through
   34.259441 in 42.16 seconds, with 911 substeps and 3,644 RK stages. Its
   physical and numerical source identities match the new DOP853 reference.
   Across the same nine selected state variables, the maximum DOP853
   refinement difference fell from 5.73e-6 at 32 segments to 1.91e-6 at
   64; the extrapolation control was at most 6.76e-11. Six alternating
   four-substep timing pairs measured medians of 34.34 ms for the current
   path and 164.04 ms for the implicit prototype, a 4.25x median paired
   ratio. The current path's largest relative state error was 1.41e-4 and
   the prototype's was 1.95e-11; the prototype remained slower in all six
   pairs. The history prefix, current-source reference and paired profile
   are retained under `ppf-current-source-prefix/`,
   `ppf-current-source-interval-reference/`, and
   `ppf-response-current-source-reference/`. This is one local interval,
   not full-window or scientific acceptance evidence.

   The current-source completion preflight passed all 23 frozen bindings in
   67.01 seconds without a CCMBS solve. Two bounded attempts for
   `model_wcdm.yml:w_minus_09` used the preflight source identity and retained
   the frozen 295-multipole (ell 2–2500), 11-spectrum request. The first
   attempt timed out at 298.56 seconds in evolution. Before timing out, the
   scalar `temperature_isw` history comparison at k=1e-6 inverse Mpc and
   eta=260.2045 found 1.1182% relative error, above the unchanged 1% limit;
   the next evolution grid increased from 264 to 528 nodes. The second
   five-minute attempt reused 13 durable histories and eight products, but
   again stopped during evolution at its bound. Its last heartbeat showed
   801 of 398,434 work units in one RK group and estimated 7,991.9 seconds
   for that group alone; future work remained unknown. Neither attempt
   completed a production spectrum or achieved numerical, parity, or
   scientific acceptance. Reports and bound records are retained under
   `completion-evidence/cases/` for case hash
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/`.
   No case, window, or tolerance changed.

   Rechecking the retained k=1e-6 native-refinement arrays with the existing
   source-history estimator gives 1.8115% relative error from 665 to 1,056
   evolution nodes, then 0.5696% from 1,056 to 1,322 nodes. The worst eta
   values are 258.2448 and 256.2126, respectively. The finer pair is below
   the unchanged 1% history limit; this history diagnostic is not a completed
   spectrum or scientific acceptance.

   Batched RK heartbeats now record exact k values for groups of up to eight
   modes, otherwise the k range, plus eta-grid bounds and interval count.
   They emit this metadata before the first RK interval. The current-source
   preflight passed all 23 frozen bindings in 67.37 seconds without a CCMBS
   solve. A five-minute repeat of the unchanged WCDM window used the same
   source identity, reused 26 durable histories and eight products, and
   still did not complete a production spectrum. It identified the high-work
   singleton at k=0.40714285714285714 inverse Mpc, on eta=[0.004156738,
   11773.975327] Mpc with 119,043 intervals and 398,434 weighted RK work
   units. After 151.4 seconds in that scope, 878 intervals and 25,830 work
   units were complete; its estimated scope remainder was 2,184.4 seconds.
   This estimate covers only the active mode group, and later adaptive work
   remains unknown. The earlier 7,991.9-second reading came from a much
   earlier heartbeat and is not a full-request estimate. No spectrum,
   numerical, parity, or scientific acceptance passed.

   An engine-scoped cProfile run then used a fixed 150-second bound for the
   unchanged completion request. It reused 26 durable histories and eight
   products, wrote no new history or product, and stopped before completing a
   production spectrum. It reached the high-work singleton at
   k=0.40714285714285714 inverse Mpc and eta=[0.004156738,
   11773.975327] Mpc. Over 31.1 seconds in that RK-group scope, the heartbeat
   advanced from 27,750 to 30,310 weighted work units and from interval 878
   to 880. cProfile perturbs Python throughput, so this is not a production
   timing or full-request estimate. The profile is retained under
   `completion-evidence/production-profile-20261122/`. In the captured work,
   `_batch_rhs` accounted for 31.8 cumulative seconds across 11,776 calls;
   the generated row-equation function used 15.2 seconds, and
   `_integrate_batched_rk4` used 35.3 seconds. Product retention took 32.5
   seconds, including 19.5 seconds in zlib compression. These overlapping
   costs do not predict full-request time.

   An exact WCDM singleton RHS capture then compared all 3,507 declared
   derivatives on the same k=0.40714285714285714 mode state and scalar
   context. The scalar equation program and generated row executor were
   bit-identical. In five 1,000-call samples, their median times were
   0.8049 and 0.8708 seconds, respectively; this 7.6% evaluator-only saving
   is not a full-solver speedup estimate. The current-source comparison is
   retained in
   `completion-evidence/production-profile-20261122/` as
   `singleton-rhs-differential-current-source.json`.

   Singleton batched RHS evaluation now calls the scalar equation program
   directly when all equation context values are scalar. Length-one vector
   contexts still use the generated row executor. An exact derivative test
   and the independent batched-versus-scalar three-ell spectrum regression
   both pass; the latter retains its 2e-5 relative comparison bound. This
   bounded internal validation is not CAMB parity or scientific acceptance.

   A cold unprofiled rerun of the unchanged 295-ell, 11-spectrum WCDM window
   then used a 300-second outer bound; the completion report recorded 231.64
   seconds. It had zero durable history/product hits, 18 history writes and
   five product writes. Its first history comparison again found
   `temperature_isw` at k=1e-6 inverse Mpc and eta=260.2045 Mpc at 1.1182%
   relative error, above the unchanged 1% limit; the next evolution grid
   increased from 264 to 528 nodes. The retry began background construction
   but the outer bound stopped it before a production spectrum. Heartbeats
   recorded singleton groups near k=0.004038925 inverse Mpc, including a
   1,823-interval grid; the earlier high-work k=0.407142857 mode was not
   reached. The log is retained in
   `completion-evidence/production-profile-20261122/` as
   `wcdm-singleton-300s-20261122T144614Z.log`.
   This cold retry does not measure the optimized RHS on the prior high-work
   mode and establishes no numerical, parity, or scientific acceptance.

   A focused current-source check compared the retained exact-request
   k=1e-6 history at the planned 264-node tier with an independently evolved
   528-node tier using the same full-window runtime context and unchanged
   estimator. The source maximum relative error was 0.9022815% for
   `temperature_isw` at eta=257.583350 Mpc; the state maximum was 0.3373816%
   (`e_gamma2` at eta=4353.202283 Mpc). Both passed the unchanged 1%
   relative and 1e-12 absolute controls. The retained histories contained
   905 actual evolution nodes at the 264 setting and 1,322 at 528; both
   share the 9,267-node source grid. This is one-mode refinement evidence,
   not a production spectrum or CAMB acceptance. Its identity-bearing report
   and raw 528-node arrays are retained under
   `completion-evidence/production-profile-20261122/` as
   `low-k-refinement-20261122T160038Z/`.

   Two bounded resumes kept the frozen 295-multipole (ell 2-2500),
   11-spectrum request and automatic resolution controls unchanged. The
   first report recorded 249.28 seconds, 13 history hits and five product
   hits, but no production spectrum. The second recorded 249.64 seconds,
   23 history hits, eight product hits and five history writes. The 264-node
   production pass again rejected the low-k `temperature_isw` comparison at
   1.1182%, then the promoted 528-node retry advanced through the low-k
   work and reached k=0.407142857 inverse Mpc. That singleton spans
   eta=[0.004156738, 11773.975327] Mpc with 119,043 intervals and 398,434
   weighted RK work units. After 121.2 seconds in that group, 17,502 work
   units had completed; the last heartbeat estimated 2,638.9 seconds for
   that group alone. Later request work remains unknown. The second run also
   stopped at its 300-second bound without a production spectrum. Reports
   and logs are retained under `completion-evidence/cases/` for case hash
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/` and
   `completion-evidence/production-profile-20261122/`.

   A bounded current-source cProfile of the promoted 528-node
   k=0.407142857 singleton stopped at 75.038 seconds without completing a
   production solve. It attributed 52.49 seconds to batch RHS work, 12.75 to
   state-context resolution, 11.40 to fast-collision projection, and 9.29
   to 2,526 collision-invariant checks. The 844 recorded-step callbacks each
   projected and validated the same state, then redundantly validated it a
   second time. The record callback now relies on the projection's existing
   validation. A focused callback test confirms one invariant evaluation per
   projected record, and the invalid-rule regression still fails loudly.
   Exact singleton equation equivalence and independently refined RK/BDF
   metric checks pass; this change removes validation work only and does not
   alter equations, states, schedules, or tolerances.

   The post-change low-k comparison used the exact WCDM full-window request
   (295 multipoles, 11 surfaces, no overrides) and its 9,267-node source
   grid. The 264/528 settings produced 905/1,322 evolution nodes. Source
   error was 0.9022815% (`temperature_isw`, eta=257.583350 Mpc); state error
   was 0.3373816% (`e_gamma2`, eta=4353.202283 Mpc). Both pass the unchanged
   1% relative and 1e-12 absolute controls and reproduce the earlier result
   to roundoff. Raw arrays and the identity-bearing report are retained in
   `completion-evidence/production-profile-20261122/` under
   `low-k-refinement-current-source-20261122T180340Z/`.

   The former full-window attempt cannot supply current-source checkpoints:
   its completion source identity was
   `5abfac88a0a12d98f5735de4f647ddf838d8e72ad121f778fd9aea1a0f800ad3`,
   versus `99bd46074330600c7b9844e0028f769dd7b9de47449da9b25fe0285cb4113959`
   now. Its physical dependency identity also differs; the numerical
   dependency identity is unchanged. A current-source completion preflight
   passed all 23 frozen bindings in 67.66 seconds and materialized contract
   `00ca465e39b5112aa0b445fb2074acc622f16e88a5e0d881f42b6d147e7b4e46`.

   A fresh attempt retained that current identity and the exact full-window
   request. Its 300-second bound stopped at 298.58 seconds with 21 durable
   history writes, eight product writes, and no cache hits. The 264-node
   pass again rejected low-k `temperature_isw` at 1.1182%; the promoted
   528-node retry was in progress when the bound expired. It produced no
   spectrum and passed no numerical, parity, or scientific acceptance. Its
   report is `20261122T180950376205Z/report.json` in that case directory.

   A bounded resume then kept the source, physical and numerical dependency
   identities and exact request unchanged. Its 300-second outer bound expired
   after 227.34 seconds of solver work. It recorded 15 durable history hits,
   15 writes, eight product hits and no product writes. The 264-node pass
   again rejected low-k `temperature_isw` at 1.11824%; the promoted 528-node
   retry reached its fifth RK group, the k=1e-6 mode on a 1,055-interval
   schedule, before cancellation. It produced no spectrum and passed no
   numerical, parity or scientific acceptance. The retained report is
   `20261122T182026499209Z/report.json` in the same case directory (SHA-256
   `839ab14898aad9b16128527daff8369466ad00c1b02214aa05f309039a71405a`).

   A further exact-request attempt used the same source and physical and
   numerical dependency identities under a 300-second outer bound. It recorded
   26 durable history hits, no completed-history writes, eight product hits
   and no product writes. The 264-node pass again rejected low-k
   `temperature_isw` at 1.11824%. The promoted 528-node retry resumed its
   k=0.407142857 inverse-Mpc RK group and extended its checkpoint from node
   868 through 872 of 119,043 intervals, reaching 16,350 of 398,434 weighted
   work units. Its final heartbeat estimated 2,842.5 seconds remaining for
   that group; this short-run estimate is not a full-request runtime. The
   bounded attempt produced no spectrum and passed no numerical, parity or
   scientific acceptance. Its report is
   `20261122T191040172220Z/report.json` (SHA-256
   `6b2af2169c5405a7e7417206d70510ee840cce0d06a56174dc37b733e2abe56c`).
   The appended checkpoint chunk covers nodes 868--872. Its durable scope is
   `dc1d6359f9e6777b0742a8af34288afbbfd4300dfdd9b55a2a40934648843f2c`, its
   RK key is
   `c27459a298c77f64818aae647d54b1ef9aabd4a50237f6b0810e995d5324ef8b`,
   and its chunk identifier is `f590154381274602a003d991643a5d40`. The
   retained chunk SHA-256 is
   `40e6b79bd67b6aa3b2ba43946d0ffda1aafafed7d7728373fc364c75fdf61256`.

   A subsequent 300-second resume used the same exact request and dependency
   identities. It logged 226.41 seconds of solver work, 26 durable history
   hits, eight product hits, and no completed-history or product writes. The
   unchanged 264-node check again rejected `temperature_isw` at 1.11824%.
   The 528-node retry resumed the retained RK checkpoint and extended it from
   node 872 through 882 of 119,043 intervals, reaching 33,702 of 398,434
   weighted work units. The latest short-run heartbeat estimated 1,315.9
   seconds remaining for that group. No spectrum or numerical, parity, or
   scientific acceptance was produced. The report is
   `20261122T193008815558Z/report.json` (SHA-256
   `6c71d853574af623411e419e16d06192afbebff286053f8a7a06d00a4e017b82`).
   The newest checkpoint chunk covers nodes 879--882, has identifier
   `4022ab726dfb45318f00b305dea3cb79`, and SHA-256
   `35e4b322fff046b096ebf7ae4cf93d322df07161e508c7f8cf64e8d54520ace7`.

   Another exact-request resume used a 300-second outer bound and the same
   source and dependency identities. It recorded 223.92 seconds of solver
   work, 26 durable history hits, eight product hits, and no completed-history
   or product writes. The 264-node comparison again rejected
   `temperature_isw` at 1.11824%. The promoted 528-node RK checkpoint advanced
   from node 882 through 893 of 119,043 intervals, reaching 52,518 of 398,434
   weighted work units. Its latest short-run heartbeat estimated 801.7 seconds
   remaining in that group. No spectrum or numerical, parity, or scientific
   acceptance was produced. The report is
   `20261122T194425511509Z/report.json` (SHA-256
   `8db208beaf242ee4c59752a5460c669729290d1f7706a4b9653ca8667a0cc4d3`).
   The newest checkpoint chunk covers nodes 889--893, has identifier
   `c45b9d3ec7f84a188535c6f50f2f4870`, and SHA-256
   `b86e6de338206dfa64ea8f66080f789db9d3b13ee912512a67f88b77d2ad7307`.

   On 2026-11-23, another exact-request resume used a 300-second outer bound.
   It recorded 230.65 seconds of solver work, 26 durable history hits, eight
   product hits, and no completed-history or product writes. The 264-node
   check again rejected `temperature_isw` at 1.11824%. The unchanged 528-node
   retry extended the checkpoint from node 893 through 914 of 119,043
   intervals, reaching 75,430 of 398,434 weighted work units. Its latest
   heartbeat estimated 650.3 seconds remaining in that group. No spectrum or
   numerical, parity, or scientific acceptance was produced. The report is
   `20261123T015852494550Z/report.json` (SHA-256
   `38669c6e977531a04873c84010dcb7dc1d66c81ec1f6cc05653f612762151f8e`).
   Its newest checkpoint chunk covers nodes 908--914, has identifier
   `d3f84e9bfeb045cf90799b3984284566`, and SHA-256
   `8179e730316e900a8fadcb5bb898404361dff5e47b65536f2889eb345ffa00e7`.

   The next 300-second bounded resume retained the same request and source
   and dependency identities. It recorded 226.97 seconds of solver work,
   26 durable history hits, eight product hits, and no completed-history or
   product writes. The 264-node check again rejected `temperature_isw` at
   1.11824%. The promoted 528-node checkpoint advanced from node 914 through
   939 of 119,043 intervals, reaching 93,494 of 398,434 weighted work units.
   Its latest short-run heartbeat estimated 393.2 seconds remaining in that
   RK group. No spectrum or numerical, parity, or scientific acceptance was
   produced. The report is
   `20261123T184223096010Z/report.json` (SHA-256
   `f8dc298f58a32e778a3f109100c43d8ab93862b7c309812d62a07e02f1977579`).
   The newest checkpoint chunk covers nodes 933--939, has identifier
   `359a3416626b40ff8db4a9e8d7fb5a05`, and SHA-256
   `edd53e1fafa63bc6c117f700dc37d8d02b05e5c365d9504c40ca55ef78183622`.

   The following 300-second bounded resume retained the same request and
   source and dependency identities. It recorded 230.81 seconds of solver
   work, 26 durable history hits, eight product hits, and no completed-history
   or product writes. The 264-node check again rejected `temperature_isw` at
   1.11824%. The promoted 528-node checkpoint advanced from node 939 through
   963 of 119,043 intervals, reaching 113,942 of 398,434 weighted work units.
   Its latest short-run heartbeat estimated 302.6 seconds remaining in that
   RK group. No spectrum or numerical, parity, or scientific acceptance was
   produced. The report is
   `20261123T185542999601Z/report.json` (SHA-256
   `19c70c10b8c887ff1295659621e637a84be071569cba6bb7d6c9015555477d3c`).
   The newest checkpoint chunk covers nodes 957--963, has identifier
   `f85acbdf7efe486c838aea031a8a99e4`, and SHA-256
   `d36ad6ea398b02e81b2550809fbbd4abfaff3bb2b6ce1d8aa87db5860cf7b63e`.

   The next 300-second bounded resume retained the same exact request and
   source and dependency identities. It recorded 224.81 seconds of solver
   work, 26 durable history hits, eight product hits, and no completed-history
   or product writes. The 264-node check again rejected `temperature_isw` at
   1.11824%. The promoted 528-node checkpoint advanced from node 963 through
   989 of 119,043 intervals, reaching 134,902 of 398,434 weighted work units.
   Its latest short-run heartbeat estimated 236.6 seconds remaining in that
   RK group. No spectrum or numerical, parity, or scientific acceptance was
   produced. The report is
   `20261123T191136653585Z/report.json` (SHA-256
   `6188dfdf372d750e9a1576da039b60211273731c5fb1d5aa661fa7cdd46d78c7`).
   The newest checkpoint chunk covers nodes 982--989, has identifier
   `dc33d9a62c9e4a2c80d1b95cae859386`, and SHA-256
   `6ad3e1ac9c053d165cf4f6ad9cb785f705f14aa63b482103bf77e0ae3e4b5b9d`.

   The following 450-second bounded resume retained the exact request and
   current source and dependency identities. It recorded 381.59 seconds of
   solver work, 26 durable history hits, eight product hits, and no completed
   history or product writes. The 264-node check again rejected
   `temperature_isw` at 1.11824%. The promoted 528-node checkpoint advanced
   from node 989 through 1,070 of 119,043 intervals, reaching 176,054 of
   398,434 weighted work units at its last heartbeat. That heartbeat estimated
   344.1 seconds remaining in the RK group. No spectrum or numerical, parity,
   or scientific acceptance was produced. The report is
   `20261123T193220995495Z/report.json` (SHA-256
   `c2e1ce14ef2f2d23ec916edafdf1e228c2354f093570f119bfbd8daaa89608a8`).
   The newest checkpoint chunk covers nodes 1,060--1,070, has identifier
   `381f000f916f459f83f4c3c37b05435a`, and SHA-256
   `7691b941ce2502dcc0fade53975fb03b981a45404a8fdff85afeef057cb341be`.

   The next 450-second bounded resume retained the exact request and source
   and dependency identities. It recorded 381.24 seconds of solver work, 26
   durable history hits, eight product hits, and no completed-history or
   product writes. The 264-node comparison again rejected `temperature_isw`
   at 1.11824%. The promoted 528-node checkpoint advanced from node 1,070
   through 1,201 of 119,043 intervals; the last heartbeat reached 225,250 of
   398,434 weighted work units and estimated 232.8 seconds remaining in that
   RK group. No spectrum or numerical, parity, or scientific acceptance was
   produced. The report is
   `20261123T195128978468Z/report.json` (SHA-256
   `29e374fae0510c5bc08c678cb52e52103fdeed60aede0391dedfec57c768e5c0`).
   The newest checkpoint chunk covers nodes 1,180--1,201, has identifier
   `d5477fa4c12a41cd905d5db0f35d32e0`, and SHA-256
   `b99c61fb00746f6a993221037b627c4ec810e2bb96e98294b9315d6f352389b0`.

   A further 450-second bounded resume retained the exact request and current
   source and dependency identities. It recorded 381.80 seconds of solver
   work, 26 durable history hits, eight product hits, and no completed-history
   or product writes. The 264-node check again rejected `temperature_isw` at
   1.11824%. The promoted 528-node checkpoint advanced from node 1,201 through
   1,715 of 119,043 intervals. Its last heartbeat reached 269,090 of 398,434
   weighted work units and estimated 145.3 seconds remaining in that RK group.
   No spectrum or numerical, parity, or scientific acceptance was produced.
   The report is `20261124T024946971148Z/report.json` (SHA-256
   `060bd8577fd2cb995446765680e08297175515f8929e027d49f359d0f654ec40`).
   The newest checkpoint chunk covers nodes 1,602--1,715, has identifier
   `1505b825702e4ed9978583d140fdde46`, and SHA-256
   `13544be010d24f5de1cfc198f6e6808f846dc82121e6ea604b297e40ec3b8ff1`.

   A 1,800-second continuation retained the exact request and reached a last
   heartbeat of 397,671/398,434 weighted RK work units. It restored checkpoint
   node 118,281, recorded 26 history hits and no history writes, and produced
   no spectrum or numerical, parity, or scientific acceptance. Its report is
   `20261124T034935167928Z/report.json` (SHA-256
   `9bbf20329f9cd40b19a3e063e85b522a0993be920def10b1085a15642b18f310`).
   System sampling observed the 3.34-GB mapped native history and prolonged
   NumPy copies on this 8-GB machine. Source inspection traced avoidable copies
   to the generated-hierarchy path where source-history reconstruction is
   disabled. That path now returns read-only views of unchanged evolved
   histories. Equations, grids, physical inputs, cases and tolerances remain
   fixed. Later bounded attempts exposed a slow strided native-history copy.

   An instrumented continuation observed the real RK progress callback reach
   398,434/398,434 weighted work units at interval 119,043/119,043, adding
   the remaining 618 units to the durable 397,816. It stopped immediately
   after that measurement and before history materialization. Its attempt
   report therefore records cancellation, no production spectrum, and no
   numerical or scientific acceptance. The separate observation is retained
   under `completion-evidence/work-unit-observations/`.

   The retention path now materializes each native history row in one
   contiguous copy and exposes state columns as views. Oversized request
   bundles go directly to durable storage or a checked local spill without an
   extra resident copy; spill hashing streams through bounded memory.

   The updated-source completion preflight passed all frozen bindings in
   64.56 seconds. An exact 192.67-second attempt for
   `model_wcdm.yml:w_minus_09` stopped in its sixth evolution group, after four
   raw observations. It produced no production spectrum or numerical, parity
   or completion acceptance. Its report is
   `20261124T095442340520Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`.

   A separate 150-second cProfile continuation reached 2,016/4,811 work units
   in its first profiled RK group. The profile attributes 43.08 seconds across
   18,125 calls to `_batch_rhs`, including 21.58 seconds in the generated
   equation program, 8.06 seconds resolving batched state contexts and 5.76
   seconds scanning equation operand shapes. Its retained profile is
   `completion-evolution-cprofile-rk.txt`. Scalar-only singleton groups now
   skip that repeated shape scan; momentum and other vector-valued contexts
   keep the generated row executor and per-stage checks. This changes source
   identity, so earlier checkpoints remain preserved but cannot be reused by
   the updated code. A bounded 180-second exact retry recorded 104.20 seconds
   of solver time before interruption in its third RK group. The first two
   groups completed 6,631 weighted work units (3,227/3,606 and 3,404/3,507);
   the third group had started but reported no completed work. The attempt
   retained background and source-time-refinement observations, but produced
   no spectrum or numerical, parity, or completion acceptance. Its report is
   `20261124T103836257266Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `379c8878bc1711801602c30eb5002544c3444627edf83eb0f84fed66b4a1893a`);
   the bounded runner log is `completion-point-20261124-scalar-singleton.log`.
   A solver-only 90-second cProfile run after setup recorded 79.29 profiled
   seconds before interruption. Across 13,698 calls, `_batch_rhs` used 32.45
   seconds, generated `_execute_equations` used 16.38 seconds, and
   `_batched_state_context` used 5.91 seconds. Native-history validation and
   its reference sink used 48.66 seconds inclusive, so these checks remain
   part of the measured cost. The profile is
   `completion-solver-post-scan-90s.prof`.

   Singleton batched RHS evaluation now uses the existing profitability check
   to group structurally identical scalar equations. The focused equation
   kernel and scalar-versus-batched comparison tests passed (9 tests; 26.16
   seconds). A bounded 90-second-interrupt exact retry recorded 96.60 seconds
   including cleanup and completed its first three RK groups before entering
   group four. It retained background, source-time-refinement and
   native-refinement observations, but produced no spectrum or numerical,
   parity, or completion acceptance. Its report is
   `20261124T114537923154Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `0a608b64282b447ea18942bb5a9273c9306923116b637149eeab02533da07bf0`);
   the bounded log is
   `completion-point-20261124-grouped-singleton-90s.log`.

   A warm exact retry reused 13 durable histories and 8 products, reproduced
   the 1.11824% `temperature_isw` history error against the existing 1.0%
   tolerance, and promoted the evolution resolution. A 300-second-interrupt
   continuation reused 26 durable histories and 8 products with no new
   history writes. It restored RK work at interval 886 with 41,574/398,434
   weighted units and advanced to 98,742/398,434 at interval 942. Its latest
   checkpoint index contains 12 chunks through node 947. The final heartbeat
   estimated 642.4 seconds remaining in this RK group; estimates rose as the
   run crossed later intervals, so this is a high-uncertainty, group-local
   estimate. The report recorded 306.78 seconds including interruption
   cleanup, no production spectrum, and no numerical, parity, or completion
   acceptance. It is `20261124T132639999012Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `7643e4d2df6de7f74343d1bee980aa2217e90b651dfc022e623b45c523cce97a`);
   the bounded log is
   `completion-point-20261124-grouped-singleton-resume-300s-2.log`.

   A further 300-second-interrupt continuation restored through interval 946
   and advanced the same 398,434-unit RK group to 157,750 units at interval
   1,023. The latest durable checkpoint contains 19 chunks through node
   1,027. The final heartbeat estimated 322.2 seconds remaining in this
   group, with the estimate rising across later intervals. The report
   recorded 307.28 seconds including cleanup, 26 durable-history hits, no
   new history writes, and no spectrum or scientific acceptance. It is
   `20261124T151501432902Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `dd77c9a6a8340b9bd9b20d87fe5434846abab255aaaf2023ec598677e75675bd`);
   the bounded log is
   `completion-point-20261124-grouped-singleton-resume-300s-3.log`.

   One further 300-second-interrupt continuation restored at interval 1,026
   with 159,542 weighted units and reached 272,178/398,434 at interval 1,806.
   Its latest RK checkpoint contains 33 chunks through node 1,829. The final
   heartbeat estimated 97.9 seconds remaining in the group, but this estimate
   varies with interval cost. The report recorded 306.87 seconds including
   cleanup, 26 durable-history hits, no new history writes, no spectrum and
   no scientific acceptance. It is
   `20261124T174229441429Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `9d3101ce47ed10f815feae1a955dee06eab91537c32333c7cb3c2a1100cbe8c7`);
   the bounded log is
   `completion-point-20261124-grouped-singleton-resume-300s-5.log`.

   A stack-instrumented, 120-second continuation of the same frozen WCDM
   point recorded 127.44 seconds including cleanup, reused 26 durable
   histories and eight products, and wrote no new histories or products. Its
   last RK heartbeat reached 397,328/398,434 weighted work units at interval
   117,937/119,043; the next stack sample was in native-history
   interpolation, and no production spectrum completed. Earlier samples in
   the same bounded run showed compressed evidence serialization in
   `write_array_products`; the retained diagnostic is
   `completion-stall-stack-20261124-120s.log`. The report is
   `20261124T183958456185Z/report.json` for case hash
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `3467caf748d31b750c9b1b08ebaf93fc85be5da2249799f5b16477597ecdbb0e`).
   The estimated zero-second scope remainder was not predictive. This remains
   incomplete component evidence, not scientific acceptance.

   A subsequent bounded comparison reloaded all 50 checkpoint chunks through
   node 117,938, containing 3,507 native states. The measured coordinates
   were synthetic and nonuniform; the retained state values were unchanged.
   On 9,186 query points, the old state-column path took 50.66 seconds,
   including 42.35 seconds gathering strided columns. Bounded overlapping
   time windows took 28.33 seconds, and all sampled values were bit-identical.
   This is one comparison on the retained prefix, not a full-solver timing or
   scientific acceptance. Its report and runnable benchmark are under
   `completion-evidence/interpolation-profile-20261125/`;
   `full-report-final.json` has SHA-256
   `59603102308f689564b71049f2584684f50d488d276385991ed63348236f6a5e`.
   The mapped route now uses those windows, preserving full-history scales,
   native-node slopes, and finite-value checks. A real source-probe regression
   also compares both interpolators on the same native histories exactly.
   The focused evolution, storage, source-probe and scalar/batch comparison
   group passed 41 tests and 48 subtests.

   This implementation changes the forward-source identity. The prior RK
   checkpoint has physical identity
   `c7f0a9b484cca84ccb658d00b8a6123781429e8162ed8e5c087454e2e54e9d58`;
   the current physical identity is
   `b0c259031a20f463cc57da90ab0ad6e982aaba0b35eb6d24325684387def1bc4`.
   Its numerical identity is unchanged. The old checkpoint and durable
   histories remain preserved, but the current execution cannot reuse them.
   A current-source preflight passed all 23 frozen bindings in 67.63 seconds;
   it was not a scientific acceptance. Its retained report is
   `preflight/20261125T053017268632Z.json` (SHA-256
   `318470d59e6ce2219c5326e7a80fccf701e2323c94e2e194b022f3181f52821c`).

   A cold, 300-second-interrupt continuation kept the same WCDM point,
   295 multipoles from ell 2 to 2500, 11 spectra and automatic numerical
   controls. It had no durable hits and wrote 33 histories and eight products.
   The low-k `temperature_isw` comparison again measured 1.11824%, above
   the unchanged 1% limit, and triggered evolution refinement. The refined
   attempt reached a sixth RK group before interruption; no production
   spectrum or numerical, parity, or completion acceptance resulted. The
   report recorded 298.91 seconds and is
   `20261125T053019009582Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `86845440f20f597cbcdc6e6b2bd7bdc09ee0f89f527842bcf70b89994be8655e`);
   the log is `completion-point-20261125-mapped-cold-300s.log`.

   A 300-second-interrupt warm continuation reused 24 histories and eight
   products, wrote three histories and no products, and again triggered
   the low-k evolution refinement. Its singleton at k=0.407142857 inverse
   Mpc reached a 398,434-unit RK group. The durable index has six chunks,
   an exclusive node stop of 893, and 51,302 completed work units. The
   report recorded 299.27 seconds, no production spectrum, and no numerical,
   parity or completion acceptance. It is
   `20261125T054009508170Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `9251ffad6c90568ea99c2238c8524f58d9ed50f5988b865e2aaa1c9cadabbea4`);
   the log is `completion-point-20261125-mapped-warm-300s.log`.

   A further 300-second-interrupt continuation restored 51,302 weighted work
   units at interval 892 and advanced the same RK group. Its durable index
   now contains 13 chunks, with an exclusive node stop of 959 and 111,254 of
   398,434 work units completed. It reused 26 histories and eight products,
   wrote no histories or products, and recorded 298.59 seconds without a
   production spectrum or numerical, parity or completion acceptance. The
   report is `20261125T063220214156Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `8138910b314d327909b7696b07a6bc13571a0808d6e150e524f7bae1fa4ffcdd`);
   the log is `completion-point-20261125-mapped-warm-300s-2.log`.

   The next 300-second-interrupt continuation restored 111,254 work units
   and advanced the same RK group to 170,038/398,434 durable units. The
   index now contains 20 chunks with an exclusive node stop of 1,050. It
   reused 26 histories and eight products, wrote none, and recorded 298.72
   seconds without a production spectrum or scientific acceptance. The
   report is `20261125T152445753479Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `e9642b7b0437480669a82046d4076de3b383c6471e4f04d6ea21d4221bd162d6`);
   the log is `completion-point-20261125-mapped-warm-300s-3.log`.

   Another 300-second-interrupt continuation restored 170,038 work units
   and advanced the same RK group to 225,506/398,434 durable units. The
   index now contains 27 chunks with an exclusive node stop of 1,221. It
   reused 26 histories and eight products, wrote none, and recorded 299.20
   seconds without a production spectrum or scientific acceptance. The
   report is `20261125T154716618313Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `f0c3ac84ce6f9a6d6a3a231feecf4667a4bafbecf2a5f83d505a5dc97ff6ebfc`);
   the log is `completion-point-20261125-mapped-warm-300s-4.log`.

   A further 300-second-interrupt continuation restored 225,506 work units
   and advanced the same RK group to 281,440/398,434 durable units. The
   index now contains 34 chunks with an exclusive node stop of 2,565. It
   reused 26 histories and eight products, wrote none, and recorded 298.97
   seconds without a production spectrum or scientific acceptance. The
   report is `20261125T160055793602Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `988f3d6ed99887f3c30fafe9fbad19b34145fed78d2719e2a56b2a1931e9e8f9`);
   the log is `completion-point-20261125-mapped-warm-300s-5.log`.

   The next 300-second-interrupt continuation restored 281,440 work units
   and advanced the same RK group to 325,178/398,434 durable units. The
   index now contains 40 chunks with an exclusive node stop of 45,788. It
   reused 26 histories and eight products, wrote none, and recorded 302.90
   seconds including cleanup without a production spectrum or scientific
   acceptance. The report is `20261125T160920486915Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `daed001c1a26d42df670fed888c52c8f32bd319c4123e824e6b715ce431a0f78`);
   the log is `completion-point-20261125-mapped-warm-300s-6.log`.

   A further continuation was interrupted after 167.12 seconds when free
   space fell below 1.5 GiB. Its durable index retained 337,571/398,434 work
   units in 42 chunks, with an exclusive node stop of 58,181. It produced no
   spectrum or scientific acceptance. The report is
   `20261125T163857744753Z/report.json` under case
   `0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9`
   (SHA-256
   `4dfe3af8e5e47f3ca4dfc4204a227b62fb8db8043ad1e21a9ed92dc491dc2bbe`);
   the log is `completion-point-20261125-mapped-warm-300s-7.log`.
   To clear the blocker, 23 byte-identical product archives from these
   WCDM attempts were replaced with independent APFS copy-on-write clones.
   Paths and checked content hashes were preserved, freeing about 6.3 GiB.
   The operations are recorded in `interpolation-profile-20261125/` as
   `clone-pilot.json` and `clone-current-products.json`.

   A subsequent 300-second-interrupt continuation restored 337,571 work
   units and advanced the RK group to 381,031/398,434 durable units. Its
   index contains 48 chunks with an exclusive node stop of 101,641. It
   reused 26 histories and eight products, wrote no additional histories or
   products, and recorded 299.49 seconds without a production spectrum or
   scientific acceptance. The report is `20261125T164827396100Z/report.json`
   under the same case
   (SHA-256
   `8d7a85cb26acf187a045ab56f33162ffd4136bb7aa811a56037f39ca12320b76`);
   the log is `completion-point-20261125-mapped-warm-300s-8.log`.

   The next continuation was interrupted after 223.08 seconds when free
   space fell below the 1.5 GiB guard. Its last heartbeat reached 393,431
   work units; the durable index retained 391,323/398,434 units in 50 chunks
   with an exclusive node stop of 111,933. It produced no spectrum or
   scientific acceptance. The report is
   `20261125T170001925657Z/report.json` under the same case (SHA-256
   `75a7f71a92027d11e521684572c3f772083c5b9767a0f502f5eff6df8b39f0d7`);
   the log is `completion-point-20261125-mapped-warm-300s-9.log`.
   To clear the blocker, 30 more byte-identical archives of the same WCDM
   product were replaced with independent APFS copy-on-write clones. Their
   paths, checked hashes and modification times were preserved, freeing about
   11.8 GiB. The operations are recorded in
   `interpolation-profile-20261125/clone-historical-same-product.json`.

   A subsequent 300-second-interrupt continuation restored 391,323 units;
   its durable index advanced to 393,410/398,434 units in 51 chunks, with
   an exclusive node stop of 114,020. It reused 26 histories and eight
   products and recorded 304.10 seconds including cleanup without a spectrum
   or scientific acceptance. The report is
   `20261125T170722494372Z/report.json` under the same case (SHA-256
   `b36c9fdfa491df17662a6024bf978b85a3317549706930c340979a609ae11990`);
   the log is `completion-point-20261125-mapped-warm-300s-10.log`. The last
   heartbeat was at restoration; the later slow phase remains unconfirmed.

   A sampled 300-second-interrupt continuation restored 393,410 units.
   Its stack advanced beyond the RK integrator into native-history
   interpolation and then retention, showing the 398,434-unit group ran to
   completion in that process. The retained checkpoint nevertheless stops
   at 395,436 units in 52 chunks, with an exclusive node stop of 116,046;
   the completed history was not published before interruption. Three later
   stack samples found `RequestSourceHistoryStore.set` checking finite values
   on the native histories. The report recorded 300.67 seconds without a
   production spectrum or scientific acceptance; it is
   `20261125T172713525884Z/report.json` under the same case (SHA-256
   `50c67920869e63f7356e91d288c30148aee437295f4fb653a427cc186a5ada74`).
   The log and native samples are named
   `completion-point-20261125-mapped-sampled-300s*` in the evidence root.
   Benchmark equivalent bounded row-wise finite checks on the retained
   history before deciding whether to change source or use a longer run;
   source changes can invalidate this checkpoint. Preserve all existing
   checks, promoted-resolution rules, windows and tolerances.

   A storage audit compacted 172 further byte-identical WCDM native archives
   into independent APFS copy-on-write clones, preserving each path and
   checked content hash. Available space increased by 43.0 GiB. The audit is
   `interpolation-profile-20261125/clone-remaining-verified.json`. The
   completion runner now shares native-refinement archives by typed content
   and forward identities while retaining individual attempt manifests and
   verifying every reused array. Four current products were seeded from the
   hash-verified prior report; full readback reused all four without writing
   another archive. The seed and readback records are
   `interpolation-profile-20261125/native-product-cache-seed.json` and
   `interpolation-profile-20261125/native-reuse-verification.json`. These
   checks did not run a solve or establish scientific acceptance. A fresh
   preflight passed all 23 bindings in 66.90 seconds; its report is
   `preflight/20261125T181637218925Z.json` (SHA-256
   `8201505136f28238abd3a2dc5b2ea5ccca7c704f5a001568d30fea3320b425ac`).
   The WCDM physical and numerical identities still match the retained
   52-chunk checkpoint through node 116,046.

   A bounded finite-check benchmark loaded the verified 52-chunk prefix:
   116,046 rows by 3,507 state columns. The current column-wise scan took
   42.10 seconds in one pass; three scans in 256-row blocks took 6.80--7.20
   seconds, with a 7.01-second median. Standalone peak process RSS was
   2.44 GiB for the column pass and 1.75--1.91 GiB for the row passes,
   including mapped pages. Both accepted the retained values and rejected
   39 NaN and infinity controls at rows including block boundaries. The
   record and benchmark are in `history-finite-profile-20261126/`; the
   report SHA-256 is
   `83fdc4813d9aa03557ac105cc716142d65c2307d398d09a8edfc2f92681a7b79`.
   This is a standalone finite-scan measurement on one checkpoint prefix,
   not a full-solver timing or acceptance. It does not establish that a row
   scan is safe for arbitrary mappings or replace the store's other checks.
   Given the measured saving and nearly completed RK checkpoint, the next
   attempt resumed the current source with a longer, disk-guarded bound
   instead of invalidating the checkpoint for this optimization.

   The 600-second continuation retained a 53rd RK chunk through exclusive
   node 118,483, with 397,873/398,434 weighted work units durable. It
   restored 26 histories and eight products, wrote no new histories or
   products, and reused all four seeded native-refinement archives. Four
   successive stack samples over roughly six minutes found the native-history
   finite-check loop active. The run was interrupted at its fixed time limit
   and recorded 602.11 seconds, no production spectrum and no numerical,
   parity or completion acceptance. The disk guard did not trigger; its
   minimum recorded free space was 49.93 GiB. The report is
   `20261126T040142466172Z/report.json` under the same WCDM case (SHA-256
   `d02e817e163c5e960e6de182bfeae2261afe937f879035a59763cce726da62e1`);
   the bounded log is `completion-point-20261126-warm-600s.log` in the
   evidence root. Before another continuation, assess an equivalent bounded
   finite-check path and its checkpoint-identity consequences; an unchanged
   repeat has no demonstrated completion time. Preserve the existing
   validation, scientific requirements, windows and tolerances.

   A standalone guarded-validation prototype checks that every state vector
   is a distinct column of the same contiguous mapped row before scanning
   that row in bounded blocks; other layouts use the original checks. It
   matched the current store's acceptance, rejection and retained values in
   51 targeted controls, including omitted columns, other batches, mixed
   layouts, malformed shapes, NaNs and infinities. On the verified 53-chunk
   prefix, the guarded scan took 6.43 seconds and the column scan took
   39.83 seconds. This is not a full-solver measurement or a proof for every
   possible mapping. The retained prototype and results are in
   `identity-migration-assessment-20261126/guarded_validation.py` and
   `guarded-validation-report.json` (report SHA-256
   `d6020f6b8625e4d63f94ec4c61cfc209ce14101765abbefcd37eaebdfd7af8dd`).

   The physical identity currently hashes the entire parsed history-store
   source: even a hypothetical no-op AST change gives a different identity.
   The retained scope links 53 checkpoint chunks, 36 history indexes and
   eight product indexes to 97 binary archives. A two-chunk synthetic
   migration restored identical arrays and counters while reusing binaries;
   identity, key and tamper controls rejected invalid inputs. This validates
   storage mechanics only: at that point the reader did not authenticate the
   migration annotation, and no real identity was rebound. The assessment is
   `identity-migration-assessment-20261126/report.json` (SHA-256
   `e52a03d7df0df6f987fb91bd7e54623b66589d371aca7cf3f1899b72c5d737a4`).
   A safe implementation must prove the exact validation-only source delta,
   validate the full old artifacts and numerical keys, preserve original
   producer identities, and verify any migration provenance before reuse.
   It must reject unrelated changes and keep generic mapping validation and
   every scientific acceptance criterion intact.

   The guarded check is now in `RequestSourceHistoryStore`: it uses bounded
   row blocks only when every state view is proven to select exactly one
   column of the same mapped row. Other bundles keep per-vector validation.
   The explicit `verified_migration` operation checks the exact reviewed
   source transition and frozen inputs, validates retained archives and
   producer identities, and atomically publishes a new scope. Its readers
   verify the migration proof and the unchanged original artifacts before
   reuse. Original evidence is retained and remains a dependency of the new
   scope; this operation is limited to the recorded WCDM checkpoint.

   A direct comparison with the preserved old store matched acceptance,
   rejection and retained values for 51 controls. The implemented guard then
   checked the verified 118,483-by-3,507 checkpoint prefix in 7.83 seconds;
   the original column check took 42.61 seconds in this standalone run.
   The records are `verified-validation-migration-20261126/` files
   `validation-comparison-final.json` (SHA-256
   `a702b4326d9e5d70016aa159aecdcaa9a92f8e0ea6c3ee30f965a525bb037bf4`)
   and `actual-validation-benchmark.json` (SHA-256
   `4b85d12dd24b15cc1b03f4ecba7b86bf2c4a39b08a07bcf1995349e1cc90e021`).
   These are component checks, not full-solver timings or acceptance.

   A fresh preflight passed all 23 bindings in 70.25 seconds; its report is
   `preflight/20261126T063227119185Z.json` (SHA-256
   `07b95d4ddfe59955da8ae874bd00bab53cb49f3ea1cd280f4ba2a112816c0dab`).
   The reviewed migration verified 97 archived products and 13 producers,
   published the 53-chunk checkpoint and 44 durable indexes in the new
   identity scope, and left the original checkpoint index unchanged. Actual
   checkpoint readback used the recorded key digest and restored 397,873 of
   398,434 work units through exclusive node 118,483. A fresh process read
   migrated histories, products and the final chunk with proof validation;
   all four native-refinement archives were seeded and reused without new
   binary writes. The migration record is
   `verified-validation-migration-20261126/migration-report.json` (SHA-256
   `6973ac95af6fedbfaa902d6032d87e7f462ea884de2bc2e0a41aadf15464bdc9`).
   At that point the ordinary solver had not yet regenerated the key or
   produced a spectrum under the new identity.

   A 600-second ordinary WCDM continuation regenerated the matching key and
   restored 397,873/398,434 work units from the migrated checkpoint. It
   reached native-history retention after the RK group ran in memory, reused
   26 histories and eight products, and reused all four seeded archives.
   Four successive stack samples over roughly six minutes found
   `DurableHistories.set` at the per-array byte conversion and content hash.
   The fixed limit interrupted the run after 606.68 seconds: no new history,
   product or spectrum was published, and numerical, parity and completion
   acceptance remain false. The migrated checkpoint still has 53 chunks and
   397,873 durable work units; the original index remains unchanged. The
   disk guard did not trigger, and its minimum recorded free space was
   50.30 GiB. The report is `20261126T140721438968Z/report.json` under the
   same WCDM case (SHA-256
   `828c28461d406aafb7bd1b05085e527f0270aab5774218e69d34b3ed2880e905`);
   the log is `completion-point-20261126-migrated-warm-600s.log`. Before
   another continuation, measure native-history hashing and archive writing
   together, preserving exact byte digests, provenance, checkpoint identity
   guarantees and every scientific acceptance criterion.

   A bounded hash and archive investigation used the verified 53-chunk
   prefix. Its state names came from the insertion order of a retained
   same-case native product; their correspondence to checkpoint columns is
   inferred, and the eta coordinates were synthetic. On all 118,483 rows
   and 3,507 state columns, the existing sequential hash and both 16- and
   32-column tiled hashes produced the same overall and per-array digests.
   Their standalone times were 44.07, 35.97 and 39.67 seconds respectively;
   both checks combined content and per-array hashing into one read, unlike
   the separate passes in the current writer. Tiled runs preceded the
   baseline, so cache effects limit the timing comparison.

   For 8,192 rows and 32 selected columns, the existing and tiled archive
   paths produced identical compressed archive hashes, typed manifests and
   content and per-array hashes. For four full-length columns, staging took
   28.01 seconds and the staged archive write took 0.18 seconds; the
   original full-length content and per-array hashes matched, but its archive
   write exceeded a 60-second limit. Earlier full-length baseline attempts
   with 128, 32 and four columns each exceeded a 100-second sample limit.
   These timings do not establish full-archive performance in the solver.
   The bounded records are `hash-archive-profile-20261126d/report.json`
   (SHA-256
   `1dd43726b34dedf3ed6ba226141c8a44656f90e3a9c91e334e75718f1f27ec0b`)
   and `hash-archive-profile-20261126e/report.json` (SHA-256
   `fcc980b5457e4549b2638ac87a3cd2cc1d8c5877e11f25a0e082670933c0e20b`).
   A full disk-backed transpose staged only 16 of 3,507 columns before its
   120-second limit; interruption arrived after 211.28 seconds during a
   native operation. No archive resulted. That record is
   `hash-archive-profile-20261126f/report.json` (SHA-256
   `610137a80c2b63b56b54adf4b65d9c23ce2c98ceefd9522fca1e1fdba1a7ac63`).

   A separate one-pass prototype, restricted to the observed sorted state
   order, gathered at most 16 columns at a time and streamed the full
   3,507-column archive without a full transpose. It completed hashing,
   compression and publication in 143.52 seconds, producing a 2.72 GiB
   archive. Its full content and per-array hashes matched the sequential
   reference; readback checked every array in 12.65 seconds. The 8,192-row,
   32-column control also matched the original compressed archive hash and
   manifest. A full original compressed-archive hash was unavailable for
   comparison. Standalone peak RSS was 2.46 GiB including mapped pages;
   minimum free disk was 51.00 GiB. The record is
   `hash-archive-profile-20261126g/report.json` (SHA-256
   `8575afa17a31274646780ef761bcd16ab5b257a0f6d90bc08ea0ec457b2bc26e`).
   Both checkpoint indexes and the reviewed migration identity remained
   unchanged. These standalone measurements do not establish a solver speedup.

   The durable writer now streams sorted, complete mapped rows in bounded
   column tiles, retaining the existing hash streams, archive form, atomic
   publication and producer provenance. Other layouts use the general path.
   A control compares complete compressed bytes, manifests and readback with
   the general writer, including permuted mapped columns and negative-stride
   coordinates; interruption, nonfinite and fallback controls also run.
   The actual guarded writer and general writer also matched compressed bytes,
   manifests and readback on an 8,192-by-32 checkpoint-derived sample. That
   control is `one-pass-migration-20261126/actual-writer-control-final.json`
   (SHA-256
   `750c50cc6fb622d75b9e16b5cd634a1b5750e4545c44439b3376ab05e1a80bca`).
   An actual-writer benchmark on the same checkpoint prefix reached its
   250-second writer limit while gathering columns. It produced no complete
   archive or full-writer digest comparison; the disk guard did not trigger.
   Its synthetic coordinates and inferred name mapping have the same limits
   as the prototype above. The record is
   `one-pass-migration-20261126/writer-benchmark.json` (SHA-256
   `77cf0f515813a5f7987c521e9d30a1632b82c87fe1a5b655171adaf991bc4f8b`).
   The benchmarked writer differs from the final writer only in a docstring
   and two local function names; `writer-benchmark-interpretation.json`
   records the source hashes and comparison. Full-writer throughput and
   ordinary completion remain unproven.

   After the writer change, completion preflight passed all 23 bindings in
   73.39 seconds; it did not establish scientific acceptance. Its report is
   `preflight/20261126T162042704865Z.json` (SHA-256
   `34fc0c05a9c1e68efcb8f51afce220012da3fc05e9c9cb50776f4751fb67e09a`).
   The reviewed transition verified 97 source archives and published the
   53-chunk checkpoint and 44 durable indexes under the new identity. Its
   readback used the recorded key digest and restored 397,873/398,434 work
   units through exclusive node 118,483; it did not regenerate the key in an
   ordinary solver run. Both earlier checkpoint indexes remained unchanged.
   All four seeded native products reused their verified archives. Records are
   `one-pass-migration-20261126/migration-report.json` (SHA-256
   `539083a917191f901e52010f9721f6afbb83fcdb63cf90d57f59a44f5fc01603`)
   and `one-pass-migration-20261126/native-reuse-verification.json`
   (SHA-256
   `787c323026b1cf38720d4e6f03263920be73edbde52cb7e4a6ff0fbb0690c634`).
   The focused storage, migration and acceptance-harness suite passed 73
   tests; four writer and source-pin controls were rerun after local naming
   changes. Numerical, parity and scientific acceptance remain open.

   Two bounded writer comparisons reconstructed the same 118,483-by-3,507
   mapped checkpoint and timed the first 64 state columns in reversed
   writer orders. The actual complete-row guard ran separately; timing called
   its writer directly on the subset. Eta was synthetic and the state-name
   correspondence remained inferred. Both paths used views of the same file,
   with identical strides. All eight outputs matched in content hash, array
   descriptions, product tree and compressed archive hash, and every archive
   passed readback. Original and migrated checkpoint indexes were unchanged.

   In the first order the initial actual-writer pass took 10.87 seconds,
   including 8.92 seconds gathering columns and 137,311 reported major page
   faults. In the reversed order the initial prototype pass took 7.89 seconds,
   including 5.99 seconds gathering and 103,257 major faults. Later passes
   took 2.01–2.83 seconds, with 0–5,893 major faults. Compression and hash
   timings were similar across the sampled passes. This supports a substantial
   mapped-data paging effect, but cache state was not controlled and the
   subset cannot establish the cause or duration of either earlier full run.
   The reports are `writer-comparison-20261126/report.json` (SHA-256
   `c1764271002ee4aaf4905eb2e3e5249b002abee2f1bbfe4b7f13561b158f1d2b`)
   and `writer-comparison-20261126/report-reverse.json` (SHA-256
   `f6a6abb707d7f8f9a8258d7030eec175f9223d634361893c75d4463460ff2512`).
   This is a storage-component investigation, not an ordinary solve or
   scientific acceptance.

   A bounded ordinary WCDM continuation regenerated the matching key and
   restored the migrated 397,873/398,434-unit checkpoint. It reused 26
   histories and eight products, then reached the guarded mapped-history
   writer. Three stack samples found it gathering columns; the largest
   observed temporary archive was 38,201,660 bytes and no complete history
   was published. The 600-second limit yielded a cancelled report after
   644.91 seconds, including interruption and reporting. No production
   spectrum, numerical acceptance, parity or completion acceptance resulted.

   All three recorded checkpoint indexes stayed unchanged at 53 chunks
   through exclusive node 118,483. The 12 GiB disk guard did not trigger;
   minimum recorded free space was 48.37 GiB. Host-wide swap usage samples
   were approximately 7.86–8.21 GiB on an 8 GiB machine; they do not by
   themselves attribute the slowdown to one process. The point report is
   `20261126T212025385694Z/report.json` under the same WCDM case (SHA-256
   `3cd9ba1cb8eb59d55ec4243ffd692f4a1112d90d473d69084e45e1d11a41e4ff`).
   The run and external samples are in the evidence root as
   `completion-point-20261126-stream-warm-600s.log` and
   `completion-point-20261126-stream-warm-600s-progress.txt`. The partial
   temporary archive was cleaned up, and no new durable history was indexed.

   A standalone block-column layout was tested on the verified 118,483-row,
   3,507-state checkpoint prefix. It buffered 512 time rows in 13.70 MiB,
   then stored each block with contiguous per-state segments. An interleaved
   simulation of one-row-at-a-time writes reconstructed all 53 source chunks
   into both layouts. Pending-block and cross-block checkpoint-style reads
   reproduced the original bytes; a reconstructed checkpoint artifact also
   matched the original typed manifest and compressed archive hash.

   On the first 64 columns, four alternating layout passes had identical
   content hashes, product trees, array descriptions and archive hashes, and
   all passed readback. The first blocked pass took 2.02 seconds; the first
   row-layout pass took 7.67 seconds, including 5.91 seconds gathering and
   111,357 reported major page faults. Later passes took 1.77 and 2.13 seconds.
   Cache state was not controlled, and the blocked layout ran first. The whole
   reconstruction took 30.04 seconds, including source loading, both layouts,
   checkpoint controls and final flushes; its measured peak RSS was 1.89 GiB.

   The blocked prototype then wrote the complete 3,507-column compressed
   archive in 122.62 seconds, including 19.76 seconds gathering. Its full
   content and per-array hashes matched the earlier sequential reference,
   and its archive hash matched the earlier full streaming prototype. Full
   readback verified 3,508 arrays in 12.50 seconds. A full original archive
   hash remains unavailable for comparison. Minimum free disk was 45.11 GiB;
   the disk guard did not trigger and all three checkpoint indexes remained
   unchanged. The record is `layout-profile-20261127/report.json` (SHA-256
   `7d153bb701382dcfb33cbc00542c0f3a7a2b59804a15c4e1bc1df0311974e904`).

   The coordinates were synthetic and checkpoint-to-name correspondence was
   inferred, as in the preceding storage benchmarks. This prototype covers
   one retained mode and checkpoint-style controls, not the live solver's
   multi-mode, interpolation or actual checkpoint interfaces. It does not
   establish a production timing, a spectrum or scientific acceptance.

   Eligible oversized durable RK histories now keep the original mapped
   trajectory and a temporary blocked companion. Completed rows and restored
   checkpoint chunks populate both; interpolation and checkpoint artifacts
   still use the original. Before durable publication, every selected finite
   original value is checked bit for bit against the completed companion.
   Mismatches fail rather than publishing altered data. Other layouts retain
   their existing paths, and the companion is released with its mode group.
   A bounded buffer and transpose require up to four million staging cells;
   the companion also requires additional temporary disk.

   The focused suite passed 117 tests, including actual mapped mode sources,
   multi-mode split RK interruption and restoration at a partial block,
   interpolation, signed-zero and corrupted-companion rejection, generic
   fallback and cleanup. An additional direct mirror control passed afterward.
   A standalone replay restored the original 53 chunks through the actual RK
   checkpoint reader and populated the actual companion. Its readback used
   the recorded key digest rather than regenerating a solver key. Restoration
   took 21.92 seconds; validation and full durable publication took 139.63
   seconds, including 15.32 seconds of validation and 23.47 seconds gathering.
   Full readback verified 3,508 arrays in 12.22 seconds. Content and array
   hashes matched the sequential reference, and the compressed archive hash
   matched the earlier full streaming prototype. A full original compressed
   archive hash is still unavailable. The replay peaked at 2.73 GiB RSS and
   recorded at least 50.57 GiB free disk; previous checkpoint indexes remained
   unchanged. Coordinates were synthetic and state names inferred, as before.
   Its record is `blocked-history-integration-20261128/replay-summary.json`
   (SHA-256
   `63061518aeb8e5e77b3c7dd2f219513a45d3a5634102028a92c03700dc8b0354`).
   These checks do not measure the ordinary solve or establish acceptance.

   A new preflight passed all 23 bindings in 66.18 seconds (report
   `preflight/20261128T084742823766Z.json`, SHA-256
   `1de361d4f19b9a7a12d909914598ace1d18d13426b9af44aeccd86d9ccd1fd3f`).
   The reviewed identity transition checked 97 source archives and published
   53 checkpoint chunks and 44 durable indexes under the new physical
   identity; the numerical identity was unchanged. A checkpoint readback
   restored 397,873/398,434 work units and verified both a completed mirror
   block and its 211 pending rows. It used the recorded key digest, so the
   ordinary solver must still regenerate that key. Earlier checkpoint indexes
   remained unchanged, and four seeded native products reused their verified
   archives. The records are
   `blocked-history-integration-20261128/migration-report.json` (SHA-256
   `e001162595cc6de4a9e5d224b6a15f888fba16b4b72790636782a17a7fee0760`)
   and `blocked-history-integration-20261128/native-reuse-verification.json`
   (SHA-256
   `79665af49c1cac10d471a5666036fc41b5dcd815d4e1878fc0ed18e27a14c8f5`).
   The migrated scope still depends on the original archived evidence.
   No ordinary continuation, spectrum or scientific acceptance was produced.

   A bounded ordinary WCDM continuation regenerated the matching key and
   restored the 397,873/398,434-unit checkpoint under the new identity. It
   reused 26 histories and eight products, then published three histories:
   two native bundles with 3,507 states on 119,044 samples and one bundle of
   eight source vectors on 9,267 samples. Both native bundles have the same
   content and compressed-archive hashes but are stored as separate files of
   2.73 GiB each. Their paths and producer records remain distinct.

   After publication, stack samples found native-mode interpolation and
   source reevaluation in progress. The 600-second limit yielded a cancelled
   report after 601.90 seconds; no production spectrum, numerical acceptance,
   parity or completion acceptance resulted. The 12 GiB disk guard did not
   trigger; minimum recorded free space was 43.40 GiB. All four previously
   recorded checkpoint indexes remained unchanged. Independent readback
   verified all three new producer links, archive bytes, array digests and
   aggregate history hashes. The point report is
   `20261128T085420687658Z/report.json` under the same WCDM case (SHA-256
   `212025787b776a645edc205f19f7df6ecfdb16b52946ab9952dd89133934da6b`).
   The readback record is
   `blocked-history-integration-20261128/continuation-verification.json`
   (SHA-256
   `79b1de13191bd779b823ee9bf1ad50bdc01482f05e41f4a52fb8c1de47e4246d`),
   and the run log is `completion-point-20261128-blocked-warm-600s.log` in
   the evidence root. These retained histories are progress, not acceptance.

   The next bounded WCDM continuation instrumented successful durable reads
   without changing their returned arrays. It observed reuse of the new source
   bundle and one full native bundle, and recorded 29 history and eight
   product hits. After native-source reevaluation it entered a 343,379-unit RK
   group and published a new checkpoint with six contiguous chunks through
   exclusive node 569. The final checkpoint records 61,037 work units; its
   association with that group is inferred from the run's sole new RK
   checkpoint and recorded heartbeat. The last heartbeat showed 60,909 units.

   Independent readback verified the new chunks, producer and counters, and
   restored node 568 using the recorded key digest. Its blocked companion had
   57 matching pending rows. All four prior checkpoint indexes and 47 durable
   pointers remained unchanged. The 600-second limit produced a cancelled
   report after 599.61 seconds; no spectrum, numerical acceptance, parity or
   completion acceptance resulted. The 12 GiB disk guard did not trigger;
   minimum recorded free space was 37.64 GiB. The point report is
   `20261128T092529323827Z/report.json` under the same WCDM case (SHA-256
   `285bd8a87e2a1aa59dfeea70538ef334d5b2a3c14b202e84727002527693142a`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-2-verification.json`
   (SHA-256
   `2ca1fe7ebd7eab23e92851cf0810f3ab660972a849732476a88783dcc9fc706d`),
   and the log is `completion-point-20261128-blocked-warm-600s-2.log` in the
   evidence root. The ordinary solver must still regenerate the new group's
   checkpoint key before that partial work can be reused.

   A further bounded continuation regenerated that exact key and restored
   61,037 work units at node 568. It observed successful reads of the source
   bundle and one full native bundle, then advanced the same 343,379-unit RK
   group. Seven new checkpoint chunks extended the original six through
   exclusive node 589, with 121,581 work units durable; the last heartbeat
   showed 116,333. Readback verified all 13 chunks, both producers, the
   original six-chunk index fingerprint, and 77 matching pending companion
   rows. Four unrelated checkpoint indexes and 47 durable pointers were
   unchanged. The readback uses the recorded key digest; the live run itself
   had already regenerated and restored that key.

   The 600-second limit produced a cancelled report after 599.71 seconds;
   there was no completed spectrum or scientific acceptance. The 12 GiB
   disk guard did not trigger; minimum recorded free space was 36.60 GiB.
   The point report is `20261129T100904855686Z/report.json` under the same
   WCDM case (SHA-256
   `e6c1a755f5200df62eaa8534e38a3d8f098c2102d4443378881efa7f0a2ef4e2`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-3-verification.json`
   (SHA-256
   `3d9db697d4c10d9b49a6a792a1d3510f920604e58157a00b370405e3fda6e47d`),
   and the log is `completion-point-20261129-blocked-warm-600s.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation regenerated the same RK key and restored
   121,581 work units at node 588. It reused the verified source and native
   histories, then extended the checkpoint by seven chunks. The 20 contiguous
   chunks now reach exclusive node 616 and retain 184,557/343,379 work units;
   the last heartbeat reached 184,877. Readback verified all chunks and their
   producers, the earlier 13-chunk index fingerprint and 104 matching pending
   companion rows. Four earlier checkpoint indexes and 47 durable pointers
   remained unchanged.

   The 600-second limit produced a cancelled report after 599.67 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 37.57 GiB. The point
   report is `20261129T142021777590Z/report.json` under the same WCDM case
   (SHA-256
   `66e7cf2685dc8104c83d0bc6bff9354d1c9f750efebad0b81adfa89024bb37e6`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-4-verification.json`
   (SHA-256
   `5290a8d601fb3078a209ace5cde3fd7267bb5baf0755cc4853864a963454ad4f`),
   and the log is `completion-point-20261129-blocked-warm-600s-2.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation regenerated the same RK key and restored
   184,557 work units at interval 615. It reused the verified source and native
   histories, then extended the checkpoint by eight chunks. The 28 contiguous
   chunks now reach exclusive node 691 and retain 251,165/343,379 work units;
   the last heartbeat reached 248,221. Readback verified all chunks and their
   four producers, the earlier 20-chunk index fingerprint and 179 matching
   pending companion rows. Four earlier checkpoint indexes and 47 durable
   pointers remained unchanged.

   The 600-second limit produced a cancelled report after 599.69 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 36.53 GiB. The point
   report is `20261129T143615123116Z/report.json` under the same WCDM case
   (SHA-256
   `56cc559dd617e59bdd66a801951858b6c58500c4b8fb31052e74bab6addbfbcd`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-5-verification.json`
   (SHA-256
   `f17d926f2d84e38604d3f6cee66cca446360005fe6f49255a22c90df26be58ed`),
   and the log is `completion-point-20261129-blocked-warm-600s-3.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation regenerated the same RK key and restored
   251,165 work units at interval 690. It reused the verified source and native
   histories, then extended the checkpoint by seven chunks. The 35 contiguous
   chunks now reach exclusive node 12,004 and retain 307,158 work units; the
   last heartbeat reached 312,654 against the reported estimate of 343,379,
   with future adaptive work unknown. Readback verified all chunks and their
   five producers, the earlier 28-chunk index fingerprint and 228 matching
   pending companion rows. Four earlier checkpoint indexes and 47 durable
   pointers remained unchanged.

   The 600-second limit produced a cancelled report after 599.84 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 37.46 GiB. The point
   report is `20261129T160556973458Z/report.json` under the same WCDM case
   (SHA-256
   `bba09924cea6cc00d4db13b1c53fb1e4d4a1a3c7b86f0619bb7d413d3cec7ca1`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-6-verification.json`
   (SHA-256
   `9c0c879e63ec2b6f2d5b386684b3550e174a487b95b0e19ed7144f47148443ef`),
   and the log is `completion-point-20261129-blocked-warm-600s-4.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation regenerated the same RK key and restored
   307,158 work units at interval 12,003. It extended that checkpoint by four
   chunks to 338,218 work units and exclusive node 27,541, then completed the
   coarse refinement trajectory. Readback verified all 39 chunks and their six
   producers, the earlier 35-chunk index fingerprint and 405 matching pending
   companion rows. Four earlier checkpoint indexes and 47 durable pointers
   remained unchanged.

   Three new raw histories were published. Independent readback verified their
   identities, producers and array hashes: two identical 3,508-array native
   histories on 30,122 nodes, and an eight-array source history on 9,267 nodes.
   The intermediate refinement then reached 6,126/346,036 live work units;
   no new RK checkpoint was published for that work before cancellation.
   The 600-second limit produced a cancelled report after 600.09 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 37.15 GiB.

   The point report is `20261129T174034772802Z/report.json` under the same WCDM
   case (SHA-256
   `af3adccdea97f5c14314f2ad600d7eae36c30218d9983804ab05fc32da5b61d8`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-7-verification.json`
   (SHA-256
   `5a612ac81fe7349f75fd395146d50acae2718c1572ab8ac1ab0327bf78b5c4e1`).
   The new history verification is `continuation-7-products-verification.json`
   in `blocked-history-integration-20261128/` (SHA-256
   `09d108d74c2d48fb33e7535f33be8b97d5242e87b66fb18fc3a091673fd881d9`),
   and the log is `completion-point-20261129-blocked-warm-600s-5.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified base and coarse native
   and source histories, then started the intermediate RK trajectory at zero.
   Its live run generated a new checkpoint key. Seven contiguous chunks retain
   61,230 of 346,036 scheduled work units through exclusive node 784; the last
   heartbeat reached 61,998. Independent readback verified every chunk, its
   producer, restoration using the recorded key and 272 matching pending
   companion rows. The five prior checkpoint indexes and 50 durable history
   pointers remained unchanged.

   The 600-second limit produced a cancelled report after 599.82 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 35.29 GiB. The point
   report is `20261129T181809223667Z/report.json` under the same WCDM case
   (SHA-256
   `4b037acf91671f4aac6ed6b902c852ce107be76c0c7f0c4041beb7f20fa0ad7f`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-8-verification.json`
   (SHA-256
   `10bdeee41d07da0754862046ae51cf2a7622bd4c634b222402e5eee7588bf058`),
   and the log is `completion-point-20261129-blocked-warm-600s-6.log` in the
   evidence root. Durable reads and checkpoint initialization were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified coarse histories and
   regenerated the intermediate RK key, restoring 61,230 work units at
   interval 783. Seven new chunks extend its checkpoint to 120,942 of 346,036
   scheduled work units through exclusive node 825; the last heartbeat reached
   123,822. Independent readback verified all 14 chunks and both producers,
   the earlier seven-chunk index fingerprint and 313 matching pending
   companion rows. Five prior checkpoint indexes and 50 durable history
   pointers remained unchanged.

   The 600-second limit produced a cancelled report after 600.11 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 34.04 GiB. The point
   report is `20261130T091308195266Z/report.json` under the same WCDM case
   (SHA-256
   `83efd91d13b0a065937c1b3187ca13558c71ef833f80b7de07491072ebe2cb0a`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-9-verification.json`
   (SHA-256
   `71330c9c2ce9f98932f30e16431c8c7c9fd7d5a637c6811bc5f75eaf871f8b84`),
   and the log is `completion-point-20261130-blocked-warm-600s.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified coarse histories and
   regenerated the intermediate RK key, restoring 120,942 work units at
   interval 824. Eight new chunks extend its checkpoint to 187,534 of 346,036
   scheduled work units through exclusive node 909; the last heartbeat reached
   184,846 before the final checkpoint. Independent readback verified all 22
   chunks and their three producers, the earlier 14-chunk index fingerprint
   and 397 matching pending companion rows. Five prior checkpoint indexes and
   50 durable history pointers remained unchanged.

   The 600-second limit produced a cancelled report after 599.91 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 34.97 GiB. The point
   report is `20261130T100659780045Z/report.json` under the same WCDM case
   (SHA-256
   `aca9eae25a04933c09ad23bec374ed4b8c48205396a77e1d80d9ec6b715ae907`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-10-verification.json`
   (SHA-256
   `24ab2ab03f7df81e4c7a4bd222aa4661721ae4c6aff247d1588583d1da181473`),
   and the log is `completion-point-20261130-blocked-warm-600s-2.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified coarse histories and
   regenerated the intermediate RK key, restoring 187,534 work units at
   interval 908. Eight new chunks extend its checkpoint to 251,214 of 346,036
   scheduled work units through exclusive node 1,168; the last heartbeat
   reached 251,150 before the final checkpoint. Independent readback verified
   all 30 chunks and their four producers, the earlier 22-chunk index
   fingerprint and 144 matching pending companion rows. Five prior checkpoint
   indexes and 50 durable history pointers remained unchanged.

   The 600-second limit produced a cancelled report after 600.14 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 34.94 GiB. The point
   report is `20261130T102033284951Z/report.json` under the same WCDM case
   (SHA-256
   `cbf83c718d0253c3c46e6d6ef1fea0b7f14311cf490c6d3c84e5a8017910183b`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-11-verification.json`
   (SHA-256
   `de2afb7ead4a442189741bc6933cdda910d80d2d47b6fe8a4a2a25cd917d24db`),
   and the log is `completion-point-20261130-blocked-warm-600s-3.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified coarse histories and
   regenerated the intermediate RK key, restoring 251,214 work units at
   interval 1,167. Seven new chunks extend its checkpoint to 305,568 of 346,036
   scheduled work units through exclusive node 34,180; the last heartbeat
   reached 305,569. Independent readback verified all 37 chunks and their five
   producers, the earlier 30-chunk index fingerprint and 388 matching pending
   companion rows. Five prior checkpoint indexes and 50 durable history
   pointers remained unchanged.

   The 600-second limit produced a cancelled report after 600.04 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 34.92 GiB. The point
   report is `20261130T110213063202Z/report.json` under the same WCDM case
   (SHA-256
   `736d45e3d081badaf4c4cd5aaad15e34480d421239c3806626b8518d3877d608`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-12-verification.json`
   (SHA-256
   `a14dbb52851bb2d257627c835aeb74f1c105e1ed54758732420091f08b23a71e`),
   and the log is `completion-point-20261130-blocked-warm-600s-4.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified coarse histories and
   regenerated the intermediate RK key, restoring 305,568 work units at
   interval 34,179. Five new chunks extend its checkpoint to 342,370 of 346,036
   scheduled work units through exclusive node 70,982; the last heartbeat
   reached 342,371. Independent readback verified all 42 chunks and their six
   producers, the earlier 37-chunk index fingerprint and 326 matching pending
   companion rows. Five prior checkpoint indexes and 50 durable history
   pointers remained unchanged.

   A sampled stack reached source interpolation after RK integration, but no
   new history index was published before the 600-second cancellation. The
   cancelled report took 599.95 seconds and did not complete a spectrum or
   scientific acceptance. The 12 GiB disk guard did not trigger; minimum
   recorded free space was 32.82 GiB. The point report is
   `20261130T121950176599Z/report.json` under the same WCDM case (SHA-256
   `1983424e729095dc7bc789cd07e24b5c5b18670191aed983ad3eca26ff81ded5`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-13-verification.json`
   (SHA-256
   `b2452bef5c722f29c17671ec228a7dc299b7be497e668bf2215bcb78ad4ebae8`),
   and the log is `completion-point-20261130-blocked-warm-600s-5.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified coarse histories and
   regenerated the intermediate RK key, restoring 342,370 work units at
   interval 70,981. It completed the intermediate trajectory and published
   three raw histories. Independent readback verified their identities,
   producers and array hashes: two identical 3,508-array native histories on
   74,648 nodes, and an eight-array source history on 9,267 nodes. The previous
   42-chunk intermediate checkpoint, five other checkpoint indexes and 50
   durable history pointers remained unchanged.

   The 600-second limit produced a cancelled report after 600.87 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 32.06 GiB. The point
   report is `20261130T130325293357Z/report.json` under the same WCDM case
   (SHA-256
   `a4b49d6e50db5ec468451faa62685400edf0433796f9638fe56716059d78f407`).
   The checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-14-verification.json`
   (SHA-256
   `87151dbab9593fa5e1ace5c8e8ccd432627819c239a89e11e90704f7a42c5161`).
   The new history verification is `continuation-14-products-verification.json`
   in `blocked-history-integration-20261128/` (SHA-256
   `17f3b3b928be2da97bd456c19993a8c8611bb4ea16b83edaafbee7a289d2c9ac`),
   and the log is `completion-point-20261130-blocked-warm-600s-6.log` in the
   evidence root. Durable reads and checkpoint restoration were instrumented
   only to report successful reuse; their returned values were unchanged.

   The next bounded continuation reused the verified base, coarse and
   intermediate native and source histories. Independent readback verified its
   12 completed observations: two backgrounds, five source-time refinements,
   four native refinements and one numerical refinement retry. The 264-node
   low-k `temperature_isw` check again measured 1.11824% against the unchanged
   1% tolerance and promoted the evolution grid to 528 nodes. This retry is
   not a final numerical acceptance decision.

   The 600-second limit produced a cancelled report after 600.48 seconds;
   sampling observed native-refinement product serialization before the
   interruption. No new durable history, product or RK index was published.
   Six prior checkpoint indexes and 53 durable pointers remained unchanged.
   The run did not complete a spectrum or establish scientific acceptance.
   The 12 GiB disk guard did not trigger; minimum recorded free space was
   28.51 GiB. The point report is `20261130T134836447914Z/report.json` under
   the same WCDM case (SHA-256
   `4f82560b166e163c043bac7b90fecc1fae0a447eb3b18d88f7d5c3025ad246ab`).
   The observation and reuse verification is
   `blocked-history-integration-20261128/continuation-15-verification.json`
   (SHA-256
   `65fbe9db2767bc8a09e833b886e2bf7c1b3e3d448cb571f18c0c8e9cea7deca5`),
   and the log is `completion-point-20261130-blocked-warm-600s-7.log` in the
   evidence root. Durable reads were instrumented only to report successful
   reuse; their returned values were unchanged.

   A longer bounded continuation reused the same six verified histories and
   completed the pending native-refinement product at k=0.40714285714285714.
   Its capture took 386.98 seconds and published a 5.42 GiB shared binary;
   independent readback verified that product and all 13 completed
   observations. The existing 264-node evolution check still triggered the
   528-node retry. A sampled stack reached the history convergence calculation;
   the run did not establish numerical or scientific acceptance.

   The 1,200-second limit produced a cancelled report after 1,205.31 seconds.
   No new durable history, product or RK index was published. Six prior
   checkpoint indexes, 53 durable pointers and 16 earlier shared-native
   manifests remained unchanged. The 12 GiB disk guard did not trigger;
   minimum recorded free space was 14.05 GiB. The point report is
   `20261130T141823752657Z/report.json` under the same WCDM case (SHA-256
   `fa597dcd6487d542e8f5ef56e6dbd903300fb3673e68a876d7d850f7ff006931`).
   The observation and reuse verification is
   `blocked-history-integration-20261128/continuation-16-verification.json`
   (SHA-256
   `e9217292ec2a0ddf2bebabf791f77222a5e16dd14b755aea42d0c11de065fd03`),
   and the log is `completion-point-20261130-blocked-warm-1200s.log` in the
   evidence root. History reads and native capture were instrumented only to
   report successful reuse and publication; their returned values were
   unchanged.

   The next bounded continuation reused the verified native product at
   k=0.40714285714285714; its capture completed in 86.83 seconds. The
   528-node evolution check rejected `theta_gamma92` at 1.48954% against the
   unchanged 1% tolerance, promoting the evolution grid to 1,056 nodes. This
   is a refinement retry, not a final numerical acceptance decision.

   At k=0.004038925224613139 the first subsequent trajectory completed and
   published three raw histories: two identical 3,508-array native histories
   on 5,664 nodes and an eight-array source history on 9,267 nodes. Four
   background products were also published. Independent readback verified all
   seven indexes, their producers and array hashes. The trajectory's partial
   RK checkpoint retained 5,171 of 7,354 scheduled work units through
   exclusive node 3,481; readback verified its 409 pending companion rows.
   The following trajectory started without publishing its own checkpoint.

   The 1,200-second limit produced a cancelled report after 1,199.41 seconds,
   without a completed spectrum or scientific acceptance. Six earlier
   checkpoint indexes, 53 durable pointers and 17 shared-native manifests
   remained unchanged. The 12 GiB disk guard did not trigger; minimum recorded
   free space was 13.78 GiB. The point report is
   `20261201T034713640344Z/report.json` under the same WCDM case (SHA-256
   `c48cb574cc41a85bc9150a90cd20ecc0bbff5b48d82de870e0262353342261ce`).
   The observation, checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-17-verification.json`
   (SHA-256
   `7919364c3039b019c201d5cca04f4416b82f4f0abc9d2bb37f6326a28c25644e`),
   and the log is `completion-point-20261201-blocked-warm-1200s.log` in the
   evidence root. History reads and native capture were instrumented only to
   report successful reuse and publication; their returned values were
   unchanged.

   The next bounded continuation reused the retained histories and shared
   native product, and continued the 1,056-node refinement. Independent
   readback verified 15 newly published histories: five matching pairs of
   3,508-array native histories and five eight-array source histories. Two
   additional shared native products were also published and verified.

   The high-k trajectory at k=0.40714285714285714 began a new RK group.
   Two contiguous checkpoint chunks retain 13,871 of 516,125 scheduled work
   units through exclusive node 1,214. Independent readback verified the
   regenerated key, both chunks, their producer and 190 matching pending
   companion rows. Seven prior checkpoint indexes, 60 durable pointers and
   17 earlier shared-native manifests remained unchanged.

   The 1,200-second limit produced a cancelled report after 1,200.27 seconds,
   without a completed spectrum or scientific acceptance. The 12 GiB disk
   guard did not trigger; minimum recorded free space was 14.41 GiB. The point
   report is `20261201T084326640985Z/report.json` under the same WCDM case
   (SHA-256
   `dec59130bcbc7ce8336b4dc9be9b2d684bb2568484b972178244c8456146bac0`).
   The observation, checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-18-verification.json`
   (SHA-256
   `4422021438a513fdbb8c8b116d2897fe7f53db0818329f7be3a017b50b509972`),
   and the log is `completion-point-20261201-blocked-warm-1200s-2.log` in the
   evidence root. History reads and native capture were instrumented only to
   report successful reuse and publication; their returned values were
   unchanged.

   The next bounded continuation reused 18 verified histories and the shared
   native product, and regenerated the high-k RK key. It restored 13,871 work
   units at interval 1,213; two new chunks extend its checkpoint to 30,263 of
   516,125 scheduled work units through exclusive node 1,231. Independent
   readback verified all four chunks and their two producers, the earlier
   two-chunk index fingerprint and 207 matching pending companion rows. Seven
   other checkpoint indexes, 75 durable pointers and 19 shared-native
   manifests remained unchanged.

   The first high-k heartbeat reported 1,115.4 seconds of request elapsed time;
   the 1,200-second limit produced a cancelled report after 1,199.64 seconds.
   The run did not complete a spectrum or establish scientific acceptance.
   The 12 GiB disk guard did not trigger; minimum recorded free space was
   12.18 GiB. The point report is `20261201T092428351840Z/report.json` under
   the same WCDM case (SHA-256
   `25ea2576a1a17ded87f9caa71647aa7d684f610019a6bf824e9b324c55b68e37`).
   The observation, checkpoint and reuse verification is
   `blocked-history-integration-20261128/continuation-19-verification.json`
   (SHA-256
   `f2a070a9e3e8ec9310fde1c596bc0ec0ad471fb3a1eec45cac35484965491b32`),
   and the log is `completion-point-20261201-blocked-warm-1200s-3.log` in the
   evidence root. History reads, checkpoint restoration and native capture
   were instrumented only to report reuse; their returned values were
   unchanged.

   A bounded profile examined 64 of the 3,507 retained WCDM high-k state
   histories on their actual coarse, intermediate and base grids, with
   reconstructed physical anchors and unchanged tolerances. Five of ten
   samples from the preceding full request were inside history convergence.
   The selected intermediate-to-base comparison used 385,721 sample points
   and reproduced the recorded 1.48954% `theta_gamma92` worst error. This
   subset is not a full convergence or scientific acceptance result.

   The current estimator retains both sampled arrays for every state even
   though the anchor pass subsequently uses only each state's scale. For all
   3,507 states and this grid, those arrays alone require a calculated
   20.16 GiB; this machine has 8 GiB of physical memory. This is a storage
   bound derived from the source and grid sizes, not a measured full-run RSS.
   In a local scale-only prototype, the 64-state intermediate-to-base call
   peaked at 29.43 MiB of traced allocations versus 400.24 MiB for the
   original. Both pairs and both normalizations returned exactly matching
   results, and nonfinite and wrong-shape controls produced matching errors.
   The subset measurement does not establish a full-solver speedup.

   The profile and scale-only probe are `report-2.json` and
   `scale-storage-probe.json` in `convergence-profile-20261201/`. Independent
   verification is `convergence-profile-20261201/verification.json`
   (SHA-256
   `2cff96560df4251094a30808f5d24a1e8114877945725e10d0ff9b5a4ab2929c`).
   The checkpoint, durable pointers and shared manifests remained unchanged;
   no repository source was altered by either probe.

   History convergence now retains only each state's scale for the later
   anchor pass. The dense comparisons, both normalization modes, anchors,
   tolerances and reported diagnostics are unchanged. The focused adaptive and
   existing migration suites passed 39 tests; a memory-lifetime regression
   rejects the saved original estimator in both normalization modes.

   A differential check against the saved original estimator compared both
   adjacent grid pairs and both normalizations on the same 64 retained WCDM
   states. Every returned field matched exactly, as did six invalid-input
   rejections. For the intermediate-to-base amplitude comparison, peak traced
   allocations were 400.24 MiB before and 29.43 MiB after. These are bounded
   component checks, not a full solve or scientific acceptance. The record is
   `scale-retention-20261201/real-differential.json` (SHA-256
   `cf2c1dca4978fdd72e421182a6cc5ad53fa8a238270a3046efb4f97091d034d0`);
   the negative control is `memory-negative-control.json` in the same
   directory (SHA-256
   `7b41c3d5d46590d60456909be019e2e3c586f94438906efdba6ca142a279faef`).

   This source change gives the WCDM forward work a new physical identity;
   its numerical identity is unchanged. The original 30,263-work-unit
   checkpoint remains unchanged under its earlier identity. The old migration
   proof rejects the changed checkout as stale, and no new scope or migration
   was published. A reviewed chained migration is required before that work
   can be reused with the changed source. The identity audit is
   `scale-retention-20261201/identity-audit.json` (SHA-256
   `c636767f5f74a2ec51ae8b2b3d871bbbb9fea88e0d60efb79cb88b3ef1c5f011`).

   A pinned chained migration now validates the prior proof and the exact
   storage-only source transition against a fresh 23-case preflight. It
   verified all arrays in 214 retained artifacts and published five checkpoint
   indexes and 75 durable indexes under the new identity. The original
   indexes, pointers and 19 shared-native manifests remained unchanged.
   Independent readback restored all four high-k chunks through interval
   1,230, with 30,263 of 516,125 work units and 207 pending mirror rows;
   every restored chunk and pending row matched bit for bit. This readback
   used the recorded key; a live request still has to regenerate that key.

   The migration receipt is `scale-retention-20261201/chained-migration.json`
   (SHA-256
   `2597ea20cbf3c8c821963993de700e8f80582200936e298d5acf1887d3652658`).
   The independent readback is `chained-migration-verification.json` in the
   same directory (SHA-256
   `323a8f8df4d84935b69461ec1379f1036d4251ac7cf12d243156d52c373da3f6`).
   The preflight passed; neither it nor the readback establishes scientific
   acceptance.

   Shared-native observations use separate identity-bound archive keys.
   Before reuse repair, seven manifests for the preceding identity lacked
   aliases under the new key; their seven distinct archives occupy 7.223 GiB.
   The manifest and size audit is `chained-shared-audit.json` in the same
   directory (SHA-256
   `c5f99e32322fe761ff58c9647ad5e6c87a4222fcc614ba5743e3608ecda248a9`).

   The seven archives were fully checked and linked under their new
   content-and-identity keys without copying their 7.223 GiB of binaries.
   The original manifests remain unchanged. The existing writer still hashes
   the current product and verifies the linked archive before reuse. A
   synthetic check rejected changed content and a damaged archive; a real
   low-k product reused its original binary without creating another archive.
   The reviewed links are recorded in `shared-reuse-proof.json` (SHA-256
   `279b9e92e58dfc5d83a2bc333ebe94eb668b049be80d9b2ee5263254f6abefbc`),
   and the real reuse check is `shared-reuse-real-verification.json`
   (SHA-256
   `194929c5d1a2fe7ff8dab49255046e3213c71f5dae59af6163cc02fe3c15eb8b`),
   both under `scale-retention-20261201/`. A real bounded full-window request
   then reused all seven reviewed native archives; its 144.9-second high-k
   capture passed content verification without writing another archive.

   The 1,200-second request limit stopped this run before a spectrum was
   produced. The live solver regenerated the recorded high-k RK key and
   restored 30,263 work units at interval 1,230. It then appended seven
   chunks, reaching 87,335 of 516,125 scheduled units at exclusive node
   1,325. Independent readback verified all eleven chunks and 301 pending
   native mirror rows bit for bit. The four other checkpoint indexes, 75
   durable pointers and 26 shared-native manifests remained unchanged, and
   free disk stayed above the 12 GiB guard. Neither production solve nor
   numerical, parity or completion acceptance passed.

   The full-window report is `20261201T112116495355Z/report.json` in the
   WCDM case directory (SHA-256
   `c10c7b3ba86400ad0534ebb4d38365632960dd08fd3b561aeb56f3946683ac46`);
   the run log is `shared-retry.log` in `scale-retention-20261201/` (SHA-256
   `f3b7f9a5ec0f9c079f38c765fec18f8f5a2250bf3060d3f1b89b44cb92cfb44d`).
   Independent verification is `shared-retry-verification.json` in the same
   directory (SHA-256
   `ea92de097ea1a6298b3fa983d38806a9d727479caa58f6be7dc7845afe508a5d`).

   A second bounded request restored the same high-k key at interval 1,324
   with all 87,335 saved work units, then reached 176,751 of 516,125 units at
   exclusive node 1,589 before its 1,200-second limit. It appended eleven
   chunks; independent mapped readback restored all 22 chunks and 53 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The second report is `20261201T120522620390Z/report.json` in the same WCDM
   case directory (SHA-256
   `2af8902f8d105602a4959ea3f352746e4ed1d7373e3a2df8416509341de113e5`).
   Its run log is `shared-retry3.log` (SHA-256
   `b83fa4bbe97c8665814d933b1583e097848933e42bcb50e0933d920778bcf93e`);
   independent verification is `shared-retry3-verification.json` (SHA-256
   `cffe0036602df72531c4b17c70694330a0264a0c526868d180e1fff8db6ce99d`),
   all under `scale-retention-20261201/`.

   A third bounded request restored that key at interval 1,588 with all
   176,751 saved work units, then reached 272,844 of 516,125 units at
   exclusive node 3,019 before its 1,200-second limit. It appended twelve
   chunks; independent mapped readback restored all 34 chunks and 459 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The third report is `20261201T144126315737Z/report.json` in the same WCDM
   case directory (SHA-256
   `3ca959b33cd10a1d28e4ff0372c5014bd9e4183c7d7f622b4bf2cb6df5a0ae8f`).
   Its run log is `shared-retry4.log` (SHA-256
   `c1d1651c2783478291d2aa168631c97af2020c541ca5151e763e2281066928bf`);
   independent verification is `shared-retry4-verification.json`
   (SHA-256
   `ba707763afcf0db937508f9b2a673fee37e386a34e40973cb2fc41e5a8b36410`),
   all under `scale-retention-20261201/`.

   A fourth bounded request restored that key at interval 3,018 with all
   272,844 saved work units, then reached 335,817 of 516,125 units at
   exclusive node 57,143 before its 1,200-second limit. It appended nine
   chunks; independent mapped readback restored all 43 chunks and 311 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The fourth report is `20261201T154603957035Z/report.json` in the same WCDM
   case directory (SHA-256
   `56f333069c4e8deb1832d9a578ce10a50c3cbfcae258fa36084383958cb03769`).
   Its run log is `shared-retry5.log` (SHA-256
   `a21b360655085002663f3d2c488b006fa9782cc54b3744811d9201a92900f97d`);
   independent verification is `shared-retry5-verification.json`
   (SHA-256
   `df10b09d8f81f0b9553968cecb567fb462ef0ea93f90dc47edac7e52c26e3828`),
   all under `scale-retention-20261201/`.

   A fifth bounded request restored that key at interval 57,142 with all
   335,817 saved work units, then reached 394,308 of 516,125 units at
   exclusive node 115,634 before its 1,200-second limit. It appended eight
   chunks; independent mapped readback restored all 51 chunks and 434 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The fifth report is `20261201T162620370903Z/report.json` in the same WCDM
   case directory (SHA-256
   `04f966bc8acf38df28b7f61abb58ba08c393cd7b186d86c2763484a1d7a1658f`).
   Its run log is `shared-retry6.log` (SHA-256
   `878b57dca4634b073abe1809511210fac027905f4bccce602a57a0256337a49d`);
   independent verification is `shared-retry6-verification.json`
   (SHA-256
   `b63427bc692cf25e1e6d319ab7d76f32d8afc73a098852a1b321c76f2e75cb37`),
   all under `scale-retention-20261201/`.

   A sixth bounded request restored that key at interval 115,633 with all
   394,308 saved work units, then reached 402,165 of 516,125 units at
   exclusive node 123,491 before its 1,200-second limit. It appended two
   chunks; independent mapped readback restored all 53 chunks and 99 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The live restore occurred near the request limit, leaving only
   7,857 additional work units persisted in this slice. Production solve and
   numerical, parity and completion acceptance remain incomplete.

   The sixth report is `20261201T170533047631Z/report.json` in the same WCDM
   case directory (SHA-256
   `08fc79c8ddb6a58fccb8cfa47dc0b42459120774eedf257002d5a8d8ddfb1b8f`).
   Its run log is `shared-retry7.log` (SHA-256
   `6324d52d68bf7c13f8f24ba703a7435df9e8a7b6c8ded621d9ac26cde955f3fc`);
   independent verification is `shared-retry7-verification.json`
   (SHA-256
   `1953def021f461af32887ff721976621f577d08a88dabba45a47bdaccf50a594`),
   all under `scale-retention-20261201/`.

   A seventh bounded request restored that key at interval 123,490 with all
   402,165 saved work units, then reached 449,471 of 516,125 units at
   exclusive node 170,797 before its 1,200-second limit. It appended seven
   chunks; independent mapped readback restored all 60 chunks and 301 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The seventh report is `20261201T180537392310Z/report.json` in the same WCDM
   case directory (SHA-256
   `0974cccf22114c1ea488acc4ec273be507da75ce00ce7e3a26f364880105bb96`).
   Its run log is `shared-retry8.log` (SHA-256
   `332b86fb8ba2067649ed70b2eb8ee33d85dc9fac680f8f9ca0b408949a91ee7b`);
   independent verification is `shared-retry8-verification.json`
   (SHA-256
   `1404ee74ae70d2ab98febd283ee04adfaecd848585f1ce01067e3b8499728d74`),
   all under `scale-retention-20261201/`.

   An eighth bounded request restored that key at interval 170,796 with all
   449,471 saved work units, then reached 464,415 of 516,125 units at
   exclusive node 185,741 before its 1,200-second limit. It appended three
   chunks; independent mapped readback restored all 63 chunks and 397 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The eighth report is `20261201T183202465463Z/report.json` in the same WCDM
   case directory (SHA-256
   `219b19e46a14d481e048492e25440a32726863123f0c7a3b839aac6719254bdd`).
   Its run log is `shared-retry9.log` (SHA-256
   `6e92cbef44ace015518c1f65c11d9698e094e734d33fdb2b41552579275b2580`);
   independent verification is `shared-retry9-verification.json`
   (SHA-256
   `d04e758e630169c6feb95e38b3e84ec1d1cb29e2f8bb980b95fc27e0c4ae8412`),
   all under `scale-retention-20261201/`.

   A ninth bounded request restored that key at interval 185,740 with all
   464,415 saved work units, then reached 486,521 of 516,125 units at
   exclusive node 207,847 before its 1,200-second limit. It appended four
   chunks; independent mapped readback restored all 67 chunks and 487 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Free disk remained above the 12 GiB
   guard. The production solve and numerical, parity and completion
   acceptance remain incomplete.

   The ninth report is `20261201T192831710327Z/report.json` in the same WCDM
   case directory (SHA-256
   `a3d579930250ff038903eeca45b55c07bda47f6d02733ba612d08411e7691f7b`).
   Its run log is `shared-retry10.log` (SHA-256
   `6ba73db306e7ed8df2f7a6ca58151786774a2c809c590ee15e2240fdfcb38763`);
   independent verification is `shared-retry10-verification.json`
   (SHA-256
   `a7eb2b5cfd78ee62b5e8c56716c37d5c5e0012c1a3a1a79c7e7d2b747dcbb657`),
   all under `scale-retention-20261201/`.

   A tenth bounded request restored that key at interval 207,846 with all
   486,521 saved work units, then reached 508,822 of 516,125 units at
   exclusive node 230,148 before its 1,200-second limit. It appended four
   chunks; independent mapped readback restored all 71 chunks and 260 pending
   mirror rows bit for bit. All seven reviewed native archives were reused.
   The unchanged checkpoint prefix, other indexes, durable pointers and
   shared manifests passed verification. Minimum free disk was 12.02 GiB,
   above the 12 GiB guard. The production solve and numerical, parity and
   completion acceptance remain incomplete.

   The tenth report is `20261201T200025684338Z/report.json` in the same WCDM
   case directory (SHA-256
   `51625f6baf38ce338f6c09a3c9bd2ac2dc96e271ae1b93f6f16a5cc319e5285c`).
   Its run log is `shared-retry11.log` (SHA-256
   `d0cbbaa601eff51d1193af7d1c73e830f0ad4a085bbbb2ed7b55f34f0a91d17a`);
   independent verification is `shared-retry11-verification.json`
   (SHA-256
   `78327e422180ffbe01315ad7013eb5d71b2153610029f719d28a0c61b0c2769e`),
   all under `scale-retention-20261201/`.

   Three further bounded continuations independently verified the same
   checkpoint through 515,739 of 516,125 work units. Retries 12 through 14
   stopped at the 12 GiB free-space guard after restoring the prior checkpoint;
   each preserved its prefix, other checkpoint indexes, durable pointers and
   shared manifests. Their verification records are
   `shared-retry12-verification.json` (SHA-256
   `54d5071ebda2dfc0d01684c2b4845ce822997663717c4f15064a2ee79872879d`),
   `shared-retry13-verification.json` (SHA-256
   `11b4e521f621aa7f8e9315c6b75528846d0f752d5f92dae5c3c058b534a6f6b5`),
   and `shared-retry14-verification.json` (SHA-256
   `0c91e8f3c80841402e5587d19bd8f8be7d5635519b804efbc258f16dbe2e6276`),
   all under `scale-retention-20261201/`.

   Retry 15 restored 515,739 work units and appended one verified chunk,
   reaching 515,740 at exclusive node 237,066. It stopped at its fixed
   1,200-second limit after 1,200.86 seconds; the disk guard remained clear.
   The production solve and numerical, parity and completion acceptance did
   not pass. All seven reviewed native archives were reused. The high-k native
   capture took 143.02 seconds; source inspection shows its content identity
   path makes a full `array.tobytes()` copy while checking and hashing each
   numerical array.

   The point report is
   `cases/0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/\
   20261201T225533645290Z/report.json` (SHA-256
   `087650aa5cbc817656c11a4f109f80e13a1f7fd41c0796e8fd587d945ac7e4ca`).
   Its run log is `shared-retry15.log` (SHA-256
   `10597edc14f6929f91aaf8f3b8e085cf24154dfdfdb6c7af5a4e8f798c30e5e6`),
   and independent mapped readback is
   `shared-retry15-verification.json` (SHA-256
   `17a4cba31b9d1fa397bfd1389385cb6ae320b2af589ae9ee47e7b10f89bcf432`),
   under `scale-retention-20261202/`.

   Native-product finite checks and SHA-256 hashing now process bounded
   C-order chunks while preserving exact bytes. Focused cases cover
   contiguous, strided and Fortran arrays. Retry 16 then failed before solver
   work: its historical migration proof compared against the changed checkout.
   No checkpoint changed in that attempt.

   Retry 17 used a fresh 23-case preflight and a source-provenance receipt
   bound to the exact historical migration-source bytes. Its verified
   dependency identity remained:
   physical identity:
   `4dc45077b1a78ac2efdc1f61bed5598bfc027a4f534ed40d032d3bfc83d601a8`
   numerical identity:
   `731d4705d146abc55e94ce80b07aa545904556d5d844c7a6f5ec085ad1ccd094`
   The request restored 515,740 work units and appended one verified interval,
   reaching 515,741 at exclusive node 237,067. All seven reviewed native
   archives were reused; the high-k capture took 132.76 seconds. The 12 GiB
   free-space guard stopped the request after 1,124.38 seconds with a minimum
   of 12,839,129,088 free bytes. Temporary mapped files were released on exit;
   free space recovered to 36,863,188,992 bytes. Production solve and
   numerical, parity and completion acceptance remain false.

   The run report is
   `cases/0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/\
   20261202T000454957032Z/report.json` (SHA-256
   `ae9a53a3a047cb2b979dd551de14ed053c1004afc4d24b5e9ed062cd970ea738`).
   Its run log is `shared-retry17.log` (SHA-256
   `d6006d314e03299baa358c01d707f3b1db58196f2d2dd452c8c8aff717461049`),
   and independent verification is `shared-retry17-verification.json`
   (SHA-256
   `ffbd9db28c38e25d68b60aec51ade128caae95659b113c55f6784c1885087c46`),
   under `scale-retention-20261202/`.

   The production migration reader validates receipt-bound source refreshes
   against the original proof, previous verified checkpoint, exact source
   delta and unchanged frozen contract before accepting later producers.

   Retry 18 restored 515,741 work units and appended one verified interval,
   reaching 515,742 at exclusive node 237,068. It reused all seven reviewed
   native archives. Its 1,200-second limit stopped the request during history
   retention; the 12 GiB disk guard remained clear. The live heartbeat
   reported 1,016.9 seconds of request time by checkpoint restoration, and
   the high-k native capture took 155.71 seconds. Stack samples also reached
   source reconstruction, convergence interpolation and history writing;
   these samples do not measure each phase's full elapsed time.

   The report is
   `cases/0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/\
   20261202T033944119453Z/report.json` (SHA-256
   `735cdb5a0d9b8bbf3c9d0c0f2fda41f82398db77b0bcb67f5b0be1da2d6b2982`).
   Its independent verification is `shared-retry18-verification.json`
   (SHA-256
   `6705eae955e02fabf21470bd13f4ba7915a5cd8708e52ffb2105e330ad7846d2`),
   under `scale-retention-20261202/`. A separate mapped readback restored
   all 78 chunks in 43.42 seconds with the 12 GiB guard, retaining the
   historical source identity. Its `retry18-restore-profile.json` is
   SHA-256 `77702fb98897cb2042338d6f2bcaa0100d7bd13a668eb642835f6e329499a14e`.

   Six physical anchors previously caused each strided native history to be
   copied in full for every scalar interpolation. Anchor checks now use the
   same two neighboring grid nodes, retaining dense comparisons, tolerances
   and reported metrics. On the full retained intermediate and base grids,
   one real strided WCDM state took 3.34 and 3.32 seconds before the change,
   and 0.86 and 0.91 seconds after it. Both adjacent grid pairs and both
   normalizations matched every reported field for 64 retained states.
   This is a bounded component result, not a whole-request speedup or
   scientific acceptance. The comparison record is
   `anchor-optimization-differential.json` (SHA-256
   `50fd636cd20385882370ae573f831f813d9cee538ed27acbe99f8097c2b7e09b`),
   under `scale-retention-20261202/`.

   The pinned migration reader permits this exact adaptive source change
   only with the original adaptive source snapshot and a matching refreshed
   preflight and receipt. A fresh 23-case preflight passed without a solve;
   its `preflight/20261202T050438877755Z.json` has SHA-256
   `f0b285119cbd8035ae04e17ba0471cdb1655e2dd25582515634aca9066124b3b`.
   The refreshed checkpoint receipt is
   `completion-source-provenance-refresh-retry19.json` (SHA-256
   `1328b23f119f6e95c48c85efe2859043a8bf6e39a0d71c5bc3ca74bfc4b4cad6`),
   under `scale-retention-20261202/`. Its frozen bindings, reviewed source
   transition, prior proof and production readback of the latest chunk
   passed.

   Retry 19 restored 515,742 units and appended one verified interval, reaching
   515,743 at exclusive node 237,069. All seven reviewed native archives were
   reused. The instrumented high-k source reconstruction took 244.65 seconds;
   the two 3,507-state convergence comparisons took 12.41 and 67.19 seconds.
   The high-k native capture took 83.04 seconds. Its guard checked the content
   key during the existing hash operation instead of hashing the product twice,
   so this timing is not directly comparable with retry 18. Checkpoint restore
   took 46.63 seconds, with a request heartbeat at 658.2 seconds.

   History writing was interrupted after 55.93 seconds when free disk fell
   below the 12 GiB guard. It published no completed history; free space
   recovered to 36,550,901,760 bytes on exit. The point report is
   `cases/0f023572d4128e984a6ae973344c311e40d600ad5670f8470209b857a1a2fff9/\
   20261202T051016080209Z/report.json` (SHA-256
   `a08016d96e61f5f83e83e05b8b96fcb5e63ba5d3217e352fd315b236054f8648`).
   The run log is `shared-retry19.log` (SHA-256
   `5a4340333f9b80690a805efaab9480070d1a10dd1128fe14aa2d5bc2cbeebd61`),
   and independent production readback is `shared-retry19-verification.json`
   (SHA-256
   `4a2927fce09a36ca69f345d2e24216f1c31dae4c478aea4d8a907e1995e7c38c`),
   under `scale-retention-20261202/`. Production, numerical, parity and
   scientific acceptance remain incomplete.

   A bounded ownership replay restored the 79-chunk checkpoint, then filled
   its last 382 rows with explicitly synthetic data. During the existing
   full native-history copy, free disk fell from 26,012,602,368 to
   18,923,581,440 bytes while host-wide swap usage rose from 2,194,604,032 to
   7,378,436,096 bytes. The 240-second bound interrupted subsequent strided
   copy checks; total time including cleanup was 283.04 seconds. A separate
   replay validated the mirror before releasing it and copying the history.
   It completed in 120.76 seconds, checked three copied rows and kept minimum
   free disk at 24,273,817,600 bytes. Neither replay wrote a native archive;
   their different cache and host states limit direct timing comparisons.

   The records are `retry19-ownership-profile.json` (SHA-256
   `5ee6cf7514aac35224ca3a1cc98b5a1d593bdd13387c1836a6231a3f7313c0ed`)
   and `retry19-deferred-ownership-profile.json` (SHA-256
   `98d5d992a3220249dbdc25ab7fbba5ab36a4ead3f8c0dad64f0630ac65bd9ca1`),
   under `scale-retention-20261202/`.

   A deferred-ownership prototype preserved callback visibility, owned
   sinks, interruption behavior and matching archives in bounded controls.
   Its full writer probe restored the real checkpoint and filled the final
   382 rows synthetically. With ownership still deferred, the first archive
   ran into the 12 GiB free-space guard before publication. The mapped writer
   created a second complete archive while atomically publishing the first.
   The interrupted result is `prepublish-full-writer-probe.json` (SHA-256
   `f0f4fa780628a8fcba4070bd6ee2508ff8627d432b7a899928e3f065bb4ace75`).

   A single-archive promotion prototype produced a byte-identical archive,
   manifest and index in a bounded control and preserved the old index on
   interruption. Its full-sized replay restored 237,069 real rows, added
   382 synthetic rows and promoted one 5,735,501,917-byte archive in 316.82
   seconds. Full readback verified all 3,508 arrays bit for bit against the
   source and took 79.67 seconds; the minimum free space was 24,429,621,248
   bytes. These measurements cover the prototype, one archive and synthetic
   tail data, not a complete solver request or scientific acceptance.
   The controls are `writer-promotion-small-check.json` (SHA-256
   `bbc64959d0598d15f65e0c699b1b23ae4fde7a10cfb075f90c10469e6c9770ae`)
   and `writer-promotion-full-probe.json` (SHA-256
   `dcfaa6ffefa495bdaa0962138bc432fee5a78165f6485e308f761c7148af7071`),
   under `scale-retention-20261202/`.

   The production mapped writer now syncs and atomically promotes its one
   temporary archive. Existing historical source pins are unchanged, and the
   new writer cannot inherit their old source review. A production writer
   replay restored the same checkpoint and synthetic tail, published one
   5,735,501,917-byte archive in 310.43 seconds, and verified all 3,508
   arrays bit for bit in 76.85 seconds. Its minimum free space was
   24,022,544,384 bytes. The isolated test used historical source overlays
   solely to read the old checkpoint; it did not authorize a new producer.
   Its `production-writer-full-probe.json` has SHA-256
   `961d1e9a9a1998e9344e838037901fc5238b2c7c76e04a15bbf0c2917c5a7972`,
   under `scale-retention-20261202/`.

   Eligible singleton callbacks now publish read-only mapped histories
   before releasing the mirror and owning the completed row. Focused controls
   preserve callback visibility and the owned sink on interruption. Other
   groups and overridden grids retain the original ordering. A controlled
   comparison against the historical runtime preserved exact callback and
   interruption results and produced matching archives. An ordinary bounded
   execution compared sources within the existing `2e-5` regression bound;
   the maximum peak-scaled difference was `3.07e-13`, with each run's
   callbacks matching its own durable readback. The records are
   `production-ownership-callback-final.json` (SHA-256
   `722ad1b7441be53b046ac9bb993423a7700fceb31aea1212ddd3e2b6277e10a6`)
   and `production-ownership-execution-final.json` (SHA-256
   `5fe7ed8e4856239eeb917c5615a08ef9210af3eb4b67b253aad1cb68d999a5ae`),
   under `scale-retention-20261202/`. The source refresh verifier now binds
   this exact writer and ownership transition to historical snapshots, the
   restored checkpoint and those three validation records. The fresh 23-case
   preflight passed without a solve: `preflight/20261202T071206605544Z.json`
   has SHA-256
   `ee662e8094cb6be740d61942fdb77e2314a3e68cc8a86c06e74b55da16920818`.
   The receipt `completion-source-provenance-refresh-storage.json` has
   SHA-256
   `17c51f70c7c9d1df2888cd6a4e85cd37a02381a9703a0b0d8fb871074236f089`;
   it validated the frozen bindings, original proof, historical source
   snapshots and latest checkpoint chunk through the production reader.
   The refreshed checkpoint record is `storage-continuity-before.json`
   (SHA-256
   `f02d69b85c35a7bf6dc512f68f7813e809107c611d928dc9e00277591a713e6b`),
   under `scale-retention-20261202/`. The guard, preflight and receipt do
   not establish numerical or scientific acceptance.

   A guarded resource replay restored the same 237,069 real rows, added 382
   synthetic rows, published two archives and then made the owned row copy.
   The archives had matching SHA-256 hashes, and all 3,508 arrays in one
   matched the mirror bit for bit; three rows of the owned copy also matched.
   Archive writes took
   311.42 and 314.34 seconds, and the complete replay took 783.19 seconds.
   Minimum free space was 18,225,238,016 bytes, above the 12 GiB guard; peak
   host-wide swap was 7,814,578,176 bytes on the 8 GiB machine. Temporary
   space was released after the replay. This exercised the production writer
   and retention order with a synthetic tail, not full solver callbacks or a
   numerical or scientific acceptance. The record is
   `combined-retention-full-probe.json` (SHA-256
   `9127791abe4f722851a58beb9e7b921f205c79122f8d8e15629ae9e591fa46f7`),
   under `scale-retention-20261202/`. Before another continuation, assess
   whether the identical archives can safely share bytes while preserving
   separate keys and provenance, and set a bounded run and disk guard.

   A request-local sharing prototype reused one archive for two keys while
   retaining distinct manifests. Controlled synthetic checks rejected changed
   coordinates, permuted states, a mismatched mirror, a forged producer and a
   damaged shared archive; interrupted index publication preserved the old
   index. Separate producers and identities did not share. The historical
   migration proof was mocked in this control. A bounded ordinary execution
   used the same prototype for its two real history callbacks, retained one
   binary with separate key identities, and read both histories back exactly.
   Its source comparison stayed within the existing `2e-5` regression bound.
   Records are `shared-history-controlled-probe-v2.json` (SHA-256
   `f9ed1fac1c37abc166c0d7b41e87c99026ed3b3def72e063f408101974f602d2`)
   and `shared-history-real-execution-probe.json` (SHA-256
   `23b5a21589b459c71d27f724be0704a68868e19b34a4276c4c67ee51ec75bc56`),
   under `scale-retention-20261202/`.

   A guarded full-scale prototype replay used the retained rows and synthetic
   tail, wrote one 5,735,501,917-byte archive and verified all 3,508 arrays.
   The second key reused that binary in 118.13 seconds; the earlier separate
   write took 314.34 seconds. Total replay time was 589.36 seconds, compared
   with 783.19 seconds for the earlier two-archive replay. These are separate
   runs with different host and free-space conditions, not a measured solver
   speedup. Minimum free space was 34,306,273,280 bytes and peak host-wide
   swap was 7,563,051,008 bytes. The record is
   `shared-retention-full-probe.json` (SHA-256
   `207e99f906d31287b1402ccf22b0b10a299e77513a86648833eb14636458bdc2`).

   A separate isolated synthetic control used the actual checkpoint proof
   and all four source receipts without mocking their verification. Both keys
   read back through the migrated-scope reader; a forged producer and a
   damaged shared archive were rejected for each. The second key survived
   removal of the first key's index and manifest while the binary remained.
   The original checkpoint and scope marker were unchanged. Its record is
   `shared-history-real-provenance-probe-v2.json` (SHA-256
   `2856c3cb0bd69dcb8cdfbf96d62872afeee159dee8bae5bd0857dbfcc990194f`).
   Both records are under `scale-retention-20261202/` and are not scientific
   acceptance. The sharing prototype is not production code. Any adoption
   must bound mirror-cache lifetime, preserve the identity and producer
   checks, and retain shared binaries while any manifest references them.

   `DurableHistories` now shares a matching live mirrored archive within one
   request by creating a key-specific hard link after checking the original
   manifest, producer, identity, typed array hashes and binary digest. Each
   key retains its own manifest and archive path; an unsupported hard link
   uses normal serialization. The weakly held cache does not retain mirrors
   and cannot reuse one after release. Focused controls cover distinct data
   and scopes, link failures, interruption, tampering and removal of another
   key's archive link. Checkpoint reuse with this source change requires a
   current preflight and source-continuity receipt.

   A bounded ordinary request produced both native-history keys with one
   compression, separate hard links and exact readbacks; its source difference
   stayed within the existing `2e-5` regression bound. An isolated synthetic
   control also read both linked keys through the actual migration proof and
   four receipts, using the previously authorized producer identity. Forged
   producer data and damaged archive bytes were rejected, and the second key
   remained readable after removing the first key's index, manifest and link.
   The controls are `production-shared-history-execution.json` (SHA-256
   `83bb88b99d5509d261e04373482e28611e6baece008c74e882f21bb3b84fd553`)
   and `production-shared-history-provenance.json` (SHA-256
   `aa18ffe3b81145ed3d33cdbc26613d2b0daa750f23e12d3538298e3b8672bf3d`),
   under `scale-retention-20261202/`. They do not authorize a new producer
   source or establish scientific acceptance.

   A guarded full-scale production replay used 237,069 retained rows and
   382 synthetic tail rows. Both linked archives passed readback of all
   3,508 arrays, and the sampled owned copy matched. Minimum free space was
   32,118,644,736 bytes. Its record is
   `production-hardlink-retention-probe.json` (SHA-256
   `5de3f99344f220403aeec6f916ec029eb400b8fe5ea0f571161a18ccd124ab98`)
   under `scale-retention-20261202/`. This synthetic-tail replay does not
   establish scientific acceptance.

   The refreshed 23-case preflight passed and the sharing receipt validated
   the previous storage receipt, writer snapshot and all three sharing
   controls. It retained the 79-chunk checkpoint at 515,743 completed work
   units and verified the last chunk through the production reader. The
   preflight is `preflight/20261202T100020935426Z.json` (SHA-256
   `5ecd0558109cf0fdc2b57e3a9ff2fd446671ae320b16acf04d967a1f76bbe0f7`).
   The new `scale-retention-20261202/` receipt is
   `completion-source-provenance-refresh-sharing.json` (SHA-256
   `e6c3313f504d9de6b781c09486033aed6671f10efdfdd063518de5300c460beb`);
   the prior marker was backed up before publication. This authorizes the
   reviewed producer source for the retained checkpoint; it does not
   establish scientific acceptance.

   Retry 20 reached its time limit after publishing one native history and
   advancing the checkpoint to 80 chunks and 515,744 work units. Independent
   readback verified all 3,508 history arrays and the new checkpoint chunk;
   `shared-retry20-verification.json` has SHA-256
   `a4cd17ee0ac5e6a3b86794e42bb891015bb6f8003a903bf010748a9b92417716`.
   Retry 21 verified that history's archive but timed out during its existing
   equality check, after 375.34 seconds in history read and comparison. It
   advanced the checkpoint by one more verified unit and published no new
   history. `shared-retry21-verification.json` has SHA-256
   `d981a454c21cff533d8c206b3d61e14cd6b5c25436c445e98e2c5fceab9f75a5`.
   Both records are under `scale-retention-20261202/` and neither establishes
   numerical or scientific acceptance.

   Existing complete mirrored native histories now compare in bounded tiles
   after full archive and array validation. A byte mismatch falls back to
   the original numeric equality check. Focused controls cover reuse across
   producers, changed data, signed zero, invalid grids and damaged evidence.
   An isolated full-scale benchmark rebuilt the verified 237,451-node history,
   checked all 3,508 arrays and reused its archive without materializing the
   saved history. The production comparison completed in 176.35 seconds; the
   full probe took 291.67 seconds and retained at least 61,823,483,904 bytes
   free. The earlier 375.34-second comparison was interrupted and used
   different run conditions, so it is not a completed speed comparison. The
   benchmark record is `production-streaming-comparison-probe.json` (SHA-256
   `2d494e8897a50df853592785bde772bc580866f749420b55125e8266ec4e479f`)
   under `scale-retention-20261202/`. This isolated check does not itself
   authorize a new producer or establish scientific acceptance.

   A fresh 23-case preflight passed and the comparison source receipt linked
   the previous sharing receipt, both verified checkpoint appends and the
   real-history benchmark. Production readback confirmed the latest chunk at
   81 chunks and 515,745 work units. The preflight is
   `preflight/20261202T140227679601Z.json` (SHA-256
   `4a16397b73465b1ab763e1f23527446c6b07c8c16adbbd0ec6c4909ce242cd75`).
   The receipt `completion-source-provenance-refresh-comparison.json`
   (SHA-256
   `3374c94b0b18b15e4155e64fc83a908bf7e481e2094e8ce014c010bda45f933b`)
   is under `scale-retention-20261202/`. It authorizes only this reviewed
   source transition; numerical and scientific acceptance remain incomplete.

   A human-approved storage cleanup retired three historical LCDM resume
   caches and two superseded WCDM scopes after an isolated proof check with
   those paths omitted. It then replaced 15 byte-identical private archives
   with independent APFS copy-on-write clones, preserving paths, contents,
   permissions, extended attributes and access, modification and creation
   times. Available space rose from 47.62 to 80.88 GiB during the recorded
   verification; host activity can affect that difference. The removed files
   and their hashes are listed in `space-cleanup-retired-caches.json`
   (SHA-256
   `3b9aadb7a5703ce1c16ac053c1c4b477fa19c62d76142835f02cf75b7c307e26`).
   The clone audit is `space-cleanup-cloned-duplicates.json` (SHA-256
   `a352524025163cacbb070f59981e3341e0f7107afcaab7954fbaaf9a00a0f82f`).
   Post-cleanup verification rechecked all 15 clones, the existing migration
   proof, 79 checkpoint binary hashes and the latest production readback.
   Its `space-cleanup-final-verification.json` has SHA-256
   `00315f1e2aa67e05f586fa232d797501a8d9a9c6887541d9dc3b2ca49d68ee1e`.
   All three records are under `scale-retention-20261202/`. This check used
   the historical source overlay; at that point the current writer still
   required its own source-continuity receipt for a resumed producer.

   A compact-storage measurement used the previously verified high-k native
   refinement at k=0.407142857. Its three grids contain 59,822, 148,707 and
   237,451 nodes. The original archive is 11,141,695,405 bytes; its actual
   source arrays, grids and 3,507-state name inventory compressed to
   4,670,993 bytes in the compact format. Each selected array was checked
   against its recorded digest and read back through the compact reader.
   Feature anchors were omitted in this size probe. It does not preserve or
   independently verify the full native states and is not acceptance.
   The full archive is `shared-native-products/` plus manifest
   `e486f0c6ca753f5ed165ca35981c1bbd8ecb32d96d268c04897789bb2b7c8a4d.json`
   (SHA-256
   `949288da622a5a418f916a21dfc7ee35dbfa7e39c0c7a44449dd71adf6c53219`).
   Its prior full readback is recorded by `shared-retry29-verification.json`
   under `scale-retention-20261202/` (SHA-256
   `53b3a69b224b0a566cacc4fcfae000d803c4e70742be2611ff1b595a56796268`).

   The intermediate-to-base source comparison peaks at 1.0329965%, above
   the unchanged 1% evolution tolerance. On its 18,533 source nodes and
   midpoints, 45 samples exceed 1%, localized near eta=229.85--232.37 Mpc.
   Nevertheless, the present global promotion doubles the requested evolution
   control, tightens phase and feature criteria across the whole interval and
   produces a 474,066-node next grid. Investigate independently evolved local
   refinement and earlier error propagation before adopting a replacement;
   localization alone does not establish a correct or sufficient method.
   Source changes in this session also require a reviewed continuity proof
   before any older source-pinned checkpoint can be reused.

   For an oversized singleton without durable retention or callbacks, the
   completed native mapping now passes directly to the owned sink after stage
   diagnostics. Its file survives until the final sink view is released.
   Other allocations retain their existing copy and cleanup behavior. Real
   small-hierarchy tests check bit-identical states and sources, independent
   cache snapshots, callbacks, interruption and file lifetime. A separate
   122,880,000-byte synthetic-row measurement observed a 122,896,384-byte
   resident increase for the previous copy and no measured increase during
   transfer; both resulting rows had identical SHA-256 hashes. This is one
   bounded memory measurement, not a full-scale solver or disk benchmark.
   The large native mapping and request-local spill can still coexist.

   A separate bounded local-refinement experiment independently evolved a
   simplified scalar hierarchy at k=0.001 with 47 coarse, 79 locally refined
   and 143 globally refined nodes. The local interval was chosen around the
   observed worst coarse source discrepancy and added 32 nodes. Relative to
   the global trajectory, the source discrepancy fell from 104.71% to 5.36%,
   while the state discrepancy remained about 63.90%. The global trajectory
   is not certified converged, and this deliberately coarse test is not the
   high-k WCDM case. It shows that this simple local strategy cannot be
   accepted without independent state checks. A fresh process read all three
   actual trajectories and reproduced the comparisons; the binary occupies
   226,900 bytes. Its result record is
   `local-refinement/20261203T041629187902Z/result.json` (SHA-256
   `7cf0e21b91ccac7e7c17cda74190dec067da7c5a6eca1b41021e4250fadbfcc0`).
   This diagnostic uses an experimental grid hook and is not acceptance.

   A request-local spill can now share bytes across two keys for the same
   complete native mapping after validating its archive and every typed array
   in bounded tiles. Each key keeps its own link and independently validates
   the archive on read. Changed data, damaged files and unsupported links
   retain fresh-spill or invalidation behavior. In one synthetic 3,507-state,
   4,000-node test, two separately written archives used 226,247,572 logical
   bytes, while linked archives used 113,123,786. All 3,508 arrays read back
   exactly. The second operations took 0.2862 and 0.2995 seconds respectively;
   these are bounded measurements, not full-scale solver performance.

   A further simplified scalar experiment at k=0.001 independently evolved
   finer histories and compared every state and source using physical feature
   anchors. The 512-to-1,024 control comparison passed 1%, but 1,024-to-2,048
   subsequently failed it, so a single passing pair was insufficient. The
   16,384-to-32,768 and 32,768-to-65,536 comparisons both passed the 1%
   history criterion. Relative to the 65,551-node last trajectory, an
   independently evolved locally refined trajectory used 23,760 nodes and
   had 0.0495% state and 0.0563% source differences. The local interval and
   its extra nodes were selected using that costly reference, so this is not
   a measured production speedup or a general refinement algorithm. The
   source discrepancy was nonmonotone; no full-window spectrum, high-k WCDM
   result or scientific acceptance follows from this component experiment.
   A fresh process verified the actual arrays and recomputed all comparisons.
   The records are `converged-refinement/20261203T043828656120Z/result.json`
   (SHA-256
   `cd8e93e0b447dba263658050e2951864e810fc2006c68c6876685bc9efd285f1`)
   and `converged-refinement/20261203T044031601775Z/result.json` (SHA-256
   `66720ab0380b65cf9ad3e0bf64b507b348e9a8c234e38891fb194c42d1e665b3`).
   Their source identity predates the final tiled spill-comparison change;
   the records do not authorize reuse or certify the current source.

   A source-selected trial now derives its local interval from the preceding
   4,096- and 8,192-control trajectories alone, selecting samples above one
   quarter of the 1% source-history tolerance and padding each selected span
   by its measured width. On the simplified scalar case, independent local
   trajectories used 8,832, 10,082 and 12,581 nodes. The last two pairs met
   the unchanged 1% state and source checks, and the final trial differed
   from the independent 65,551-node reference by 0.0495% in states and
   0.1185% in sources. This is a component experiment, not a production
   convergence certificate. A wrong-window control exposed a false positive:
   its two adjacent refinements showed zero source difference while the final
   trajectory still differed from the reference by 1.431%. Therefore even two
   local checks cannot alone replace independent global error verification.
   Both records were reloaded and recomputed in a separate process:
   `local-rule/20261203T045423914464Z/result.json` (SHA-256
   `69633a3690b476aacd1303c14137c2f0f368420ff05f31d7509188b1b6c0be73`)
   and `local-rule/20261203T045901389458Z/result.json` (SHA-256
   `eff072ccfe9e616bb954f18f716f735ca76155cf42a0b4ffa6ade0a241f7d167`).

   A historical high-k WCDM profile checked all 3,507 state histories from
   the 59,822- and 148,707-node trajectories at their combined nodes and
   midpoints. A source-only interval of eta=177.89--285.03 Mpc omitted
   21,429 samples where at least one state exceeded 1%; `theta_gamma92`
   differed by 3.625% at eta=477.79 Mpc. Including all state samples above 1%
   produced a padded interval through eta=1,101.75 Mpc and a proposed
   163,849-node grid, compared with 148,707 before local bisection. The
   padded intervals and 0.25% source selector are experimental. A separate
   process reread and verified every selected historical array and reproduced
   the profile; physical feature anchors were not added to these sample grids.
   The record `local-rule/20261203T045829050942Z/result.json` has SHA-256
   `e59d875fe54176db4a150b07ae069c0c9f6d19cbb5e014157b686d0a56f5c795`.
   This is a historical comparison across two trajectories, not an evolution
   on the proposed grid or authorization to reuse old source-pinned work.

   A new bounded state-aware experiment independently evolved the simplified
   scalar case at k=0.001 using 1,024 and 2,048 controls. The 1% state
   selector found 2,211 over-threshold samples outside the source-selected
   windows. With one observed-span padding, the union covered the full time
   domain: successive independently evolved candidates used 4,125 and 8,249
   nodes, so this rule provided no local-grid saving in that case. Against
   the independent 65,551-node trajectory, the second candidate differed
   by 0.2466% in states and 1.4298% in sources; the source check failed its
   unchanged 1% threshold. The 32,783- to 65,551-node comparison differed by
   0.0502% in states and 0.2858% in sources. This reference comparison is not
   a proof of exact convergence or of the observable-level error budget.

   A deliberately misplaced-window pair agreed to below 0.00003% in both
   local checks while differing from the finer trajectory by 1.4429% in
   states and 7.7706% in sources. Thus neither a state-aware window nor
   adjacent local agreement establishes global convergence. The experiment
   used 30 states, the existing physical anchors, and no WCDM full-window
   spectrum. A separate process verified the actual arrays and all 16
   comparisons before the failed candidate's 24,580,191 bytes of numerical
   payload were pruned. The compact reports and producer remain, but those
   arrays are no longer available for replay. The result is
   `state-aware-refinement/20261203T064437002100Z/result.json` (SHA-256
   `7bdf26305c0a3dd4738afc3e95bf55792983f4227ca15084482d61192f41ebc1`);
   its readback report is `verification.json` in the same directory (SHA-256
   `f631b75ab810ee240c04841a225c8dd69576ec506adf3b9ff0f3af4e52dd2352`).
   This is a failed component candidate, not scientific acceptance.

   A separate current-source component experiment tested a global check on
   the simplified 30-state scalar case at k=0.001. After independently
   evolving local and deliberately misplaced-window trajectories, it evolved
   global controls with 16,399 and 32,783 nodes and a 65,551-node reference.
   The misplaced local pair falsely passed the unchanged 1% state and source
   checks. Both global controls rejected it on source differences of 1.1324%
   and 1.1486%; its source difference from the finer reference was 1.4311%.
   Both global controls accepted the selected local candidate, whose source
   difference from the finer reference was 0.1185%. Its state difference from
   that reference was 0.0494%. The successive global controls also passed
   the unchanged component comparisons, but those passes do not prove exact
   convergence or an observable-level error bound.

   The two global evolutions took 9.864 and 19.695 seconds respectively;
   all three local evolutions took 19.860 seconds together. The measured
   global checks therefore added 29.560 seconds of evolution on this case.
   All 20 state/source comparisons, selected grids and the negative control
   were reread and recomputed in a separate process. The ten retained
   trajectories and reports occupy 35,816,219 bytes. The result is
   `global-refinement-check/20261203T071140988936Z/result.json` (SHA-256
   `78e7b05e6ecb454a2d47d89800809e99da07d217bea6a308c8e1c4242a1f3523`);
   its `verification.json` has SHA-256
   `b8131a895bc49c7d57941cf06132f48a7c684c5fb2cbf1927316c9e94cbfb6c7`.
   This is one bounded component result, not a practical full-window cost,
   a general convergence guarantee, or scientific acceptance.

   A historical high-k WCDM check then compared all 3,507 states and eight
   sources across the retained 59,822-, 148,707- and 237,451-node trajectories.
   Reconstructed physical anchors used the same frozen inputs and an exact
   matching source grid; the relevant background and anchor owners were
   unchanged. The producer's overall source identity differs from the current
   checkout, so this is historical analysis, not permission to reuse work.

   The coarse-to-intermediate comparison failed the unchanged 1% criterion:
   198 states exceeded it, with a worst state difference of 3.6254%, and the
   worst source difference was 4.0253%. Intermediate-to-base state histories
   passed at 0.9326%, but the temperature Doppler source failed at 1.0330%
   near eta=231.04 Mpc. Thus the retained finer pair still requires further
   resolution; no independent local WCDM candidate was evolved in this check.
   All compared arrays and the archive digest were checked; 34 state
   comparisons were spot-checked against the production checker, and a
   separate process
   recomputed both complete pairs and the physical anchors.

   Comparing the existing arrays took 86.168 seconds, including reads and
   production-checker spot checks. Anchor preparation took 64.844 seconds and
   the full archive digest took 5.907 seconds. These are readback costs, not
   the cost of evolving new trajectories. In the earlier instrumented run, the
   148,706-interval high-k group reached interval 141,176 at 684.0 seconds of
   group elapsed time; that elapsed time is not an isolated cold benchmark.
   The result and verification reports use 1,707,431 bytes and add no new
   large history archives. The result is
   `wcdm-global-check/20261203T081910378832Z/result.json` (SHA-256
   `054827b40c4eca441e9534075ae8936a60575e48d31a69d45199a7c7d7d575ed`);
   its `verification.json` has SHA-256
   `0ac7afd23b7ce288148532d3eeaf063eed0802f35eddcbb6946f7d053b4c979e`.
   Neither this historical comparison nor its readback establishes scientific
   acceptance or current-source continuity.

   A focused readback traced that Doppler discrepancy to the baryon velocity
   histories at the same source-grid node. In the retained Newtonian-gauge
   declaration, the generated Doppler source is visibility times `theta_b`
   divided by k. At eta=231.0436 Mpc, the intermediate and base velocities
   are -0.0266593 and -0.0269376, a 1.0330% local difference. Their source
   values differ by the same 1.0330% of the source's full-history scale.
   The full-history `theta_b` comparison instead reports 0.0834%, because
   its largest velocity amplitude is 5.4216 at a different epoch. Passing
   that state-normalized check therefore does not imply the visibility-weighted
   source has passed its own unchanged tolerance.

   The base native velocity resampled to the source grid matches the retained
   base source history bit for bit. A common factor inferred from that base
   reproduces all three retained Doppler sources to within 1.85e-16 of the
   source scale at all 9,267 source nodes. This tests consistency across the
   histories; it is not an independent visibility reconstruction. Replacing
   the cubic interpolant with a linear diagnostic at the worst node gives a
   1.0346% source-scaled gap, versus 1.0330% with cubic interpolation. In a
   local decimation check, interpolation errors at eight intermediate and
   thirteen base held-out native nodes were at most 0.0893% and 0.0361% of
   the velocity gap at the source maximum. These checks do not bound the
   interpolation error or establish the exact velocity. A separate process
   reread and verified the selected retained arrays and recomputed the trace.
   The report is `wcdm-doppler-trace/20261203T084242569318Z/result.json`
   (SHA-256
   `0f8aada8a93be5a5ebb5f4a419ebad233b3b6c1175df2115dd38a271e353d908`);
   its `verification.json` has SHA-256
   `fe640d57256b99d12016b591a78579f3097e3b2d853fdab7570b6198253f5da1`.
   This historical trace does not establish scientific acceptance or permit
   checkpoint reuse under changed source identity.

   A further historical readback compared the intermediate and base baryon
   velocity and photon dipole before the Doppler maximum. Their first 480
   native grid nodes, through eta=4.14235 Mpc, and both velocities on that
   prefix are bitwise identical. The grids then diverge. At their first later
   common native node, eta=4.21458 Mpc, the base-minus-intermediate baryon
   difference is 1.7440596e-6 and the corresponding photon velocity
   difference is 1.7440604e-6. Their slip difference is -8.25e-13. On the
   base grid, with the intermediate history interpolated, the baryon gap
   first reaches the absolute magnitude of the later Doppler-peak gap at
   eta=12.2655 Mpc; the signed gap subsequently oscillates. This locates an
   earlier discrepancy without establishing which numerical term caused it.

   The frozen background product was independently read from its original
   producer, whose physical inputs match the native histories. It reproduces
   all three retained Doppler sources within 1.31e-12 of the source scale.
   At eta=45.5189 Mpc the baryon and photon velocity differences are about
   -0.0044999 and -0.0045000, while their slip difference is 1.79e-7; the
   collision-rate-to-k ratio is 103.86. At the Doppler maximum, eta=231.0436
   Mpc, the slip difference is 33.72% of the baryon difference and that rate
   ratio is 0.3682. These samples show earlier common-mode differences and a
   later slip difference; they do not prove that collision splitting, another
   integration term, or the choice of grid caused the discrepancy.

   A separate process reread the selected native arrays, background product
   and producer bindings and recomputed the trace. The result and verification
   reports and producer script occupy 24,702 bytes. The result is
   `wcdm-coupling-trace/20261203T090506905260Z/result.json` (SHA-256
   `b0f6f9be51af77b0a1afee8cd04e247139fe0f0689df49eea6b5cfa199d7c92e`);
   its `verification.json` has SHA-256
   `46c89c43f0dc96fee535c8c60a15b1162b475bff693183ec7e6a8b9cb1b2bcfd`.
   The readback is historical and does not establish scientific acceptance or
   permit reuse under the current source identity.

   A fresh historical-identity readback also restored the preserved WCDM
   prefix through interval 2,307 with 124,515 completed work units. Its
   numerical identity still matches the frozen request, but its physical
   source identity differs from the current source. Five source files changed,
   including checkpoint ownership, history storage, execution and evolution
   paths; the checkpoint-only mode explicitly rejects this migrated scope.
   A reviewed transition with appropriate equivalence checks is still required
   before reusing that prefix. No cross-source reuse is authorized by the
   historical readback or by the component experiment.

   A bounded replay then used an isolated copy matching all 124 files in the
   historical source identity. The frozen physical inputs and source grid also
   matched. At eta=4.14235 Mpc, all 3,507 starting states from the retained
   intermediate and base histories matched bit for bit. Using that shared
   state, the original two-interval grids reproduced all 3,507 retained states
   bit for bit at their first later common node, eta=4.21458 Mpc.

   A six-interval control combined both original grids and bisected their
   resulting intervals. Tight coupling was active throughout, with one RK
   substep per interval. At the final node, base minus intermediate was
   1.74406e-6 for baryon velocity, whereas control minus base was 1.44290e-5,
   about 8.27 times larger. The corresponding photon velocity differences were
   1.74406e-6 and 1.44290e-5. This short control moves farther than the older
   pair differs; it does not establish convergence or identify the responsible
   numerical term. Its background was sampled on its own finer grid, so grid
   effects in the sampled inputs also remain to be examined.

   A separate process checked the archive and all retained starting and final
   state arrays, and recomputed the reported differences from saved replay
   vectors. It did not independently rerun the evolution. The result, vector,
   verification and scripts occupy 211,275 bytes. The result is
   `wcdm-early-replay/20261203-run3/result.json` (SHA-256
   `1527ce77f89e585efe00f0a8a118d786386173aa340975539bc4f79de8de2b14`);
   `verification.json` has SHA-256
   `7893d7f2742fae6072c79ff574426cdc94e589a1b44b6d28adf2dd5162d4a635`.
   This historical component replay does not establish scientific acceptance
   or authorize reuse of its states under the current source identity.

   A follow-up historical replay isolated two possible contributors to that
   short-interval shift. On the six-interval grid, replacing the sampled
   background and coordinate-rate arrays with the base-grid interpolant
   reproduced the ordinary fine-grid output bit for bit for all 3,507 states.
   The interpolants agreed at the tested RK stage coordinates to within
   1.92e-14 of each field's scale. The baryon velocity gap from the base
   remained 1.44290e-5. Direct physical background sampling at stage times
   remained enabled, so this tests the sampled-grid arrays, not every possible
   background effect.

   As a diagnostic negative control, omitting only the additional projection
   at recorded interval boundaries changed that baryon gap to 1.442997e-5,
   about 0.0066% relative to the original gap. The post-step collision and
   projection still ran; the negative control is not a proposed solver mode.
   Thus neither the tested sampled-grid arrays nor that extra boundary
   projection explains the observed shift. The RK stages and post-step path
   remain to be isolated, and convergence is still unproven.

   A separate process independently repeated all six solver replays, matching
   their full state vectors bit for bit. The result, vectors, verification and
   scripts occupy 250,642 bytes. The result is
   `wcdm-early-attribution/20261203-run/result.json` (SHA-256
   `7863364e6ff62b30989f4d7e84a9efe1eef969e609e5d214362ccee731ed0706`);
   `verification.json` has SHA-256
   `5d1a3a21a3e0850efce7c7163e55473eb813e29a219df33fb832f0be8fa74540`.
   This historical component experiment is not scientific acceptance and does
   not authorize reuse of states under the current source identity.

   A further historical replay separated the observed updates along those two
   trajectories. For the baryon velocity, the fine-minus-base RK update was
   1.94692e-5, the post-step projection difference was -5.04017e-6, and the
   recorded-boundary projection difference was -7.86e-12. The split collision
   half-steps made no direct change to this velocity on the tested interval.
   These terms sum to the 1.44290e-5 final gap. They are pathwise accounting
   along different trajectories, not independent causal effects.

   Suppressing the post-step projection while retaining the boundary
   projection left a 1.44300e-5 gap. Suppressing both projections reduced
   the gap to 5.76e-12, but changed the base baryon velocity by about 0.0034
   and removed the fast-manifold enforcement. This is a diagnostic negative
   control, not a valid solver mode or evidence of accuracy. The result
   identifies an interaction with projection, but does not yet establish which
   part of the constrained evolution causes the grid dependence.

   A separate process independently repeated all six solver replays and their
   stage accounting, matching every final state bit for bit. The result,
   vectors, verification and scripts occupy 247,340 bytes. The result is
   `wcdm-early-step-attribution/20261203-run/result.json` (SHA-256
   `d08fdb96346321eb1730863fca8ec8524e08a456b819d50387b9ef8c658dfd45`);
   `verification.json` has SHA-256
   `cb90a5586e6eeea7c916e0bc2364e701b5577d58a795a273d2684ef56bd08522`.
   This historical component experiment is not scientific acceptance and does
   not authorize reuse of states under the current source identity.

   An independent frozen-coefficient photon--baryon reference then checked
   16 actual projections from those historical base and fine paths. For
   `S = 3*k*theta_gamma1 - theta_b` and photon-to-baryon momentum ratio `R`,
   the declared collision equations give
   `S' = 3*k*f_gamma1 - f_b - Gamma*(1+R)*S`. Their collision invariant is
   `M = 3*k*R*theta_gamma1 + theta_b`. The reference holds the forcing,
   collision rate and background fixed; it is not a full-background solution.
   The same slip structure follows from the tight-coupling equations in
   https://arxiv.org/abs/1802.06788, without its additional dark-matter drag.

   All 16 production projections preserved the instantaneous momentum to
   within 7.11e-15 absolute, but their frozen-equilibrium slip differed from
   the reference by up to 1.06e-8 absolute, or 18.34% of that reference slip.
   Their largest frozen slip-derivative residual was 15.60% of the largest
   force term or force difference. Re-evaluating the forcing at the projected
   state did not remove the residual. An independent matrix exponential
   reproduced the reference slip within 3.97e-17 absolute; symmetric and
   asymmetric synthetic controls also distinguished the tested cases.

   An independent linear-algebra readback matched the production targets to
   5.56e-17 using a source projected orthogonally to the collision left null.
   Projecting the source along the collision right null instead matched the
   frozen reduced-dynamics reference to 5.56e-17. This isolates a mismatch
   in the rank-deficient source projection, while leaving its effect on full
   variable-background trajectories and scientific acceptance to be tested.
   The collision solver file and the fast-projection body still match the
   historical producer; this does not authorize cross-source checkpoint reuse.

   An independent process repeated both 3,507-state solver replays bit for bit,
   and a second process recomputed the projection algebra. Their result,
   vectors, verification, algebra reports and scripts occupy 126,548 bytes.
   The result is `wcdm-projection-reference/20261203-run/result.json` (SHA-256
   `85d883022a7cff80163e49b1e0aaaa294b86db7c4e36f65de8a21ec6331239ff`);
   `verification.json` has SHA-256
   `d4d5ed0a050dcfac05c2ba0a210af5f0f6a3efaf99dee8fdfaef1afb1839420e`.
   `algebra.json` has SHA-256
   `1fc3162f9abccfa89353de8c06910e13fae176bdf3ed393998a98fdfcfd28d27`;
   `algebra-verification.json` has SHA-256
   `393770c11e2da820b0a44a0ea6c1bfe876e386cd28d8b76018c68d05d569a5ae`.

   The rank-deficient fast collision solver now removes slow forcing along the
   right null space while preserving left-null invariants, including the
   general, small-block and batched paths. The general solve retains every
   singular value accepted by its rank test; defective zero modes are rejected.
   Regression tests cover asymmetric forcing, state scaling, multiple
   conserved modes, independent full-rank blocks and a defective zero mode.

   A fresh current-source WCDM check evolved the full shared prefix from new
   initial data and compared the base, six-interval and twelve-interval grids
   over eta=4.14235--4.21458 Mpc. All 3,507 prefix states matched bit for bit.
   Across 43 projections, the maximum frozen-force slip error was 4.17e-17,
   the largest residual was 6.09e-10 of the force scale, and momentum changed
   by at most 7.11e-15. These measurements verify the corrected projection
   locally; they do not prove full-trajectory accuracy.

   The common-mode grid discrepancy remains: fine minus base baryon velocity
   was 1.44290e-5, essentially unchanged from the historical comparison, and
   finer minus fine was 3.17913e-6. Photon velocity changed by nearly the
   same amounts. The finer difference was 4.54 times smaller on this short
   interval, but neither result establishes full-window convergence or
   scientific acceptance. A separate process independently repeated all three
   current-source evolutions, matching all saved states bit for bit.

   The result, vectors, verification and scripts occupy 220,900 bytes. The
   result is `wcdm-current-projection/20261203-run/result.json` (SHA-256
   `40f76355815bbbfb3d132071236e3e16a9a5d61568f0009cdecbf834b2a24227`);
   `verification.json` has SHA-256
   `a07be6f914c37010bd9d1fc350ae828c355d4a3c29df62be289f0684d9b65ed9`.
   Source identity was
   `f3a105a3cc88e848d31778472bc4aab630a69c15a7c3b62b25193d2e95b53728`.
   Two unrelated singleton-RHS tests also failed with the same errors when
   the pre-fix collision solver was restored for comparison; they remain
   unresolved rather than being counted as passing validation.

   A current-source momentum trace then compared the same three fresh WCDM
   paths over that early interval. At RK stages the base path departed from
   its projected photon--baryon slip by up to 0.002352. Projecting a stage
   state changed the instantaneous shared velocity by at most 8.33e-17, but
   changed its evaluated derivative by up to 6.94e-4. The boundary
   projections also preserved that velocity to roundoff on this interval.

   A diagnostic control evaluated the declared RHS on a projected state at
   each RK stage within the interval, without changing production code. The
   base-to-fine baryon gap fell from 1.44290e-5 to -8.85082e-8, and the
   fine-to-finer gap fell from 3.17913e-6 to -1.94858e-8: about 163 times
   smaller in each comparison. All control trajectories started from freshly
   evolved, bitwise-matching current-source prefix states. This isolates an
   interaction between off-manifold RK stages and the shared momentum rate;
   the control is not yet a validated general solver or an accuracy bound.

   A separate process independently repeated all six 3,507-state evolutions,
   reproducing their saved states bit for bit. The result, vectors,
   verification and scripts occupy 517,942 bytes. The result is
   `wcdm-momentum-stage/20261203-run/result.json` (SHA-256
   `5aafd8578c1699459e8ad33f84ef9ab034e1aa6b88f657070fdf29fbbb27b922`);
   `verification.json` has SHA-256
   `1c0fd103aa7e60e702ff08283d07e0174bb1a4648a8df83106461d4db3d18196`.
   Full-window convergence and scientific acceptance remain open.

   The diagnostic stage projection was then tested on five independent
   synthetic stiff systems, at three collision rates and four grid spacings:
   60 comparisons in total. They included asymmetric two-state collisions,
   a varying three-state null space, two conserved modes, a mixed four-state
   block, and a moving two-state manifold. Each batch also included an
   inactive independent mode. The experiment used the production RK driver
   and collision projection with synthetic equations; it did not alter the
   production solver or establish behavior for every declaration.

   Radau and BDF reference trajectories agreed to within 9.46e-12 absolute;
   constant systems also agreed with a matrix exponential within 6.17e-13.
   For the fixed asymmetric two-state case at collision rate 400, the
   64-interval final-state error fell from 3.02e-5 to 1.22e-10 with the
   diagnostic stage projection. Inactive trajectories remained bitwise
   identical between the two methods.

   The moving-manifold negative control exposed a limitation. At rate 400,
   both methods retained a 1.91e-5 final-state error across all four grids.
   Independently differentiating its changing equilibrium gives a first-order
   lag of 1.906e-5, close to the Radau/BDF result of 1.910e-5. Increasing
   the rate by ten reduced the error by about ten, while refining the grid
   did not. Thus projecting only the instantaneous forcing omits a response
   to the moving collision null space; the diagnostic stage change alone is
   not established as a general first-order fast-manifold treatment. On the
   eight-interval active example, the number of projection calls rose from
   17 to 49; these counts do not measure full-solver runtime.

   A separate process repeated the 60 comparisons with a maximum numerical
   difference of 5.56e-17, and another process recomputed the moving-manifold
   asymptotic check. The reports and scripts occupy 94,400 bytes. The result
   is `stage-stiff-reference/20261203-run2/result.json` (SHA-256
   `90c3114b77de2ddbf8d57c576a42bb903ae1b8262fea7227844916cf5eb2ea03`);
   `verification.json` has SHA-256
   `f6875f5b6143f866974db5f236a6fa3b77754d5b4dee0008f8f7153c02764350`.
   `asymptotic.json` has SHA-256
   `b9a225276e1144f9d6eebb58a17a309cbf45a7e3e1aec2e36e38cec71519826e`;
   `asymptotic-verification.json` has SHA-256
   `5b2154701f892c5582aada90d41920244379137bd6f27aa0d65908d7efb94ef3`.
   These component results do not establish full-window scientific acceptance.

   A separate diagnostic derived a first-order correction for a smooth,
   semisimple moving collision operator `A`. With left and right null bases
   `L` and `Z`, it uses `P = Z*(L^T*Z)^-1*L^T`, `D = (A+P)^-1-P`, and
   `u = P*y`. The fast correction is
   `D*(-(I-P)*f - D*A_dot*u)/Gamma`. Here `A_dot` is the derivative along
   the leading slow trajectory. The synthetic fixtures have explicit time
   dependence, so their analytic matrix derivatives were supplied directly;
   state-dependent declarations and changing rank were not tested.

   The diagnostic repeated the same five stiff systems, three rates and four
   grids from the same corrected initial state for both compared methods.
   At rate 400 on the moving two-state manifold, its final error fell from
   1.910e-5 to 3.743e-8. At rate 4000, the corresponding errors were
   1.906e-6 and 3.741e-10. The varying three-state case improved on the
   64-interval grid, but the correction did not improve every grid point or
   remove the separate finite-rate error in the mixed four-state example.
   Fixed-manifold projection checks agreed within 1.67e-16; the inactive mode
   remained bitwise identical. The reference methods agreed within 9.47e-12.

   For one active and one inactive tiny synthetic block, three 400-call
   timing samples measured median diagnostic projections of roughly 35--66
   microseconds, versus 79--120 microseconds for the instantaneous path.
   This microbenchmark excludes a general declaration's derivative acquisition
   and does not predict full-solver runtime. The dense correction remains a
   prototype, not a production change or a general error bound.

   A separate process repeated all 60 comparisons; its largest numerical
   difference was 4.45e-16. The reports and scripts occupy 111,155 bytes.
   The result is `moving-correction/20261203-run/result.json` (SHA-256
   `96e94e02b02c0215f4a61cc3214b124dfdb94bef9afe41dc3e955637d3dd3001`);
   `verification.json` has SHA-256
   `bedad4ea3b05c0237ab75297656fb539673e1ea0bd4e586b66f6a14870b6f49d`.
   `benchmark.json` has SHA-256
   `6ce3c2dce54fd956a52317e1feeb1d43265b632faaa0d275c6ef72f4c5a1ad58`;
   `benchmark-verification.json` has SHA-256
   `996681aff2e3a8bf7daae85f86e29f29f88ba9f6d486d44d3f2f2767aa2619d2`.
   Full-window convergence and scientific acceptance remain open.

   The current WCDM collision declaration was then checked at six background
   times and three wave numbers. Its matrix uses the declared momentum ratio
   `(4*Omega_gamma0)/(3*Omega_b0*a)` and `acoustic_k = k`; its rate is the
   declared collision rate. Analytic time derivatives using the background
   interpolant derivatives agreed with centered differences of the compiled
   expressions within 1.29e-10 relative for the matrix and 1.04e-6 for the
   full rate-scaled operator. The corresponding null-space motion agreed
   after rate scaling within 3.27e-16 absolute at these samples.

   The examined compiled metadata retains expressions and dependencies, but
   exposes no dedicated automatic collision-matrix time derivative. Three
   consistent synthetic variants introduced state dependence directly in the
   rate, indirectly through a derived rate, or indirectly through the matrix.
   Each was observed dispatching to the nonlinear BDF route with a finite
   initial RHS; the probe stopped before integration. On a synthetic changing
   state path, freezing that state omitted about 28.7% of the total rate
   derivative in the first two variants and 80.3% of the total matrix
   derivative in the third. These are examples, not general error bounds.

   An independent process repeated the derivative checks with no numerical
   difference. The reports and scripts occupy 41,148 bytes. The result is
   `collision-derivative/20261203-run/result.json` (SHA-256
   `953fc401dee3c70d9864204266c00f26c5ac5662b936ef8a75366074b336f657`);
   `verification.json` has SHA-256
   `9309003d1c639746f3259b6af978f64706dd6ac5ad978313a5e8f360ccf0326a`.
   These sampled and synthetic checks do not establish production solver
   correctness, full-window convergence or scientific acceptance.

   A bounded WCDM comparison then integrated all 3,507 declared states over
   `eta = 4.1423521038` to `4.2145818974`, starting from the previously
   verified current-source production prefix. BDF and Radau used the same
   full scalar declared RHS and physical background; their final states agreed
   within 2.09e-12 absolute. A separately built sparse affine Jacobian passed
   a combination check within 1.77e-16 relative. These references share the
   declared equations and do not independently establish their physics.

   The diagnostic RK driver evaluated the scalar slow RHS on projected
   stages, with and without the first-order moving-manifold correction. The
   two final states were bitwise identical on each 2-, 6- and 12-interval
   grid. Their maximum final-state errors against Radau were respectively
   1.275e-7, 4.256e-8 and 2.127e-8. For this Thomson block the right null
   vector `(1, 3*k, 0, 0)` is independent of the momentum ratio, so the
   collision-matrix derivative annihilates that vector. This explains why
   the added moving-null-space term cannot address the observed error here.
   The comparison does not certify the prefix, batched production execution,
   other collision declarations, or full-window convergence.

   An independent process repeated both stiff integrations and all six
   diagnostic trajectories with no numerical difference. The reports, vectors
   and scripts occupy 284,740 bytes. The result is
   `wcdm-moving-reference/20261203-run/result.json` (SHA-256
   `b3a94736b1f86ea1289610dacd51625ece7e227de4949d8df6ac71f4250de095`);
   `verification.json` has SHA-256
   `aed2d96ff79983bd00a0107d93b78caa4a37e29d973bbc5b4e0c84490b47be62`.
   Scientific acceptance remains open.

   A follow-up used the same physical interval, prefix and full-state stiff
   references to test projected RK derivatives. At each diagnostic stage it
   first projected the state, then used `P*f - D*A_dot*P*y` for the collision
   target derivatives and zero for separately damped derivatives. This is a
   scalar diagnostic, not a production solver change. The previously recorded
   stage-only results were reproduced bitwise on the 2-, 6- and 12-interval
   grids. BDF and Radau agreed within 2.09e-12 absolute across final states.

   On the 2-interval grid, the maximum final-state error against Radau fell
   from 1.275e-7 for stage-only projection to 7.603e-10 with projected
   derivatives. On 6, 12, 24 and 48 intervals the latter errors stayed near
   7.153e-10, so this check also exposed a residual error floor. A control
   that projected derivatives without first projecting the stage state had
   errors from 4.585e-8 down to 1.256e-9 over the same grids. Maximum
   measured tangent-constraint residual was 2.23e-15. These observations
   concern this interval and do not establish accuracy for other collision
   blocks, the production batched path or the complete WCDM window.

   An independent process repeated both stiff references and all 15
   trajectories without numerical difference. The reports, vectors and
   scripts occupy 542,644 bytes. The result is
   `wcdm-projected-derivative/20261203-run/result.json` (SHA-256
   `4e2dfae16b6ff01aa8bef5d0cd78ee8c10ea9336cb84b2b63c7f914f9fb32f62`);
   `verification.json` has SHA-256
   `f39b3ddee0a5d9a0ee73edf4ac1755a4ea441704a7f20d1020532f360537bbbd`.
   Scientific acceptance remains open.

   The projected derivative was then compared on the five earlier synthetic
   collision systems, at three rates and four grids: 60 combinations. The
   comparison included instantaneous and moving state projections, the moving
   correction with a projected derivative, and a control omitting the normal
   motion term. All methods shared their initial states, and inactive mode
   trajectories remained bitwise identical. BDF and Radau agreed within
   9.47e-12 absolute; constant systems also agreed with a matrix exponential
   within 6.17e-13. These are bounded synthetic checks, not scientific
   acceptance or tests of the production batched solver.

   For the varying three-state null space at rate 400 on 64 intervals, the
   final error fell from 1.065e-5 with the moving state projection alone to
   1.754e-7 when its derivative was projected. Omitting normal motion left
   a 7.419e-6 error. Improvement was not universal: for the fixed two-state
   case at rate 40 on eight intervals, the corresponding errors increased
   from 1.145e-8 to 1.670e-8; the two-invariant case at rate 400 on 16
   intervals increased from 1.718e-9 to 2.401e-9. At rate 400 and 64
   intervals the mixed four-state example retained an error near 5.55e-7.
   Maximum measured tangent residual with normal motion was 1.67e-16.
   These results support further testing but do not establish an error bound
   or a universally beneficial solver change.

   A separate process repeated all 60 comparisons with maximum numerical
   difference 4.28e-15; adaptive reference work counts varied in some runs.
   The reports and scripts occupy 192,925 bytes. The result is
   `synthetic-projected-derivative/20261203-run/result.json` (SHA-256
   `af95ba1333463f791746ba00881760300a5606f5766b9e16e1ce2075aa1692c6`);
   `verification.json` has SHA-256
   `377998d1e0bd83ba5a0d55f20aa681b4700aeea3fed2cc12b93015b5893cb741`.
   Scientific acceptance remains open.

   The prototype was next exercised through the actual singleton batched WCDM
   RHS, collision projection, boundary callbacks and PPF relaxation on the
   same short interval. Freshly evolved prefixes matched the verified
   reference bitwise for the 2-, 6- and 12-interval grids. On the 12-interval
   grid, the maximum final-state error against the full-state Radau reference
   was 6.553e-5 for production, 2.127e-8 with projected stages, and 7.153e-10
   with projected stages and derivatives. The latter differed from the prior
   scalar prototype by at most 8.89e-16 across the final state. This is a
   local diagnostic and does not establish accuracy for the full window or
   for other collision declarations.

   One warmup and five alternating-order timings measured median wall times
   of 0.142 seconds for production, 0.337 seconds for projected stages and
   0.342 seconds for projected stages and derivatives on the 12-interval
   singleton batch. The latter was about 2.41 times the production time;
   these short local timings do not predict full-solver runtime. The extra
   stage projection therefore needs cost investigation before any production
   change, alongside the synthetic accuracy limitations already recorded.

   An independent process reproduced all nine final trajectories and three
   fresh prefixes without numerical difference. The reports, vectors and
   scripts occupy 375,548 bytes. The result is
   `wcdm-batched-tangent/20261203-run/result.json` (SHA-256
   `452e67510c1a7ae6dbf1a21ed83a12f81c36f1897b0d428f31297ba844f7b4cf`);
   `verification.json` has SHA-256
   `fdc99b84498bfd6f04918d729883452aea9d1f1c3ce56e8a54d224483dc39c7f`.
   Scientific acceptance remains open.

   A diagnostic then replaced the full forcing evaluation inside each stage
   projection with the declared equations for collision targets and damped
   states, while retaining the same graph context and the full RHS after
   projection. On WCDM this selected 198 of 3,507 state equations and six
   of 20 equation groups. The selected forcing and projected states matched
   the full calculation exactly at all 80 stages of the 2-, 6- and
   12-interval checks. Final trajectories were bitwise identical to the
   full-forcing tangent prototype on all three grids.

   The bounded 12-interval singleton benchmark used one warmup and five
   alternating-order samples. Median wall time fell from 0.347 seconds with
   full forcing to 0.314 seconds with selected forcing, about 9.7%; ordinary
   production took 0.144 seconds. In one separately instrumented run, the
   48 forcing calls occupied 0.0389 seconds of 0.200 seconds spent in stage
   projection; selected forcing took 0.0051 seconds inside 0.166 seconds of
   projection. First compilation took 0.0187 seconds and was excluded from
   the medians. These short timings do not predict full-solver runtime.

   A two-row batched check covered nine combinations of stage position and
   active masks: selected forcing and projections matched exactly, and
   inactive rows remained bitwise unchanged. A grouped-equation control also
   matched selected nonlinear and promoted equations for one and three rows.
   These controls do not establish correctness for all declarations; no
   production shortcut has been added. An independent process reproduced
   the checked trajectories without numerical difference. The reports,
   vectors and scripts occupy 478,325 bytes. The result is
   `wcdm-selective-forcing/20261203-run/result.json` (SHA-256
   `3dd07b7bab6fa53994aa407e59142c71017475a525f749f62092fb39a18cc2ea`);
   `verification.json` has SHA-256
   `f520734c58f455caa4c0290376c27ed8b1f0f7fccd987b6353d3091fd698246a`.
   Scientific acceptance remains open.

   A separate five-sample component profile measured the 48 stage
   projections on the same 12-interval singleton WCDM case. With full
   forcing, median stage-projection time was 0.1985 seconds, including
   0.1497 seconds for conservation validation. Building its diagnostic
   context took 0.1395 seconds; evaluating the declared conservation rules
   took 0.0023 seconds. The collision target solve took 0.0056 seconds.
   Context and rule timings are nested within conservation validation.

   With selected forcing, median stage-projection time was 0.1662 seconds;
   conservation validation still took 0.1504 seconds, including 0.1401
   seconds to build its context. Each component was called 48 times, and the
   generic collision-solver fallback was not used. These instrumented,
   component-wise medians identify a local cost, not a full-solver runtime
   prediction. Conservation validation remained enabled and unchanged.
   Selected and full-forcing trajectories retained the same verified
   reference accuracy, and the fresh prefix matched bitwise.

   An independent process reproduced the trajectories without numerical
   difference. The reports, vectors and scripts occupy 168,238 bytes. The
   result is `wcdm-projection-cost/20261203-run/result.json` (SHA-256
   `f2399a713e9b1f4337c7fe9c06a6fed29b7bed7c18dff03e94a02c07c6e71244`);
   `verification.json` has SHA-256
   `dcc384b084b3dfb98ff1536b97b4b732365e43c30f3f5adbef1d162deb964e24`.
   Scientific acceptance remains open.

   A dependency-pruned conservation-context prototype was then tested on
   the same 12-interval WCDM batch. It retained every selected rule and its
   transitive dependencies, selecting two of 3,507 state bindings and two of
   3,574 state-dependent value steps for the Thomson balance rule. All 120
   checked validation calls, including repeated comparison calls, used
   identical rule inputs; the final trajectory matched the full-context
   prototype bitwise. Checks with one and two rows gave matching outcomes for
   additional rules, violations, non-finite residuals, unsupported rule kinds
   and missing rule symbols. This fixture had no derivative-symbol steps.

   One warmup and five alternating-order local samples measured median wall
   times of 0.312 seconds for selected forcing with the full conservation
   context, 0.0876 seconds with the pruned context, and 0.143 seconds for
   ordinary production. The pruned diagnostic also affected boundary
   validation; these timings do not predict full-solver runtime. Independent
   replay reproduced the trajectory without numerical difference. The reports,
   vectors and scripts occupy 177,709 bytes. The result is
   `wcdm-pruned-conservation/20261203-run/result.json` (SHA-256
   `e36568e4bd184b369de943e1b752e874ec430713b3468aee520b2b7e01beb53a`);
   `verification.json` has SHA-256
   `5e8808597300a932e7f132fba574141fd05be2be7b103ccfd23088ca7fe86a52`.

   A further synthetic graph control exposed a failure-behavior limitation:
   when an unrelated declared value had a division by zero or incompatible
   array shapes, the full context raised the corresponding error while the
   pruned context skipped that value and passed the selected rule. The
   expressions passed syntax validation, and the control used the production
   graph and rule evaluators. A separate process reproduced both outcomes.
   Its 8,045-byte report and script are under
   `wcdm-pruned-conservation/20261203-failure-control/`; `result.json` has
   SHA-256 `f6dba71691d75c33a3412e897c8ede9f9abe6a1b4301038ea6d75c9a3e869260`
   and `verification.json` has SHA-256
   `b878ff11a181bba3ce7bf99ed9f12edb9fba818809498e80fd1f7c6d69ec6695`.
   The prototype therefore does not preserve all existing graph failures and
   is not ready for production. Scientific acceptance remains open.

   A conservative diagnostic guard was tested before pruning conservation
   contexts. It permits only simple alias and numeric-literal value steps,
   checks derivative-slot resolution and state shape, and falls back to the
   full context for expressions or graph arrangements it cannot establish as
   safe. Ten synthetic controls included one- and two-row derivative-symbol
   rules, a violated rule, the earlier division and shape failures, unresolved
   derivatives, invalid state shape, duplicate outputs and missing aliases.
   Guarded and full validation produced the same outcomes in these controls.

   The actual WCDM graph contains nontrivial expressions, so this conservative
   guard used the full context on all 72 measured validation calls. Its final
   trajectory matched the full-context control bitwise. Five alternating-order
   12-interval samples measured a median of 0.313 seconds with the guard,
   0.313 seconds for the full-context control and 0.0870 seconds for unguarded
   pruning. The guard therefore recovered none of the observed WCDM saving;
   these local results do not establish full-solver runtime or general error
   parity. An independent process reproduced the trajectories and controls.

   The reports, vectors and scripts occupy 223,559 bytes. The result is
   `wcdm-conservation-guard/20261203-run/result.json` (SHA-256
   `a802fec844cf33672dfebf576b4f5c5a99ac9345376922554dbff99412f5b4c4`);
   `verification.json` has SHA-256
   `0da6cd2dfc5c50df140d543135d95c1e407f4e78afffd18cf82e4f966f798705`.
   No guarded shortcut has been added to the production solver, and
   scientific acceptance remains open.

   A full-context profile then measured all 72 conservation calls on the
   same 12-interval WCDM batch, including stage and boundary projections.
   Across five instrumented samples, median context construction took 0.2057
   seconds, including 0.1834 seconds in the complete 3,574-step value
   program. State binding and context overhead accounted for 0.0221 seconds;
   the base context took 0.000071 seconds. The program timing is nested in
   context construction, and component medians are measured independently.

   A diagnostic compiled all declared assignments without suppression checks
   when no outputs were suppressed and specialized the contiguous state
   bindings. Five alternating-order samples measured 0.3062 seconds for
   selected forcing with the original full context and 0.2979 seconds with
   both specializations; production took 0.1398 seconds. Compilation took
   0.419 seconds outside these medians. These local timings do not predict
   full-solver runtime, and the small improvement does not justify a production
   shortcut by itself.

   All 120 checked calls compared complete contexts, with 957,720 values and
   zero observed difference. The combined trajectory was bitwise identical
   to the full-context prototype. Two-row contexts, suppressed outputs and
   short state errors were checked; seven synthetic controls covered ordinary
   evaluation, suppression, division and shape failures, missing symbols,
   repeated outputs and overwriting. Independent replay reproduced the
   trajectories without numerical difference. These controls do not establish
   general error parity. The 251,159-byte reports, vectors and scripts are
   under `wcdm-full-context/20261204-run/`; `result.json` has SHA-256
   `37926fa715678ff4cc470a14b02a54ed23d5cfc40aba36f9a9554bdd60c473df`
   and `verification.json` has SHA-256
   `f6f91c597d0a225af5136013ed89315b28be53c627da05df9121a75ec45d393a`.
   No production shortcut has been added; scientific acceptance remains open.

   A guarded singleton-sum diagnostic retained every declared graph step
   and evaluated eligible left-associated sums using scalar arithmetic.
   At one WCDM stage, all 203 eligible sums used the guarded path. Across
   120 checked calls, all 957,720 complete-context values matched bitwise,
   and the local trajectory matched the original context. Sixteen synthetic
   controls included 256 randomized 16-term sums, signed zero, suppression,
   shape and missing-symbol failures, overflow and non-finite fallbacks.
   Two-row physical contexts and their short-state errors also matched.

   Five alternating-order local samples measured median times of 0.3075
   seconds with the original context and 0.3103 seconds with the specialized
   program; production took 0.1409 seconds. This guarded specialization did
   not improve the measured cost and has not been added to the solver. These
   checks do not establish general error parity or full-solver runtime.
   Independent replay reproduced the trajectory without numerical difference.
   The 257,229-byte reports, vectors and scripts are under
   `wcdm-singleton-sums/20261204-run/`; `result.json` has SHA-256
   `358e8d52b0cd49f3f92e07000d5ed9b29484a55d6a1abf4c97a1fdcfd58fa768`
   and `verification.json` has SHA-256
   `bf74be624086159ffed3c5ae68c2783ca1028c448b6644e0ef10c9f5fb28d356`.
   Scientific acceptance remains open.

   An alternative diagnostic projected the RK derivatives onto the moving
   collision tangent space without projecting each intermediate stage state.
   Production boundary projections, the declared RHS and PPF relaxation
   remained in place. On the same WCDM interval, its 12-step final-state
   maximum error against the saved full-state Radau reference was 7.085e-9,
   compared with 6.553e-5 for production and 7.153e-10 with state projection
   at every stage. The raw-stage result matched the earlier scalar prototype
   within 1.12e-16; fresh prefixes matched bitwise on all three grids.

   Five alternating-order samples on the 12-step grid measured 0.1460
   seconds for raw-stage derivatives, 0.1400 for production and 0.3385 for
   stage-projected derivatives. These measurements cover a short singleton
   batch, not a full solve. The diagnostic did not alter production code.

   The same alternative was checked on 60 previously referenced synthetic
   affine systems, rates and grids, using the existing verified BDF, Radau and
   matrix-exponential results. Inactive modes stayed bitwise identical to
   the projected-stage control. Results were mixed: on the fixed two-state
   system at rate 40 and eight steps, final error increased from 1.670e-8
   with stage projection to 1.986e-7 without it. The raw-stage method is
   therefore not established as a general replacement; it needs a justified
   error check and fallback, including tests beyond these affine systems.

   Independent repeats reproduced the synthetic and WCDM results without
   numerical difference. Their respective artifacts occupy 78,454 and
   463,222 bytes. The synthetic result and verification under
   `raw-tangent-synthetic/20261204-run/` have SHA-256 values
   `ae0bfc98f22654866601bf2f467fe143f8c9503fd391893552409bede1dc185e`
   and `6c742934fb0d68bcdf9929f8f66d2ab10f910c94bd83a6dcb1df7075dbe4e5c3`.
   The WCDM result and verification under `raw-tangent-wcdm/20261204-run/`
   have SHA-256 values
   `7416ff4363cc3bdae7616d13617a5ab071115e2b57ba1628102c273bc222adbc`
   and `d4e0dde0fa7d0f170e417456776a331588cc16be682dd9a8fa987f7d8c532b78`.
   Scientific acceptance remains open.

   A diagnostic fallback compared complete candidate state histories with
   independently integrated BDF and Radau histories, requiring the references
   and candidate to satisfy the existing 1% relative and 1e-12 absolute
   component checks over the same window. It selected BDF when the candidate
   failed and rejected disagreeing references. This is a state-history check,
   not a bound on source or spectrum errors, and both references use the
   declared equations rather than an independent physical model.

   Across 60 synthetic combinations the check selected the raw-stage candidate
   50 times and BDF 10 times. All 60 deliberately damaged candidates fell
   back, and 15 deliberately damaged reference pairs were rejected. A separate
   process repeated the histories and decisions; its maximum numerical
   difference was 1.69e-13. A cheaper same-method refinement comparison is
   insufficient: on the moving-manifold case at rate 40, the 16- to 32-step
   final-state difference was 1.11e-16 and the 32- to 64-step difference was
   zero, while the 64-step final state still differed from Radau by 3.75e-6.

   The check also retained all three WCDM candidates on each of two nested
   windows, from eta=4.14235 to 4.21458 and 4.36554 Mpc. It rejected six
   damaged candidates, six truncated windows and one damaged reference pair.
   All 3,507 state histories were compared; the largest candidate difference
   was 0.2062% of its state-history amplitude. Fresh prefixes and independent
   replay matched. These results cover one wave number and do not establish
   scientific acceptance or general correctness.

   On the wider WCDM window, the 48-interval candidate took 0.599 seconds;
   building its reference Jacobian took 0.433 seconds, BDF 0.825 seconds,
   Radau 2.037 seconds and one history check 0.171 seconds. The references
   were shared across three candidate grids. This single local measurement
   shows that unconditional independent checks are costly; it does not
   predict a full-solver runtime. No fallback was added to production.

   The synthetic and WCDM artifacts occupy 363,461 and 5,057,805 bytes.
   Their results under `independent-fallback-synthetic/20261204-run/` and
   `independent-fallback-wcdm/20261204-run/` have SHA-256 values
   `ea25d66b7334b5922da0696531a89202b1bdce1baa19a55ea9a2cea476f14924`
   and `0f5a6783da822b5153235ece59ff3208c853168633702c670e6e3613d9a88bd8`.
   Their verification reports have SHA-256 values
   `50e7448f616f105f4ec8b7dbb9f8e293dded5e13288e5364d0e22d29be56cf0c`
   and `306b5d5e46423f3bedada96d6878d4dc10c3346f00ce642e1032c342e8048d57`.

   A separate defect-bound diagnostic used the full declared right-hand side
   for a piecewise-linear candidate history. For a known constant-affine
   system, it bounded the residual at each interval endpoint and used an
   infinity-norm growth bound. Rational arithmetic preserved the supplied
   floating-point coefficients exactly. The prototype accepted a candidate
   only when this bound met the existing state-history tolerances; it selected
   the previously verified BDF history when its assumptions or bound failed.
   It is limited to 32 states and does not establish source or spectrum error.

   Of 60 synthetic cases, the bound accepted 12 fixed two-state candidates;
   12 fell back because the growth bound was inconclusive and 36 because
   time or state dependence was not certified. Every selected history met the
   existing state-history comparison against the saved Radau reference. The
   analytic decay, corrupt history, changed initial condition, non-finite
   input and unsupported-growth controls behaved as expected. The known
   moving-manifold counterexample fell back because it was not constant.

   All six previously checked WCDM windows also selected BDF: their sampled
   collision rate and matrix vary with time, outside this prototype's proven
   domain. Thus this diagnostic does not yet accelerate the physical case.
   One run spent 0.0254 seconds on the 60 synthetic checks, excluding input
   preparation and any fallback solve; this is not a full-solver timing.
   Independent replay reproduced its decisions and reported bounds exactly.
   No defect-based shortcut has been added to production, and scientific
   acceptance remains open. The 47,141-byte report and scripts are under
   `defect-fallback/20261204-run3/`; `result.json` has SHA-256
   `e5fa034a3af31425241c31d150e013ccf5f9da8efefea4a78984f41dfaa99ce1`
   and `verification.json` has SHA-256
   `d533aa68222acbaa3085b7482329a80e95e1621baa0abf62cd0be52424528908`.

   A follow-up diagnostic extended the defect check to time-varying affine
   systems using supplied interval enclosures for the matrix, forcing and
   positive time-varying weights. It bounded the weighted residual and
   growth on subdivided intervals with rational arithmetic; unknown systems,
   unsafe weights and inconclusive bounds selected the saved BDF history.
   These bounds are conditional on the supplied enclosures and the exact
   mathematical fixture coefficients, not a proof for arbitrary production
   declarations or floating-point evaluation.

   At eight subdivisions, the combined diagnostic retained the same 12
   constant-affine candidates as before and selected BDF for the other 48
   synthetic cases: 29 exceeded the defect budget and 19 had inconclusive
   growth. A time-varying analytic scalar control was accepted on a fine
   grid and fell back on a coarse grid. All selected histories met the
   existing state-history check against the saved Radau references. The 360
   coefficient samples were enclosure sanity checks, not a proof between
   samples. The known moving-manifold stress case fell back at a separate
   1e-8 diagnostic tolerance; the production tolerance was unchanged.

   With 32 subdivisions, one rate-40 moving-manifold case met the existing
   1% component check, while the rate-400 and rate-4000 cases still fell
   back. That single check took 0.482 seconds; fresh BDF and Radau reference
   integrations took 0.010 and 0.020 seconds respectively on the same small
   case. These are local single-run timings. All six WCDM windows fell back
   because full-system enclosures were not supplied; the 32-state prototype
   cannot certify its 3,507-state system. It does not accelerate the physical
   case and has not been added to production.

   An independent process reproduced the decisions and bounds. The 57,362-byte
   report and scripts are under `varying-defect/20261204-run3/`;
   `result.json` has SHA-256
   `0944da4496ffd509a192ae2829be1c54804980c07db940e41df51052c75fefdf`
   and `verification.json` has SHA-256
   `af7b2c9ad5876b6f4463d3ccbb3285586571c177b650a03600e9446a7f3fd4f2`.
   Scientific acceptance remains open.

   A current-source full-window benchmark exercised the actual continuous BDF
   and batched RK owners on the 30-state simplified scalar fixture at
   k=0.001. BDF at the fixture's rtol=1e-5 and atol=1e-8 agreed with Radau
   at ten times tighter tolerances within 0.0071% in state histories and
   0.0011% in sources. The initial states agreed within 5.30e-23 absolute.
   These are component comparisons under the existing 1% history checks, not
   matched CAMB spectra or scientific acceptance.

   RK at 32,783 nodes still differed from tighter Radau by 74.20% in the
   `e_gamma2` state history and 71.68% in the temperature-quadrupole source,
   each normalized by that history's amplitude. This is a measured route
   discrepancy, not an attribution of its cause. Including fixture preparation,
   background, runtime construction and history capture, single runs took
   1.756 seconds for BDF, 5.991 seconds for RK at 8,207 nodes and 20.821
   seconds for RK at 32,783 nodes. These fixture timings do not predict the
   cost or accuracy of frozen full-window cases.

   The production scaled continuous integrator was then exercised on the
   previously verified 3,507-state WCDM restart from eta=4.14235 to 4.36554
   Mpc, at the existing rtol=1e-6 and atol=1e-9. Both BDF and Radau stopped
   before the second output sample because the required step fell below
   floating-point spacing. The smallest state scale was 2.53e-320; 1,220
   scales were below 1e-100. A sampled scaled-Jacobian combination differed
   by 1.35e-6 relative to its global maximum. These observations identify a
   precision problem to investigate, but do not by themselves prove its
   complete cause or represent a fully routed full-window BDF solve.

   A diagnostic minimum scale equal to one subnormal quantum divided by the
   normalized absolute tolerance changed four WCDM scales and let BDF finish
   this short window. Its maximum differences from the previously saved
   Radau reference were 3.56e-13 in states and 2.73e-13 in sources, below
   the existing 1e-12 absolute history allowance. This comparison cannot
   validate the tiny high moments themselves. A larger minimum-normal scale
   also finished, but neither floor was added to production.

   An independently repeated affine counterexample shows why a general scale
   floor alone is not a safe fix. A subnormal initial state coupled by a large
   declared coefficient to a normal output produced a 5.0% peak-history error
   against a 100-digit analytic reference with the unchanged integrator and
   with either diagnostic floor. The same equations written analytically in
   normal scaled coordinates reduced that error to 5.49e-7. The normal-scale
   control also passed. This illustrates loss during conversion back to raw
   subnormal coordinates; a generic normalized declared-graph evaluation and
   its applicability remain unverified end-to-end.

   An independently repeated normalized BDF diagnostic completed the same
   short WCDM window in about 6.7 seconds of integration and matched the
   saved state references within the existing component tolerances. It kept
   417 nonzero normalized samples that rounded to zero in raw output. The
   existing durable BDF checkpoint restored its normalized WCDM trajectory
   bitwise and rejected changed scales. At nine WCDM nodes the affected high
   photon moments did not appear in the tested native-source dependencies;
   this is not a general bound. An amplified subnormal witness showed that
   a rounded source vanished and a raw sampled restart had 4.4% error.
   The verified reports are under `wcdm-extended-bdf/20261205-run/` and
   `wcdm-source-restart/20261205-run2/`; scientific acceptance remains open.

   Initial implementation work adds retained-exponent arithmetic, a normalized
   BDF integration interface and compact history storage. Focused checks
   cover scaled source expressions, nonlinear collision operands, a lost
   initial drive and durable scale readback. The ordinary BDF route remains
   unchanged until bounded source processing, complete boundary and diagnostic
   handling, cache identity checks and current-source WCDM verification pass.

   An independently repeated WCDM RHS profile measured 0.187 seconds for
   the initial implementation versus 0.021 seconds for the prototype. The
   current context performed 10,837 normalizations on singleton arrays; the
   prototype used scalar operands. The implementation now binds scalar
   operands for scalar modes while retaining vector-shaped Jacobian probes.
   An independently repeated WCDM check measured 0.0515 seconds per RHS
   against 0.0237 for the prototype, and completed the same short-window BDF
   solve in 14.9 seconds. All saved state histories met the existing BDF and
   Radau comparison bounds. The measured result is
   `wcdm-scaled-scalar/20261205-run/result.json`, SHA-256
   `4a0468d57509f048695d1a3b5a66c1c70b022cc088b2066d278f75a99c4476da`.
   The profile report is under `wcdm-current-profile/20261205-run/`; its
   `result.json` SHA-256 is
   `0108b74a07926c250357a93c2318aaec0be05ae18bfb9290565e81bde2b0ba54`.

   Bounded generated-hierarchy tests now exercise normalized source and
   Einstein diagnostics, including reconstruction, and normalized end-boundary
   shooting. Complete bounded source processing, convergence and diagnostic
   consumers and a current-source WCDM check are still required before
   enabling the normalized route. The focused run also found
   that an existing singleton optimization skipped per-stage shape checks;
   dispatch now rechecks and avoids a row executor for non-indexable values.
   Normalized convergence now compares physical values and interpolated
   samples with retained exponents, one state at a time, and source contexts
   no longer cache converted base-history rows. In a synthetic 3,507-state,
   1,024-sample input-read probe, tracked retained context allocations fell
   from 55.96 MiB to 0.04 MiB; computed graph values are not included. A
   single synthetic comparison with 3,507 states and 9,267 input nodes took
   32.7 seconds with normalized histories versus 1.13 seconds with raw arrays.
   Reusing interpolation positions and weights and avoiding repeated
   normalization reduced an alternating, three-repeat synthetic 256-state
   comparison from a median 2.438 to 1.041 seconds, with matching reports. A
   separate 3,507-state run took 14.38 seconds and peaked at 147 MiB RSS;
   these are not physical solve timings, and overhead remains. Normalized
   source resolution now releases graph-owned intermediates after their last
   consumer, while still resolving all declarations and retaining source,
   conservation and diagnostic dependencies. An isolated synthetic probe of
   3,507 independent expressions over 9,267 nodes reduced tracked peak graph
   allocations from 497.43 MiB to 0.79 MiB with identical selected outputs.
   A disabled-by-default normalized BDF version now separates spectrum,
   transfer, source, native-history and checkpoint cache identities; focused
   tests verify old retained histories miss when the version changes.

   Normalized source graphs now retain at most 16 MiB of computed rows,
   recomputing evicted dependencies, while native diagnostic histories are
   converted on request. Source and conservation wrappers do not retain each
   input they read. A synthetic high-fan-out graph with 3,507 outputs and
   9,267 samples produced identical output digests while tracked peak
   allocations fell from 497.68 MiB to 17.09 MiB; elapsed time increased
   from 1.113 to 1.555 seconds. A separate synthetic conservation check
   preserved the same violation while tracked validation allocations fell
   from 504.83 MiB to 23.98 MiB. These allocations exclude input histories
   and are not measurements of a physical solve. Focused checks cover deep
   dependency chains, evicted derivatives and a generated native fixture.
   Full native trajectory storage and source-window processing still need
   bounded handling, followed by current-source WCDM verification. These
   checks do not establish scientific acceptance.

   Independent replays verified the fixture benchmark, WCDM failure, scale
   trials and analytic witness. The superseded fixture payload was pruned
   after verification while its reports and retention receipt were kept. The
   current reports and scripts are under
   `bdf-physical-benchmark/20261204-run2/`,
   `bdf-wcdm-diagnosis/20261204-run/`, `scale-witness/20261204-run/` and
   `scaled-affine-witness/20261204-run/`. Their `result.json` SHA-256 values
   are
   `9f348da7ee7479478dadcae405e5d5cbd90025c05f5ff9a9e4745c30ff2a3f84`,
   `7d5909fbd89ae3f1fc604398190e29e70a879c2aaee62b55258e3a9709008a3f`,
   `f966553d8b4b56b565d050db7927da3b2a3dd2f7e599ddb84d627805e7a18d19` and
   `bbc0266efaca7e7cb5f3e606034a554203e56ac0cf47092ecd74dffdd21ecff6`.
   No production shortcut or tolerance change was made; scientific acceptance
   remains open.

3. **Optimize measured bottlenecks.** Profile real LCDM, massive-neutrino and
   PPF executions, including evolution, hierarchy, projection, memory and
   repeated work. Repair the dominant owning kernels and scheduling or reuse
   paths. Keep the solver general across declarations and sectors. Validate
   every interpolation or approximation independently, with its own error
   bound, applicability and negative controls; retain ordinary-route parity.
4. **Set and demonstrate practical budgets.** Measure cold and valid-warm
   time, memory and actual work for bounded checks, ordinary sparse requests
   and frozen full-window cases on this machine. From those measurements,
   record proposed per-machine time and memory budgets and obtain human
   agreement before the full matrix. Define a time or work limit before each
   bounded investigation, retain its outcome, and stop at that limit rather
   than letting an unbounded attempt consume the development loop. A timing
   target never substitutes for numerical or physical acceptance.
5. **Restore scientific acceptance.** Preserve the frozen cases, reference
   identities, windows, surfaces, tolerances and combined 0.5% observable
   numerical budget. Establish actual extended k-domain support and every
   applicable independent numerical axis. Then run matched LCDM, Planck and
   all remaining required cases with durable products and readback, following
   Slice Seven's existing physical and consumer criteria.

Slice Six remains open until its existing closure conditions and the agreed
budgets are met. Slice Seven remains in progress until its existing scientific
closure passes. A passing preflight, bounded component test or green gate is
not a scientific acceptance decision.

### Measured baseline and work in progress, 2026-10-27

The unmodified ordinary public LCDM request for ell=(2,10,20), TT/TE/EE,
completed under cProfile in 532.556 seconds, including its production
refinement. It evolved 512 modes and then a 1024-mode refinement on 3072
source samples. The native Planck hierarchy/source prefix completed under
cProfile in 169.332 seconds. The two profiles ran concurrently; these are
instrumented baseline costs, not uninstrumented speedup measurements.
Raw products, source identities and cumulative profiles are retained under
the configured output root in
`ccmbs-acceptance/completion-evidence/numerical-planning-20261027/`.

The Planck profile identifies repeated condition-symbol set construction,
scalar state-context binding, and recursive cache payload accounting as
avoidable Python work. Kernel changes remove those repetitions without
changing their equations or scalar conversions. Request-owned raw source
and selected native/reference histories now survive nested refinements and
global LRU pressure, with bounded resident arrays and checked spill files.
Independent comparisons are recomputed; certificates are not retained there.

The actual-batch checks exposed false earlier refinement evidence. The hidden
early prefix consumed the late-time sampling controls, and reference meshes
could overwrite the shared fine grid. The repaired grids add that prefix,
resolve measured opacity/expansion/visibility features and actual Fourier
phase, retain rate transitions, and keep independent controls distinct.
Selected native states and their compiled sources are checked before the
remaining modes are scheduled. Unresolved engine-owned evolution controls
are promoted; measured stagnation remains a failure.

An analytic forced-damping regression demonstrates why exact collision
exponentials alone can be stable and inaccurate after tight coupling ends.
Scalar and batch schedules now resolve that collision phase. Native states
use smooth shape-preserving Hermite sampling before source differentiation;
this preserves the evolved metric instead of substituting an algebraic one.
Per-state amplitude normalization retains tiny states independently, applies
each absolute allowance to its own samples, and reports local zero-crossing
errors separately. State and physical-source checks remain independent.

Phase accounting no longer adds repeated projection prefixes or nested
intervals twice. Outer refinement shares the request clock and contributes
its timings. Heartbeat estimates use known mode-row RK work or ell/eta
quadrature cells for their named scope. Unplanned future adaptive work is
unknown. Cached work does not complete unscheduled chunks, and native RK
history grids determine memory chunking instead of projection-grid lengths.

At this earlier checkpoint, implementation and verification were incomplete.
The remaining obligations included declared role/distribution planning, a
combined observable
error budget with validated propagation, final current-identity LCDM/Planck
cold/warm/subset/batch evidence and the complete focused regression handoff.
The earlier diagnostic or interim production passes do not close Slice Six.

The measured ordinary LCDM ell=(2,10,20), TT/TE/EE request completes its real
production refinement in 454.420 seconds under concurrent verification work.
Its exact repeat takes 0.013 seconds; the reordered subset ell=(20,2) takes
252.237 seconds and agrees within 7.6e-16, 4.8e-16 and 7.9e-17 of the sampled
TT, TE and EE amplitudes. The retained production-refinement errors are
1.06e-7 (TT), 8.26e-8 (TE) and 2.50e-9 (EE), within the unchanged final
thresholds. The finer calculation reuses 513 already evolved modes. Raw
retention records 239 spills with a 128 MiB resident-array budget.

The measured full-time-domain, three-mode Planck native/source diagnostic
completes in 158.407 seconds. Its largest native-state error is 0.00212 and
its largest compiled-source error is 0.00913 under independent evolution
comparison. This is not a full Planck angular request or CAMB-parity report.
Both records retain unchanged producer identities and products under the
progress evidence directory above; `numerical-progress-summary.json` links
their digests. All 172 direct runtime tests pass in 214.600 seconds, and nine
public-route/hardware regressions pass in 378.090 seconds. These were focused
checks, not a replacement for the human-run full workflow. Slice Six remained
open at that checkpoint against its unfulfilled closure obligations.
The measurements precede the final docstring/layout cleanup; their producer
hashes are preserved rather than relabelled as a later source revision.

### Additional numerical implementation

Physical hierarchy roles and phase-space laws now flow through declarations,
compilation, support planning, bound momentum moments and reuse identities.
The bundled kinetic declarations explicitly preserve their thermal law and
present-temperature convention. Numerical q support and density are measured
separately, including a nonthermal peak beyond the initial search interval.

Ordinary final execution independently refines actual background grids,
hierarchy depth and applicable q quadrature on informative modes including
both endpoints. Source probes evolve real equations and return before angular
projection. Changed background comparisons must use a distinct accepted grid;
kinetic/depth comparisons must materialize additional states. Tail estimates
remain candidates, not measured certificates. Native source discrepancies
propagate through absolute LOS operators and signed spline weights; geometry
changes, quadratic transfer errors, projection, Fourier refinement and
cross-spectrum denominators participate in one additive observable budget.
The between-wave source envelope is the maximum measured normalized source
discrepancy on that explicitly sampled domain, not an analytic universality
claim. The unchanged acceptance thresholds still apply.

Grouped arithmetic preserves each validated equation's operands and operation
order. Actual declared collision operators set split phase schedules in a
coordinate-scale-invariant way. Full native trajectories can use scoped
file-backed buffers; live RK working memory determines batching, while mapped
history cells and the OS page cache remain distinct accounting categories.
Stiff operators without a fast manifold use controlled local full-equation
integration, preserving boundary and conservation semantics. The old scalar
substep ceiling is removed. Schedule evidence bounds extra compatible-group
work against the actual scalar work instead of requiring zero extra steps.
Kinetic binding keys exclude unrelated amplitudes while retaining every
actual distribution, temperature and mass dependency.
Production projection grids measure visibility/Fourier features and compare
nested grids instead of filling the allowed search budget. Native evolution
samples the full physical background independently of projection thinning.

`tests.project.lib.numerical_planning_acceptance` is an explicit ordinary
LCDM/Planck angular workload runner. It persists cold, exact-repeat, compatible
warm, changed-request, reordered-subset, changed-Hubble-parameter and ordered
batch outcomes, including actual global-LRU pressure. Its assessment requires
numerical budgets and consistent products; timings alone cannot earn closure.
It remains outside discovery, as does scientific reference acceptance.
The final measured closure record below supplies current-identity workload
evidence and the focused regression handoff.

The workload reader compares common raw and public multipoles within both
calculations' propagated absolute error budgets. Accepted adaptive subsets
may choose different meshes. The initial new reader's arbitrary 1e-7
roundoff-style cutoff incorrectly rejected small, bounded subset differences;
the producer reports retain that assessment. Separate readback reports bind
the original payload digest, original runner identity and current reader
identity, without rerunning or relabeling the physical products. Negative
controls reject raw or public differences outside the two recorded budgets.
The numerical acceptance thresholds themselves are unchanged.

The subsequent algebra review found missing cross-axis quadratic transfer
terms and a coarse-only final axis bound. The corrected budget includes all
transfer-error products and the larger coarse/finer-grid measured bound.
Independent zero-transfer and disjoint-axis tests expose the omitted terms.
Additional regressions retain newly resolved signals from exactly zero
histories and include geometry changes multiplying other source errors.
Earlier independent-axis reports remain profiling/history records and cannot
close the corrected budget. Parameter-matched resolution hints retain only
starting controls, with physical-key isolation and fresh-acceptance tests.
Grouped scalar/one-row arithmetic retains an independent ungrouped CPU
reference rather than duplicating slow row evaluation in refinement probes.
The interrupted corrected-budget attempt also exposed a cache-pressure
execution switch: one remaining physical probe bypassed the compatible RK
executor and re-entered the scalar adaptive solver. A one-row compatible
schedule now remains eligible, including singleton independent-reference
partitions. The kinetic single/pair regression also exercises the actual
coarse-reference override and verifies its distinct retained native grid.
The first one-row repair missed a second guard on reference partitions;
the expensive retained Planck attempt exposed that incomplete repair.
The retained LCDM budget also showed repeated source-grid increases with
little reduction in the source contribution. Joint-budget refinement now
records measured axis contributions, avoids repeating an unproductive axis
while another material contributor can be reduced, and retries a material
axis when the remaining small contributors cannot close the deficit.
Stagnation comparisons use the same failure kind and the total joint-budget
violation, including normalized cross errors. All acceptance checks and
physical tolerances remain unchanged; these observations only choose the
next independent trial.
Source/projection promotion now changes its own measured LOS node minima,
not the background-resolution seed. Native event searches use the accepted
physical background instead of source sampling. A real-grid regression
checks increased source sampling against identical background and native
inputs. Selected pilot/reference histories are retained under identities
covering physical inputs, compiled equations, q weights, integration controls
and exact native background/coordinate/rate arrays. Source-only changes
resample that raw work and re-evaluate sources, constraints and numerical
comparisons; no acceptance certificate crosses the refinement. Kinetic
regressions force eviction and integrity-checked spills, prohibit another
ODE on a compatible source-only change, require fresh integration for new
controls, and compare refreshed sources with an independent cold solve.
Reference-state diagnostics do not overwrite the primary state statistics.
Background promotion now starts from its accepted internal refinement seed
through a separate `background_minimum_nodes` control. Doubling the original
input could otherwise select the same already-refined background. A real
planning regression changes the background from 3,796 to 13,657 samples while
preserving the 192-node LOS seed; source-only promotion changes 695 to 1,615
samples while preserving actual background/native inputs. These are numerical
counts, not seconds. Both directions retain independent fresh comparisons.
New transfer-refinement nodes also use chunked compatible evolution, retaining
separate reference work counts and the scalar fallback for incompatible
contracts. A kinetic TT/TE/EE comparison uses the original ungrouped scalar
equations under actual global-cache pressure.

The subsequent resolved-axis measurement accepted the ordinary LCDM cold
request in 4,936.365 seconds, its exact repeat in 0.016 seconds and its warm
request in 1,321.027 seconds. The cold combined TT/TE/EE relative bounds were
0.002737, 0.002581 and 0.000208; normalized TE was 0.006712. Evolution consumed
4,348.445 seconds. Those costs do not satisfy practical closure. The Planck
attempt remained unaccepted when both workers were interrupted for the
profiled repair; neither incomplete producer is relabelled as closure.
Their original identity and partial outcomes remain in the resolved-axis
evidence files. Additional bounded profiles are explicitly partial records.

The batch profile locates over half its cost in repeated scalar background
evaluation at already known stage coordinates, including repeated kinetic
moments. The stage-background owner now evaluates the exact same coordinates,
interpolants and declared graph in bounded vector blocks. Momentum bindings
separate constant fields from varying columns once per batch. These changes
require fresh measured workload evidence; no tolerance or physical equation
is changed, and the independent scalar executor remains the authority.
The vector-stage LCDM attempt subsequently accepted the same numerical
request in 3,333.709 seconds with nine resolution retries. Its exact repeat
took 0.021 seconds. The expensive cold search still prevented practical
closure, so that retained producer remains a partial cost record.
Initial ordinary scalar planning now proposes active evolution/LOS densities
from the accepted physical background's actual sample count, rather than
repeatedly starting far below its measured feature resolution. This is only
a candidate: every full independent numerical check still runs, failed
acceptance still propagates, finer inputs and disabled controls are retained,
and later background/LOS promotions remain independent. The final record
below supplies fresh workload evidence after this planning change.
The first measured candidate completed all seven LCDM operations, with cold
execution in 894.059 seconds. The Planck cold request accepted in 4,697.143
seconds, but that cost still required work; its later workload was interrupted
and cannot close the slice. The retained producer identities remain intact.
The historical final proposal started evolution at measured background
density and LOS products at paired density. Slice Seven removed that
coupling after profiling its excessive work; those historical measurements
do not describe the current starting proposal. Mixed equation operands gather
interior state rows directly and bind only boundary/rebound replacements;
RHS contexts retain only actual dependencies. Full diagnostic, collision,
custom-coordinate and independent scalar contexts retain their semantics.
Grid logs explicitly label conformal-time node counts as `eta_samples` and
`source_eta_samples`, distinct from elapsed or remaining wall-clock seconds.

### Historical sparse numerical evidence, 2026-10-29

At the recorded source revision, both ordinary public workloads complete
all seven operations with their
engine-selected final controls and unchanged numerical thresholds. The cold
and changed-parameter requests cover the full time domain, with TT/TE/EE at
ell=(2,10,20); the changed request adds ell=3 and the reordered subset uses
ell=(20,2). No user numerical overrides or diagnostic execution are used.
Each independent background, evolution, source, hierarchy, projection and
Fourier comparison runs; the kinetic Planck graph additionally compares q
quadrature. Both producer assessments and separate digest-bound readbacks
pass, with identical initial/final/current source identity:

`6065e65fefae78086c4e957a2e8b25bd72d9342c98bd627deae9a658d42c6880`.

| Operation | LCDM seconds | Planck seconds |
| --- | ---: | ---: |
| Cold, with global-cache pressure | 617.956 | 3053.376 |
| Exact repeat | 0.015 | 0.172 |
| Warm, complete result caches cleared | 651.770 | 2767.460 |
| Changed request | 611.965 | 2577.990 |
| Reordered subset | 570.090 | 2547.245 |
| Changed Hubble parameter | 678.115 | 2760.111 |
| Ordered batch including one invalid contract | 0.037 | 0.307 |

Common raw and public products agree within their two propagated absolute
budgets. The changed physical point produces different spectra. Exact repeats
report exact cache hits. Batch results retain order, isolate the invalid
middle request, and reproduce the accepted raw results exactly. Warm solves
retain fresh acceptance checks; these measurements do not imply that every
compatible request is cheaper than its cold counterpart.

Cold LCDM TT/TE/EE relative bounds are 0.003884, 0.003172 and 0.000288;
Planck bounds are 0.005426, 0.004131 and 0.000215. All individual and combined
checks pass the unchanged TT/EE 0.01 and TE 0.02 targets, including cross
normalization. LCDM evolves 93 state slots; Planck evolves 1,021 with 32
momentum points. Their cold refinements retain seven native and fourteen
independent-reference history reuses each. The 128 MiB raw-retention budget
causes 223/216 spills and 19/49 checked loads under actual global LRU pressure.
Incoming bundles can transiently exceed that retention budget before spill;
it is not a limit on the solver's full working memory.

The recorded machine is a four-core Intel i5-4690K at 3.50 GHz with 16 GiB,
macOS 26.2, Python 3.11.14, NumPy 1.26.4 and SciPy 1.12.0. The two workers
start together without simultaneous numerical tests or gates. Whole-worker
peak RSS across their seven operations is 1.92 GiB and 8.98 GiB. Compared
with the preceding physical-seed checkpoint, cold costs fall from 894.059
to 617.956 seconds for LCDM and 4697.143 to 3053.376 seconds for Planck.
Planck remains costly on this Intel machine; the measured baseline is explicit
rather than a promise of dense-window or sampler throughput. Historical time
targets remain optimization guides, not altered acceptance tolerances.

The evidence directory identified above retains
`lcdm-completion-runtime.json`, `planck-completion-runtime.json`, their logs
and separate `*-completion-readback.json` files.
`completion-numerical-environment.json` records machine, dependency/thread
environment, per-worker CPU cost and RSS. `numerical-completion-summary.json`
binds their payload digests and outcomes without rewriting earlier attempts.

The final focused handoff passes 215 runtime tests in 391.583 seconds, three
public scalar/batch/regular-metric regressions in 150.589 seconds, and nine
phase-space/workload-reader tests in 2.819 seconds. It includes independent
ungrouped scalar equations, kinetic single/pair/coarse references, pressure
and spill integrity, distinct physical-axis work, zero/localized/oscillatory
errors, joint bounds and weighted heartbeat accounting. This is the focused
verification requested for the slice; the human runs the full workflow.

These results establish that recorded sparse workload only. They did not
establish full-suite practicality, and their original closure claim is
withdrawn. Dense matched CAMB angular parity remains Slice Seven;
the universal matrix, sampler/application throughput and final bounded demo
remain Slices Eight through Eleven. Neither the scientific reference acceptance
nor these explicit numerical workload measurements join ordinary discovery.

### Full-workflow repair, 2026-10-29

The interrupted human workflow ran for 36,694 seconds and recorded 47
failure/error occurrences across 21 methods before its final report. Its
discoverable graph test had entered a real 99-multipole production solve:
442 modes, 16,367 source samples and about 689.6 million projection cells.
Five retained scalar kernel matrices alone represented about 25.7 GiB of
array payload. The global LRU budget did not bound local all-mode references.
The earlier three/four-multipole measurements could not expose this growth.

Projection now prepares, consumes and releases one Fourier-mode chunk for
every request, including adaptive requests and small maximum multipoles.
The same native validation, source-error propagation, geometry comparisons,
coarse projection and quadrature still execute. The Bessel recurrence also
partitions columns without changing any physical sample; its input/value
caches have byte budgets. Actual live kernel bytes and mode counts are
reported rather than claiming a constant as a measured peak.

The dense graph physics assertions are preserved in the explicitly invoked
`tests.project.lib.ccmbs_production_graph.ProductionGraphTestCase`. Run it
with the managed interpreter and `python -m unittest -v` when requesting
dense acceptance. Discovery instead tests manufactured wave rendering,
fresh-process artifact reload, digest corruption and the discovery boundary.
It does not earn a scientific acceptance certificate from manufactured data.
Ordinary real public-route and independent physics tests remain in discovery.

Bundled kinetic declarations preserve their existing temperature convention:
models without a declared heating parameter use their original temperature
ratio, while Planck retains its explicit heating factor. Compilation rejects
unbound physical-law symbols before numerical planning or evolution. The
early-prefix test observes actual scalar or batch integration stages, and
history error tests compare real reference estimates and inject a localized
history defect rather than assuming an improved solver must remain inaccurate.

Per-test profiling also exposed repeated scalar Jacobian work in stiff
vector-sector interval solves. A compiler proof of affine state dependence
now allows all Jacobian coefficient probes to share one graph evaluation;
the actual trajectory still uses the original scalar RHS. Collision products
retain the scalar column reduction order, including conservation-row
cancellation. Nonlinear systems and state-dependent collision coefficients
retain the general Jacobian path. Direct scalar-column comparisons and an
independent stiff analytic solution with a 1e-20 state test the optimization
without changing tolerances, equations, interval boundaries or projections.
Projected local intervals use one-step L-stable Radau integration rather
than rebuilding multistep BDF history at each output boundary. Whole-history
integration retains its BDF reference path. Both methods retain the same
component scaling and error tolerances and are checked against an independent
stiff analytic trajectory. Initial scale probes also share the validated
affine graph without dropping initially zero or extremely small states.
Alias-routing checks bind their bounded diagnostic request after preparation,
so public replanning honors the fixture's original hierarchy. They require
nonzero finite spectra. Independent sector physics/refinement comparisons
retain their original domains and thresholds. The direct Jacobian-column test
instead enters the public planner's expanded graph, stopping before numerical
integration.

The public planner expands the vector fixture to 113 states, compared with
38 in its direct source probe. Its initial Jacobian has only 360 nonzero
entries out of 12,769. Dense LU factorization made this actual public route
far more expensive than the earlier direct probe. Continuous integration now
selects sparse LU storage when the initial Jacobian is mostly zero, retaining
every nonzero coefficient and allowing new nonzeros at later times. Storage
format stays fixed for that solve, as required by the integrator. This changes
linear algebra storage, not equations, tolerances, hierarchy depth or samples.
An independent exact stiff trajectory checks BDF and Radau down to 1e-25
amplitudes, including a Jacobian that becomes dense after sparse startup.

Repair verification profiles individual test time and sampled process memory,
retaining progress and immediate tracebacks if interrupted. All 716 distinct
focused tests passed without skips across the repaired owner groups:

| Verification group | Passed | Measured seconds |
| --- | ---: | ---: |
| Complete CMB module, three completed partitions | 221 | 2831.318 |
| Three final alias cases and expanded public Jacobian case | 4 | 102.321 |
| Runtime owners, including sparse stiff analytic checks | 222 | 397.012 |
| Compiler, contracts and diagnostic/artifact readers | 187 | 306.047 |
| Bundled model declarations and physical outputs | 34 | 1737.267 |
| Frozen mapping, interfaces and adapter exports | 49 | 736.383 |

The Jacobian case overlaps the runtime group, giving 716 distinct tests and
complete 224-case CMB coverage. The bundled-model and interface profiles
precede the sparse-LU change; the final runtime/CMB groups check that numerical
change. Only the three alias fixtures and public Jacobian test changed during
the final partitioned reruns; their updated cases passed separately. Discovery
also imported all 1144 tests, included graph artifact checks and excluded the
explicit dense acceptance case. The retained profile manifests record these
producer boundaries under the output root's
`ccmbs-acceptance/completion-evidence/workflow-repair-20261029*` directories.
These partitioned measurements were followed by the successful full workflow
`devcovenant/logs/20261108T012634504227Z-run`: 1144 tests in 5978.307 seconds.
The human confirmed that run passed and the gate closed before authorizing
Slice Seven. That establishes the repaired development-loop result, not
ordinary angular acceptance or its cost; the remaining cost obligation is
recorded with the Slice Seven investigation below.

**Focused owners:** all direct runtime numerical/physics tests, public
`test_cmb` method selectors, cache/performance tests, and the existing
acceptance runner. Keep scalar CPU results as the comparison authority.

**Closure:** ordinary requests select and enforce adequate resolution with
measured/validated bounds, request-subset consistency, and identity-safe reuse.
Actual cold LCDM and Planck requests have reasonable measured costs and retain
usable products; errors or runtime blockers are repaired here. Heartbeats
and scoped estimates agree with completed work and phase attribution.
Finite output and a cheap diagnostic path alone cannot close this slice.

## Slice Seven - demonstrate actual matched CAMB parity

**Status:** in progress (2026-11-08); physical acceptance is not complete.
**Entry:** ordinary execution is accurate and practical. The current
low-ell ordinary-route investigation has not yet established this condition.

### Reference and durable-product prerequisites (2026-11-08)

The existing runner now exposes `--completion-preflight`, which performs no
CCMBS solve and retains every success/failure attempt with original checkout
provenance. Compact frozen requirements, historical full-case hashes and
current declaration bindings have separate roles. A corrupt retained
reference is rejected rather than silently regenerated. Numerical product
archives retain actual typed arrays, survive producer exit/temporary cleanup,
publish immutable binaries before atomic manifests and reject tampering,
missing arrays, wrong dimensions and escaped paths. Physical, numerical,
reference and assessment dependency identities are tested separately; pure
rendering changes do not invalidate the forward identity. These are
prerequisites, not accepted physical rows or a completed resume runner.

Preflight exposed an actual Planck normalization change made before this
slice: the current declaration resolves `omnuh2=0.000644866570625114` and
`omch2=0.11935498653217487`; the frozen independent point instead has
`omnuh2=0.0006441915396177796` and `omch2=0.1193556615631822`. Restoring a
missing default-temperature spelling recovers the massless reference hashes
without changing physics, but cannot reconcile these different densities.
The human authorized updating the affected independent reference after
checking the current normalization. Unmodified CAMB and an independent
Fermi-Dirac number-density calculation both reproduce the current density;
the latter agrees within 3.2e-10 fractionally. Only the Planck reference
changed, from SHA-256
`277731908a3ef8fe8c4a4ebfc8e759e94a53999e73b3e17153230b730027b206`
to `7f23ae11b641aa9f02aff6c6ead03fdeeedce76b1196ec6fe8ab297e5d40d769`.
The frozen requirements record the decision and preserve every physical
case, multipole, window, surface and tolerance. A lossless portable archive
retains all twelve canonical CAMB references; preflight validates those
arrays and their resolved physical inputs rather than expecting different
CAMB builds to reproduce an identical floating-point serialization.

A current LCDM native-history component comparison completed in 55.684
seconds. The main temperature/polarization/lensing source errors were below
0.4%; the small E quadrupole alone had a 1.24% relative difference. This is
component evidence, not angular parity. The ordinary unmodified TT/TE/EE
request at ell 2, 20 and 100 was interrupted after more than 36 minutes,
still in adaptive evolution. It produced no accepted angular spectrum.
Subsequent profiling found that the old initial-density proposal forced
unrelated background, native and source resolutions to grow together. That
proposal is removed. Native refinements now obey their phase criteria at
every level and share meshes within deterministic wave cohorts. Compatible
schedule batching preserves each mode's minimum subdivisions and limits
both total and per-interval extra work. The singleton executor uses the
measured faster equivalent scalar-row kernel. Independent validation remains
required. Already excessive observable-axis bounds now reject before the
separate doubled-k calculation; final acceptance still includes that
independent calculation when the preliminary bounds permit it.

A later ordinary diagnostic retained actual projected candidates at ell
2, 20 and 100. Its TT ratios to CAMB were approximately 0.980, 0.962 and
0.681; doubling the k grid left the last ratio effectively unchanged.
The actual upper wave number was 0.014965389806815388 inverse Mpc.
Independently truncating CAMB's transfer integral at that same endpoint
retained about 0.669 of its TT power near ell 100, while TE and EE retained
0.932 and 0.982. This isolates omitted high-k radial tails as a material
physical-domain defect. Increasing density inside the truncated domain
cannot repair missing support. This is diagnostic evidence from unaccepted
calculations, not a passing angular row.

Before expanding the matrix, repair physical-domain planning and validate
source sampling independently from the denser angular quadrature. Merely
checking the endpoint against the planner's own projection heuristic does
not measure omitted power. The older optional source-interpolation path
does not provide the independent interpolation evidence required here;
enabling it alone cannot establish fidelity. Ordinary low/full request
consistency, actual tail convergence and reasonable measured costs remain
open. Slice Seven therefore remains in progress.

### Source, angular and metric repairs (2026-11-08)

The ordinary planner now retains its full proposed k domain and separates
independently evolved native source meshes from angular-k quadrature.
Sources, rather than oscillatory transfers, are interpolated onto a common
angular grid. Separate nested angular and native-k calculations retain their
actual spectra and error bounds. Saved source times are independent of the
radial phase grid; freshly reevaluated native-time sources check that the
saved representation has not missed oscillations or a signal between knots.
Source promotion must strictly enlarge its actual representation while
preserving native evolution, background and radial resolution. The outer
k comparison must preserve the larger measured native-source bound, including
axes present only in its finer calculation.

An ordinary full-domain probe exposed overflow at k approximately 0.0371
inverse Mpc and eta approximately 10485 Mpc. The generated energy-only metric
equation introduces a k-squared/H expansion-time stiffness. Its owning
materializer now combines the equivalent Einstein energy and momentum
equations using dimensionally matched horizon weights. Both constraints
remain independently audited. Manufactured horizon limits, the scalar
correctness reference and gauge regressions check the formulation; these
checks do not certify its final angular spectra.

The pilot selector previously could keep splitting an already adjacent pair
of indices on an uneven wave grid. It now chooses only refinable gaps.
Scheduled physical stage contexts are stored as compact columns instead of
one dictionary per microstep. Evicting transient caches leaves future
precomputed values intact, and momentum lookups use their actual stage key.
The scalar RHS avoids singleton array allocation without changing equations,
collision stages or RK schedules. Focused storage, evolution and equation
checks passed (109 tests in 198.064 seconds), as did 81 angular, planning and
budget tests in 61.041 seconds. Source/axis repairs have their own regressions.
The ordinary diagnostic retained at
`ordinary-preflight/20261108T173531Z/report.json` was interrupted after
1383.238 seconds while still preparing independent native references. It
produced no accepted angular spectrum. There is no accepted full-window
physical case from these repairs yet.

On 2026-11-09, projection source-time interpolation was moved before the
k interpolation when its working representation fits the memory budget.
The streamed route remains available for larger representations. Independent
manufactured tests compare both routes, including signed sources, coarse radial
quadrature and propagated uncertainty. In one synthetic 2,000-node benchmark,
interpolation took 0.039 seconds rather than 0.449 seconds; this is not a
measurement of total scientific-acceptance runtime or evidence of parity.

The completion product chain now identifies the numerical spectrum actually
returned after refinement. Its named quadratures must match that projection's
wave grid, transfer components, primordial weighting and spectra on reload;
a later refinement cannot replace the returned result by event order. Tests
also retain the actual radial time, distance and weights, and reject rehashed
unrelated arrays and inconsistent operators. This repairs the
product linkage only: independent domain and axis evidence, consumer/graph
verification and the actual accepted cases remain open.
Measured-axis assessment now also requires retained base and refined spectra
on distinct effective grids and recomputes their discrepancy. This rejects
metadata-only or understated error claims; it does not supply the missing
physical calculations or validate an unmeasured domain bound. Declared
bounds cannot satisfy the assessment until an independent verifier for their
derivation and inputs is implemented.

The named-point runner screens sampled late electron-fraction histories
against CAMB before evolving perturbations. Its two background resolutions
and sampled histories are retained; a passing screen is not a physical
matching certificate. The initial massive-neutrino, wCDM and w0wa models
declare collapse-source reionization while their frozen CAMB references use
tanh. Representative background comparisons found maximum absolute electron
fraction differences of about 0.148. The physics and independent reference
must be matched before those cases can establish parity.
The wCDM initial point also declares photon density 0.000055 while its
2.7255 K CAMB reference resolves approximately 0.000043964; its expansion
rates differ by about 1.36% at redshift 1100. The named-point runner now
checks this physical input before the reionization screen or a full solve.
The mismatch must be resolved without changing the declared physics silently.
The existing declarations already allow independent photon density and
temperature, and the background resolver retains the declared density. A
focused model-adapter check varies that density at fixed temperature in all
three models and checks that the declared expansion responds. Matching the
independent reference does not require a model-convention change.

Before closure, finish actual physical k-domain/tail verification, complete
the ordinary full-window comparisons, and supply independently verified axis,
graph, consumer and reload evidence for all twelve comparable points. A
corrected proposal, a component pass or an interrupted ordinary probe must
not be recorded as that closure.

Durable investigation artifacts live below the configured output root's
`ccmbs-acceptance/completion-evidence/` directory, including
`native-components/current-lcdm-20261108T081437Z.json`, the preflight attempts
and the ordinary probe interruption record. Scientific acceptance remains
explicit and outside ordinary discovery and `devcovenant run`.

Focused prerequisite verification passed: 30 tests in 2.225 seconds. The
exact selection is:

```bash
source .venv/bin/activate
completion_test_owner=tests.copernican.lib.likelihoods.cmb
python -m unittest -q \
  "${completion_test_owner}.test_evidence_assets" \
  "${completion_test_owner}.test_diagnostics.CompletionContractTestCase" \
  "${completion_test_owner}.test_diagnostics.CompletionPersistenceTestCase" \
  "${completion_test_owner}.test_diagnostics.CompletionDependencyTestCase" \
  tests.project.lib.test_scientific_acceptance
```

**Owners:** extracted physics/numerical owners for residual defects, existing
CAMB fixtures, diagnostics, acceptance runner, graph tests, and readers.

**Physical prerequisites:** Before expensive case execution, reproduce and
resolve the applicable radiation and neutrino normalization, mass-limit,
curved-distance, and declared parameter-propagation findings above. Test
cross-route parameter responses and relevant physical domains with independent
expectations. Match each independent reference to the same actual physics
without silently replacing a declared law. CAMB in Copernican remains stock.
For nonstandard physical inputs, the human authorized an experimental CAMB
copy under `/tmp`; label its results separately from stock CAMB and record its
source identity, physical changes, build and inputs. Check its standard limit
against stock CAMB and its changed histories independently before trusting
its spectra. A cheap preflight can reject an inconsistent point, but cannot
certify physical parity.

The human approved an explicit transverse-geometry convention on 2026-11-10.
Models can declare FLRW curvature or a transverse-distance expression; wCDM
and w0wa declare FLRW geometry. Independent signed-curvature tests cover their
BAO and SNe distance helpers. This repair does not resolve the other physical
prerequisites or establish angular acceptance.
The q-resolved background now receives declared `model_parameters` as well
as `param_map`, preserving the latter's precedence as in hierarchy evolution.
A renamed phase-space temperature parameter is checked against the equivalent
literal declaration and a changed value. The human also approved an explicit
relativistic-density normalization. LCDM+Mnu, wCDM and w0wa now specify the
zero-mass q amplitude from their declared radiation and derive rest density
and cold-matter normalization from the same Fermi-Dirac moments. Independent
moment tests and the LCDM+Mnu zero-mass limit check this change. Matched CAMB
physical histories and affected reference identities required review.
The frozen initial LCDM+Mnu reference has `omnuh2=0.002684131415074082`;
the revised declaration resolves `0.0033249223708688874`. Both wCDM and w0wa
initial references have `omnuh2=0.0006441915396177796`, while their revised
declarations resolve `0.0007979813690085331`. Their complementary cold-matter
inputs also change. These are physical identity changes, not permission to
relabel the old CAMB arrays as matched. Standard CAMB's photon density and
reionization differences motivated the independent matching reference
described below; the affected cases still require actual parity comparisons.
The explicit completion preflight rejected the first stale LCDM+Mnu reference
in 133.004 seconds without running CCMBS. It now verifies artifact integrity
separately from physical-input identity and records the old and current
parameter values in the typed failure. This is an early diagnostic result,
not a matched reference or accepted scientific case.
With the revised wCDM initial point, a bounded screen found declared
`Omega_gamma=0.000055` versus standard CAMB's `0.00004396400582895195`
(25.1% relative difference). The sampled late ionization screen found a
12.7% maximum difference normalized to the reference peak, with 0.17%
between its two background resolutions. These are diagnostic screens, not
complete histories or permission to change the declared theory or reference.
The bounded `test_lcdm_mnu_declared_surfaces_are_finite` exercised the actual
revised hierarchy and projection in 151.228 seconds on this Intel host; it
used eight evolved modes and 19 multipoles. Its finite diagnostic output is
not an ordinary-route or independent-parity acceptance.

The prior distance and CMB expansion histories differed at redshift 1100 by
about 0.56% for LCDM+Mnu and 0.15% for wCDM and w0wa at their initial points.
The human approved extending the model convention with an explicit
`sound_horizon_redshift` expression. These three models now select their
declared CMB background for distance and ruler calculations, retain `z_rec`
as the recombination-ruler endpoint, and resolve the BAO drag epoch from the
same atomic background. This does not establish their full physical parity.

### Temporary experimental reference investigation (2026-11-10)

The authorized temporary CAMB 1.6.0 copy accepts an independent photon density
and externally integrated recombination and collapse-reionization histories.
Its neutrino radiation uses that photon normalization; an independent
Fermi-Dirac energy integral supplies the present total massive density. With
the experimental inputs absent, its H(z), electron fraction, and all raw
unlensed, lensed and lens-potential arrays through ell 2500 matched the stock
CAMB build exactly at one tested standard point. This is a standard-limit
check, not a proof of every possible experimental configuration.

For the revised wCDM initial point, sampled expansion agreed to 2.9e-8
relative, total neutrino density to 8.9e-6, and matter temperature to 1.6e-5.
The independent recombination and collapse integrations and temporary CAMB
histories differed from the native electron fraction by at most 0.00132
absolute on the sampled grid. These are component checks; they do not certify
the spectra. Successively refined temporary reference calculations still show
changes in low-ell EE and TE. Resolve and retain reference refinement evidence
before freezing or accepting any affected spectrum. Existing stock reference
arrays retain their original identities.
The temporary source's natural-spline interpolation of the first spherical
Bessel cell produced a spurious small-argument contribution when late
polarization remained nonzero near the observer. Evaluating the same spherical
Bessel function directly in that cell reduced the largest sampled raw-surface
change from 6001 to 12001 reionization nodes to about 2.1e-5 of its surface
scale for the checked wCDM point. Stock-mode behavior remains separately
checked; repeat the physical and refinement checks for every reference case.

The previous wCDM and w0wa declarations used a smooth dark-energy background
without perturbation states. A representative w=-0.9 diagnostic changed
low-ell TT by about 11% when CAMB's dark-energy stress was disabled. The
human authorized a conserved PPF closure, explicitly selected in these models
and absent from theories that do not declare it. Its Gamma equation and
Einstein density and momentum sources use the zero large-scale relative
momentum prescription of Fang, Hu and Lewis (2008). PPF is an approximation,
not an assertion about every possible dark-energy theory. Independent PPF
history, conservation, crossing, curvature and full-spectrum comparisons
remain necessary before this physical change is accepted.
An independent stock-CAMB PPF history fixture now checks the compiled Gamma,
density and momentum relations at 16 points, including either side of a
phantom-divide crossing. Gamma derivatives are independently estimated from
nearby CAMB times. The check exposed and corrected a factor-of-three error
in the momentum denominator. These local relations do not establish coupled
CCMBS history or spectrum parity.
For the w0wa initial point, the refreshed temporary PPF and previous
no-stress CAMB references agree exactly on every dense raw surface in their
shared w=-1, wa=0 limit. This checks that limit only.
The stiff PPF relaxation now uses exponential integration for eligible
batched modes and retains fully coupled BDF for the scalar fallback. In one
bounded wCDM solve, batched and BDF TT, TE and EE differed by at most
3.8e-5, 8.2e-6 and 2.7e-6 respectively when each difference was normalized
by its surface peak. The batched solve took 119 seconds and BDF 352 seconds
on this host. This comparison does not establish full-window accuracy or
independent spectral parity.

The nine affected physical points now have separately identified experimental
references. Their archived coarse and fine calculations retain all multipoles
from 2 through 2500, independently integrated input tables, background samples,
source/build hashes and generator scripts. Every original required multipole
remains in its comparison window; feature windows are also recalculated for
the changed physical inputs. The original stock arrays remain in the archive.
The reference comparator charges the measured coarse/fine discrepancy against
the unchanged scientific allowance. The human authorized a temporary
`handoff/` package containing the modified CAMB source, its generators and
reference inputs for transfer to another computer. The normal Copernican
dependency remains stock CAMB; see `handoff/HANDOFF.md` for recovery and
provenance checks. These calculations do not establish CCMBS parity. The five
wCDM and w0wa references now select
stock CAMB's PPF perturbation closure in the temporary input-matched build;
their superseded no-stress reference arrays remain archived separately.
Before the later PPF declaration change, the explicit 23-case completion
preflight passed in 118.497 seconds on this
host. It verified reference and physical identities without a CCMBS solve;
this is not scientific acceptance.
After the PPF declaration and reference changes, the same preflight passed
in 135.585 seconds before the subsequent integration changes. It likewise
did not run or accept a CCMBS spectrum.

### Independent reference support investigation (2026-11-12)

On the new arm64 machine, stock CAMB reproduced the frozen initial LCDM
reference within the existing rebuild envelope. Increasing its
`max_eta_k` from 7,375 to 14,750 changed raw PP at ell 2500 by 17.48%
relative to the finer calculation; 14,750 to 29,500 changed it by 2.20%.
The next changes, 29,500 to 59,000 and 59,000 to 118,000, were 0.217%
and 0.0199%, respectively. These are CAMB-only numerical diagnostics,
not CCMBS acceptance or proof of support for another declaration.
For ell 2500, independently integrating the sampled CAMB lensing transfer
through k=0.407 retained about 48.5% of its sampled integral through
k=1.242 inverse Mpc. That diagnostic neither verifies CAMB's internal
quadrature nor bounds the remaining contribution above the sampled endpoint.

An input-matched temporary wCDM reference changed raw PP at ell 2500 by
18.95% between the frozen setting and `max_eta_k=118000`. Its retained
input-table comparison at 118,000 and its independent 59,000-to-118,000
support comparison together passed the existing reference error budget.
Across nine input-matched points, the same combined check rejected the
`w0wa` `wa_plus_02` EP surface. At ell 50, the 59,000-to-118,000
support change alone was 2.54 times the existing numerical allowance.
The subsequent 118,000-to-236,000 and 236,000-to-472,000 support
comparisons passed across that point's frozen surfaces and multipoles. At
236,000, the combined independent input-table and 118,000-to-236,000
support comparison passed for all nine input-matched points. The three
stock-CAMB points also passed that support comparison. The independently
regenerated candidates now own the completion references, with the original
archive preserved byte-for-byte. One input-matched point's independent
neutrino density differed by two floating-point units across machines; its
new calculations use the exact frozen density. All frozen physical inputs,
windows, cases and tolerances are unchanged. Independent production-domain
evidence remains required before scientific acceptance. Runtime endpoint
checks now report this domain as unresolved instead of calling the planner's
own endpoint heuristic a measured tail bound.
The named-point report distinguishes a completed production solve from
numerical acceptance while independent completion axes remain unverified.

A full-surface numerical-budget probe reproduced a missing BB threshold;
TP and EP were also absent from the production refinement inventory. The
planner and convergence checks now retain these surfaces with the existing
0.5% numerical budget. Cross refinements use their matching auto spectra,
including component-specific autos, and subset requests retain declared
normalization inputs. This repairs numerical routing, not physical parity.

The low-ell ordinary LCDM background failed when BDF reached the discontinuous
hydrogen escape switch at ionization fraction 0.985. The atomic integrator now
locates that transition and restarts from the same state on the other exact
branch, including reverse crossings. A finer background also exposed loss of
precision in the almost fully ionized initial relaxation. Evolving the neutral
fraction with elapsed logarithmic time preserves the same atomic equations
without changing tolerances. Both reproduced failures pass; against the
earlier full-plan history, the largest hydrogen and helium absolute changes
were 6.5e-8 and 1.7e-8. This is a thermal component check, not matched
angular acceptance.

The comparator now adds supplied input-sampling and k-support reference
errors, preventing opposite-signed changes from cancelling. Reference helpers
validate the preserved candidates, source identities and previous archive.
Fixed-history LCDM source probes at k=0.2 and k=0.4 retained all 306 native
state histories and reevaluated sources on 5,143 and 10,286 time samples.
Their largest peak-scaled discrepancies were 0.000537 and 0.000242,
respectively, for the ISW source. Under concurrent load, the k=0.4 probe
took 252.6 seconds. A further extended-domain probe at k=0.8 completed in
515.2 seconds for one native history; it did not compare a refined history
or establish a spectrum error. These modes do not give an observable error
bound or a practical full-window timing. Raw products are
retained under `ccmbs-acceptance/completion-evidence/` in the configured
output root, in `domain-probe-20261112T173431Z/`.

Compatible generated, kinetic and final-accuracy mode batches now split at
intervals with differing subdivision requirements and rejoin on the shared
mesh. Every split mode retains its own schedule. Other diagnostic graphs
retain their earlier grouping. Numerical limits, collision behavior,
relaxation and independent acceptance checks remain in force. The full-window
physical domain and matched acceptance remain open.

For the LCDM high-k pair at 0.79 and 0.8 per Mpc, independently evolved
histories and eight source arrays per mode matched the split result exactly.
The measured separate runs took 1,023.0 seconds and the shared run took
414.8 seconds, including source preparation. This is a two-mode diagnostic,
not an end-to-end speed estimate. A real ordinary LCDM TT request at ell 2
was stopped after 1,197.8 seconds. Its first two evolution refinements
reported relative errors of 0.0100083 and 0.0104218 against the unchanged
0.01 target; a third attempt had started. It returned no spectrum, so the
ordinary request's completion and full-window practicality remain unresolved.
The complete histories and measurement records are retained in
`ccmbs-acceptance/completion-evidence/production-split-retest-20261113/`
under the configured output root.

The first ordinary evolution failure was isolated to the low-k ISW source
at k=1e-6 per Mpc and eta=271.63 Mpc. Its error decreased from 0.0100083
to 0.00632623 after the ordinary evolution promotion. The second failure was
the k=0.3 photon hierarchy state `theta_gamma26` at eta=345.79 Mpc. Its
0.0104218 error is also present at common native nodes, and decreased to
0.00606284 after the next promotion. These isolated histories are not a
whole-request convergence result. Native pilot validation now checks the
central and endpoint modes first, preserving all selected checks while
avoiding unrelated high-k work before an endpoint rejection. Raw diagnostic
histories are retained under the output root's
`ccmbs-acceptance/completion-evidence/` in
`evolution-investigation-isolated-20261113/`,
`evolution-second-tier-20261113/` and `evolution-third-tier-20261113/`.

The subsequent ordinary ell 2 request also promoted hierarchy depth after
measured errors of 0.04492, 0.0472409 and 0.0127818. During its 16-mode
native-history resampling, the process reached a 13.2 GiB peak footprint on
an 8 GiB machine and was interrupted after 10,331 seconds without a result.
Native-state interpolation now works in bounded column blocks without
changing the individual splines. On a retained physical 119,441-by-306
history, the previous and blocked outputs were bit-for-bit equal. One local
run measured 7.90 versus 1.39 seconds and 2.10 versus 0.74 GB peak RSS.
This isolated comparison does not establish end-to-end runtime or physical
acceptance. Its retained data and script are under the output root's
`ccmbs-acceptance/completion-evidence/history-interpolation-20261113/`.

**Work:**

1. Extend the existing runner to execute and persist named frozen cases and
   their complete windows. Resolve sparse-only handoff and completion-contract
   differences in that owner. Validate exact requests and references before
   expensive execution; persist each attempt so unaffected work can resume.
   Before relying on resume, implement and test physical/reference/numerical
   dependency identities, payload validation and durable readback after
   producer exit. Reject stale/missing/tampered cases and distinguish whole
   checkout provenance from reusable product dependencies. Do not defer
   these prerequisites to Slice Ten or relabel old payload identities.
2. Execute massless LCDM first through the ordinary route without numerical
   overrides. Require quantitative TT/TE/EE raw/public parity, acoustic
   locations/amplitudes, TE signs/zeros, damping, numerical acceptance, and
   request-subset consistency. Repair first divergences in their owner.
3. Execute fixed Planck2018ref next, with its actual massive-neutrino contract
   and matched physical histories. Keep the two models' curves and identities
   distinct. Extend to the massive-neutrino and dark-energy response points,
   amplitude response, zero/nonzero mass continuity, and common limits.
4. Compare every applicable declared surface, including PP/TP/EP, BB, lensing,
   sector totals, and lensed products. Retain physical zeros with reasons,
   cross signs, covariance bounds, and exact C/D conventions. A successful
   TT/TE/EE row does not certify other declared products.
5. Feed each accepted execution's arrays into real graph, likelihood/export,
   and repeat-cache assertions without separate cold solves per assertion.
   Keep independent observations for plumbing, and persist actual artifacts
   beyond producer exit and ordinary temporary-directory cleanup.

**Focused owners:** `tests.project.lib.scientific_acceptance`,
`test_camb_reference`, `test_ccmbs_production_graph`, CMB diagnostics tests,
public CMB tests, and direct regressions for every repaired owner.

**Closure:** all twelve comparable physical points have actual accepted
matched comparisons for their required surfaces/windows. LCDM and Planck
have durable quantitative ordinary-route graphs. Independent numerical axes,
physical matching, raw products, and reload verification pass. Commands,
mocked reports, and accepted CAMB-versus-CAMB rows cannot close this slice.

## Slice Eight - reconcile all bundled theories and model convention

**Status:** pending. **Entry:** Slice Seven's matched physical acceptance
passes. Corrections discovered here that invalidate earlier evidence require
selective revalidation before this slice closes.

**Owners:** bundled model declarations and their theory sources; model
validator, compiler and adapter; background, species and perturbation owners;
SNe/BAO/CMB distance and sound-horizon paths; model templates and mirrors;
existing focused tests, diagnostics and retained evidence.

**Work:**

1. Inventory all ten bundled models individually: equations, assumptions,
   sampled and fixed parameters, units, domains, species and distributions,
   interactions, gauges, initial/boundary conditions, physical limits and
   observables. Map each equation and parameter to its implementation and
   applicable independent derivation or reference. Identify unsupported,
   missing or ambiguous mathematics instead of filling it with LCDM defaults.
2. Trace each shared quantity and parameter through background, SNe, BAO and
   CMB routes. Independently check expansion, curvature and distances, sound
   horizon and drag/recombination endpoints, densities, temperatures,
   neutrino mass limits, conservation, and response across representative
   physical and boundary points. Respect intentional theory-specific
   differences when explicitly justified; route agreement does not prove
   physics.
3. Resolve each investigation finding above, including QAUC radiation and
   recombination, QRSF normalization, TOG temporal and early limits, TORG
   radiation and sound speed, and USMF2 dynamics and constraints. Check all
   perturbation equations and their source, gauge and initial-condition wiring.
   Correct model declarations only where the model's own intended mathematics
   requires it; correct shared implementation at its owner. Make valid
   domains explicit without arbitrary clipping or a common thermal law.
4. Audit and repair name-dependent behavior, parameter propagation through
   phase-space backgrounds and evolution, dependencies and caches. Include
   equivalent consistently renamed declarations, fixed versus sampled model
   parameters, parameter changes and independent expected responses. Verify
   that all active declarations use their own equations and that failures
   distinguish invalid input from missing engine capability.
5. Review the complete model convention, including primordial spectra, and
   the canonical template and its package mirror against actual capability.
   Correct misleading template examples and document supported theory inputs
   and limitations. If required physics cannot be expressed without changing
   the model convention, stop and present the proposed contract amendment to
   the human for an explicit decision before implementing that change.
6. For each model retain an evidence and disposition record identifying the
   tested equations, domain and parameter responses, independent expectations,
   corrections, unsupported capabilities and unresolved questions. Require
   reproducible focused tests for each repair and relevant negative controls.
   Use bounded checks before expensive acceptance; share setup and exact
   products when valid without weakening independent or cold evidence.
7. Rerun affected physical and numerical acceptance after model or engine
   repairs, retaining unaffected products only under verified dependency
   identities. Keep scientific acceptance explicit and outside ordinary
   unittest discovery and `devcovenant run`; report actual measured cost.

**Closure:** all ten models have complete theory-specific equation and
parameter disposition, independent applicable checks, coherent shared routes,
resolved identified defects, and current affected acceptance evidence. No
model passes merely by loading, producing finite arrays, or agreeing with a
route sharing the same error. Convention limitations and decisions are
recorded honestly; unresolved required physics prevents closure.

## Slice Nine - demonstrate universal declarations and active sectors

**Status:** pending. **Entry:** Slice Eight model and convention review closes.

**Owners:** validator/compiler/adapter, generic background/hierarchy/source
and projection owners, corpus diagnostics, and existing declaration fixtures.

**Work:**

1. Execute the five non-CAMB bundled theories using their own equations and
   named invariants. Reuse comparable accepted products only under complete
   current dependency identity. Every required bundled row remains present.
2. Execute the six auxiliary cases: unrelated names, changed recombination
   and opacity, extra physical state/interaction, and nonzero vector, tensor,
   and lensing. Verify conservation, initial/boundary conditions, independent
   analytic/manufactured limits, physical support, and refined output.
3. Repair valid grammar/compiler/runtime gaps generically. Do not supply
   missing model mathematics, compare a novel theory with borrowed LCDM
   spectra, manufacture a zero, or classify unfamiliar valid physics as
   unavailable. Keep malformed/singular mathematics negative tests separate.
4. Verify declaration/parameter dependency separation, changed rates and
   distributions, nonstandard clocks, gauge/source/kernel routing, scalar
   versus batch ordering, failure isolation, and cross-theory cache identity.
5. Consume the per-model equation and disposition evidence from Slice Eight;
   verify independent parameter responses and equivalent renamed declarations.
   The 23 cases do not excuse unresolved model or convention defects.
6. Preserve all applicable raw/public/sector/lensed surfaces and numerical
   axes. Document the demonstrated grammar and tested domain honestly:
   representative coverage supports a general engine, not a theorem that
   arbitrary mathematical systems are well posed or numerically tractable.

**Focused owners:** model validator/coder/adapter and perturbation-contract
modules, runtime source/sector/projection tests, contract audits, diagnostics,
and the existing completion matrix execution/readback paths.

**Closure:** all 23 required physical/auxiliary cases have complete accepted
current evidence, with meaningful nonzero sector execution and no unresolved
engine capability defect. New complete declarations retain automatic
numerical enforcement; successful renaming alone is insufficient.

## Slice Ten - close application integration and final readiness

**Status:** pending. **Entry:** accepted forward physics and universal cases.

**Owners:** CMB API/likelihood/cache boundaries, both samplers, dataset parser
and registry, shared executor/pipeline, GUI/CLI, outputs, evidence, and docs.

**Work:**

1. Remove unconditional `joint_mcmc` convergence deferral. Every proposal
   obtains numerical acceptance or reuses a certificate for its exact
   dependency identity. Verify real forward/proposal and scalar/batch
   equivalence on a small sequence; no long chain is needed for this proof.
2. Preserve domain rejection versus engine/numerical failure and incomplete
   cancellation/timeout. Verify worker and serial paths, partial outputs,
   manifest state, and exported success cannot turn inability to compute into
   an ordinary rejected posterior or a successful incomplete inference.
3. Make Planck spectrum rows, full covariance/cross blocks, likelihood
   selection, diagnostics, graphs, and CSVs agree. Preserve table ordering and
   repeated/noncontiguous ell semantics. Test with small independent data and
   separate real parser/hash checks; do not alter observational tables.
4. Preserve independent SNe intercept treatment and BAO drag-ruler evaluation
   with CMB unavailable. Keep component failure visible and test both sampler
   backends through the actual shared pipeline. Reuse accepted physical
   products for broad output tests with explicit tested identities.
5. Verify fixed Planck evaluation versus free LCDM sampling, priors/transforms,
   model role labels, progress, GUI worker dispatch, summary/NetCDF/CSV/plot
   products, and lifecycle outcomes. Do not describe fixed traces as sampled
   evidence or assume a validation filename implies the selected model.
6. Extend Slice Seven's validated physical-product identity/readback to
   application comparisons, consumers and rendering invalidation. A pure
   rendering change must not trigger fresh unchanged physical evolution.
   Assemble one final current manifest; rerun affected physical acceptance
   after implementation changes, while retaining verified unaffected work.
   Reopen every raw graph/history/refinement after producer exit and cleanup.
7. Measure full ordinary discovery, affected exact acceptance, nearby proposal
   work, memory, and cold/warm reuse against the cost contract. Resolve
   remaining bottlenecks without reducing accuracy, products, or coverage.
8. Audit code, docs, comments/docstrings, tests, config, managed assets,
   mirrors, consistency, performance, and architecture against this roadmap.
   Reconcile stale numerical recipes, historical slice claims, reference
   descriptions, and documentation audiences through their owning sources.
   Record the human's successful full workflow and required gate evidence.

**Focused owners:** sampler/public CMB tests, SNe/BAO/isolation tests, real
pipeline/executor/worker tests, dataset parsing, comparison/plot/export tests,
persistence/tamper tests, and all numerical cases invalidated by repairs.

**Closure:** inference and application consumers share the accepted numerical
contract, correct datasets and model roles, explicit failures, coherent
outputs, practical cost, and durable current evidence. The complete audit
finds no unresolved requirement; green workflow checks accompany that result
and do not substitute for it.

## Slice Eleven - prepare the ordinary LCDM/Planck 5/10 demonstration

**Status:** pending. **Entry:** final engine/application readiness accepted.

**Owners:** existing manifests/configuration, comparison validation, launcher,
validation documentation, bounded application tests, and final evidence.

**Work:**

1. Prepare a concrete supported configuration for `model_lcdm.yml` control and
   `model_ref_planck2018.yml` fixed test, CCMBS, seed, dataset identities and
   hashes, worker/walker settings, output location, and 5 burn-in/10 production
   steps. Use the human's actual configured observational choices; obtain
   missing choices rather than inventing them or silently using TORG.
2. Preserve fixed reference semantics. The free model samples; the reference
   follows its ordinary fixed evaluation path. Include initialization and all
   walker/proposal evaluations when estimating runtime; 15 iterations do not
   mean 15 forward solves. Base estimates on measured accepted work.
3. Validate configuration, model/data loading, parser trust, dispatch, and
   output contracts without starting the human's observational comparison.
   Prove that the preflight cannot start that solve. Existing bounded
   integration tests may consume accepted products and controlled data.
4. Record the exact verified CLI launch command, equivalent GUI selections,
   configuration path, prerequisites, expected output paths, and measured
   runtime estimate. Do not invent a dry-run flag or call preflight execution.
5. State expected observations: two correctly labelled theory curves, complete
   requested spectra, coherent SNe/BAO/CMB summaries, exported canonical
   arrays, numerical/source provenance, and honest complete/incomplete state.
   Define missing curves, stale results, unreported failures, or unexplained
   spikes as failures for follow-up, not a completed demonstration.
6. Hand off the already accepted engine separately from the unexecuted
   demonstration. Launch it only when the human explicitly instructs it.
   Longer inference/scientific campaigns and subsequent polish remain human
   work; no unresolved bounded engine acceptance is deferred to those runs.

**Closure:** the final accepted evidence remains current; configuration and
launch instructions are concrete and validated; the only pending action is
the human's explicit launch of the short observational demonstration.

## Final completion checklist

CCMBS and the application handoff are complete under this roadmap only when:

* independent inexpensive tests catch the demonstrated physics and
  application defects, and ordinary discovery remains meaningfully physical;
* every comparable point has actual matched raw/public CAMB parity and
  quantitative wave/damping evidence through the ordinary engine;
* every bundled model has a complete equation, domain and parameter review,
  independent applicable evidence, and resolved cross-route discrepancies;
* every bundled/auxiliary declaration and nonzero required sector has
  complete theory-faithful accepted output, without hidden substitutions;
* solver and convention limitations are resolved or explicitly documented,
  with any necessary convention changes approved by the human;
* automatic engine planning meets the combined observable numerical budget
  with measured refinement or validated bounds over its declared domain;
* execution and the development suite have reasonable measured costs,
  with independent correctness decisions and informative work accounting;
  identity-safe reuse preserves necessary cold proof, and no costly job is
  repeated merely to test another consumer of identical products;
* samplers, likelihoods, GUI/CLI, manifests, and all result consumers share
  accepted numerical products and correct complete/incomplete semantics;
* retained source/reference identities, raw/refined payloads, graphs, and
  decisions survive process exit and cleanup and reject tampering/staleness;
* the complete repository review, documentation/mirror reconciliation,
  focused acceptance, human full workflow, and required gates are successful;
* the ordinary LCDM/Planck2018ref 5/10 configuration and exact launch handoff
  are ready, with the demonstration honestly recorded as not yet run.

The final report may then state that CCMBS implementation and bounded engine
acceptance are complete and that the short LCDM/Planck2018ref observational
comparison is ready for the human to launch. It must not claim a converged
posterior from ten production steps, universal proof for all mathematics, or
execution of a demonstration that has not run.
