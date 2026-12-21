# Development Plan
**Doc ID:** PLAN
**Doc Type:** plan
**Project Version:** 12.0.26
**Project Stage:** stable
**Maintenance Stance:** active
**Compatibility Policy:** forward-only
**Versioning Mode:** versioned
**Last Updated:** 2026-12-21
**DevCovenant Version:** 1.0.1b6

<!-- DEVCOV:BEGIN -->
This opening section is managed by DevCovenant.
Use `PLAN.md` to track active implementation work below this block.
<!-- DEVCOV:END -->

## Overview

**Goal:** Complete CCMBS as Copernican's ordinary CMB engine for complete
physics expressible by its declaration grammar. Independently validate the
numerics and matched physical outputs, then complete the surrounding
SNe/BAO/CMB application and its reproducible evidence.

Slices One through Five are complete. Slice Six is open: a full workflow
passed on 2026-11-08, but ordinary angular requests remain impractical and
numerical acceptance is unresolved. Slice Seven is in progress but has not
established full-window CAMB parity. Slices Eight through Eleven are pending.
Component checks, preflight, a green gate and finite arrays are not scientific
acceptance.

The approved next work is an execution redesign that limits resource use,
streams only the products actually needed and investigates integration
speed, while preserving the general declared-physics contract and every
scientific requirement below. Do not start another completion matrix until
its numerical and practical prerequisites are demonstrated.

The final demonstration compares free LCDM with fixed Planck2018ref using
**5 burn-in and 10 production steps**. Each CCMBS point is compared with its
own physically matched CAMB reference; the two models need not have identical
spectra. The human's later scientific campaigns and posterior convergence
studies remain separate from bounded engine acceptance.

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
   them. Public orchestration composes these owners. The approved
   execution redesign preserves these boundaries; do not grow another
   monolith or add a parallel certification framework.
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

## Open physical and numerical investigations

Reproduce findings against current source, identify their earliest owner and
preserve independent controls. A bounded historical measurement is a lead,
not full-window evidence or a reason to alter a theory's intended physics.

* Trace each shared expansion, distance, sound-horizon and CMB parameter.
  QAUC radiation and recombination semantics, TORG radiation domains,
  clipping and sound speed, and wCDM/w0wa curvature-distance mapping require
  theory-specific review. Audit zero-mass neutrino normalization and
  continuity. QRSF's name-dependent normalization and phase-space parameter
  propagation, TOG temporal limits, and USMF2 dynamics and constraints remain
  explicit Slice Eight obligations. Review the primordial convention; seek
  the human's decision before changing that convention.
* Preserve photon/baryon continuity, gauge/sign and regular initial-data
  invariants, the matched standard-model thermal and reionization histories,
  neutrino distributions and drag/recombination rulers. Keep independent
  collision momentum, damping, polarization and metric-constraint controls.
  The selected LCDM and Planck native background and mode/source comparisons
  close Slice Five only; they do not prove complete angular results.
* Tiny or subnormal state values can be physically significant after later
  amplification or cancellation. Preserve retained scales and exponents where
  required, signed and nonlinear controls, and interruption/restart tests.
  Raw state rounding or a scale floor alone cannot prove source accuracy.
* Same-grid agreement, local step doubling and successive refinements can
  agree while the answer is wrong. Test against analytic or independently
  evolved, tighter references and source/observable effects. Include
  oscillatory aliasing, narrow between-node features, source cancellation,
  background- and state-driven features, and model-dependent sensitivity.
  Derive or validate propagation bounds; sampled states alone do not prove
  the combined observable-error budget.
* Moving, nonlinear and switching collision or constraint manifolds require
  finite-rate and activation-transition controls. Exercise rank changes,
  projection semantics and independent references. A tangent or projection
  prototype is not a generally valid production rule without these checks.
* A sparse Jacobian assembled from unit probes can lose coefficients through
  cancellation even when two probing schemes agree. Use graph structure only
  when its assumptions are justified, retain a safe fallback, and check
  nonlinear or time-varying coefficients, subnormal amplification, malformed
  declarations and error semantics. An approximate Newton matrix is not a
  substitute for the declared physical RHS.
* Preserve exact physical, source, numerical, initial-state and checkpoint
  identities across processes and machines. Validate background
  reproducibility, cache dependencies, restart ordering, implementation and
  factor identities, and stale/corrupt checkpoints without weakening identity.
  Check scalar/batch parity, full effective support and interpolation error.
* The historical low-ell high-k tail requires independently extended support;
  denser samples over a truncated interval cannot establish its accuracy.
  Preserve peak/zero-aware cross-spectrum metrics and independent sign checks.
* The shipped Planck wide-table/covariance path, reference-manifest model
  selection, application lifecycle and output consumers remain Slice Ten
  work. Preserve actual free/fixed sampler and consumer behavior tests.

## Test workloads and practical cost

Use independent analytic and manufactured checks, bounded real physics,
ordinary discovery, and explicit frozen physical acceptance for their
respective claims. Keep scientific acceptance outside ordinary discovery and
`devcovenant run`. Share setup and verified exact products when identities
permit, but retain independent cold/refinement work and negative controls.

Record the hardware, interpreter, numerical libraries, thread settings,
cold/warm state, actual work, timing and material memory/disk use. Estimates
must identify their scope and unknown adaptive work. Historical time targets
are optimization references, not physical validity cutoffs. A user-selected
watchdog may report incomplete work; it cannot turn a timeout into rejected
physics. Unreasonable recurring cost still requires an owner-level repair.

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

Follow AGENTS.md and the active slice in the managed `.venv`. Open a gate
before edits, inspect a dirty worktree once, and preserve existing work. Run
focused tests and calculations appropriate to the authorized work, inspect
DevCovenant artifacts, repair blockers, then run:

```bash
source .venv/bin/activate && python -m devcovenant gate --verify
```

Stage each completed slice and leave the gate open. The human runs
`devcovenant run`; do not run it or close the gate without instruction. Never
commit, push, run `devcovenant check --nofix`, or launch the final
demonstration without explicit instruction for that action.

Keep concise evidence of the claims, commands, results, material costs and
remaining work. Slice closure requires its behavioral/scientific conditions
and required workflow evidence; a policy gate alone does not establish them.
Changes reopen affected evidence, while verified unaffected products may be
reused under their actual dependencies.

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
parity. The approved execution redesign retains those ownership boundaries
and verifies any replacement against the same physical contract.

## Slice Four - independent, practical development checks

**Status:** complete; the human's full workflow and gate closed on
2026-10-21. Preserve independently derived continuity, regular initial data,
gauge/sign, collision conservation/damping, polarization, projection and
unit tests, including wrong-sign, phase, spike, missing-tail and cache
negative controls. Keep the compact independent CAMB fixtures, physical
matching checks and real bounded application composition tests. These
component and application checks do not establish angular parity.

## Slice Five - physical inputs and first disagreement

**Status:** complete; the human's full workflow and closure were confirmed on
2026-10-25. Preserve matched LCDM and Planck background, thermal,
reionization, drag and recombination comparisons, regular initial data,
independent metric constraints and selected gauge/normalization-matched
state and source histories. The native component bounds include 0.02% for
expansion, 0.05% for conformal time, 0.1% for recombination electron
fraction, 0.5% for gas temperature/visibility, 2% peak-normalized mode/source
agreement and at most 0.5% independent refinement change. Keep the retained
late-ionization and drag bounds as well. These selected checks do not certify
late-time support, lensing or full angular acceptance.

## Slice Six - make automatic production planning accurate and practical

**Status:** open for ordinary angular numerical acceptance and practical cost.
The repaired full workflow passed on 2026-11-08, but that is not evidence
that a full spectrum has completed or passed the scientific contract.

A stopped frozen LCDM full-window request passed preflight but produced no
spectrum after about 111 minutes. Host free space fell by up to about 78.4 GiB;
that host-wide observation includes other activity and is not an allocation
measurement. Its temporary files and checkpoint were removed at the human's
request; compact reports remain, and there is no restart for that attempt.

One active group had 52 modes and 240,434 native time nodes. At the 306 states
observed in preceding same-case runs, a binary64 full history of that shape
would be about 28.5 GiB before checkpoints or other buffers. Current batching
bounds live RK work rather than the whole retained history; large histories
are mapped to temporary files. Additional full-size companions apply only to
eligible durable-product paths.

For context, stock CAMB 1.6.0 independently reproduced the frozen LCDM
reference C_ell and D_ell arrays for all 231 requested multipoles and eleven
surfaces in two one-thread runs of 3.588 and 3.538 seconds. The comparison
used the frozen physical inputs and reference k-support factor 32. The two
solvers' internal accuracy and certification policies differ; these timings
are neither accepted CCMBS parity nor a like-for-like accuracy speedup.

### Approved execution redesign

Proceed in this order; keep the existing declaration grammar, physical
requirements, reference fixtures, windows and tolerances unchanged.

1. **Bound actual resources.** Plan batches from the full native trajectory
   shape and account for resident arrays, mappings, eligible companions,
   checkpoint copies and other temporary products, not just live RK stages.
   Use configurable, hardware-appropriate memory and disk budgets and reserve
   available space. Verify bounded use, cleanup and clear resource failures on
   small and large budgets, including a single mode that cannot fit. A
   resource limit reports incomplete work, not invalid physics. Do not
   convert elapsed time into a hard physical acceptance criterion.
2. **Stream declared products safely.** Derive required source, gradient,
   constraint and convergence dependencies from the declared graph. Retain
   only what a consumer or independently verified numerical comparison needs;
   incrementally accumulate or spill bounded products where justified.
   Preserve boundary samples, interpolation, source gradients, per-mode
   ordering, all active sectors and required independent histories. Validate
   streamed and existing paths against independent references and negative
   controls before replacing an owner. Exact dependencies and product
   identities must continue to protect reuse and resume.
3. **Address integration speed separately.** Profile full-request work after
   storage is bounded and repair measured evolution, refinement and
   projection costs at their owners. Evaluate alternative integration or
   scheduling only against declared equations, finite-rate/transition
   controls and independent physical accuracy. Streaming alone does not prove
   a reasonable solve time, and neither a BDF choice nor CAMB's performance
   implies a safe general shortcut.
4. **Verify before the matrix.** Exercise bounded ordinary-route LCDM,
   wCDM/PPF, massive-neutrino and explicitly nonstandard declarations, with
   difficult collisions and activations, tiny states, normalization, source
   interpolation, independent numerical axes and invalid-reuse controls.
   Measure actual memory, disk, work and time across useful hardware budgets.
   Retain compact reports and only necessary evidence, plus at most the
   current validated resume point per active scope. Clean unsuccessful
   attempts by default. A hash cannot replace a required physical payload.
   Then demonstrate ordinary full-window LCDM and Planck practical cost and
   numerical closure before proceeding to Slice Seven's matched comparisons.

**Owners:** planner, adaptive/convergence controls, background, mode evolution,
projection, caches, numerical work accounting, and their direct tests.

**Work:**

1. Profile representative actual production work before another full matrix:
   compilation, background/calibration, initial data, evolution, projection,
   internal/outer refinements, diagnostics, serialization, memory, and reuse.
   Account for every repeated cold mode and distinguish counts from timings.
   Include schedule fragmentation, repeated graph preparation, collision
   work, diagnostic overhead and duplicate test solves. Profile discovery
   baselines on relevant available machines as well as forward requests.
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

**Status:** in progress; full-window physical acceptance is open. Entry
requires the accurate and practical ordinary execution established in Slice
Six. Existing preflights, component checks, diagnostic spectra and
CAMB-versus-CAMB checks do not meet that requirement.

Before expensive comparisons, validate the matched physical inputs and
reference identities, including the Planck massive-neutrino point and PPF
closure where applicable. Preserve independently extended high-k support,
all frozen windows and surfaces, the combined numerical budget, and durable
payload readback. Diagnose the first mismatch in its physical or numerical
owner; do not trade a missing tail, source or required observable for a pass.

**Work:**

1. Extend the existing runner to execute and persist named frozen cases and
   their complete windows. Resolve sparse-only handoff and completion-contract
   differences in that owner. Validate exact requests and references before
   expensive execution; retain compact attempt reports and the validated
   payloads needed to resume unaffected work.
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
