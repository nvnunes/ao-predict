# Architecture

This document is the source of truth for `ao-predict` package structure, public API
boundaries, persisted-contract ownership, and simulation and model lifecycles.

## Package Surface

`ao_predict` is the deliberate public Python API boundary.

- Re-export only supported user-facing types and entrypoints from the package
  root.
- Keep lower-level orchestration, persistence helpers, and internal wiring in
  their natural modules.
- Keep the CLI as a thin wrapper over the Python API.

## Module Boundaries

Keep one obvious owner for each major concern:

- Simulation execution belongs under `simulation/*`.
- Neutral PSF metadata, preprocessing, and EE, FWHM, and Strehl calculations
  belong to `ao_core.stats`. AO Predict selects which
  statistics to calculate and supplies them to shared result storage.
- Hybrid science-HO-PSF and NGS-HO-metric interpolation products belong to the
  direct `hybrid-ao-psf` dependency. AO Predict owns the Hybrid dataset adapter,
  not interpolation builders, files, or evaluation.
- NGS magnitude, photon-flux, and WFS photon conversions belong to
  `ao_core.photometry`. Shared physical INI values come from
  `ao_core.models.config`. AO Predict owns setup and option precedence,
  calibration choice, active-star selection, TIPTOP rounding, and runtime
  request binding.
- AO Core owns shared result fields and HDF5 I/O. AO Predict's
  `persistence/*` validates the simulation dataset, adapts its payloads to
  shared storage and manages batch status and resumption.
- Model-training data, lifecycle, and package publication belong under
  `training/*` rather than growing out of simulation or persistence modules.
- Deployable model loading, prediction, and aggregate evaluation belong under
  `prediction/*`.
- Dense-model construction, device selection, and model-package validation
  shared by training and prediction have one private package-level owner.
- Analysis read models and load composition belong under `analysis/*`.
- Generic analysis plotting belongs in `plotting`, including PSF views,
  centered PSF-core views, and interpolated metric-field views over persisted
  science coordinates.

Core concerns stay in core modules. Simulation-specific behavior stays in
subclasses or feature modules.

## TIPTOP PSF Flux

`TiptopSimulation` persists science PSFs normalized by complete sampled
propagation-plane power, before statistics or further cropping. Its statistics
hook validates this scale without crop sum-normalization. A retained crop can
therefore contain less than unit flux; SR and EE use the conserved denominator.

The adapter requests `fullFluxNormalization=True` when TIPTOP exposes that
constructor option. In this mode MASTSEL normalizes on complete propagation
and resampling support before cropping, and TIPTOP retains the scale through
LO and jitter convolution. Science pixels already represent fractions of
full-plane power. The public `ao_predict.tiptop_full_flux_denominators(runtime)`
helper returns ones for runtimes explicitly marked with that contract.

For unmarked runtimes, the helper uses retained propagation state and MASTSEL's
FFT convention: `N_prop**2 * real(OTF_system(0)) / q_eff**2`. The no-OPD branch
reduces to resampled pupil power divided by the effective averaging factor
squared. MASTSEL normalizes the telescope OTF in its separate OPD-map branch,
giving unit DC and a denominator of `N_prop**2 / q_eff**2`. Multi-wavelength PSD
padding changes the propagation size and effective oversampling per wavelength.
`skip_reshape=True` omits the averaging divisor. The simulation adapter executes
one science wavelength per dataset row.

For unmarked outputs, TIPTOP's convolution divides its input by its image sum. The adapter
restores that known scaling from retained pre-convolution HO pixels before
applying the conserved denominator. Gaussian convolution transfer functions
have unit DC. Final-image sums never define the denominator. Boundary loss
from subpixel shifting and cropping remains visible. Marked full-flux outputs
are read directly, without applying this correction a second time.

The protected `_normalize_tiptop_psfs` hook accepts raw pixels for downstream
adapters. It clips interpolation negatives only when no pixel exceeds 1e-6
and their total is at most 1e-5 of full flux; larger violations fail. Clipping
precedes persistence and never triggers crop renormalization. Stats reject
nonfinite/negative pixels, nonpositive flux, and flux above `1 + 1e-5`.

TIPTOP execution version `0.0.2` identifies this normalization. Existing
datasets retain their stored pixels and statistics and remain readable through
analysis. Execution version checks prevent resuming the prior normalization
with the new implementation; loading analysis does not execute that adapter.

## Cross-Lifecycle API Consistency

Simulation and model-training APIs should express similar problems with the
same project vocabulary and ownership pattern:

- use passive immutable public configuration objects and prepare private
  validated state at the operation boundary
- use one flat lifecycle request, one public operation, and one immutable
  result rather than exposing orchestration internals
- collect coupled input problems on a focused `ValueError` subclass with a
  public list of messages
- keep persisted-contract helpers and mutable execution state private
- choose names and field order that follow the lifecycle and match established
  AO Predict terms

New model-lifecycle behavior should reuse these patterns unless its semantics
require a deliberate difference. It should not introduce a second naming
system or a parallel abstraction for a problem already solved by another AO
Predict API.

## Physical Unit Contract

Public scientific values carry Astropy units directly. Field names describe
the quantity (`wavelength`, `zenith_angle`, `fwhm`), not its storage unit.
Physical values and scientifically dimensionless values use
`astropy.units.Quantity`; identifiers, counts, booleans, categories, and text
remain plain values. Equivalent caller units are converted to the contract's
canonical unit at preparation or execution boundaries.

The CLI expresses standalone quantities as `{value, unit}`. Numeric table and
CSV cells remain compact, with a sibling `units` mapping keyed by physical
column name. HDF5 stores quantity datasets in canonical units and records the
generic Astropy unit string in each quantity dataset's `units` attribute;
dimensionless scientific values use `1`.

`setup.ngs_magnitude_zeropoint` is a photon flux per collection area in
`photon / (m2 s)`. The magnitude conversion produces flux in the same unit;
the nominal LO-WFS subaperture area `(telescope_diameter / n_channels)^2`
converts it to an effective photon rate. Dividing by LO frame rate gives
photons per frame for TIPTOP. AO Predict uses the setup zeropoint to
convert default photon counts to magnitudes for MASTSEL and E2E-Calibrated.
For Analytical it uses the model's configured zeropoint for that conversion.
Hybrid receives active magnitudes and applies its model photometry at prediction.
Direct Hybrid callers may also supply effective photon rates to MASTSEL.
The TIPTOP adapter converts magnitudes in AO Predict.
Instrument-specific magnitude standards and calibration values are supplied
by the simulation implementation and its setup.

Simulation-owned scalar metadata declarations map each field name to its
Astropy unit. A declaration value of `None` identifies an ordinary numeric
scalar such as a count; its `/meta` dataset has no `units` attribute and loads
as a plain NumPy value. This keeps physical dimensionless quantities distinct
from nonphysical numbers.

Direct model prediction matrices are the intentional exception: their column
order and native units are already fixed by the model package, so plain matrix
values are interpreted in those units. Named prediction values use quantities,
with plain scalar values additionally accepted by `predict_one()` as
model-native values.

## Model Training Lifecycle

`ao_predict.training` owns the dense-regression training lifecycle. Its public
boundary consists of `ModelTrainingDataConfig`, `TrainModelRequest`,
`train_model()`, the training result records, and focused validation and
recovery-mismatch errors. Model construction, standardized prepared state,
partition membership, optimizer and scheduler machinery, recovery mappings,
locks, and package persistence remain private.

Training follows this ownership sequence:

1. Validate the complete request and borrow caller arrays and quantities without
   mutation or full-matrix duplication.
2. Resolve explicit validation or split complete simulations from one pool.
3. Fit population standardizers on training observations in `float64`,
   standardize physical values in `float64`, and then create owned standardized
   `float32` arrays.
4. Construct and initialize the supported dense model from a private random
   stream, then fit and validate in bounded batches.
5. Save exact recovery after each completed validation boundary.
6. Publish and independently validate the best model package, finalize the
   human log, and only then remove recovery state.

Training and prediction use the same private numerical operation: subtract and
divide in `float64`, then convert the standardized values to `float32` for the
model. Before a fresh run opens its stable training log, training verifies that
the fitted scalers satisfy the model-package representation contract and that
standardized targets reconstruct as finite, strictly positive `float32`
physical values.

The first axis of every training values array is the simulation axis. Targets
have either one value per simulation or one common second example axis. Each
feature may match the target shape or remain compact with one value per
simulation. Automatic partitioning operates only on the simulation axis;
training shuffles the resulting scalar examples.

### Training Clocks

One aligned example position supplies one feature vector and one target vector
to the model. A simulation may contribute one example or multiple related
examples. Partitioning keeps complete simulations together, while fitting
shuffles and batches the resolved example positions.

For `N` training examples and training batch size `B`, one epoch contains
`ceil(N / B)` optimizer updates. A smaller final batch uses every remaining
example and still produces one update. AO Predict does not accumulate
gradients across batches.

The lifecycle tracks several clocks because they answer different questions:

- `optimizer_updates` counts parameter updates.
- `training_examples_seen` counts examples consumed by training batches.
- `training_epochs` is `training_examples_seen / N` and may therefore be
  fractional at a validation boundary.
- `validation_checks` counts complete evaluations of the validation
  partition.

Warmup and the minimum-training eligibility gate are configured in epochs and
resolved to optimizer updates using `ceil(N / B)`. Validation cadence is
configured with `validation_check_epochs` and resolved to an example-exposure
threshold of `ceil(validation_check_epochs * N)`. AO Predict runs a validation
check after the batch that first reaches or exceeds that threshold, then resets
the validation-exposure counter. A validation check may therefore occur within
an epoch, and the final batch before a check may carry exposure slightly past
the threshold.

### Objective And Complete Validation

AO Predict fits the supported dense model with physical relative MSE. For each
strictly positive physical target, the relative residual is
`(prediction - target) / target`. The objective is the mean squared relative
residual over all evaluated examples and target elements.

The lifecycle constructs PyTorch Adam internally. Callers select the base
learning rate and coupled weight decay; AO Predict fixes `betas=(0.9, 0.999)`,
`eps=1e-8`, `amsgrad=False`, and `maximize=False`, enables `foreach` only on
CUDA, and disables fused execution. These choices belong to the supported
training lifecycle rather than to a caller-supplied optimizer plug-in.

Training batches calculate the objective needed for their optimizer update.
At a validation check, AO Predict predicts the complete validation partition
in bounded execution batches, accumulates squared relative residuals over the
complete population, and divides once. It does not average independently
calculated batch objectives or errors. Validation Error is the square root of
that complete validation objective expressed as a percentage.

Each `TrainingValidationRecord` describes one validation boundary. Its
training objective covers the training examples consumed since the preceding
check, or since fitting began for the first record. Its validation objective
and Error cover the complete validation partition. Learning-rate fields record
the value before and after scheduler processing at that boundary.

### Scheduling And Stopping

The learning-rate scheduler and early stopping use independent monitors,
threshold units, eligibility gates, and improvement references:

- Warmup increases the learning rate linearly from
  `warmup_start_fraction * base_learning_rate` to `base_learning_rate`. The
  scheduler neither acts nor accumulates patience before warmup is complete.
- The scheduler becomes eligible after warmup. It monitors validation
  objective and requires the configured relative decrease from its best
  eligible objective. `scheduler_patience_checks` names the consecutive
  unsuccessful check on which the learning rate is reduced.
- Early stopping becomes eligible only after minimum training is complete and
  the scheduler has reduced the learning rate at least once. Its first eligible
  check establishes a validation-Error reference. It then requires the
  configured absolute decrease in percentage points from the last qualifying
  reference; smaller decreases may accumulate toward that threshold.
  `early_stopping_patience_checks` names the consecutive unsuccessful check on
  which training terminates.

Every scheduled validation check, including checks during warmup or before
early stopping becomes eligible, counts toward `maximum_validation_checks`.
When early stopping and the maximum bound act on the same check, the completed
run reports early stopping as its termination reason.

A validation check applies lifecycle actions in this order:

1. Calculate and record the complete validation objective and Error.
2. Replace the best-model state when the validation objective is the lowest
   observed in the run.
3. Apply eligible scheduler processing to the validation objective.
4. Apply eligible early-stopping processing to validation Error.
5. Apply the maximum-validation-check bound.
6. Retain the complete updated recovery state.

### Model Selection And Exact Continuation

The published model is the state from the lowest validation objective, not
necessarily the final training state. Validation Error is
`100 * sqrt(validation objective)`, so both measurements select the same
validation check. AO Predict retains both to expose the squared training
objective and its percentage-error form.

Recovery state serves a different purpose from best-model selection. It
retains the current and best model states, optimizer and scheduler state,
batch order and cursor, private random streams, preprocessing, progress,
history, runtime identity, and publication state needed to continue the same
logical run. Exact continuation appends to the existing validation history and
keeps the original run identity. Terminal recovery performs no further fitting
and exists only long enough to finish model-package publication and log
finalization safely.

The [Python API guide](api.md#model-training) owns the executable usage path,
and the [training API reference](reference/training.md) owns the exact public
fields and defaults. This architecture document owns how those controls
interact across the lifecycle.

### Training Persisted Contracts

One caller-selected `model_path` owns a tightly coupled set of sibling files:

- `<model_path>.model.zip` is the immutable deployable package. It contains
  exactly `manifest.json`, `metadata.json`, and weights-only `weights.pt`.
- `<model_path>.training.log` is an output-only, append-only human record. No
  execution or loading path parses it.
- `<model_path>.recovery.pt` is transient weights-only exact-continuation
  state. It contains identity, standardized parameters, lifecycle state, and
  private random-stream state, but no source feature or target arrays.

Package and recovery formats have independent `kind` and integer `version`
contracts. Model packages are portable across supported inference runtimes;
their producer version is provenance. Exact recovery additionally requires an
exact training-runtime fingerprint and the original caller data to reproduce
the retained schema, dtype, shape, and content checksums.

Publication uses temporary siblings and atomic replacement. A private
exclusive lock covers inspection, fitting, logging, recovery replacement, and
publication for one `model_path`. `overwrite=True` authorizes replacement of
the stable derived output set but never bypasses an active lock.

## Model Prediction And Evaluation Lifecycle

`ao_predict.prediction` owns the deployed dense-model runtime. Its public
boundary consists of `load_model_predictor()`, `ModelPredictor`, and
`ModelEvaluationResult`. The loader validates one versioned model package,
reconstructs the concrete model family, moves the model and target
reconstruction state to the selected device, and returns a runtime whose public
state is read-only. Feature standardization remains private and host-side so
bounded physical-value batches can be standardized in `float64` before their
`float32` model inputs are transferred to the selected device. Raw model state,
weights, metadata mappings, and standardization state remain private.

Prediction follows this sequence:

1. Resolve a model stem or exact `.model.zip` path syntactically.
2. Validate the package manifest, member integrity, metadata, weights, and
   reconstructed dense-model state.
3. Resolve the explicit runtime device and optional process-wide CPU thread
   setting without automatic fallback.
4. Validate and bind caller feature values to the package's ordered feature
   contract.
5. Gather a bounded physical-value batch, standardize it in `float64` with the
   persisted population parameters, convert the standardized batch to
   `float32`, execute it, and reconstruct physical values under model
   evaluation and inference modes.
6. Restore the caller-visible example shape and return a `float32` NumPy array
   for direct matrix input or a target-name mapping of quantities for named
   input.

Training and prediction deliberately have different public data forms.
Training defines and persists a feature and target schema, so its public data
configuration is an ordered mapping from each field name to its values.
Prediction consumes values against that already-fixed package schema, so
callers may provide either one positional matrix or an exact-name mapping.
Internally, both lifecycles preserve simulation-major order, treat the
last partial batch normally, and gather simulation-level features without
permanently repeating them.

Named prediction features may be rank one at simulation scope or rank two over
a common related-example axis. The runtime creates only the current dense
feature batch: it does not build a complete combined input matrix or repeat a
complete simulation-level feature. Direct inputs and complete outputs remain
caller-shaped. Prediction accepts an empty example population and returns the
corresponding empty output; evaluation requires at least one example.

Evaluation uses the same prediction pipeline but accumulates squared physical
relative residuals instead of retaining predictions. Targets must match the
resolved example shape exactly, are never broadcast, and must be strictly
positive. The runtime sums batch contributions and divides once over the
complete population. Overall relative MSE pools all examples and targets;
overall relative RMSE is its square root; per-target relative RMSE uses each
target's complete example population. These values are dimensionless ratios,
while the training lifecycle's validation Error expresses the same pooled RMSE
as a percentage.

Model packages are device-independent. CPU and accelerator execution must
agree within the public API guide's documented floating-point tolerance, not
bitwise identity. Runtime device and batch selection do not alter package
identity.

The `.model.zip` package is the only deployed-model input. Prediction does not
read the training log or recovery checkpoint and does not support legacy
packages, caller-provided model factories, alternate model families, custom
statistics, study orchestration, or execution benchmarking.

The [Python API guide](api.md#model-prediction-and-evaluation) owns executable
usage, and the [prediction API reference](reference/prediction.md) owns the
exact public signatures and result fields.

## Persisted Contract Ownership

Treat persisted simulation payloads, setup data, options data, and analysis
load inputs as explicit contracts.

- Validate early and return actionable errors.
- Avoid silent coercions or hidden behavior changes.
- Validate coupled multi-field inputs as one logical family rather than as
  unrelated independent keys.
- Define persisted keys, required-key collections, and stable field maps as
  named constants in the narrowest shared module that owns the contract.

Keep one clear owner per rule:

- schema and key definitions in schema or contract modules
- persisted payload validation in core validation modules
- payload preparation and defaulting in prepare or build paths
- typed state binding in load or bind paths

Avoid split ownership where builders, validators, and subclasses all partially
enforce the same persisted rule.

## Persisted Simulation Contract

Dataset initialization writes `peak_method` for peak estimation and
`ee_center` for EE aperture placement. Loading a `/setup` without
`ee_center` resolves it to `peak`. Hybrid execution contract 0.0.3 stores the source INI text and path, the checksum of the model’s prediction inputs, and the resolved precision when required. Hybrid AO PSF interprets these
settings. Execution checks the adapter version and prediction-input checksum
before loading a model. Completed datasets from earlier contracts remain readable through
the analysis API without access to their model inputs.

## Simulation Lifecycle

Keep preparation, validation, and binding clearly separated:

- `prepare_*_payload()` builds or completes persisted payloads.
- core validation modules: enforce AO Predict's requirements for persisted payloads
- `load_*`: deserialize and bind typed state
- `prepare_runtime_options()` prepares shared runtime state from resolved row options.

Core-owned fields and behaviors should be validated and computed in core
modules. Subclass hooks should handle only simulation-specific behavior.

Builders may normalize inputs and apply defaults. Core validation modules
enforce AO Predict's requirements before passing payloads to shared storage.

Avoid validating by temporarily mutating bound instance state and then
restoring it.

If a module has a strong lifecycle or execution flow, prefer method order that
follows that lifecycle.

### Runtime Settings

`RuntimeSettings` travels separately from the simulation, setup and
options payloads. The runner uses the worker count and chunk size and
distributes the settings when workers reconstruct the simulation.
After validating the saved simulation payload and before binding it, the
loader calls `Simulation.configure_runtime()` with the adapter-specific
fields and dataset path. This applies in the parent and each worker. The
selected adapter owns validation. Hybrid uses the dataset path to derive
a managed cache directory when requested, then supplies the cache when
it loads the model. For runs with adapter-specific settings, the parent
calls `Simulation.complete_runtime()` after all rows succeed and their
results are saved. When automatic cache cleanup is enabled, the Hybrid
adapter calls AO Core's `DiskCache.clear_disk_cache()` from this hook.

### Hybrid Adapter Boundary

`HybridSimulation` is AO Predict's public Hybrid dataset adapter and defines
its persisted dataset identity. Its responsibilities include
setup/options resolution, photometry, calculation of AO statistics and batch
diagnostic field allocation. `prepare_runtime_options()` translates indexed
option rows into Hybrid observation inputs. The bound model constructs the
`HybridRequest` objects in a single call. `run()` looks up the prepared request
by row index. The model holds the science HO provider across rows and evaluates
it during prediction. For MASTSEL,
AO Predict resolves the atmospheric profile and effective Fried parameter for
each row. Hybrid receives these quantities and the observation geometry and
constructs the native configuration from its parsed base INI.
`BaseSimulation` records an explicitly supplied precision.
`ConfigBackedSimulation` records the configuration text and its resolved path.
`TiptopConfigBackedSimulation` parses that text. The runner resolves the simulation class using the part of `simulation.name` before any bracketed selector.
`HybridSimulation` reads that selector from the original name and records its choice as `/simulation/lo_model`. Once preparation returns,
the runner requests any enabled diagnostic declarations for the completed payload.

Each simulation class loads its own state through `load_simulation_payload()`.
`BaseSimulation` retains precision and diagnostics level,
`ConfigBackedSimulation` retains the saved text, and
`TiptopConfigBackedSimulation` retains the parsed INI for setup and option defaults. The Hybrid adapter passes that INI and the requested precision
to Hybrid’s configuration loader, then asks its factory to construct the model.
Downstream adapters can override `_load_model()` to supply their own artifact
readers using the resolved configuration and runtime cache. The adapter retains
the new model once the parent settings bind successfully.
Downstream instrument adapters can wrap the science provider or set a MASTSEL
correction in `_customize_model()` when the simulation payload loads. AO Predict supplies the setup's effective zeropoint on observations whose model accepts it.
The AO Predict base adapter alone calls `hybrid_ao_psf.simulate()` once per
option row and maps its result to AO fields.
It forwards the correction unchanged. Hybrid AO PSF owns callback execution,
runtime context, conditioning and convolution; downstream owns the correction
and any simulation-level metadata it appends during payload preparation.

Hybrid AO PSF owns interpolation evaluation, effective MASTSEL translation
and execution, Ctot conditioning, finite-field blur, jitter, and scientific
diagnostics. The AO adapter passes the batch level as `diagnostics` to
Hybrid's `simulate()` and uses the fields Hybrid
declares. AO Predict reads `ngs_used` from the option row to align per-star diagnostics with batch NGS slots and
passes the values to AO Core for storage.

Completed AO Predict datasets are readable with their persisted class identity
and field meanings without loading the referenced interpolator files.
Execution requires interpolator files in Hybrid AO PSF's formats.

## Per-Simulation Science Coordinates

The persisted `/setup/sci_r` and `/setup/sci_theta` vectors define
the invariant base science grid. Code-driven initialization may additionally
provide `/options/sci_dx` and `/options/sci_dy` matrices with
shape `[N, M]`, where `N` is the simulation count and `M` is the base-grid
point count.

- Each Cartesian offset axis is independently optional and defaults to zero
  when absent.
- Persisted offset matrices use finite `float32` values. An all-zero axis is
  normalized away instead of being stored or loaded.
- Execution resolves one options row against the base grid and records the
  effective polar coordinates in
  `SimulationContext.resolved_sci_r` and
  `SimulationContext.resolved_sci_theta`.
- `SimulationContext.setup`, the bound setup, and persisted `/setup` remain
  invariant.
- TIPTOP and Hybrid execution consume the effective runtime coordinates.
- Analysis and plotting continue to expose the invariant setup grid; adopting
  effective coordinates in those surfaces is a separate change.

The offset matrices are an `OptionsConfig` API capability. The CLI does not
provide a dedicated table input surface for them. The generic generation
surface can create both axes jointly from a regular Cartesian setup grid.

## Simulation-Option Generation

`ao_predict.simulation.sampling` owns deterministic field sampling, built-in
instrument-independent policies, external `Sampler` resolution, and assembly
of generated option arrays. It prepares simulation and setup before drawing,
then routes completed arrays through the existing option-preparation path.
The Python `generate_options(...)` operation and YAML `options.generate` branch
use that same path. Generated populations therefore enter the same validation,
initialization, config-checking, and guarded-resume lifecycle as caller-supplied
arrays or tables.

The caller owns scientific ranges, empirical-source construction, asterism
constraints, campaign selection, and sidecar provenance. Generation stores no
recipe or sampler metadata in HDF5; only realized canonical `/options` arrays
are persisted. Existing datasets remain executable from those arrays without
resolving their original samplers.

`ao_predict.simulation.sampling_balancing` owns direct population reassignment
through `balance_options(...)`. It returns a new `OptionsConfig`, changing only
one selected field and borrowing the others. Entry mode redistributes scalar
values; row mode preserves complete target rows and optimizes equal-priority
column distributions. Downstream supplies the fixed balancing values and owns
any interpolation, scientific policy or coupled-field recalculation. Balancing
is not part of YAML generation, does not draw values and adds no persisted keys.

`ao_predict.simulation.sampling_selection` owns direct whole-case selection
through `select_options(...)`. Unlike balancing, it selects complete rows
without reassigning their values. Named options fields or aligned external
measurements define equally weighted uniform or supplied-population targets;
matrix measurements contribute one pooled distribution. The operation returns
owned selected arrays in a new `OptionsConfig`. Downstream owns candidate
generation, measurement/model evaluation, duplicate precision and research
diagnostics. Opt-in selection deduplication compares combined declared measurements,
with optional per-field rounding and unordered matrix-row comparison, without
removing parent rows or changing their distribution weights. Selection is
deterministic best-effort local search, with no YAML
branch, seed parameter, persisted recipe or schema change.

## Extension Points And Hooks

Subclass hooks should prepare simulation-specific inputs and runtime state.
They should not redefine core persisted contracts.

For docstring expectations on class-contract hooks and published-reference
docstrings, follow the shared Python-development guidance.

## Simulation Output Precision

`simulation.precision` selects float32 or float64 for shared output calculations
and storage. `SimulationConfig.dtype` maps to that key. The Hybrid adapter
passes the dataset precision to Hybrid AO PSF. An absent key selects float32.
BaseSimulation binds the setting for preprocessing, PSF measurements and
result metadata. Diagnostic buffers use each field's declared dtype. HO
PSF-Driven declares physical diagnostics as float64 at either PSF precision.
Direct Simulation implementations must expose their bound `dtype`. Native
engines keep their own arithmetic.

New buffers follow the bound precision, including lazy PSF allocation and row
clearing. Normal configuration matching rejects a changed precision on resume.
Declared new output buffers are validated against that precision. Existing
unlabelled datasets load their actual stored arrays without assigning historical
uniform arithmetic or coercing them to the current default.
