# Python API Documentation

This document describes the primary code-first simulation, model-training,
prediction, and evaluation APIs exposed at `ao_predict`.

For analysis reads from an existing dataset, use
`ao_predict.load_analysis_dataset(...)` or
`ao_predict.analysis.load_analysis_dataset(...)`. That is the supported
upstream analysis read path; callers should not need to construct
`SimulationStore` directly just to load analysis views.

For Matplotlib PSF, PSF-core, and metric-field plots from loaded analysis
simulations, use `ao_predict.plotting`. Plotting helpers live in that submodule
rather than the package root.

## Model Training

Use `train_model(TrainModelRequest(...))` to fit the AO Predict dense-regression
family. Training owns data validation, whole-simulation partitioning,
standardization, deterministic model construction, optimization, exact
continuation, and publication of a validated model package.

```python
import numpy as np
from astropy import units as u

from ao_predict import (
    ModelTrainingDataConfig,
    TrainModelRequest,
    train_model,
)

data = ModelTrainingDataConfig(
    features={
        "wavelength": np.asarray([1.25, 1.65, 2.18, 2.20]) * u.um,
        "airmass": np.asarray([1.0, 1.1, 1.3, 1.5]) * u.one,
    },
    targets={
        "fwhm": np.asarray([80.0, 72.0, 65.0, 63.0]) * u.mas,
    },
)

result = train_model(
    TrainModelRequest(
        model_path="models/example",
        training_data=data,
        validation_count=1,
        split_seed=17,
        hidden_widths=(32, 32),
        batch_size=64,
        training_seed=23,
    )
)
```

### Inspecting Training Results

The returned result identifies the published model and records every validation
boundary from the complete logical run:

```python
print(result.termination_reason.value)
print(result.model_path)
print(result.best_validation_check)
print(result.best_model_validation_error_percent)

history = result.validation_history
training_epochs = np.asarray([record.training_epochs for record in history])
training_error_percent = 100.0 * np.sqrt(
    np.asarray([record.training_objective for record in history])
)
validation_error_percent = np.asarray(
    [record.validation_error_percent for record in history]
)
learning_rate = np.asarray([record.learning_rate_after for record in history])
```

These arrays can be passed directly to a plotting tool, with
`training_epochs` as the horizontal axis. Each training measurement summarizes
the examples fitted since the preceding validation check, while each validation
measurement covers the complete validation partition. `learning_rate` is the
rate retained after scheduler processing at each boundary.

Exactly one validation source is required: `validation_data`,
`validation_count`, or `validation_fraction`. Automatic partitioning withholds
complete simulations. For explicit partitions, AO Predict checks the ordered
feature and target schema but trusts the caller to prevent scientific leakage
between the partitions.

The public data configuration holds one named array per feature and target.
Physical and scientifically dimensionless columns use Astropy quantities, so
units travel with the values instead of being encoded in field names.
Targets have shape `(simulations,)` or
`(simulations, examples_per_simulation)` and must all share a shape. A feature
may have that complete shape or the compact `(simulations,)` shape; compact
features are expanded only while assembling a batch. Caller arrays are borrowed
without mutation until AO Predict has made its owned standardized `float32`
state, so callers must not mutate them while `train_model()` is active. Build
the feature and target mappings directly from an analysis dataset when that is
the training source:

```python
from ao_predict import ModelTrainingDataConfig

data = ModelTrainingDataConfig(
    features={
        "wavelength": dataset.options["wavelength"],
        "zenith_angle": dataset.options["zenith_angle"],
    },
    targets={"fwhm": dataset.stats["fwhm"]},
)
```

`model_path` is a path stem, not a directory. For `models/example`, training
owns these companions:

- `models/example.model.zip`: independently loadable prediction-model package
- `models/example.training.log`: output-only, append-only human record
- `models/example.recovery.pt`: transient exact-continuation state, removed
  after successful package publication and log finalization

A compatible recovery checkpoint is continued automatically. Set
`overwrite=True` to remove the complete derived output set and start again.
Incompatible recovery raises `TrainingRecoveryMismatchError`; invalid coupled
inputs raise `ModelTrainingValidationError` with all collected messages in
`issues`.

Training defaults to CPU. `device` accepts an explicit available `cpu`, `cuda`,
or `mps` device and never silently falls back. `cpu_threads` is optional and,
when set for CPU training, changes PyTorch's process-wide thread count. The
validation execution batch defaults to `2 * batch_size` and affects memory and
throughput, not metric semantics.

See the [Training API reference](reference/training.md) for the complete request,
result, and data contracts.

## Model Prediction And Evaluation

Use `load_model_predictor()` to load the validated `.model.zip` package
published by `train_model()`. The loader accepts either the model stem or the
exact package path; it resolves the path from the suffix alone and never picks
between candidates according to what exists.

```python
import numpy as np
from astropy import units as u

from ao_predict import load_model_predictor

predictor = load_model_predictor(
    "models/example",
    device="cpu",
    batch_size=16_384,
)

features = np.asarray(
    [[0.75, 1.1], [1.25, 1.8]],
    dtype=np.float32,
)
predictions = predictor.predict(features)

targets = np.asarray([[0.95], [1.45]], dtype=np.float32)
evaluation = predictor.evaluate(features, targets)
print(evaluation.relative_rmse)
```

Direct feature input has shape `(examples, features)` and direct predictions
have shape `(examples, targets)`. Model metadata fixes the input and output
order, exposed through `feature_names` and `target_names`. Direct matrices are
interpreted in model-native units and return a `float32` NumPy matrix in the
model's target units.

Named input avoids assembling a complete feature matrix and can keep values
shared at simulation scope:

```python
predictions = predictor.predict(
    {
        "wavelength": np.asarray([1.25, 1.65], dtype=np.float32) * u.um,
        "airmass": np.asarray(
            [[1.0, 1.2, 1.4], [1.1, 1.3, 1.5]],
            dtype=np.float32,
        ) * u.one,
    }
)
assert predictions["fwhm"].shape == (2, 3)
assert predictions["fwhm"].unit == u.mas
```

Each named feature is either `(simulations,)` or
`(simulations, related_examples)`. Rank-one values are shared over the related
axis while AO Predict gathers each bounded batch; they do not need to be
repeated by the caller. When every feature is rank one, prediction returns
one value array per target with shape `(simulations,)`. Mapping insertion order
is irrelevant, but names must match the package exactly. Physical named input
values must carry units compatible with the model; named output carries the
model target unit for each physical target.

`predict_one()` accepts one positional feature vector or an exact-name mapping
of scalar quantities. Plain named scalars are also accepted and interpreted in
model-native units. Positional input returns a `(targets,)` NumPy vector;
named input returns a target-name mapping of scalar quantities. `predict()` and
`evaluate()` accept a positive per-call `batch_size`; `None` uses the predictor
default. A loaded predictor also exposes its normalized `model_path`, exact
`model_package_path`, resolved `device`, names, and units as read-only
properties.

Evaluation accepts direct arrays or exact-name mappings independently for
features and targets. Targets must provide every resolved example value, must
be finite and strictly positive, and are never broadcast. Direct target arrays
follow `target_names` order and use the model's native target units. In a named
mapping, physical targets must be quantities compatible with the model's target
units, while genuinely nonphysical targets remain plain NumPy arrays. The
immutable result reports dimensionless ratios:

- `relative_mse`: mean squared relative residual pooled over all examples and
  targets
- `relative_rmse`: square root of that pooled value
- `target_relative_rmse`: complete-population relative RMSE by target name

These values are not percentages. Training's percent-valued validation Error
is `100 * relative_rmse` for the same model and population, within normal
floating-point tolerance.

Prediction defaults to CPU and supports explicit available PyTorch `cpu`,
`cuda`, `cuda:<index>`, and `mps` device names without automatic fallback.
Optional `cpu_threads` applies only to CPU and changes PyTorch's process-wide
thread count. Batch size bounds conversion, standardization, device transfer,
model execution, and physical reconstruction; AO Predict allocates the complete
output but does not assemble or repeat a complete named input matrix.
Numerically equivalent CPU and accelerator predictions are expected to agree
within `rtol=1e-5` and `atol=1e-6`; they are not required to be bitwise
identical.

See the [Prediction API reference](reference/prediction.md) for the exact
public signatures and result fields.

## Lifecycle Functions

### `generate_options(request: GenerateOptionsRequest) -> OptionsConfig`

Prepare simulation and setup, invoke each declared field owner once, then
return complete canonical option arrays without creating a dataset. Pass the
result directly as `InitDatasetRequest.options` to inspect a population before
initialization. Alternatively, pass `GenerateOptionsConfig` to initialization
so that generation runs in the same preparation lifecycle. Config-guarded
checking and resume regenerate expected options and compare all persisted
values exactly.

### `balance_options(options, *, field, balance_field, mode, groups, seed=0) -> OptionsConfig`

Reassign one realized options field across equal-count groups of fixed balancing
values. Supply `balance_field` as another options field name or an external
NumPy array/quantity; the operation does not evaluate scientific metrics.

| Mode | Target shape | Balancing shape | What moves |
| --- | --- | --- | --- |
| `entries` | `(N,)` or `(N, K)` | Exact target shape | All scalar entries together. |
| `rows` | `(N,)` or `(N, K)` | `(N,)` | Intact rows of the selected field. |

Both `mode` and `groups` are required. Groups contain equal numbers of sorted
balancing values, differing by at most one; ties use the private seeded stream.
The group count cannot exceed the number of entries or rows for the mode.
One group leaves values unchanged. Whole-row mode improves combined squared
empirical-CDF departure with equal column priority to a pair-swap local optimum;
individual columns need not improve, and exact or globally optimal balance is
not guaranteed.

Target and balancing arrays must be nonempty, dense, finite and real numeric.
Masked arrays and NaN-padded inactive NGS slots are rejected. Known physical
options fields require compatible quantities; an external balancing array may
have different units or plain numeric values, including zero and negative
values. No broadcasting, transposition or row reduction occurs.

```python
from ao_predict import balance_options

# options is the result of generate_options; fwhm is a downstream (N, K) quantity.
balanced = balance_options(
    options, field="ngs_magnitude", balance_field=fwhm,
    mode="entries", groups=6, seed=0,
)
# Pass balanced directly as InitDatasetRequest.options.
```

The result has a new mapping and owned target array, preserving its dtype,
unit, shape and entry/row multiset. Other fields are borrowed unchanged, not
deep-copied; inputs are never mutated. Only the selected field moves, not
complete options records. The caller owns coupled-field validity and any
recalculation of derived inputs. Ordinary dataset validation and persistence
remain unchanged; there is no balancing YAML branch or stored recipe.

The default seed is zero and follows generation's field-specific seed binding.
Identical inputs replay within the producing environment without changing
global random state. Changing population size may change earlier assignments;
balanced populations do not promise count-extension stability.

### `select_options(options, *, count, fields, start_field=None, max_passes=8, dedup=False) -> OptionsConfig`

Select complete cases from realized options, rather than generating values or
reassigning a field. Declare each measurement's target as `uniform` or `parent`.
Omitting `values` resolves its name from options; supplying `values` uses an
aligned external array or quantity. Parent targets always come from the supplied
population, not a separate reference. Uniform targets span the measurement's
minimum and maximum unless `bounds` supplies a finite increasing pair with
compatible units. Bounds are allowed only for uniform targets; candidates are
not clipped. A constant measurement without bounds contributes zero departure.

Scalar measurements have shape `(N,)`; matrices `(N, K)` contribute one pooled
distribution across all entries, with one field weight. No broadcasting,
transposition, row averaging or separate column targets occur. Measurements
must be unmasked, finite and real; known physical option fields require
compatible quantities. All carried arrays share their first axis but retain
their trailing dimensions, units and dtype. Unmeasured inactive-slot NaNs are
preserved. Ordinary simulation validation remains separate.

```python
from astropy import units as u
from ao_predict import select_options

# options is a realized population; performance is a caller-computed (N,) array.
selected = select_options(
    options, count=27,
    fields={
        "performance": {"values": performance, "target": "uniform"},
        "ngs_magnitude": {"target": "uniform", "bounds": (15*u.mag, 18.5*u.mag)},
        "ngs_r": {"target": "parent"},
    },
    start_field="performance",
)
# Pass selected directly as InitDatasetRequest.options.
```

Fields have equal priority. The search minimizes their combined squared CDF
departure at 5%, 10%, ..., 95% of each resolved range. Optional `start_field`
names a scalar declaration for evenly spaced initialization; omission greedily
builds a selection using all fields. Whole-row replacement then improves the
same objective for up to `max_passes` passes (eight by default), stopping when
a pass makes no improvement greater than `1e-14`. This is a local compromise,
not exact balance or a global
optimum; individual fields need not improve.

The result is a new `OptionsConfig` with owned copies of complete selected rows.
Inputs and global random state remain unchanged. Selection draws no random
values and uses input order to resolve ties; fixed inputs replay deterministically.
`count` and `max_passes` must be positive integers, and count cannot exceed the
population size. Selected row indices are distinct. With `dedup=True`, initialization
and replacement also exclude cases with the same combined declared field values.
An optional positive scalar `dedup_step` in each field declaration rounds that
field to the nearest multiple of the step for duplicate comparison only.
For example, use `5 * u.arcsec` for 5″ steps or `0.5 * u.mag` for 0.5-mag steps.
Quantity fields require a step with compatible units; numeric fields require a
numeric step. Rounding is anchored at zero, with halfway values rounded to the
nearest even multiple. Omission uses exact values.
Matrix columns retain their order unless that field declares `dedup_unordered=True`.
This compares each row's values regardless of column order, retaining repeated
values: `[1, 1, 2]` differs from `[1, 2, 2]`. Scalar fields are unaffected.
Each field is compared independently; this does not resolve joint permutations
across multiple aligned fields. Both deduplication declarations are ignored with
`dedup=False`.
The parent distribution still includes every input row, and neither objective
values nor returned options are rounded. Count cannot exceed the available distinct
combined field values. This is measurement-based uniqueness, not a physical identity
test. There is no returned index/diagnostic record,
count-extension guarantee, YAML branch or additional persisted metadata.

### `init_dataset(request: InitDatasetRequest) -> int`

Initialize an HDF5 simulation dataset from code-provided config.

Responsibilities:
- create and validate simulation payload (`/simulation`)
- create and validate setup payload (`/setup`)
- complete and validate options payload (`/options`)
- allocate status/meta/stats (and optional psfs) datasets

Simulation payload note:
- ao-predict assembles the core `/simulation` fields: `name`, `version`,
  `extra_stat_fields`, and `ngs_mag_standard`.
- Simulations expose extra-stat names and units through the
  `Simulation.extra_stat_fields` property. Names must start with a letter or
  underscore, contain only letters, digits, and underscores, and must not
  collide with the core `sr`, `ee`, or `fwhm` statistics.
- `Simulation.ngs_mag_standard` declares the photometric standard of
  `/options/ngs_magnitude`; `BaseSimulation` supplies `R` as the default and
  subclasses override it when needed.
- The simulation implementation completes that base payload with simulation-specific persisted fields.
- This mirrors the existing core-plus-completion pattern used for `/setup` and `/options`.

Stats note:
- Core stats under `/stats` are `sr`, `ee`, and `fwhm`.
- Successful runs may persist `fwhm = NaN` when contour-based FWHM cannot be
  recovered; `sr` and `ee` remain finite for successful results.
- Dataset-level stats selectors live under `/setup` as `peak_method`, `fwhm_summary`, and `ee_geometry`.
- The implemented core stats family is:
  - Strehl: image-domain `gaussian_fit` (default) or `pixel_max`
  - EE: fixed peak-centered image-domain aperture accumulation selected by `/setup/ee_geometry`
  - FWHM: fixed native contour measurement summarized by `/setup/fwhm_summary`
- Core metadata under `/meta` mixes one per-simulation field and invariant telescope fields:
  - `/meta/pixel_scale` is `[N]`
  - `/meta/tel_diameter` is a scalar
  - `/meta/tel_pupil` is `[Ny, Nx]`
- Simulations may also declare extra 2D stats with shape `[N, M]`.
- The declared extra-stat unit registry is persisted in `/simulation/extra_stat_fields`.
- During execution, successful simulations expose PSFs and metadata in `finalize(...)` and leave `result.stats` empty.
- ao-predict computes the core stats from PSFs and assembles the final `result.stats`.
- Simulations contribute only declared extra stats through the `Simulation.build_extra_stats(...)` hook.

### `RuntimeSettings`

Pass `runtime=RuntimeSettings()` or `runtime={}` to use the defaults of
one worker and ten rows per parallel chunk. The typed form has
`num_workers`, `chunk_multiple` and `specific_fields`. The mapping form
accepts worker settings and adapter keys together, as in the YAML
`runtime` section. Existing `num_workers=` and `chunk_multiple=` arguments
override the corresponding fields for that call.

For Analytical or Precomputed Hybrid predictions, `cache` enables AO Core
preparation reuse. Each worker has its own RAM cache. Workers with the
same disk path and disk budget share disk entries. With `disk_bytes`
and an omitted `disk_path`, AO Predict derives a temporary cache directory
from the resolved dataset path so later runs can reuse it.
`clear_on_success=True` removes that directory after all rows succeed.
An explicit `disk_path` is mutually exclusive with automatic cleanup.
See the [runtime cache settings](cli.md#runtime-settings) for disk sharing
requirements and retention rules.

```python
from ao_predict import RuntimeSettings, resume_simulations

runtime = RuntimeSettings(
    num_workers=2,
    specific_fields={
        "cache": {
            "ram_bytes": 4_000_000_000,
            "disk_bytes": 20_000_000_000,
            "clear_on_success": True,
        },
    },
)
resume_simulations("dataset.h5", runtime=runtime)
```

Runtime settings apply to scheduling and model execution. The saved
dataset and configuration matching use the simulation, setup and options
payloads.

### `run_simulations_by_state(dataset_path: str | Path, *, state: SimulationState | int = SimulationState.PENDING, indexes: list[int] | None = None, runtime: RuntimeSettings | ConfigMapping, verbose: bool = False, num_workers: int | None = None, chunk_multiple: int | None = None) -> RunSummary`

Run simulations for a selected source state.

Supported `state` values:
- `SimulationState.PENDING`: run pending simulations
- `SimulationState.FAILED`: retry failed simulations

Execution controls:
- `num_workers=1` runs serially and preserves the original execution behavior.
- `num_workers > 1` uses joblib/loky worker processes.
- `chunk_multiple` controls how many simulations are assigned to each worker chunk.
- Worker processes return completed in-memory results; HDF5 writes remain owned by the parent process.
- Each worker loads its simulation and setup on its first chunk of an execution pass, then reuses the simulation across that pass's chunks.
- Simulation implementations may override `Simulation.warmup_worker()` to prepare worker-local state after loading.

### `resume_simulations(dataset_path: str | Path, *, expected_request: InitDatasetRequest | None = None, runtime: RuntimeSettings | ConfigMapping, verbose: bool = False, num_workers: int | None = None, chunk_multiple: int | None = None) -> RunSummary`

Resume a dataset by running pending rows and retrying only preexisting failures.

Behavior:
- validates schema
- validates the dataset against `expected_request` when supplied
- records rows that are failed before the call begins
- runs pending rows
- retries only rows that were already failed before the call began
- does not retry newly failed rows in the same invocation

Before Hybrid runs any remaining rows, it checks the stored simulation
execution version and prediction-input checksum against the installed
adapter and bound input files. This also applies when `expected_request` is
omitted. A mismatch requires the original compatible inputs and adapter or a
new dataset. Use the analysis API to inspect completed results.

Resumed rows use the storage layout chosen when the dataset was initialized.

### `reset_simulations(dataset_path: str | Path, indexes: list[int] | None = None) -> int`

Reset all simulations to pending state (`SimulationState.PENDING`).

Returns:
- number of simulations whose state changed

Notes:
- If `indexes` is provided, only those simulation indexes are reset.
- Existing `/stats`, `/meta`, and `/psfs` values are retained and overwritten as simulations are rerun.

### `check_dataset(dataset_path: str | Path) -> DatasetStatus`

Validate schema and completion status.

`ok=True` only when:
- schema validation passes
- `num_pending == 0`
- `num_failed == 0`

### `validate_dataset(dataset_path: str | Path) -> None`

Strict dataset validation that raises when issues are present.

Raises:
- `DatasetValidationError` when schema/state checks fail.

### `validate_dataset_matches_request(dataset_path: str | Path, request: InitDatasetRequest) -> None`

Validate that an existing dataset matches an initialization request.

The request is prepared through the same lifecycle as `init_dataset(...)`.
The prepared `/simulation`, `/setup`, and `/options` payloads are compared to
the persisted dataset payloads. The request's `dataset_path`, `overwrite`, and
`save_psfs` fields do not participate in matching.

Raises:
- `DatasetConfigMismatchError` when prepared payload values differ from the existing dataset.

## Dataclasses

### `SimulationConfig`

- `name: str`
- `base_path: str | None = None`
- `specific_fields: dict[str, object] = {}`
- `dtype: DTypeLike | None = None` (keyword-only float32/float64 selection)

Use `specific_fields` for simulation-specific passthrough keys.
An explicit `dtype` becomes `simulation.precision`; the mapping/YAML equivalent
is `precision: float32|float64`. If omitted, prediction uses float32.
AO Predict uses the loaded simulation’s precision for dataset storage. An
omitted precision field in the saved file represents float32 for new datasets.
Shared preprocessing, statistics, metadata and PSFs follow the effective
precision. Diagnostics follow each field's declaration. Physical diagnostics on
the analytical path retain float64 when PSFs use float32. Native simulation
arithmetic is separate. Other families keep existing defaults when omitted.
Analysis reads stored arrays without conversion and does not need the providers.

For `TiptopSimulation`, provide `specific_fields["config_path"]` and optionally
`base_path` to resolve relative `config_path` values.

### `SetupConfig`

- `ee_apertures: u.Quantity`
- `peak_method: str | None = None`
- `fwhm_summary: str | None = None`
- `ee_geometry: str | None = None`
- `ee_center: str | None = None`
- `specific_fields: dict[str, object] = {}`

Core typed setup fields are `ee_apertures`, `peak_method`, `fwhm_summary`, `ee_geometry`, and `ee_center`. All other setup fields can be passed in `specific_fields`.
The shared peak, FWHM, and EE selectors control how persisted `/stats/sr`,
`/stats/ee`, and `/stats/fwhm` are computed and interpreted across the dataset.

Dataset initialization defaults to `ee_center="image"`. Loading a `/setup`
without `ee_center` resolves it to `"peak"`. When checking a config against a
dataset, an omitted `ee_center` uses the dataset's effective value.

For TIPTOP, MASTSEL and the precomputed path, set
`specific_fields["ngs_magnitude_zeropoint"]` to the zero-magnitude photon flux
in `photon / (m2 s)` for the row magnitude standard. When batch options omit
NGS inputs, AO Predict uses `[sources_LO] Magnitude` in source order. An INI
with `[sensor_LO] NumberPhotons` instead supplies detector counts, which AO
Predict converts using the applicable zeropoint.

At prediction time, TIPTOP converts row magnitudes to photons per frame using
the LO-WFS subaperture area and frame rate. MASTSEL uses the effective rate per
subaperture in `photon / s`. The precomputed path converts row magnitudes to photons
per frame using the photometry saved with its coma and sensing calibrations.
The analytical path uses its fixed INI zeropoint for conversions between
magnitudes and detector counts.

### `OptionsConfig`

- `option_arrays: dict[str, np.ndarray | u.Quantity]`

Columnar per-option arrays keyed by unit-free option names. Physical and
scientifically dimensionless numeric columns are quantities; identifiers,
counts, Boolean values, categories, and text remain ordinary arrays.

Code-driven initialization may include independently optional
`sci_dx` and `sci_dy` matrices with shape `[N, M]`, where `M`
is the invariant science-point count in `/setup`. Retained matrices are finite
`float32`; an absent or all-zero axis means zero offset and is not persisted.
During execution, `SimulationContext.setup` remains invariant and the
effective polar field is available through `resolved_sci_r` and
`resolved_sci_theta`.

### `GenerateOptionsConfig` and `GenerateOptionsRequest`

`GenerateOptionsConfig` has `count`, `num_ngs`, `fields`, optional integer
`seed` (default `0`), and optional `broadcast`. `fields` maps canonical option
names to full sampler definitions or a direct `"@owner"` reference. Each full
definition has a built-in short name or external class path in `sampler`, a
required positive integer `version`, a `parameters` mapping, and `unit` for
physical fields. A version mismatch fails before drawing; versions assert the
current implementation rather than retaining old generators.

`GenerateOptionsRequest` combines `simulation`, `setup`, and the generation
config. Its result is ordinary `OptionsConfig` with canonical quantities and
arrays; HDF5 stores only the realized `/options` values. Retain the recipe and
software environment for regeneration. An omitted root seed is deterministic,
and each owner field derives a separate stable seed. Individual new catalog
rows need not match older shared-stream generation workflows.

The supported built-ins are:

| Sampler | Parameters | Output |
| --- | --- | --- |
| `uniform` | finite `minimum`, `maximum` | Bounded independent draws for one field. |
| `weighted_discrete` | ordered `values`, nonnegative `weights` with positive sum | Selection with replacement from caller-supplied values. |
| `weighted_uniform` | ordered `values` interval pairs, nonnegative `weights` with positive finite sum | Uniform draws within weighted intervals; overlaps, repeats and gaps are allowed. |
| `uniform_mean_mag` | `minimum`, `maximum` in `mag` | One-, two-, or three-NGS magnitude tuples with uniform means. |
| `uniform_area_radius` | positive `maximum` | Area-uniform NGS radii. |
| `uniform_theta` | empty mapping | Full-turn NGS angles. |
| `stratified_science_offsets` | empty mapping | Joint grid-cell `sci_dx`/`sci_dy` jitter with reflection at the grid boundary. |
| `stratified_science_offsets_redistributed` | empty mapping | Joint grid-cell `sci_dx`/`sci_dy` jitter with area-uniform replacement of exterior points. |

Numeric parameters for a physical field use that definition's `unit`. Weights
are dimensionless. The number of NGS slots comes from `num_ngs`, without a
per-field shape declaration. All generated physical outputs are Astropy
quantities; nonphysical outputs are NumPy arrays.

For `weighted_uniform`, weights describe relative interval masses, not densities;
they are normalized internally and zero-weight intervals are skipped. For example,
this definition gives 10% bright and 90% faint magnitude draws:

```yaml
ngs_magnitude:
  sampler: weighted_uniform
  version: 1
  unit: mag
  parameters:
    values: [[8, 16], [16, 18.5]]
    weights: [10, 90]
```

Both science-offset samplers infer equal x/y cell spacing and the convex field
boundary from a square regular Cartesian setup lattice. Under
`options.generate.fields`, declare `sci_dx` as the owner with an angular
`unit`, and `sci_dy: "@sci_dx"` as its joint output:

```yaml
sci_dx:
  sampler: stratified_science_offsets_redistributed
  version: 1
  unit: arcsec
  parameters: {}
sci_dy: "@sci_dx"
```

The existing `stratified_science_offsets` sampler reflects exterior draws back
inside, keeping each offset within half a grid spacing per axis. The
redistributed sampler leaves interior draws unchanged and replaces exterior
positions uniformly within the convex field boundary. It preserves point
count, but replacement points can leave their original grid cells. Its source
cells must cover that convex field without gaps; grids with uncovered regions
are rejected. Pooled positions are area-uniform in expectation, not guaranteed
to contain one point per original cell. Both samplers return `[count, M]`
offset matrices in arcseconds and replay deterministically from the seed.

External samplers subclass `Sampler`, declare a positive integer `version`,
and implement `sample(request: SamplerRequest)`. They receive one owner-specific
seed, read-only prepared simulation/setup context, unchanged sampler-owned
parameters, and the exact declared output fields. They must return exactly
those fields, avoid process-global random state, and replay from their seed.
Use `package.module:ClassName` or `package.module.ClassName` in `sampler`.
AO Predict validates the returned units, shapes, names, and finite values; the
external package owns deterministic replay tests for its implementation.

### `TableOptionsConfig`

- `broadcast: dict[str, object] = {}`
- `columns: list[str] | None = None`
- `units: dict[str, str | u.UnitBase] = {}`
- `rows: list[list[object]] | None = None`

Config-style options input for table/broadcast workflows. Each physical table
column must have a corresponding `units` entry; values are converted to AO
Predict's canonical field unit during preparation. Physical broadcast values
carry units directly as quantities.

### `InitDatasetRequest`

- `dataset_path: str | Path`
- `simulation: SimulationConfig | Mapping[str, object]`
- `setup: SetupConfig | Mapping[str, object]`
- `options: OptionsConfig | TableOptionsConfig | GenerateOptionsConfig | Mapping[str, np.ndarray | u.Quantity]`
- `overwrite: bool = False`
- `save_psfs: bool = False`

### `DatasetStatus`

- `dataset_path: Path`
- `num_sims: int`
- `num_pending: int`
- `num_failed: int`
- `num_succeeded: int`
- `ok: bool`
- `issues: list[str]`

### `DatasetValidationError`

- subclass of `ValueError`
- `issues: list[str]` with collected validation messages

## Options Input Modes

`init_dataset` supports four options payload styles:

1. `OptionsConfig(option_arrays=...)` typed columnar input.
2. `TableOptionsConfig(...)` typed table/broadcast input.
3. Raw direct columnar mapping (`{key: ndarray_or_quantity}`).
4. `GenerateOptionsConfig(...)` typed generation input.

Notes:
- Inputs must be columnar per-option arrays with first dimension `N` (one entry per simulation).
- Physical arrays in code-first input must be quantities. Bare arrays do not
  acquire implicit physical units.
- Use columnar arrays when calling `init_dataset` from Python code.
- API mapping keys are case-sensitive and must be lowercase (`simulation`, `setup`, and options keys).
- `TableOptionsConfig.columns`, `TableOptionsConfig.units`, and
  `TableOptionsConfig.broadcast` keys must be lowercase.
- `wavelength` is required at execution time because the core Strehl
  calculation builds a diffraction-limited reference PSF for each simulation.
- The persisted `/options` payload always contains the NGS triplet (`ngs_r`, `ngs_theta`, `ngs_magnitude`).
- If NGS input is provided explicitly, provide the full triplet. Unused star slots may be represented with `NaN`, but each slot must be either all finite or all `NaN` across the triplet.
- If explicit NGS input is omitted, the selected simulation must supply the persisted NGS triplet during options preparation.
- During execution, ao-predict derives a runtime-only `ngs_used` boolean vector from the persisted NGS triplet. This field is not persisted in `/options`.
- If omitted, setup defaults `peak_method` to `gaussian_fit`, `fwhm_summary` to `geom`, and `ee_geometry` to `ensquared`.

Atmospheric input note:
- For TIPTOP and MASTSEL, each row's explicit Fried parameter or seeing takes precedence over its selected profile's `r0`.
- For the analytical and precomputed paths, omit `setup.atm_profiles` and row `r0`, `seeing` and `atm_profile_id`. An explicit `setup.atm_wavelength` must match the fixed atmosphere. Each Hybrid selector accepts row `zenith_angle`.
- `r0` is the canonical persisted per-sim atmospheric option.
- `seeing` is accepted as an input alias and converted to `r0` using `setup.atm_wavelength` before persistence.
- `seeing` is never persisted in `/options`.
- In `setup.atm_profiles`, `seeing` is accepted per profile and normalized to `r0` before persistence.
- Bound `SimulationSetup` instances contain normalized concrete arrays for `lgs_*` and `sci_*` fields; absent LGS inputs are represented as empty arrays, not `None`.

Generated table helper:
- Use `ao_predict.simulation.options.options_from_rows(...)` when code
  generates one mapping per simulation and needs a stable
  `TableOptionsConfig`.
- The helper returns `GeneratedOptions`, which preserves table `columns`,
  `units`, `rows`, and `broadcast` defaults and exposes
  `to_table_options_config()` for `InitDatasetRequest.options`.

## Working Example

```python
from pathlib import Path

import numpy as np
from astropy import units as u

from ao_predict import (
    InitDatasetRequest,
    SetupConfig,
    SimulationConfig,
    SimulationState,
    TableOptionsConfig,
    check_dataset,
    init_dataset,
    resume_simulations,
    run_simulations_by_state,
    validate_dataset_matches_request,
)

request = InitDatasetRequest(
    dataset_path="examples/sims/demo.h5",
    simulation=SimulationConfig(
        name="Tiptop",
        base_path="examples",
        specific_fields={"config_path": "sample_tiptop.ini"},
    ),
    setup=SetupConfig(
        ee_apertures=np.array([50.0, 100.0]) * u.mas,
        peak_method="gaussian_fit",
        fwhm_summary="geom",
        ee_geometry="ensquared",
        specific_fields={"ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s)},
    ),
    options=TableOptionsConfig(
        broadcast={"zenith_angle": 20.0 * u.deg},
        columns=["wavelength"],
        units={"wavelength": u.um},
        rows=[[1.654], [2.179]],
    ),
    overwrite=True,
    save_psfs=False,
)

num_sims = init_dataset(request)
dataset_path = Path(request.dataset_path)
summary = run_simulations_by_state(dataset_path, state=SimulationState.PENDING, runtime={})
resume_summary = resume_simulations(dataset_path, expected_request=request, runtime={})
validate_dataset_matches_request(dataset_path, request)
status = check_dataset(dataset_path)

print(summary)
print(resume_summary)
print(num_sims)
print(status.ok, status.issues)
```

See also:
- `examples/simulate_tiptop_api.py`
- `examples/simulate_tiptop_cli_example1.yaml`
- `examples/simulate_tiptop_cli_example2.yaml`
- `examples/simulate_tiptop_cli_example2.csv`
- `examples/simulate_tiptop_cli.sh`
- `examples/sample_tiptop.ini`

## Generated Option Populations

For a complete YAML example, use `examples/simulate_tiptop_generate.yaml`.
The following code reuses the preceding working example's simulation and setup
configuration to generate a different population. To initialize it, construct
a new `InitDatasetRequest` with these `options`:

```python
from ao_predict import GenerateOptionsConfig, GenerateOptionsRequest, generate_options

generation = GenerateOptionsConfig(
    count=2,
    num_ngs=2,
    seed=23,
    broadcast={"wavelength": 1.65 * u.um, "zenith_angle": 20 * u.deg},
    fields={
        "ngs_r": {"sampler": "uniform_area_radius", "version": 1, "unit": "arcsec", "parameters": {"maximum": 30}},
        "ngs_theta": {"sampler": "uniform_theta", "version": 1, "unit": "deg", "parameters": {}},
        "ngs_magnitude": {"sampler": "uniform_mean_mag", "version": 1, "unit": "mag", "parameters": {"minimum": 12, "maximum": 15}},
    },
)
options = generate_options(GenerateOptionsRequest(request.simulation, request.setup, generation))
```

Inspect `options.option_arrays`, then pass `options` to initialization; or
pass `generation` directly as `InitDatasetRequest.options` to generate during
initialization. The same root seed and normalized recipe replay exactly within
the producing software environment. The `uniform_mean_mag` built-in currently
accepts one, two, or three NGS values; other arities fail before drawing.

## Hybrid Model Configuration

Select the low-order model with `simulation.name`. Use `hybrid[analytical]`, `hybrid[precomputed]` or `hybrid[mastsel]`. The unqualified `hybrid` selects MASTSEL.
Supply the library paths in the Hybrid INI.
Relative library paths use the original INI directory. The dataset stores
the INI text and its source path.

```python
import ao_predict as aop
from astropy import units as u

request = aop.InitDatasetRequest(
    dataset_path="hybrid.h5",
    simulation=aop.SimulationConfig(
        name="hybrid[analytical]",
        specific_fields={"config_path": "hybrid.ini", "diagnostics_level": "validation"},
    ),
    setup=aop.SetupConfig(ee_apertures=[50] * u.mas),
    options=aop.OptionsConfig(option_arrays={"zenith_angle": [20] * u.deg}),
)
aop.init_dataset(request)
aop.run_simulations_by_state(request.dataset_path, runtime={})
```

This example uses the science wavelength, source coordinates and detector
photon counts from the supplied analytical INI. Choose `none`,
`validation` or `debug` for `diagnostics_level`. See the
[Hybrid adapter reference](reference/simulation/hybrid.md) for field
allocation and [Hybrid AO PSF](https://github.com/nvnunes/hybrid-ao-psf)
for model settings and input formats.

## Error Behavior

- Invalid payload structure and schema mismatches raise `ValueError`/`TypeError`.
- Existing dataset without `overwrite=True` raises `FileExistsError`.
- Dataset/config mismatches raise `DatasetConfigMismatchError`.


## PSF Statistics

AO Core owns the neutral `PsfMetadata` contract, preprocessing, and EE, FWHM,
and Strehl calculations used by AO Predict. Import those interfaces directly
from `ao_core.stats`; AO Predict retains only its simulation setup and persisted
dataset contracts for selecting and storing the resulting statistics. See the
[AO Core PSF measurement guide](https://github.com/nvnunes/ao-core/blob/main/docs/stats.md)
for the standalone calculation interface.

## Plotting Helpers

`ao_predict.plotting` provides Matplotlib helpers for loaded analysis
simulations:

- `plot_psf(sim, psf_index=0)`
- `plot_psf_core(sim, psf_index=0)`
- `plot_metric_field(sim, metric_name="sr")`
- `plot_metric_field_panel([sim1, sim2, ...], metric_name="sr")`
- `plot_metric_field_comparison(left, right, metric_name="sr")`
- `prepare_metric_field_grid(...)`
- `prepare_metric_field_comparison_grid(...)`

They return unshown Matplotlib figures. PSF helpers use the persisted pixel
scale for milliarcsecond axes. Metric-field plots use persisted science
coordinates and generic SciPy interpolation to render a regular field image.
Metric-field plots can also draw generic NGS/LGS markers from persisted
coordinates and optional contour overlays when requested.

Metric-field panel and comparison helpers own generic subplot layout, shared
colorbar placement, metric-name placement, relative-percent comparison fields,
and prepared grid rows for dense caller-composed figures. They accept
`field_plotter` and `field_plotter_kwargs` so downstream packages can reuse AO
Predict composition while routing each field through a domain-specific
single-field wrapper.
- `check_dataset` returns issues in `DatasetStatus` for schema/state problems instead of raising, unless the file cannot be opened/read at all.

## Analysis Read Path

`load_analysis_dataset(path, *, dataset_cls=AnalysisDataset, simulation_cls=AnalysisSimulation, extra_field_extractors=None)`
returns an immutable `AnalysisDataset` built from store-backed reads after
schema validation succeeds.

Use:
- `len(dataset)` for the dataset size
- `dataset.setup` for dataset-level setup values
- `dataset.options` for eager per-simulation option columns
- `dataset.meta` for eager loaded-analysis metadata values
- `dataset.stats` for eager per-simulation stats columns
- `dataset.sim(i)` to get one `AnalysisSimulation`
- `sim.config` for the persisted simulation view with exactly `setup` and `options`
- `sim.meta` for persisted scientific metadata, including per-simulation
  `pixel_scale` plus dataset-level telescope metadata such as
  `tel_diameter` and `tel_pupil`
- `sim.stats` for the persisted scientific stats surface, including core
  `sr`, `ee`, and `fwhm` plus any declared extra stats
- `sim.psfs` for lazy PSF access when PSFs were saved

If the dataset was initialized without persisted PSFs, `sim.psfs` raises a
clear error instead of falling back silently.

The loader also exposes a generic downstream-agnostic extension seam.
Downstream packages can override `from_load_payload(...)` on dataset/simulation
subclasses and register `extra_field_extractors` that read through
`AnalysisLoadContext` and return `AnalysisLoadContribution` objects. Those
contributions can add eager or lazy dataset/simulation fields without
re-loading the dataset or exposing raw HDF5 handles, and downstream simulation
properties can access them through `_require_extra_field(...)`.

`AnalysisDataset` is generic over the simulation view type, so downstream
dataset subclasses can declare their simulation subtype directly and usually
inherit `sim()` unchanged:

```python
from ao_predict.analysis import AnalysisDataset, AnalysisSimulation


class CustomAnalysisSimulation(AnalysisSimulation):
    ...


class CustomAnalysisDataset(AnalysisDataset[CustomAnalysisSimulation]):
    pass
```

Compatibility adapters and legacy shaping are handled by `girmos-aosims`.
