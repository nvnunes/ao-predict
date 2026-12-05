# CLI Documentation

This document describes the `ao-predict` command-line interface for simulation
dataset lifecycle management.

## Command Structure

```bash
ao-predict [--version] <command-family> <subcommand> [options]
```

`ao-predict --version` prints the package version and exits.

Command families:
- `simulate`: simulation dataset lifecycle management

Simulation subcommands:
- `init`
- `run`
- `retry`
- `resume`
- `reset`
- `check`

## `simulate init`

Initialize a dataset file from a YAML configuration.

```bash
ao-predict simulate init <config_yaml> [--dataset <path>] [--overwrite] [--save-psfs] [--precision {float32,float64}]
```

Arguments:
- `config_yaml`: path to YAML simulation config.

Options:
- `--dataset`: explicit output HDF5 path.
- `--overwrite`: overwrite existing dataset file.
- `--save-psfs`: allocate `/psfs/data` and persist PSF cubes.
- `--precision`: override simulation output precision (`float32` or `float64`).

Behavior:
- If `--dataset` is omitted, dataset path defaults to `<config-dir>/sims/<config-stem>.h5`. The `sims/` folder is created automatically if needed.
- Simulation metadata is written under `/simulation`.
- Invariant setup values are written under `/setup`.
- Per-simulation options are written under `/options`.
- Initial status is `SimulationState.PENDING` (`0`) for all simulations.

### Simulation Output Precision

`ao-predict simulate init CONFIG --precision float32|float64` overrides YAML
`simulation.precision`. If both are omitted, output precision defaults to
float32. The dataset stores the effective choice;
run/retry/resume use it. A supplied resume/check configuration with a conflicting
precision fails ordinary configuration matching.

## `simulate run`

Run all pending simulations.

```bash
ao-predict simulate run <dataset> [--config <config_yaml>] [--verbose] [--sims 2,5,8] [--threads 4] [--chunks 10]
```

Behavior:
- Validates schema.
- Loads simulation and setup from dataset.
- Runs only simulations where `/status/state == SimulationState.PENDING` (`0`).
- With `--sims`, runs only the selected simulation numbers (1-based) that are pending.
- With `--threads`, uses joblib/loky worker processes. The default is serial execution.
- With `--chunks`, sets the number of simulations assigned to each worker chunk.
- With `--verbose`, prints failure messages for failed simulations.
- Worker processes return completed results; dataset writes remain in the parent process.

Output:
- `Run summary: attempted=<N> succeeded=<S> failed=<F>`

## `simulate retry`

Retry failed simulations only.

```bash
ao-predict simulate retry <dataset> [--config <config_yaml>] [--verbose] [--sims 2,5,8] [--threads 4] [--chunks 10]
```

Behavior:
- Validates schema.
- Loads simulation and setup from dataset.
- Runs only simulations where `/status/state == SimulationState.FAILED` (`2`).
- With `--sims`, retries only the selected simulation numbers (1-based) that are failed.
- With `--threads`, uses joblib/loky worker processes. The default is serial execution.
- With `--chunks`, sets the number of simulations assigned to each worker chunk.
- Keeps successful simulations unchanged.
- With `--verbose`, prints failure messages for failed simulations.
- Worker processes return completed results; dataset writes remain in the parent process.

Output:
- `Retry summary: attempted=<N> succeeded=<S> failed=<F>`

## `simulate resume`

Resume an existing dataset.

```bash
ao-predict simulate resume <dataset> [--config <config_yaml>] [--verbose] [--threads 4] [--chunks 10]
```

Behavior:
- Validates schema.
- With `--config`, prepares `/simulation`, `/setup`, and `/options` from the YAML config exactly as `simulate init` would and compares those prepared payloads to the existing dataset.
- Hybrid execution checks the stored adapter version and prediction-input checksum even when `--config` is omitted. A mismatch stops execution before another row runs. Restore the matching inputs and adapter or initialize a new dataset.
- Fails before running if the dataset does not match the supplied config.
- Records rows that are failed before the command begins.
- Runs pending simulations.
- Retries only the rows that were already failed before the command began.
- Does not retry rows that fail during the pending pass in the same invocation.
- Uses the dataset's existing storage layout. PSF storage is controlled only by `simulate init --save-psfs`.
- With `--threads`, uses joblib/loky worker processes. The default is serial execution.
- With `--chunks`, sets the number of simulations assigned to each worker chunk.
- With `--verbose`, prints failure messages for failed simulations.

Output:
- `Resume summary: attempted=<N> succeeded=<S> failed=<F>`

## Runtime settings

`simulate run`, `retry` and `resume` accept `--config` with the dataset
YAML. Supply the complete configuration that matches the saved
`simulation`, `setup` and `options`. If `simulate init --precision`
overrode the YAML, set `simulation.precision` to the effective dataset
precision. The optional `runtime` section controls execution.
`--threads` and `--chunks` override `num_workers` and `chunk_multiple`.
The defaults are one worker and ten rows per parallel chunk.

```yaml
runtime:
  num_workers: 2
  chunk_multiple: 10
  cache:
    ram_bytes: 0
    disk_bytes: 20000000000
    clear_on_success: true
```

Analytical and Precomputed Hybrid simulations accept `cache`.
`ram_bytes` is per worker and defaults to 4 GB when caching is enabled.
A RAM budget of zero sends eligible entries directly to a writable disk
path. With a positive budget, eligible entries spill when evicted or
when larger than the RAM budget.

Use `paths` to search several disk directories in order after RAM. This
example reads a shared cache and writes new entries to a dataset-managed
cache.

```yaml
runtime:
  cache:
    ram_bytes: 4000000000
    clear_on_success: true
    paths:
      - path: /local/ao-cache/shared
        retention: readonly
      - retention: lru
        max_disk_bytes: 8000000000
```

Specify at most one writable entry, using `lru` or `warmup` retention
and a positive `max_disk_bytes`. An `lru` entry can omit `path` to
request a dataset-managed directory. Relative explicit paths resolve
from the command's working directory. For one path, use the shorthand
`disk_bytes` and optional `disk_path` shown above.

AO Predict derives the managed directory from the resolved dataset path,
under `/private/tmp` on macOS or the system temporary directory on other
POSIX systems. Later runs of the same dataset can reuse that directory.
Use owner-controlled storage with trusted files and give concurrent
workers sharing a writable directory the same disk budget. [AO Core disk cache guide](https://github.com/nvnunes/ao-core/blob/main/docs/scientific-models.md#sharing-preparations-across-workers)

`clear_on_success: true` requires a dataset-managed directory and clears
it after every row has succeeded and its results are saved. Read-only
paths remain available. Pending or failed rows keep the managed cache for
resume. The managed path must be a real directory when automatic cleanup
is enabled. The default is `clear_on_success: false`.

## `simulate check`

Validate schema and completion status.

```bash
ao-predict simulate check <dataset> [--config <config_yaml>]
```

Behavior:
- Runs dataset schema validation.
- Reports pending and failed counts.
- With `--config`, prepares `/simulation`, `/setup`, and `/options` from the YAML config exactly as `simulate init` would and compares those prepared payloads to the existing dataset.
- Raw YAML or CSV formatting does not participate in matching; the prepared payload values are compared.

Exit code:
- `0` when dataset is valid and all simulations are successful.
- `1` when schema errors, unfinished/failed simulations, or config mismatches exist.

Output examples:
- Pass:
  - `Dataset check PASSED: ...`
  - `All simulations completed successfully (N=<num_sims>).`
- Fail:
  - `Dataset check FAILED: ...`
  - issue list lines prefixed with `-`

## `simulate reset`

Reset all simulations to pending state.

```bash
ao-predict simulate reset <dataset> [--sims 2,5,8]
```

Behavior:
- Validates schema.
- With no `--sims`, sets every `/status/state` value to `SimulationState.PENDING` (`0`).
- With `--sims`, resets only the selected simulation numbers (1-based).
- Keeps existing `/stats`, `/meta`, and `/psfs` data in place; reruns overwrite results as simulations complete.

Output:
- `Reset summary: changed=<C>`

## YAML Configuration Reference

Top-level sections:
- `simulation`
- `setup`
- `options`

Key casing:
- YAML and CSV keys are accepted in any case by the CLI.
- CLI normalizes all keys to lowercase before calling the API.
- Use lowercase keys in examples/specs.

### `simulation`

Required:
- `name`: simulation class identifier.

TIPTOP usage:
- `name: Tiptop` (short form) or `ao_predict.simulation.tiptop:TiptopSimulation`.
- `config_path`: path to source INI file.

Hybrid accepts `hybrid[mastsel]`, `hybrid[precomputed]` and
`hybrid[analytical]`. Bare `hybrid` selects MASTSEL. Set `config_path`
to the chosen model's INI. Relative library paths resolve from the INI
directory. Select `none`, `validation` or `debug` for `diagnostics_level`.

Save the following as `hybrid.yaml` beside a complete analytical
`hybrid.ini` with source coordinates, science wavelength and detector
photon counts covering the observation.

```yaml
simulation:
  name: hybrid[analytical]
  config_path: hybrid.ini
  diagnostics_level: validation
setup:
  ee_apertures: {value: [50], unit: mas}
options:
  broadcast:
    zenith_angle: {value: 20, unit: deg}
```

```bash
ao-predict simulate init hybrid.yaml --dataset hybrid.h5
ao-predict simulate run hybrid.h5
```

Additional simulation settings belong to the selected implementation.

### `setup`

Core required key:
- `ee_apertures`

Most simulation-specific setup values are resolved by the simulation implementation (for TIPTOP, usually from INI).
TIPTOP, MASTSEL and the precomputed path require `setup.ngs_magnitude_zeropoint`,
the zero-magnitude photon flux in `photon / (m2 s)` used to derive default
row magnitudes from the INI detector counts. TIPTOP predicts with photons per
frame and MASTSEL with photons per second per LO-WFS subaperture.
The precomputed path converts row magnitudes to photons per frame using its saved
coma and sensing calibration photometry. The analytical path uses its fixed INI
zeropoint for default magnitudes and prediction.

Physical setup values use a `{value, unit}` mapping. Field names remain
unit-free:

```yaml
setup:
  ee_apertures: {value: [50.0, 100.0], unit: mas}
  ngs_magnitude_zeropoint: {value: 3.0e10, unit: photon / (m2 s)}
```

### `options`

Four supported inputs:

1. Broadcast defaults (single values):
```yaml
options:
  broadcast:
    wavelength: {value: 1.65, unit: um}
    zenith_angle: {value: 20, unit: deg}
```

2. Inline table:
```yaml
options:
  table:
    columns: [wavelength, zenith_angle, atm_profile_id, r0, ngs1_r, ngs1_theta, ngs1_magnitude]
    units:
      wavelength: um
      zenith_angle: deg
      r0: m
      ngs1_r: arcsec
      ngs1_theta: deg
      ngs1_magnitude: mag
    rows:
      - [1.65, 20, 0, 0.16, 10.0, 0.0, 14.0]
      - [1.65, 25, 0, 0.14, 12.0, 30.0, 15.0]
```

3. CSV table:
```yaml
options:
  table:
    path: path/to/options.csv
    units:
      wavelength: um
      zenith_angle: deg
```

4. Generated population:
```yaml
options:
  broadcast:
    wavelength: {value: 1.65, unit: um}
    zenith_angle: {value: 20, unit: deg}
  generate:
    count: 2
    num_ngs: 2
    seed: 23
    fields:
      ngs_r:
        sampler: uniform_area_radius
        version: 1
        unit: arcsec
        parameters: {maximum: 30}
      ngs_theta:
        sampler: uniform_theta
        version: 1
        unit: deg
        parameters: {}
      ngs_magnitude:
        sampler: uniform_mean_mag
        version: 1
        unit: mag
        parameters: {minimum: 12, maximum: 15}
```

`options.generate` and `options.table` are mutually exclusive. `count` is the
positive row count; `num_ngs` is the positive width of all generated NGS fields.
An omitted `seed` uses the fixed root seed `0`; an explicit integer chooses a
different reproducible population. Each field has a private deterministic
stream keyed by its canonical name, so field order and unrelated fields do not
change existing draws. The required positive `version` asserts the resolved
sampler's current algorithm version; it does not select an older implementation.

`fields` uses canonical option names, not flattened table column names. A
definition contains `sampler`, `version`, a `parameters` mapping, and `unit` for
physical values. A joint sampler can expose another field by a direct quoted
reference; for example `sci_dy: "@sci_dx"` shares one
`stratified_science_offsets` or `stratified_science_offsets_redistributed`
draw owned by `sci_dx`. The prepared setup must
then contain a regular Cartesian science grid. Supported built-ins and their
parameters are in the [Python API guide](api.md#generated-option-populations).

The complete generated TIPTOP example at
`examples/simulate_tiptop_generate.yaml` can be initialized, executed, and
checked with:

```bash
ao-predict simulate init examples/simulate_tiptop_generate.yaml
ao-predict simulate run examples/sims/simulate_tiptop_generate.h5
ao-predict simulate check examples/sims/simulate_tiptop_generate.h5 --config examples/simulate_tiptop_generate.yaml
```

Generation creates ordinary `/options` values, not sampler metadata in HDF5.
Keep the YAML recipe to regenerate or check the population. Instrument-specific
sampling ranges, empirical-source provenance, and acceptance/rejection rules
remain the caller's responsibility.

Rule:
- `options.table.path` is mutually exclusive with inline `columns` and `rows`.
- `options.table.units` must name every physical table column and must omit
  nonphysical columns such as `atm_profile_id`.
- CSV column names are lowercased by CLI parsing.
- The persisted `/options` payload always contains the NGS triplet.
- If you provide any of `ngs*_r`, `ngs*_theta`, or `ngs*_magnitude`, provide the full triplet.
- Unused star slots may be represented with `NaN` after normalization, but each slot must be either all finite or all `NaN` across radius, angle, and magnitude.
- If you omit the NGS triplet entirely, the selected simulation must supply it during options preparation.

Precedence:
- table values first
- broadcast values fill missing values
- simulation completion logic fills remaining required option keys from simulation defaults

For generation, sampled fields and broadcast fields must not overlap; both enter
the same simulation-completion and persisted-option validation path.

Atmospheric input note:
- For TIPTOP and MASTSEL, explicit row `r0` or `seeing` takes precedence over the selected profile's Fried parameter.
- The analytical and precomputed paths use fixed atmospheres. Omit `setup.atm_profiles` and row `r0`, `seeing` and `atm_profile_id` for either path. An explicit `setup.atm_wavelength` must match the INI. Both accept `zenith_angle`.
- `r0` is the canonical persisted option in `/options`.
- `seeing` is accepted as an input alias (table/broadcast), converted to `r0` using `setup.atm_wavelength`, and is not persisted.
- If both `r0` and `seeing` are provided for one simulation, they must be consistent.
- In `setup.atm_profiles`, `seeing` is also accepted per profile, normalized to `r0`, and not persisted.

## Dataset Layout

Top-level groups:
- `/simulation`
- `/setup`
- `/options`
- `/status`
- `/meta`
- `/stats`
- optional `/psfs`

Stats layout:
- `/stats/sr`: core `[N, M]`
- `/stats/ee`: core `[N, M, A]`, selected by `/setup/ee_geometry`
- `/stats/fwhm`: core `[N, M]`, selected by `/setup/fwhm_summary`
- Successful runs may store `NaN` in `/stats/fwhm` when contour-based FWHM
  measurement is unrecoverable.
- Additional `/stats/*` datasets may appear when declared by the simulation in `/simulation/extra_stat_fields`; each extra stat dataset is `[N, M]`.

Every physical or scientifically dimensionless numerical HDF5 dataset carries
its canonical generic Astropy unit string in a `units` attribute. The value is
`1` for dimensionless scientific quantities.

Implemented core metric family:
- Shared peak estimation: `gaussian_fit` (default) or `pixel_max`, selected by `/setup/peak_method`; Strehl uses its amplitude and EE uses its location
- EE: fixed peak-centered image-domain aperture accumulation selected by `/setup/ee_geometry`
- FWHM: fixed native contour measurement summarized by `/setup/fwhm_summary`

Setup-level stats selectors:
- `/setup/peak_method`: dataset-level shared peak estimator, `gaussian_fit` or `pixel_max`
- `/setup/fwhm_summary`: dataset-level contour-summary selector, `geom`, `mean`, `max`, or `min`
- `/setup/ee_geometry`: dataset-level EE aperture selector, `ensquared` or `encircled`

Stats input note:
- Per-simulation `/options/wavelength` is required at execution time because
  the Strehl calculation builds a diffraction-limited reference PSF for each
  simulation.

Core state dataset:
- `/status/state`: `uint8[N]`

Core metadata layout:
- `/meta/pixel_scale`: per-simulation `[N]`
- `/meta/tel_diameter`: dataset-level scalar
- `/meta/tel_pupil`: dataset-level `[Ny, Nx]`

State values:
- `0`: pending
- `1`: success
- `2`: failed

## Example Files

- API-driven example script: `examples/simulate_tiptop_api.py`
- CLI YAML config: `examples/simulate_tiptop_cli_example1.yaml`
- CLI YAML config with CSV table: `examples/simulate_tiptop_cli_example2.yaml`
- CLI CSV options table: `examples/simulate_tiptop_cli_example2.csv`
- CLI shell script: `examples/simulate_tiptop_cli.sh` (`1` by default, pass `2` for the CSV-table example)
- Sample TIPTOP INI: `examples/sample_tiptop.ini`
