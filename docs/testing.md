# Testing

This document is the source of truth for local verification commands and
completion expectations in `ao-predict`.

## Environment

Use the local `./.conda` environment for Python commands, test runs, and docs
builds unless a task explicitly requires something else.

For fresh clones, use:

```bash
AO_PREDICT_HYBRID_SOURCE=../hybrid-ao-psf \
./scripts/bootstrap.sh
```

Bootstrap installs AO Core from GitHub by default. Use
`AO_PREDICT_AO_CORE_SOURCE=../ao-core` for a sibling editable checkout. See the
[development guide](development.md#bootstrap) for dependency source options.

That script creates the local environment when needed, installs the package
with `dev` and `docs` extras, configures the git hooks path, runs the test
suite, and builds the docs in strict mode.

## Canonical Verification Commands

Refresh the local editable install when needed with:

```bash
./.conda/bin/python -m pip install -e ".[dev,docs]"
```

Run the Python test suite with:

```bash
./.conda/bin/python -m pytest -q
```

Build the docs with:

```bash
./.conda/bin/mkdocs build --strict
```

## Completion Expectations

Run the full test suite before concluding substantial refactors.

Always finish with the full test suite for changes that affect:

- persisted schema or validation behavior
- simulation lifecycle or runner behavior
- public API exports
- CLI behavior
- docs examples that describe executable workflows

Run the strict docs build for changes that affect:

- `README.md`
- `docs/*`
- examples or API/docs snippets
- package exports or docstrings that feed generated reference pages

Targeted tests are acceptable during iteration, but final verification should
match the changed surface area.

## Git Hook Behavior

The repo includes a versioned pre-commit hook at `.githooks/pre-commit`.

When active, it runs:

- `pytest -q`
- `mkdocs build --strict`

If the hooks path is not active in your clone, set it with:

```bash
git config core.hooksPath .githooks
```

## Simulation Precision Coverage

`test_simulation_precision.py` checks float32/float64 Hybrid execution across
two separately resumed rows. It verifies PSFs, statistics, metadata, floating
diagnostics, caller-selected precision, conflicting configurations, and analysis
with provider files unavailable. Hybrid declaration tests also cover fixed float64
physical diagnostics at float32 PSF precision and nonfloating field types.
The persistence and generic simulation suites retain unconfigured non-Hybrid
default and failed-row behavior. Training/model precision remains separate.

## TIPTOP Flux Coverage

`tests/test_tiptop_flux.py` runs bounded MASTSEL propagation fixtures for zero
and nonzero turbulence, resampled fractional pupils, OPD maps, oversampling
factors 1–3, wavelength-dependent sampling and cropping. With MASTSEL's optional
`full_flux` API the fixtures request complete-plane unit normalization;
otherwise they check the retained FFT/pixel-averaging denominator. They check
TIPTOP convolution scaling under both contracts, retained flux below unity, SR/EE on
the conserved scale, unchanged FWHM under scalar normalization, bounded
interpolation negatives and rejection of the old execution version. Explicitly
marked full-flux outputs must not receive a second convolution correction or
depend on the older integer-oversampling metadata.

Run the focused checks with:

```bash
MASTSEL_DISABLE_GPU=1 ./.conda/bin/python -m pytest -q tests/test_tiptop_flux.py tests/test_tiptop_simulation.py
```

The fixtures use propagation primitives without running the full AO solver or
rewriting saved scientific datasets. Gaussian-fit centroids use numerical
tolerances when testing EE scaling.
