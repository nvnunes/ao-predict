# ao-predict

AO Predict: a framework for fast AO performance prediction

AO Predict provides seeded generation of representative simulation-option
populations, batched TIPTOP and Hybrid AO PSF simulation with resumable HDF5
persistence, and an instrument-independent PyTorch lifecycle for training
dense surrogate models from named feature and target arrays, then loading
those models for bounded physical prediction and aggregate evaluation.

## Installation

To install AO Predict from a local checkout, install AO Core from its
GitHub repository first. AO Predict requires Hybrid AO PSF 0.2.0 or later.
If your package index lacks that version, install a compatible sibling checkout:

```bash
python -m pip install --force-reinstall --no-deps "git+https://github.com/nvnunes/ao-core.git"
# If needed: python -m pip install -e ../hybrid-ao-psf
python -m pip install .
python -c 'import ao_core.photometry'
```

The [development setup](docs/development.md#bootstrap) can instead use a
sibling AO Core checkout.

That path is intended for package use. For local development in this repo, use
the canonical workflow in `Local Development Setup` below.

## Quickstart: CLI

These examples assume `ao-predict` is available on your `PATH`.

```bash
ao-predict simulate init examples/simulate_tiptop_cli_example1.yaml
ao-predict simulate run examples/sims/simulate_tiptop_cli_example1.h5
ao-predict simulate check examples/sims/simulate_tiptop_cli_example1.h5
```

To retry failed simulations:

```bash
ao-predict simulate retry examples/sims/simulate_tiptop_cli_example1.h5
```

To reset all simulations, or selected simulation numbers, back to pending:

```bash
ao-predict simulate reset examples/sims/simulate_tiptop_cli_example1.h5 --sims 2,5
```

CLI key casing:

- YAML/CSV keys can be any case; CLI normalizes them to lowercase.

Full CLI documentation: [`docs/cli.md`](docs/cli.md)

## Quickstart: Python API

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
    reset_simulations,
    run_simulations_by_state,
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
status = check_dataset(dataset_path)
print(num_sims, summary, status.ok, status.issues)
```

To rerun simulations after a successful pass, call `reset_simulations(dataset_path)`
explicitly and then run pending simulations again.

Python API guide: [`docs/api.md`](docs/api.md)

API key casing:

- Mapping keys are case-sensitive and must be lowercase.

## Model Training And Prediction

The Python API can train a supported dense-regression model with explicit
validation data or an automatic whole-simulation split. Training publishes a
validated `.model.zip` package, writes an append-only `.training.log`, and
automatically continues compatible `.recovery.pt` state after interruption.
The prediction API loads that package for bounded direct or named-input
prediction and complete-population relative-error evaluation.

See the [model-training guide](docs/api.md#model-training),
[prediction guide](docs/api.md#model-prediction-and-evaluation),
[training API reference](docs/reference/training.md), and
[prediction API reference](docs/reference/prediction.md) for the public
contracts.

## Documentation

- CLI reference: [`docs/cli.md`](docs/cli.md)
- Python API guide: [`docs/api.md`](docs/api.md)
- Architecture: [`docs/architecture.md`](docs/architecture.md)
- Testing: [`docs/testing.md`](docs/testing.md)
- Development setup: [`docs/development.md`](docs/development.md)

## Local Development Setup

The canonical local development workflow uses the repo-managed `./.conda`
environment.

Bootstrap a fresh clone with:

```bash
AO_PREDICT_HYBRID_SOURCE=../hybrid-ao-psf \
./scripts/bootstrap.sh
```

Bootstrap installs AO Core from GitHub by default. Set
`AO_PREDICT_AO_CORE_SOURCE=../ao-core` to use a sibling editable
checkout. See the [development setup](docs/development.md#bootstrap) for
source choices and the Hybrid dependency.

That script creates `./.conda`, installs the package with `dev` and `docs`
extras, configures the git hooks path, runs the test suite, and builds the
docs.

After bootstrap, use commands from the local environment:

```bash
./.conda/bin/python -m pytest -q
./.conda/bin/mkdocs build --strict
```

To reinstall the package and extras into the local environment:

```bash
./.conda/bin/python -m pip install -e ".[dev,docs]"
```

To run the local docs server:

```bash
./.conda/bin/mkdocs serve
```

Pre-commit checks are versioned in `.githooks/pre-commit`.
If your clone is not using that hooks path, run:

```bash
git config core.hooksPath .githooks
```

## Working Examples

- API script: `examples/simulate_tiptop_api.py`
- CLI YAML config: `examples/simulate_tiptop_cli_example1.yaml`
- CLI YAML config with generated options: `examples/simulate_tiptop_generate.yaml`
- CLI YAML config with CSV table: `examples/simulate_tiptop_cli_example2.yaml`
- CLI CSV options table: `examples/simulate_tiptop_cli_example2.csv`
- CLI shell script: `examples/simulate_tiptop_cli.sh` (`1` by default, pass `2` for the CSV-table example)
- Sample TIPTOP INI: `examples/sample_tiptop.ini`
