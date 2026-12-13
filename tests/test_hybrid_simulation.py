from __future__ import annotations

from configparser import ConfigParser, MissingSectionHeaderError
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import h5py
import hybrid_ao_psf
import numpy as np
import pytest
from ao_core.models import DiskCache
from ao_core.photometry import WFSPhotometryConfig, magnitudes_to_photons_per_frame
from ao_core.stats import PsfMetadata
from astropy import units as u
from hybrid_ao_psf import (
    HybridCtotCorrection,
    HybridResult,
    PsfMetricSamples,
    PsfPrediction,
    PsfSamples,
    build_psf_interpolator,
    build_psf_metric_interpolator,
    save_psf_interpolator,
    save_psf_metric_interpolator,
)

import ao_predict
from ao_predict import (
    InitDatasetRequest,
    OptionsConfig,
    RuntimeSettings,
    SetupConfig,
    SimulationConfig,
    run_simulations_by_state,
)
from ao_predict.analysis import load_analysis_dataset
from ao_predict.persistence import SimulationStore
from ao_predict.simulation import schema
from ao_predict.simulation.config import add_runtime_derived_options
from ao_predict.simulation.hybrid import (
    HybridSetup,
    HybridSimulation,
    _slot_aligned,
)
from ao_predict.simulation.runner import (
    _populate_result_stats,
    create_simulation_from_config,
    create_simulation_from_payload,
    prepare_simulation_payload,
)


def _ini_text() -> str:
    return (
        "[hybrid]\nscience_psf_file=science.pkl\nngs_metric_file=ngs.pkl\n"
        "ngs_magnitude_zeropoint=3.0e10\n"
        "[telescope]\nZenithAngle=20\nTelescopeDiameter=8.0\n"
        "[atmosphere]\nWavelength=500e-9\nr0_Value=0.16\nSeeing=0.6\nL0=25.0\n"
        "Cn2Heights=[0,5000]\nCn2Weights=[0.6,0.4]\nWindSpeed=[5,10]\nWindDirection=[0,90]\n"
        "[RTC]\nSensorFrameRate_LO=500.0\n"
        "[sensor_LO]\nNumberLenslets=[16]\nNumberPhotons=[100]\n"
        "[sources_LO]\nWavelength=[710e-9]\nZenith=[0.0]\nAzimuth=[0.0]\n"
        "[sources_science]\nWavelength=[1.0e-06]\nZenith=[0.0,1.0]\nAzimuth=[0.0,0.0]\n"
    )


def _base_payload(sim: HybridSimulation) -> dict[str, object]:
    return {
        "name": sim.name,
        "version": sim.version,
        "extra_stat_fields": {name: unit.to_string() for name, unit in sim.extra_stat_fields.items()},
        "ngs_mag_standard": sim.ngs_mag_standard,
    }


def _write_hybrid_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    ini_path = tmp_path / "mastsel.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")
    science_path = tmp_path / "science.pkl"
    ngs_path = tmp_path / "ngs.pkl"
    save_psf_interpolator(
        build_psf_interpolator(_science_samples()),
        science_path,
    )
    save_psf_metric_interpolator(
        build_psf_metric_interpolator(_ngs_samples()),
        ngs_path,
    )
    return ini_path, science_path, ngs_path


def _simulation_payload(tmp_path: Path, *, diagnostics_level: str | None = None) -> dict[str, object]:
    sim = HybridSimulation()
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)
    simulation_cfg = {
        "base_path": str(tmp_path),
        "config_path": ini_path.name,
    }
    if diagnostics_level is not None:
        simulation_cfg["diagnostics_level"] = diagnostics_level
    return dict(
        prepare_simulation_payload(
            sim,
            simulation_cfg,
        )
    )


def test_diagnostic_fields_follow_subclass_preparation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ao_predict.simulation import tiptop_config_backed

    class DoublePrecisionHybrid(HybridSimulation):
        def prepare_simulation_payload(self, base_simulation_payload, simulation_cfg):
            payload = super().prepare_simulation_payload(base_simulation_payload, simulation_cfg)
            payload["precision"] = "float64"
            return payload

    ini, science, ngs = _write_hybrid_inputs(tmp_path)
    parsed = []
    parse_ini = tiptop_config_backed.parse_ini

    def count_parse(text):
        parsed.append(text)
        return parse_ini(text)

    monkeypatch.setattr(tiptop_config_backed, "parse_ini", count_parse)
    payload = prepare_simulation_payload(DoublePrecisionHybrid(), {
        "config_path": str(ini),
        "precision": "float32",
        "diagnostics_level": "validation",
    })
    assert parsed == [_ini_text()]
    assert payload["diagnostic_fields"]["covariance/ctot"]["dtype"] == "float64"


def test_batch_declarations_preserve_hybrid_physical_precision(tmp_path, monkeypatch):
    ini, science, _ = _write_hybrid_inputs(tmp_path)
    config = replace(
        hybrid_ao_psf.load_model_configuration(ini, lo_model="mastsel", dtype="float32"),
        lo_model=hybrid_ao_psf.LowOrderModel.ANALYTICAL,
        ngs_psf_file=science,
        noise_model="sampled",
    )
    sim = HybridSimulation()
    monkeypatch.setattr(sim, "_load_model_configuration", lambda payload: config)
    fields = sim.prepare_diagnostic_fields({"precision": "float32", "diagnostics_level": "debug"})
    assert fields["covariance/ctot"]["dtype"] == "float32"
    history = fields["analytical/displacement_distribution/noise_displacements"]
    assert history["dtype"] == "float64"
    assert history["shape"] == [2**20, 2]


def test_preparing_another_ini_preserves_loaded_simulation(tmp_path: Path) -> None:
    sim = HybridSimulation()
    initial = _simulation_payload(tmp_path)
    sim.load_simulation_payload(initial)
    model, config, dtype = sim._model, sim.base_config, sim.dtype
    candidate = tmp_path / "second.ini"
    candidate.write_text(_ini_text().replace("ZenithAngle=20", "ZenithAngle=40"), encoding="utf-8")
    settings = {"config_path": str(candidate), "precision": "float64"}
    payload = prepare_simulation_payload(sim, settings)
    assert payload["base_config"] == candidate.read_text(encoding="utf-8")
    assert sim.base_config is config and sim._model is model and sim.dtype == dtype

    candidate.write_text("invalid INI", encoding="utf-8")
    with pytest.raises(MissingSectionHeaderError):
        prepare_simulation_payload(sim, settings)
    assert sim.base_config is config and sim._model is model and sim.dtype == dtype
    assert sim.base_config_text == initial["base_config"]


@pytest.mark.parametrize(("name", "expected"), [
    ("Hybrid", hybrid_ao_psf.DEFAULT_LO_MODEL),
    ("hybrid[mastsel]", "mastsel"),
    ("Hybrid[precomputed]", "precomputed"),
    ("ao_predict.simulation.hybrid:HybridSimulation[precomputed]", "precomputed"),
])
def test_preparation_records_model_from_simulation_name(tmp_path, name, expected, monkeypatch):
    ini = tmp_path / "model.ini"
    ini.write_text("[telescope]\nTelescopeDiameter=8", encoding="utf-8")
    sim = HybridSimulation()
    configuration = Mock(spec=hybrid_ao_psf.HybridConfiguration)
    configuration.prediction_inputs_checksum.return_value = "a" * 64
    loader = Mock(return_value=configuration)
    monkeypatch.setattr(sim, "_load_model_configuration", loader)
    payload = sim.prepare_simulation_payload(_base_payload(sim), {"name": name, "config_path": str(ini)})
    assert loader.call_args.args[0]["lo_model"] == expected
    assert payload["prediction_inputs_checksum"] == "a" * 64
    assert payload["lo_model"] == expected
    assert payload["name"] == sim.name
    assert sim._model is None


def test_hybrid_automatic_cache_path_depends_on_dataset(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.h5"
    simulation = HybridSimulation()
    simulation.configure_runtime({"cache": {"disk_bytes": 1000}}, dataset_path=dataset)
    original_path = simulation._cache_settings.disk_path

    monkeypatch.chdir(tmp_path)
    simulation.configure_runtime({"cache": {"disk_bytes": 2000}}, dataset_path=Path("dataset.h5"))
    assert simulation._cache_settings.disk_path == original_path
    assert simulation._cache_settings.disk_bytes == 2000

    simulation.configure_runtime({"cache": {"disk_bytes": 1000}}, dataset_path=tmp_path / "other.h5")
    assert simulation._cache_settings.disk_path != original_path


@pytest.mark.parametrize("automatic, clear_on_success", [(True, True), (True, False), (False, False)])
def test_hybrid_completion_cleans_only_enabled_automatic_cache(tmp_path, monkeypatch, automatic, clear_on_success):
    from ao_predict.simulation import hybrid

    dataset = tmp_path / "dataset.h5"
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(hybrid, "_dataset_cache_path", lambda _dataset: cache_dir)
    settings = {"disk_bytes": 1000, "clear_on_success": clear_on_success}
    if not automatic:
        settings["disk_path"] = cache_dir
    simulation = HybridSimulation()
    simulation.configure_runtime({"cache": settings}, dataset_path=dataset)
    payload = _simulation_payload(tmp_path)
    configuration = replace(
        simulation._load_model_configuration(payload),
        lo_model=hybrid_ao_psf.LowOrderModel.ANALYTICAL,
    )
    monkeypatch.setattr(simulation, "_load_model_configuration", lambda _payload: configuration)
    model = Mock(spec=hybrid_ao_psf.BaseModel, dtype=configuration.dtype)
    loader = Mock(return_value=model)
    monkeypatch.setattr(hybrid, "load_model", loader)
    simulation.load_simulation_payload(payload)
    assert loader.call_args.kwargs["cache"].directory == cache_dir.resolve()
    assert cache_dir.is_dir()

    simulation.complete_runtime()
    assert cache_dir.exists() is not clear_on_success
    simulation.complete_runtime()


def test_hybrid_ordered_cache_cleanup_preserves_readonly_paths(tmp_path, monkeypatch):
    from ao_predict.simulation import hybrid
    from ao_predict.simulation.api import _complete_runtime

    dataset = tmp_path / "dataset.h5"
    managed = tmp_path / "managed"
    monkeypatch.setattr(hybrid, "_dataset_cache_path", lambda _dataset: managed)

    def lookup(cache, entry_name, value):
        return cache.get_or_compute(entry_name, (), lambda: value, policy="ram_and_disk")

    shared = [tmp_path / "first", tmp_path / "last"]
    for index, path in enumerate(shared):
        seed = DiskCache(path=path, max_disk_bytes=2000, max_bytes=0)
        lookup(seed, "priority", index)
    seeded = {
        entry: (entry.read_bytes(), entry.stat().st_mtime_ns)
        for directory in shared
        for entry in directory.rglob("*.prepared")
    }
    assert len(seeded) == 2

    runtime = RuntimeSettings(specific_fields={
        "cache": {
            "ram_bytes": 0,
            "clear_on_success": True,
            "paths": [
                {"path": shared[0], "retention": "readonly"},
                {"retention": "lru", "max_disk_bytes": 2000},
                {"path": shared[1], "retention": "readonly"},
            ],
        },
    })
    simulation = HybridSimulation()
    simulation.configure_runtime(runtime.specific_fields, dataset_path=dataset)
    payload = _simulation_payload(tmp_path)
    configuration = replace(
        simulation._load_model_configuration(payload),
        lo_model=hybrid_ao_psf.LowOrderModel.ANALYTICAL,
    )
    monkeypatch.setattr(simulation, "_load_model_configuration", lambda _payload: configuration)
    loader = Mock(return_value=Mock(spec=hybrid_ao_psf.BaseModel, dtype=configuration.dtype))
    monkeypatch.setattr(hybrid, "load_model", loader)

    simulation.load_simulation_payload(payload)
    cache = loader.call_args.kwargs["cache"]
    assert cache.directory == managed
    assert lookup(cache, "priority", "miss") == 0
    assert not list(managed.rglob("*.prepared"))
    lookup(cache, "new-entry", "managed")
    assert len(list(managed.rglob("*.prepared"))) == 1

    store = Mock(spec=SimulationStore)
    store.num_sims.return_value = 2
    store.indices_with_state.return_value = np.array([0])
    _complete_runtime(store, simulation, runtime)
    assert managed.exists()

    store.indices_with_state.return_value = np.array([0, 1])
    _complete_runtime(store, simulation, runtime)
    _complete_runtime(store, simulation, runtime)
    assert not managed.exists()
    assert {
        entry: (entry.read_bytes(), entry.stat().st_mtime_ns)
        for directory in shared
        for entry in directory.rglob("*.prepared")
    } == seeded


@pytest.mark.parametrize("retention", ["lru", "warmup", "readonly"])
def test_hybrid_ordered_cache_rejects_cleanup_of_explicit_paths(tmp_path, retention):
    path = {"path": tmp_path / "shared", "retention": retention}
    if retention != "readonly":
        path["max_disk_bytes"] = 1000
    settings = {"paths": [path], "clear_on_success": True}
    with pytest.raises(ValueError, match="clear_on_success requires a dataset-managed writable path"):
        HybridSimulation().configure_runtime({"cache": settings}, dataset_path=tmp_path / "dataset.h5")


@pytest.mark.parametrize(
    "settings",
    [
        {"disk_bytes": 1000, "disk_path": "/explicit/cache", "clear_on_success": True},
        {"ram_bytes": 1000, "clear_on_success": True},
    ],
)
def test_hybrid_rejects_cleanup_without_an_automatic_disk_cache(tmp_path, settings):
    with pytest.raises(ValueError, match="clear_on_success requires disk_bytes and an omitted disk_path"):
        HybridSimulation().configure_runtime({"cache": settings}, dataset_path=tmp_path / "dataset.h5")


@pytest.mark.parametrize("cache", [{"disk_bytes": 1000}, {"paths": [{"retention": "lru", "max_disk_bytes": 1000}]}])
def test_hybrid_rejects_a_managed_cache_path_that_is_a_symlink(tmp_path, monkeypatch, cache):
    from ao_predict.simulation import hybrid

    cache_dir = tmp_path / "cache"
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    notes = unrelated / "notes.txt"
    notes.write_text("keep this", encoding="utf-8")
    cache_dir.symlink_to(unrelated, target_is_directory=True)
    monkeypatch.setattr(hybrid, "_dataset_cache_path", lambda _dataset: cache_dir)
    settings = hybrid._CacheSettings.from_mapping(
        {**cache, "clear_on_success": True}, tmp_path / "dataset.h5",
    )

    with pytest.raises(ValueError, match="Automatic cache cleanup requires a real directory"):
        settings.create_cache()

    assert cache_dir.is_symlink()
    assert list(unrelated.iterdir()) == [notes]


def test_hybrid_exports_and_short_name_resolution() -> None:
    from ao_predict import simulation

    assert ao_predict.HybridSimulation is HybridSimulation
    assert simulation.HybridSimulation is HybridSimulation


@pytest.mark.parametrize("name", ["Hybrid", "hybrid[mastsel]", "ao_predict.simulation.hybrid:HybridSimulation[mastsel]"])
def test_hybrid_name_resolves_through_public_config_path(tmp_path: Path, name: str) -> None:
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)

    sim, payload = create_simulation_from_config(
        {
            "name": name,
            "base_path": str(tmp_path),
            "config_path": ini_path.name,
        }
    )

    assert isinstance(sim, HybridSimulation)
    assert payload["name"] == sim.name
    assert payload["lo_model"] == "mastsel"
    assert isinstance(create_simulation_from_payload(payload)._model, hybrid_ao_psf.MastselPsfModel)


@pytest.mark.parametrize("name", ["Hybrid[]", "Hybrid[mastsel", "Hybrid[mastsel]extra"])
def test_invalid_selector_syntax(name):
    with pytest.raises(ValueError, match="Invalid simulation name"):
        create_simulation_from_config({"name": name})


def test_hybrid_payload_lifecycle_resolves_and_loads_interpolators(tmp_path: Path) -> None:
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)

    assert payload["base_config"] == _ini_text()
    assert payload["diagnostics_level"] == "none"
    assert "diagnostic_fields" not in payload
    assert schema.KEY_SIMULATION_META_FIELDS not in payload
    assert payload["config_source_path"] == str(tmp_path / "mastsel.ini")
    assert "precision" not in payload
    assert "model_overrides" not in payload

    sim.validate_simulation_payload(payload)
    sim.load_simulation_payload(payload)

    assert sim._model.science_psfs.psf_shape == (5, 5)
    assert set(sim._model.ngs_metrics.metric_names) == {"ee", "fwhm", "sr"}


def test_validation_rejects_replaced_prediction_library(tmp_path):
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    sim.validate_simulation_payload(payload)
    # Replace the library with a valid one at the same path and a different precision.
    save_psf_interpolator(
        build_psf_interpolator(_science_samples(), dtype="float64"),
        tmp_path / "science.pkl",
        overwrite=True,
    )
    with pytest.raises(ValueError, match="prediction inputs have changed"):
        sim.validate_simulation_payload(payload)


def test_instrument_consumes_its_inputs_and_loads_its_own_metadata(tmp_path):
    class InstrumentHybrid(HybridSimulation):
        def prepare_simulation_payload(self, base_simulation_payload, simulation_cfg):
            settings = dict(simulation_cfg)
            calibration = settings.pop("instrument_calibration")
            payload = super().prepare_simulation_payload(base_simulation_payload, settings)
            payload["calibration"] = calibration
            return payload

    ini, _, _ = _write_hybrid_inputs(tmp_path)
    sim = InstrumentHybrid()
    payload = prepare_simulation_payload(sim, {
        "config_path": str(ini), "instrument_calibration": "example", "diagnostics_level": "validation",
    })
    assert payload["calibration"] == "example"
    assert "instrument_calibration" not in payload
    sim.validate_simulation_payload(payload)
    sim.load_simulation_payload(payload)


def test_model_hooks_run_once_per_load_and_accept_libraries_from_the_ini(tmp_path):
    calls = []

    class InstrumentHybrid(HybridSimulation):
        def _load_model(self, configuration, *, cache):
            model = super()._load_model(configuration, cache=cache)
            calls.append(("load", model))
            return model

        def _customize_model(self, model, simulation_payload):
            calls.append(("customize", model))
            return model

    ini, science, metrics = _write_hybrid_inputs(tmp_path)
    sim = InstrumentHybrid()
    payload = sim.prepare_simulation_payload(_base_payload(sim), {"config_path": str(ini)})
    ini.unlink()
    sim.load_simulation_payload(payload)
    sim.load_setup_payload(_setup_payload())
    original = sim._model
    assert calls == [("load", original), ("customize", original)]
    first = sim.create(0, _options())
    assert first.runtime["model"] is sim.create(1, _options()).runtime["model"]
    sim.load_simulation_payload(payload)
    loaded = sim._model
    assert loaded is not original
    assert calls[2:] == [("load", loaded), ("customize", loaded)]


def test_model_hook_cannot_change_bound_precision(tmp_path):
    class InstrumentHybrid(HybridSimulation):
        change_precision = False

        def _customize_model(self, model, simulation_payload):
            if self.change_precision:
                return replace(model, dtype=np.float32)
            return model

    sim = InstrumentHybrid()
    payload = {**_simulation_payload(tmp_path), "precision": "float64"}
    sim.load_simulation_payload(payload)
    original = sim._model
    sim.change_precision = True

    with pytest.raises(ValueError, match="preserve the dataset precision"):
        sim.load_simulation_payload(payload)

    assert sim._model is original
    assert sim.dtype == np.float64


@pytest.mark.parametrize(
    ("lo_model", "error"),
    [
        ("unknown", "Invalid lo_model 'unknown'"),
        ("analytical", "Unsupported Analytical"),
    ],
)
def test_hybrid_propagates_model_configuration_errors(tmp_path, lo_model, error):
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    sim.load_simulation_payload(payload)
    model = sim._model
    payload["lo_model"] = lo_model

    for read in (sim.validate_simulation_payload, sim.load_simulation_payload):
        with pytest.raises(ValueError, match=error):
            read(payload)
        assert sim._model is model


def test_hybrid_validates_configured_policy(
    tmp_path: Path,
) -> None:
    payload = _simulation_payload(tmp_path)
    sim = HybridSimulation()
    sim.load_simulation_payload(payload)
    assert sim._model.non_psd_policy.value == "error"

    invalid_root = tmp_path / "invalid"
    invalid_root.mkdir()
    ini_path, _, _ = _write_hybrid_inputs(invalid_root)
    ini_path.write_text(ini_path.read_text().replace("[hybrid]", "[hybrid]\nnon_psd_policy=unsupported"))
    with pytest.raises(ValueError, match="non_psd_policy"):
        sim.prepare_simulation_payload(_base_payload(sim), {"config_path": str(ini_path)})
    with pytest.raises(ValueError, match="non_psd_policy"):
        sim.validate_simulation_payload(payload | {"base_config": ini_path.read_text()})


def test_hybrid_payload_retains_file_paths_and_diagnostic_units(
    tmp_path: Path,
) -> None:
    sim = HybridSimulation()
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)
    payload = dict(
        prepare_simulation_payload(
            sim,
            {
                "base_path": str(tmp_path),
                "config_path": ini_path.name,
                "diagnostics_level": "validation",
            },
        )
    )

    assert payload["base_config"] == ini_path.read_text()
    assert schema.KEY_SIMULATION_META_FIELDS not in payload
    assert not any(
        key.endswith(("_interpolator_provenance", "_interpolator_builder"))
        for key in payload
    )
    assert payload["diagnostic_fields"]["covariance/ctot"]["unit"] == "mas2"
    sim.validate_simulation_payload(payload)


def test_hybrid_load_simulation_payload_binds_model_before_setup(tmp_path: Path) -> None:
    sim = HybridSimulation()
    sim.load_simulation_payload(_simulation_payload(tmp_path))

    assert isinstance(sim._model, hybrid_ao_psf.MastselPsfModel)

    assert sim._model.science_psfs.psf_shape == (5, 5)
    assert set(sim._model.ngs_metrics.metric_names) == {"ee", "fwhm", "sr"}


def test_hybrid_prepares_requests_once_and_reuses_them_by_row(tmp_path, monkeypatch):
    simulation = HybridSimulation()
    simulation.load_simulation_payload(_simulation_payload(tmp_path))
    simulation.load_setup_payload(_setup_payload())
    options = [(7, _options()), (3, {**_options(), "zenith_angle": 30 * u.deg})]
    built = []
    prepare = hybrid_ao_psf.MastselPsfModel.prepare_requests

    def record_preparation(model, **observation_options):
        requests = prepare(model, **observation_options)
        built.append(requests)
        return requests

    monkeypatch.setattr(hybrid_ao_psf.MastselPsfModel, "prepare_requests", record_preparation)
    engine = Mock()
    monkeypatch.setattr("ao_predict.simulation.hybrid.simulate", engine)

    simulation.prepare_runtime_options(options)
    assert len(built) == 1
    assert [request.zenith_angle.to_value(u.deg) for request in built[0]] == [20, 30]

    for index, row in reversed(options):
        simulation.run(simulation.create(index, row))

    assert engine.call_args_list[0].args[0] is built[0][1]
    assert engine.call_args_list[1].args[0] is built[0][0]
    assert len(built) == 1


def test_hybrid_request_preparation_rejects_invalid_batch(tmp_path):
    simulation = HybridSimulation()
    simulation.load_simulation_payload(_simulation_payload(tmp_path))
    simulation.load_setup_payload(_setup_payload())
    valid = _options()
    invalid = {**valid, "zenith_angle": 91 * u.deg}

    simulation.prepare_runtime_options([(4, valid)])
    with pytest.raises(ValueError, match="zenith_angle"):
        simulation.prepare_runtime_options([(3, valid), (4, invalid)])

    assert simulation._prepared_requests is None


def test_hybrid_run_requires_a_prepared_request_for_the_row(tmp_path):
    simulation = HybridSimulation()
    simulation.load_simulation_payload(_simulation_payload(tmp_path))
    simulation.load_setup_payload(_setup_payload())
    context = simulation.create(4, _options())

    with pytest.raises(RuntimeError, match="prepare_runtime_options"):
        simulation.run(context)

    simulation.prepare_runtime_options([])
    with pytest.raises(KeyError, match="row 4"):
        simulation.run(context)


def test_hybrid_binds_interpolators_at_dataset_precision(tmp_path: Path, monkeypatch) -> None:
    def load_with_float64_default(ini, *, lo_model=None, ho_model=None, dtype=None):
        return hybrid_ao_psf.load_model_configuration(
            ini, ho_model=ho_model, lo_model=lo_model, dtype="float64" if dtype is None else dtype,
        )

    monkeypatch.setattr(
        "ao_predict.simulation.hybrid.load_model_configuration", load_with_float64_default,
    )
    payload = _simulation_payload(tmp_path)
    assert schema.KEY_SIMULATION_PRECISION not in payload
    first = HybridSimulation()
    first.load_simulation_payload(payload)
    assert first._model.ngs_metrics.dtype == np.dtype("float32")

    double = HybridSimulation()
    double.load_simulation_payload(payload | {schema.KEY_SIMULATION_PRECISION: "float64"})
    assert double._model.science_psfs.dtype == np.dtype("float64")
    assert double._model.ngs_metrics.dtype == np.dtype("float64")
    assert double._model.science_psfs is not first._model.science_psfs
    assert double._model.ngs_metrics is not first._model.ngs_metrics
    assert first._model.science_psfs.dtype == np.dtype("float32")


def test_hybrid_validate_simulation_payload_does_not_rebind_interpolators(tmp_path: Path) -> None:
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    sim.load_simulation_payload(payload)
    original = sim._model.science_psfs

    invalid = dict(payload)
    invalid["base_config"] = payload["base_config"].replace("science.pkl", "missing.pkl")
    with pytest.raises(FileNotFoundError, match="science_psf_file"):
        sim.validate_simulation_payload(invalid)

    assert sim._model.science_psfs is original


def test_direct_hybrid_load_requires_a_configured_science_psf_library(tmp_path: Path) -> None:
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    sim.load_simulation_payload(payload)
    previous = sim._model
    payload["base_config"] = payload["base_config"].replace("science_psf_file=science.pkl\n", "")

    with pytest.raises(ValueError, match="PSF prediction requires a science PSF library"):
        sim.load_simulation_payload(payload)

    assert sim._model is previous


def test_hybrid_load_simulation_payload_failure_does_not_partially_bind(tmp_path: Path) -> None:
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    payload["base_config"] = payload["base_config"].replace("science.pkl", "missing.pkl")

    with pytest.raises(FileNotFoundError, match="science_psf_file"):
        sim.load_simulation_payload(payload)

    with pytest.raises(TypeError, match="base config is not configured"):
        _ = sim.base_config


@pytest.mark.parametrize(
    "changes, error, message",
    [
        ({"diagnostics_level": "validation"}, ValueError, "diagnostic_fields"),
        ({"base_config": 42}, TypeError, "base_config"),
        ({"base_config": "invalid INI"}, MissingSectionHeaderError, "section headers"),
        ({"base_config": _ini_text().replace("ngs.pkl", "missing.pkl")}, FileNotFoundError, "ngs_metric_file"),
    ],
)
def test_hybrid_rejected_reload_preserves_bound_model_and_dataset_settings(
    tmp_path: Path, changes, error, message
) -> None:
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    sim.load_simulation_payload(payload)
    original_model = sim._model
    original_dtype = sim.dtype
    original_base = sim.base_config

    invalid = payload | {
        "base_config": payload["base_config"] + "\n; replacement INI\n",
        "precision": "float64",
        **changes,
    }
    with pytest.raises(error, match=message):
        sim.load_simulation_payload(invalid)

    assert sim._model is original_model
    assert sim.base_config is original_base
    assert sim.base_config_text == payload["base_config"]
    assert sim.dtype == original_dtype
    assert sim.diagnostics_level == payload["diagnostics_level"]


def test_hybrid_provider_uses_file_pixel_scale_and_passes_magnitude(tmp_path: Path) -> None:
    sim = HybridSimulation()
    payload = {**_simulation_payload(tmp_path), "precision": "float64"}
    sim.load_simulation_payload(payload)
    sim.load_setup_payload(_setup_payload())
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)
    request = sim._prepared_requests[0]
    assert request.ngs_flux is None
    np.testing.assert_array_equal(request.ngs_magnitude.to_value(u.mag), [14.0])
    result = context.runtime["model"].science_psfs.evaluate(
        zenith_angle=request.zenith_angle,
        wavelength=request.wavelength,
        x=request.science_positions[:, 0],
        y=request.science_positions[:, 1],
    )

    assert result.pixel_scale.to_value(u.mas) == pytest.approx(4.0)
    assert isinstance(result.metadata, PsfMetadata)
    assert result.metadata.wavelength.to_value(u.um) == pytest.approx(1.0)
    np.testing.assert_allclose(
        np.sum(result.psfs, axis=(-2, -1)),
        np.sum(_science_samples().psfs[0], axis=(-2, -1)),
        rtol=1.0e-6,
    )


def test_hybrid_create_applies_science_offsets_to_runtime_setup(tmp_path: Path) -> None:
    sim = HybridSimulation()
    payload = _simulation_payload(tmp_path)
    payload["base_config"] = str(payload["base_config"]).replace(
        "ZenithAngle=20", "ZenithAngle=19"
    )
    sim.load_simulation_payload(payload)
    sim.load_setup_payload(_setup_payload())
    options = {
        **_options(),
        schema.KEY_OPTION_SCI_DX: np.array([0.25, -0.25], dtype=np.float32) * u.arcsec,
        schema.KEY_OPTION_SCI_DY: np.array([0.5, 0.5], dtype=np.float32) * u.arcsec,
    }

    context = sim.create(0, options)

    assert context.setup is sim.setup
    np.testing.assert_allclose(context.setup.sci_r.to_value(u.arcsec), np.array([0.0, 1.0]))
    np.testing.assert_allclose(context.setup.sci_theta.to_value(u.deg), np.array([0.0, 0.0]))
    np.testing.assert_allclose(
        context.resolved_sci_r.to_value(u.arcsec),
        np.hypot([0.25, 0.75], [0.5, 0.5]),
    )
    np.testing.assert_allclose(
        context.resolved_sci_theta.to_value(u.deg),
        np.mod(np.rad2deg(np.arctan2([0.5, 0.5], [0.25, 0.75])), 360.0),
    )
    sim.prepare_runtime_options([(0, options)])
    request = sim._prepared_requests[0]
    np.testing.assert_allclose(
        request.science_positions.to_value(u.arcsec), [[0.25, 0.5], [0.75, 0.5]]
    )
    pre_engine_ini = ConfigParser()
    pre_engine_ini.read_string(context.runtime["model"].mastsel_ini)
    assert pre_engine_ini["sources_science"]["Zenith"] == "[0.0,1.0]"
    assert pre_engine_ini["sources_LO"]["Zenith"] == "[0.0]"
    assert pre_engine_ini["sensor_LO"]["NumberLenslets"] == "[16]"
    assert pre_engine_ini["telescope"]["ZenithAngle"] == "19"
    assert request.zenith_angle.to_value(u.deg) == pytest.approx(20.0)


@pytest.mark.parametrize("field", ["atm_profiles", "atm_wavelength", "r0", "seeing", "atm_profile_id", "zenith_angle"])
@pytest.mark.parametrize("accepts_atmosphere", [False, True])
def test_init_checks_explicit_atmosphere_before_applying_ini_defaults(tmp_path, monkeypatch, field, accepts_atmosphere):
    ini, _, _ = _write_hybrid_inputs(tmp_path)
    # Exercise the adapter with the same inputs under both model contracts.
    monkeypatch.setattr(hybrid_ao_psf.MastselPsfModel, "accepts_observation_atmosphere", accepts_atmosphere)
    setup = _setup_payload()
    profiles = setup.pop("atm_profiles")
    options = {"zenith_angle": [5, 25] * u.deg}
    if field == "atm_wavelength":
        setup[field] = 0.7 * u.um
    elif field == "atm_profiles":
        setup[field] = profiles
    elif field == "r0":
        options[field] = [0.16, 0.2] * u.m
    elif field == "seeing":
        options[field] = [0.6, 0.8] * u.arcsec
    elif field == "atm_profile_id":
        options[field] = np.array([0, 0])

    path = tmp_path / "atmosphere.h5"
    request = InitDatasetRequest(
        dataset_path=path,
        simulation=SimulationConfig(name="hybrid", specific_fields={"config_path": str(ini)}),
        setup=setup,
        options=OptionsConfig(options),
    )
    if not accepts_atmosphere and field != "zenith_angle":
        with pytest.raises(ValueError, match=rf"fixed atmosphere.*{field}"):
            ao_predict.init_dataset(request)
        assert not path.exists()
        return

    assert ao_predict.init_dataset(request) == 2
    store = SimulationStore(path)
    for index, angle in enumerate(options["zenith_angle"]):
        row = store.read_sim_options(index)
        assert row["zenith_angle"] == angle
        if field == "r0":
            assert row["r0"] == options[field][index]
        elif field == "seeing":
            expected = 0.98 * setup["atm_wavelength"].to(u.m) / options[field][index].to_value(u.rad)
            assert u.isclose(row["r0"], expected)
        else:
            assert u.isclose(row["r0"], 0.16 * u.m)


def test_init_dataset_rejects_hybrid_row_without_active_ngs(tmp_path: Path) -> None:
    ini, _, _ = _write_hybrid_inputs(tmp_path)
    path = tmp_path / "empty-ngs-row.h5"
    request = InitDatasetRequest(
        dataset_path=path,
        simulation={"name": "hybrid", "config_path": str(ini)},
        setup=_setup_payload(),
        options=OptionsConfig({
            "ngs_r": [[1.0, np.nan], [np.nan, np.nan]] * u.arcsec,
            "ngs_theta": [[0.0, np.nan], [np.nan, np.nan]] * u.deg,
            "ngs_magnitude": [[15.0, np.nan], [np.nan, np.nan]] * u.mag,
        }),
    )

    with pytest.raises(ValueError, match="at least one active NGS per row"):
        ao_predict.init_dataset(request)
    assert not path.exists()


@pytest.mark.parametrize("as_table", [False, True])
def test_dataset_rows_resolve_atmosphere_before_building_mastsel_request(tmp_path, as_table):
    ini, _, _ = _write_hybrid_inputs(tmp_path)
    setup = _setup_payload()
    setup["atm_wavelength"] = 0.7 * u.um
    setup["atm_profiles"]["1"] = {**setup["atm_profiles"]["0"], "name": "second", "r0": 0.31 * u.m}
    if as_table:
        options = ao_predict.TableOptionsConfig(
            columns=["atm_profile_id", "r0", "seeing"], units={"r0": "m", "seeing": "arcsec"},
            rows=[[0, None, None], [1, None, None], [1, 0.27, None], [1, None, 0.8]],
        )
    else:
        options = OptionsConfig({
            "atm_profile_id": np.array([0, 1, 1, 1]),
            "r0": [np.nan, np.nan, 0.27, np.nan] * u.m,
            "seeing": [np.nan, np.nan, np.nan, 0.8] * u.arcsec,
        })
    path = tmp_path / "profiles.h5"
    ao_predict.init_dataset(InitDatasetRequest(
        dataset_path=path, simulation={"name": "hybrid", "config_path": str(ini)}, setup=setup, options=options,
    ))
    store = SimulationStore(path)
    sim = create_simulation_from_payload(store.read_simulation())
    sim.load_setup_payload(store.read_setup())

    expected = [0.16, 0.31, 0.27, 0.98 * 0.7e-6 / (0.8 * u.arcsec).to_value(u.rad)] * u.m
    rows = [(i, add_runtime_derived_options(store.read_sim_options(i))) for i in range(len(expected))]
    sim.prepare_runtime_options(rows)
    for (i, row), r0 in zip(rows, expected, strict=True):
        assert u.isclose(row["r0"], r0)
        request = sim._prepared_requests[i]
        assert u.isclose(request.atmosphere.fried_parameter, r0)
        assert u.isclose(request.atmosphere.reference_wavelength, setup["atm_wavelength"])


@pytest.mark.parametrize("explicit_ngs", [False, True])
def test_hybrid_initialization_reads_ini_magnitudes_as_ngs_defaults(tmp_path, explicit_ngs):
    ini, _, _ = _write_hybrid_inputs(tmp_path)
    ini.write_text(
        ini.read_text()
        .replace("NumberPhotons=[100]\n", "")
        .replace(
            "Zenith=[0.0]\nAzimuth=[0.0]\n",
            "Zenith=[2.0, 4.0]\nAzimuth=[30.0, 60.0]\nMagnitude=[15.0, 16.0]\n",
        )
    )
    options = {"zenith_angle": [20, 20] * u.deg}
    if explicit_ngs:
        options.update({
            "ngs_r": [[3.0], [5.0]] * u.arcsec,
            "ngs_theta": [[15.0], [45.0]] * u.deg,
            "ngs_magnitude": [[17.0], [18.0]] * u.mag,
        })

    dataset = tmp_path / "hybrid.h5"
    ao_predict.init_dataset(InitDatasetRequest(
        dataset_path=dataset,
        simulation={"name": "hybrid", "config_path": str(ini)},
        setup={
            "ee_apertures": [50] * u.mas,
            "ngs_magnitude_zeropoint": 3e10 * u.photon / (u.m**2 * u.s),
        },
        options=OptionsConfig(options),
    ))

    store = SimulationStore(dataset)
    for index in range(2):
        row = store.read_sim_options(index)
        if explicit_ngs:
            expected_r = options["ngs_r"][index]
            expected_theta = options["ngs_theta"][index]
            expected_magnitudes = options["ngs_magnitude"][index]
        else:
            expected_r = [2.0, 4.0] * u.arcsec
            expected_theta = [30.0, 60.0] * u.deg
            expected_magnitudes = [15.0, 16.0] * u.mag
        np.testing.assert_array_equal(row["ngs_r"], expected_r)
        np.testing.assert_array_equal(row["ngs_theta"], expected_theta)
        np.testing.assert_array_equal(row["ngs_magnitude"], expected_magnitudes)


@pytest.mark.parametrize("setup_factor", [None, 2.0])
@pytest.mark.parametrize("model_area", [None, 45])
def test_default_photon_counts_use_model_photometry(tmp_path, monkeypatch, setup_factor, model_area):
    ini, _, _ = _write_hybrid_inputs(tmp_path)
    fixed = 1e10 * u.photon / (u.m**2 * u.s)
    monkeypatch.setattr(hybrid_ao_psf.MastselPsfModel, "fixed_ngs_magnitude_zeropoint", property(lambda self: fixed))
    if model_area is not None:
        monkeypatch.setattr(hybrid_ao_psf.MastselPsfModel, "ngs_collecting_area", property(lambda self: model_area * u.m**2))
    setup = {"ee_apertures": [50] * u.mas}
    if setup_factor is not None:
        setup["ngs_magnitude_zeropoint"] = setup_factor * fixed
    path = tmp_path / "photometry.h5"
    ao_predict.init_dataset(InitDatasetRequest(
        dataset_path=path, simulation={"name": "hybrid", "config_path": str(ini)},
        setup=setup, options=OptionsConfig({"zenith_angle": [20] * u.deg}),
    ))
    store = SimulationStore(path)
    sim = create_simulation_from_payload(store.read_simulation())
    sim.load_setup_payload(store.read_setup())
    row = add_runtime_derived_options(store.read_sim_options(0))
    sim.prepare_runtime_options([(0, row)])
    request = sim._prepared_requests[0]
    expected_area = (64 if model_area is None else model_area) * u.m**2
    photometry = WFSPhotometryConfig(collecting_area=expected_area, n_channels=16, frame_rate=500 * u.Hz, zeropoint=fixed)
    photons = magnitudes_to_photons_per_frame(request.ngs_magnitude, photometry)
    assert u.allclose(photons, [100] * u.photon)


@pytest.mark.parametrize("field", [
    "lo_model", "e2e_config_path", "model_overrides", "science_ho_psf_interpolator_path",
    "ngs_ho_metric_interpolator_path", "non_psd_policy", "science_psf_file", "ngs_metric_file", "ngs_psf_file",
    "noise_model", "prediction_inputs_checksum", "version",
])
def test_hybrid_rejects_unsupported_simulation_settings(tmp_path, field):
    ini, _, _ = _write_hybrid_inputs(tmp_path)
    with pytest.raises(ValueError, match=field):
        create_simulation_from_config({"name": "hybrid", "config_path": str(ini), field: "unusable"})


@pytest.mark.parametrize("name", ["Tiptop[analytical]", "ao_predict.simulation.tiptop:TiptopSimulation[mastsel]"])
def test_simulation_rejects_unsupported_name_selector(name):
    with pytest.raises(ValueError, match="does not accept a simulation name selector"):
        create_simulation_from_config({"name": name})


def test_mastsel_rows_reuse_model_across_profiles_and_payload_rebind(tmp_path):
    sim = HybridSimulation()
    setup = _setup_payload()
    setup["atm_profiles"]["1"] = {
        **setup["atm_profiles"]["0"], "name": "wind", "r0": 0.22 * u.m,
        "wind_speed": [7, 13] * u.m / u.s,
    }
    sim.load_simulation_payload(_simulation_payload(tmp_path))
    sim.load_setup_payload(setup)
    options = _options()
    options.pop(schema.KEY_OPTION_R0, None)
    sim.prepare_runtime_options([(0, options)])
    first_row = sim.create(0, options)
    first = sim._prepared_requests[0]
    sim.load_setup_payload({**setup, "ngs_magnitude_zeropoint": 2 * setup["ngs_magnitude_zeropoint"]})
    assert sim._prepared_requests is None
    second_options = {**options, "atm_profile_id": 1}
    sim.prepare_runtime_options([(1, second_options)])
    second_row = sim.create(1, second_options)
    second = sim._prepared_requests[1]
    model = first_row.runtime["model"]
    assert second_row.runtime["model"] is model
    assert model.ngs_magnitude_zeropoint == 3.0e10 * u.photon / (u.m**2 * u.s)
    assert first.atmosphere.fried_parameter != second.atmosphere.fried_parameter
    assert second.atmosphere.fried_parameter == 0.22 * u.m
    np.testing.assert_array_equal(second.atmosphere.wind_speeds.to_value(u.m / u.s), [7, 13])


def test_hybrid_subclass_can_customize_science_provider_at_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluations = []

    class ScienceProvider:
        def evaluate(self, *, zenith_angle, wavelength, x, y):
            del zenith_angle
            evaluations.append((x.to_value(u.arcsec), y.to_value(u.arcsec)))
            return PsfPrediction(
                psfs=np.full((2, 5, 5), 2.0, dtype=np.float32),
                pixel_scale=7.0 * u.mas,
                metadata=PsfMetadata(
                    wavelength=wavelength,
                    pixel_scale=7.0 * u.mas,
                    tel_diameter=9.0 * u.m,
                    tel_pupil=np.ones((3, 3), dtype=np.float32) * u.one,
                ),
            )

    class CustomHybrid(HybridSimulation):
        def _customize_model(self, model, simulation_payload):
            return replace(model, science_psfs=ScienceProvider())

    monkeypatch.setattr(
        "hybrid_ao_psf.mastsel.model._load_mavis_lo",
        lambda: _fake_mavis_lo(np.zeros((2, 2, 2), dtype=float)),
    )

    sim = CustomHybrid()
    sim.load_simulation_payload(_simulation_payload(tmp_path))
    sim.load_setup_payload(_setup_payload())
    options = {
        **_options(),
        schema.KEY_OPTION_SCI_DX: np.array([0.25, -0.25], dtype=np.float32) * u.arcsec,
        schema.KEY_OPTION_SCI_DY: np.array([0.5, 0.5], dtype=np.float32) * u.arcsec,
    }
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)
    assert context.runtime["model"] is sim._model
    sim.run(context)
    sim.finalize(context)

    expected_x = np.array([0.25, 0.75])
    expected_y = np.array([0.5, 0.5])
    [(resolved_x, resolved_y)] = evaluations
    np.testing.assert_allclose(resolved_x, expected_x)
    np.testing.assert_allclose(resolved_y, expected_y)
    assert context.result is not None
    assert context.result.meta["pixel_scale"].to_value(u.mas) == np.float32(7.0)
    assert context.result.meta["tel_diameter"].to_value(u.m) == np.float32(9.0)
    np.testing.assert_allclose(context.result.psfs, np.full((2, 5, 5), 2.0, dtype=np.float32))


def test_hybrid_run_calls_mastsel_with_metrics_and_converts_units(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = HybridSimulation()
    sim.load_simulation_payload({**_simulation_payload(tmp_path), "precision": "float64"})
    sim.load_setup_payload(_setup_payload())
    calls: dict[str, object] = {}

    class FakeMavisLO:
        def __init__(self, path2param, parameters_file, verbose=False):
            calls["init"] = (path2param, parameters_file, verbose)
            parser = ConfigParser()
            parser.optionxform = str
            parser.read(Path(path2param) / f"{parameters_file}.ini")
            calls["parser"] = parser
            self.error = False
            self.mas2nm = 2.0

        def computeTotalResidualMatrix(
            self,
            science_coords,
            ngs_coords,
            ngs_flux,
            ngs_frequency,
            star_sr,
            star_ee,
            star_fwhm,
            *,
            aNGS_FWHM_DL_mas=None,
            doAll=True,
        ):
            calls["ctot"] = (
                science_coords.copy(),
                ngs_coords.copy(),
                ngs_flux.copy(),
                ngs_frequency.copy(),
                star_sr.copy(),
                star_ee.copy(),
                star_fwhm.copy(),
                aNGS_FWHM_DL_mas,
                doAll,
            )
            return np.stack([np.eye(2), 4.0 * np.eye(2)])

    monkeypatch.setattr("hybrid_ao_psf.mastsel.model._load_mavis_lo", lambda: FakeMavisLO)

    science_positions = []
    evaluate_science = hybrid_ao_psf.ScienceHoPsfInterpolator.evaluate

    def observe_science(provider, **coordinates):
        science_positions.append((coordinates["x"], coordinates["y"]))
        return evaluate_science(provider, **coordinates)

    monkeypatch.setattr(hybrid_ao_psf.ScienceHoPsfInterpolator, "evaluate", observe_science)
    evaluations = []
    evaluate = hybrid_ao_psf.NgsHoPsfMetricInterpolator.evaluate

    def count_evaluations(provider, **coordinates):
        evaluations.append(provider)
        return evaluate(provider, **coordinates)

    monkeypatch.setattr(hybrid_ao_psf.NgsHoPsfMetricInterpolator, "evaluate", count_evaluations)
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)
    assert not evaluations and not science_positions
    sim.run(context)
    assert len(science_positions) == 1
    np.testing.assert_allclose(science_positions[0][0].to_value(u.arcsec), [0, 1])
    np.testing.assert_allclose(science_positions[0][1].to_value(u.arcsec), [0, 0])
    assert len(evaluations) == 1
    assert evaluations[0] is sim._model.ngs_metrics
    sim.finalize(context)
    extra = sim.build_extra_stats(context)

    science_coords, ngs_coords, ngs_flux, ngs_frequency, sr, ee, fwhm, dl, do_all = calls["ctot"]
    parser = calls["parser"]
    assert isinstance(parser, ConfigParser)
    assert parser["telescope"]["ZenithAngle"] == "20"
    np.testing.assert_allclose(
        np.fromstring(parser["sources_science"]["Zenith"].strip("[]"), sep=","),
        np.array([0.0, 1.0]),
    )
    np.testing.assert_allclose(
        np.fromstring(parser["sources_science"]["Azimuth"].strip("[]"), sep=","),
        np.array([0.0, 0.0]),
    )
    np.testing.assert_allclose(
        np.fromstring(parser["sources_science"]["Wavelength"].strip("[]"), sep=","),
        np.array([1.0e-6]),
    )
    assert parser["sources_LO"]["Zenith"] == "[0]"
    assert parser["sources_LO"]["Azimuth"] == "[0]"
    assert parser["sensor_LO"]["NumberLenslets"] == "[16]"
    assert parser["atmosphere"]["r0_Value"] == "0.16"
    assert "Seeing" not in parser["atmosphere"]
    assert parser["atmosphere"]["Cn2Heights"] == "[0,5000]"
    assert parser["atmosphere"]["Cn2Weights"] == "[0.6,0.4]"
    assert parser["atmosphere"]["WindSpeed"] == "[5,10]"
    assert parser["atmosphere"]["WindDirection"] == "[0,90]"
    np.testing.assert_allclose(science_coords, np.array([[0.0, 0.0], [1.0, 0.0]]), atol=1.0e-12)
    np.testing.assert_allclose(ngs_coords, np.array([[0.0, 0.0]]), atol=1.0e-12)
    np.testing.assert_array_equal(ngs_flux, np.array([18839.148236321827]))
    np.testing.assert_allclose(ngs_frequency, np.array([500.0]))
    np.testing.assert_allclose(sr, np.array([0.1]))
    np.testing.assert_allclose(ee, np.array([0.3]))
    np.testing.assert_allclose(fwhm, np.array([80.0]))
    assert dl is None
    assert do_all is True
    np.testing.assert_allclose(
        extra["jitter"].to_value(u.mas),
        np.sqrt(np.array([0.5, 2.0])),
        rtol=1.0e-6,
    )
    assert context.result is not None
    assert context.result.stats == {}


def test_hybrid_run_calls_upstream_engine_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hybrid_ao_psf.mastsel.model._load_mavis_lo",
        lambda: _fake_mavis_lo(np.zeros((2, 2, 2), dtype=float)),
    )
    calls: list[tuple[object, object, str]] = []

    def observed_simulate(request, *, lo_model, diagnostics):
        assert lo_model.ctot_correction is None
        calls.append((request, lo_model, diagnostics))
        return hybrid_ao_psf.simulate(request, lo_model=lo_model, diagnostics=diagnostics)

    monkeypatch.setattr("ao_predict.simulation.hybrid.simulate", observed_simulate)
    sim = HybridSimulation()
    sim.load_simulation_payload(_simulation_payload(tmp_path, diagnostics_level="validation"))
    sim.load_setup_payload(_setup_payload())
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)

    sim.run(context)

    assert len(calls) == 1
    _, lo_model, diagnostics = calls[0]
    assert lo_model.non_psd_policy.value == "error"
    assert diagnostics == "validation"
    assert context.runtime[HybridSimulation.KEY_RUNTIME_RESULT].diagnostics is not None
    assert lo_model.science_psfs is sim._model.science_psfs
    assert lo_model.ngs_metrics is sim._model.ngs_metrics
    assert isinstance(context.runtime[HybridSimulation.KEY_RUNTIME_RESULT], HybridResult)


def test_hybrid_subclass_forwards_exact_correction_once(tmp_path, monkeypatch):
    correction = HybridCtotCorrection(lambda ctot, context: None, {"fit": "fit.json"})

    configured = []

    class CorrectedHybrid(HybridSimulation):
        def _customize_model(self, model, simulation_payload):
            model = replace(model, ctot_correction=correction)
            configured.append(model)
            return model

    sim = CorrectedHybrid()
    sim.load_simulation_payload(_simulation_payload(tmp_path))
    sim.load_setup_payload(_setup_payload())
    calls = []
    sentinel = object()

    def engine(request, *, lo_model, diagnostics):
        calls.append(lo_model)
        assert lo_model.ctot_correction is correction
        return sentinel

    monkeypatch.setattr("ao_predict.simulation.hybrid.simulate", engine)
    work_items = [(index, _options()) for index in range(2)]
    sim.prepare_runtime_options(work_items)
    for index, options in work_items:
        context = sim.create(index, options)
        sim.run(context)
        assert context.runtime[HybridSimulation.KEY_RUNTIME_RESULT] is sentinel
    assert len(configured) == 1
    assert len(calls) == 2
    assert all(model is configured[0] for model in calls)


def test_hybrid_adapter_runs_real_mastsel(tmp_path: Path) -> None:
    pytest.importorskip("mastsel")
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)
    ini_path.write_text(
        _ini_text()
        .replace("TelescopeDiameter=8.0", "TelescopeDiameter=8.0\nTechnicalFoV=121")
        .replace(
            "[RTC]\n",
            "[DM]\nDmHeights=[0.0]\n[RTC]\n"
            "LoopGain_HO=0.5\nSensorFrameRate_HO=500.0\n"
            "LoopDelaySteps_HO=2\nLoopDelaySteps_LO=2\n",
        )
        .replace(
            "NumberLenslets=[16]\n",
            "NumberLenslets=[16]\nPixelScale=278.1\n"
            "WindowRadiusWCoG=2.75\nSigmaRON=0.5\n"
            "ExcessNoiseFactor=1.0\nDark=0.0\nSkyBackground=0.0\n"
            "ThresholdWCoG=0.5\nNewValueThrPix=0.0\n",
        ),
        encoding="utf-8",
    )
    sim = HybridSimulation()
    sim.load_simulation_payload(
        prepare_simulation_payload(
            sim,
            {
                "base_path": str(tmp_path),
                "config_path": ini_path.name,
            },
        )
    )
    sim.load_setup_payload(_setup_payload())
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)

    sim.run(context)
    sim.finalize(context)

    assert context.result is not None
    assert context.result.psfs.shape == (2, 5, 5)
    assert np.all(np.isfinite(context.result.psfs))
    assert np.all(sim.build_extra_stats(context)["jitter"] >= 0 * u.mas)


def test_hybrid_run_persists_jitter_through_public_dataset_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)
    dataset_path = tmp_path / "hybrid.h5"

    class FakeMavisLO:
        def __init__(self, path2param, parameters_file, verbose=False):
            del path2param, parameters_file, verbose
            self.error = False
            self.mas2nm = 2.0

        def computeTotalResidualMatrix(self, *args, **kwargs):
            del args, kwargs
            return np.stack([np.eye(2), 4.0 * np.eye(2)])

    monkeypatch.setattr("hybrid_ao_psf.mastsel.model._load_mavis_lo", lambda: FakeMavisLO)

    request = InitDatasetRequest(
        dataset_path=dataset_path,
        simulation=SimulationConfig(
            name="Hybrid",
            base_path=str(tmp_path),
            specific_fields={
                "config_path": ini_path.name,
            },
        ),
        setup=SetupConfig(
            ee_apertures=np.array([50.0]) * u.mas,
            specific_fields={
                "atm_wavelength": 0.5 * u.um,
                "atm_profiles": _setup_payload()["atm_profiles"],
                "lgs_r": np.array([]) * u.arcsec,
                "lgs_theta": np.array([]) * u.deg,
                "ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s),
                "sci_r": np.array([0.0, 1.0]) * u.arcsec,
                "sci_theta": np.array([0.0, 0.0]) * u.deg,
            },
        ),
        options=OptionsConfig(
            option_arrays={
                "wavelength": np.array([1.0]) * u.um,
                "zenith_angle": np.array([20.0]) * u.deg,
                "atm_profile_id": np.array([0]),
                "r0": np.array([0.16]) * u.m,
                "ngs_r": np.array([[0.0]]) * u.arcsec,
                "ngs_theta": np.array([[0.0]]) * u.deg,
                "ngs_magnitude": np.array([[14.0]]) * u.mag,
            }
        ),
        save_psfs=True,
    )
    ao_predict.init_dataset(request)

    ao_predict.validate_dataset_matches_request(dataset_path, request)

    summary = run_simulations_by_state(dataset_path, runtime={}, num_workers=1)

    assert summary.succeeded == 1
    store = SimulationStore(dataset_path)
    stats = store.read_simulation_stats(0)
    meta = store.read_simulation_meta(0)
    np.testing.assert_allclose(
        stats["jitter"].to_value(u.mas),
        np.sqrt(np.array([0.5, 2.0])),
        rtol=1.0e-6,
    )
    assert "norm_correction" not in meta
    assert set(meta) == {"pixel_scale", "tel_diameter", "tel_pupil"}
    assert store.read_analysis_diagnostics() == {}
    assert store.read_simulation_diagnostics(0) == {}

    assert store.read_simulation()["lo_model"] == "mastsel"

    # A completed older dataset can still be analysed after its input files are removed.
    with h5py.File(dataset_path, "r+") as handle:
        simulation = handle["simulation"]
        del simulation["config_source_path"]
        del simulation["version"]
        simulation["version"] = "0.0.1"
        simulation["science_ho_psf_interpolator_path"] = str(science_path)
        simulation["ngs_ho_metric_interpolator_path"] = str(ngs_path)
    science_path.unlink()
    ngs_path.unlink()
    with pytest.raises(ValueError, match="version mismatch"):
        create_simulation_from_payload(store.read_simulation())
    historical = load_analysis_dataset(dataset_path)
    assert historical.simulation_payload["name"] == (
        "ao_predict.simulation.hybrid:HybridSimulation"
    )
    assert historical.simulation_payload["version"] == "0.0.1"
    assert "model_overrides" not in historical.simulation_payload
    np.testing.assert_allclose(
        historical.sim(0).stats["jitter"].to_value(u.mas),
        stats["jitter"].to_value(u.mas),
    )
    assert historical.sim(0).psfs.shape == (2, 5, 5)


@pytest.mark.parametrize("full_flux", [1.0, 4.0])
def test_hybrid_normalizes_pixels_before_batch_storage_and_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_flux: float
) -> None:
    class FakeMavisLO:
        def __init__(self, path2param, parameters_file, verbose=False):
            del path2param, parameters_file, verbose
            self.error = False
            self.mas2nm = 2.0

        def computeTotalResidualMatrix(self, *args, **kwargs):
            del args, kwargs
            return np.stack([np.eye(2), 4.0 * np.eye(2)])

    metric_inputs = []

    class ObservingHybrid(HybridSimulation):
        def prepare_psfs_for_stats(self, psfs, setup, meta):
            metric_inputs.append(psfs)
            return super().prepare_psfs_for_stats(psfs, setup, meta)

    monkeypatch.setattr("hybrid_ao_psf.mastsel.model._load_mavis_lo", lambda: FakeMavisLO)
    sim = ObservingHybrid()
    sim.load_simulation_payload(_simulation_payload(tmp_path, diagnostics_level="debug"))
    sim.load_setup_payload(_setup_payload())
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)
    context.runtime["extra_stat_fields"] = dict(sim.extra_stat_fields)

    sim.run(context)
    upstream = replace(context.runtime[sim.KEY_RUNTIME_RESULT], full_flux=full_flux)
    context.runtime[sim.KEY_RUNTIME_RESULT] = upstream
    sim.finalize(context)

    assert set(context.result.meta) == {"pixel_scale", "tel_diameter", "tel_pupil"}
    np.testing.assert_array_equal(context.result.psfs, upstream.psfs / full_flux)
    np.testing.assert_array_equal(
        context.result.diagnostics["psfs_ho"],
        upstream.diagnostics.psfs_ho / full_flux,
    )

    _populate_result_stats(sim, context)
    assert len(metric_inputs) == 1
    np.testing.assert_array_equal(metric_inputs[0], upstream.psfs / full_flux)


@pytest.mark.parametrize("non_psd_policy", ["error", "clip"])
def test_hybrid_validation_diagnostics_are_persisted_and_readable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    non_psd_policy: str,
) -> None:
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)
    ini_path.write_text(ini_path.read_text().replace("[hybrid]", f"[hybrid]\nnon_psd_policy={non_psd_policy}"))
    dataset_path = tmp_path / "hybrid_validation.h5"

    class FakeMavisLO:
        def __init__(self, path2param, parameters_file, verbose=False):
            del path2param, parameters_file, verbose
            self.error = False
            self.mas2nm = 2.0

        def computeTotalResidualMatrix(self, *args, **kwargs):
            del args, kwargs
            second = 4.0 * np.eye(2)
            if non_psd_policy == "clip":
                second[1, 1] = -1.0
            return np.stack([np.eye(2), second])

    monkeypatch.setattr("hybrid_ao_psf.mastsel.model._load_mavis_lo", lambda: FakeMavisLO)

    ao_predict.init_dataset(
        InitDatasetRequest(
            dataset_path=dataset_path,
            simulation=SimulationConfig(
                name="Hybrid",
                base_path=str(tmp_path),
                specific_fields={
                    "config_path": ini_path.name,
                    "diagnostics_level": "validation",
                },
            ),
            setup=SetupConfig(
                ee_apertures=np.array([50.0]) * u.mas,
                specific_fields={
                    "atm_wavelength": 0.5 * u.um,
                    "atm_profiles": _setup_payload()["atm_profiles"],
                    "lgs_r": np.array([]) * u.arcsec,
                    "lgs_theta": np.array([]) * u.deg,
                    "ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s),
                    "sci_r": np.array([0.0, 1.0]) * u.arcsec,
                    "sci_theta": np.array([0.0, 0.0]) * u.deg,
                },
            ),
            options=OptionsConfig(
                option_arrays={
                    "wavelength": np.array([1.0]) * u.um,
                    "zenith_angle": np.array([20.0]) * u.deg,
                    "atm_profile_id": np.array([0]),
                    "r0": np.array([0.16]) * u.m,
                    "ngs_r": np.array([[0.0, np.nan]]) * u.arcsec,
                    "ngs_theta": np.array([[0.0, np.nan]]) * u.deg,
                    "ngs_magnitude": np.array([[14.0, np.nan]]) * u.mag,
                }
            ),
        )
    )

    store = SimulationStore(dataset_path)
    summary = run_simulations_by_state(dataset_path, runtime={}, num_workers=1)

    assert summary.succeeded == 1
    store.validate_schema()
    diagnostics = store.read_simulation_diagnostics(0)
    all_diagnostics = store.read_analysis_diagnostics()
    assert "diagnostics" not in store.read_simulation_stats(0)
    assert diagnostics["mastsel"]["angle_to_wavefront_scale"].to_value(u.nm / u.mas) == 2.0
    np.testing.assert_array_equal(diagnostics["covariance"]["psd_valid_mask"], [True, True])
    np.testing.assert_array_equal(
        diagnostics["covariance"]["psd_clipped"], [False, non_psd_policy == "clip"]
    )
    np.testing.assert_array_equal(diagnostics["hybrid"]["ngs_used"], [True, False])
    np.testing.assert_allclose(diagnostics["mastsel"]["ngs_metrics"]["ee"].to_value(u.one), [0.3, np.nan])
    rate = diagnostics["mastsel"]["frame_rate"]
    assert rate.dtype == np.float32 and rate.isscalar and rate == 500 * u.Hz
    expected_second = [[1.0, 0.0], [0.0, 0.0]] if non_psd_policy == "clip" else np.eye(2)
    ctot = diagnostics["covariance"]["ctot"]
    np.testing.assert_array_equal(ctot[0].to_value(u.mas**2), np.eye(2) * 0.25)
    np.testing.assert_array_equal(ctot[1].to_value(u.mas**2), expected_second)
    assert "effective_ini" not in diagnostics["mastsel"]
    assert "psfs_ho" not in diagnostics
    assert all_diagnostics["mastsel"]["frame_rate"].shape == (1,)


def test_hybrid_debug_string_diagnostics_read_as_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ini_path, science_path, ngs_path = _write_hybrid_inputs(tmp_path)
    dataset_path = tmp_path / "hybrid_debug.h5"

    class FakeMavisLO:
        def __init__(self, path2param, parameters_file, verbose=False):
            del path2param, parameters_file, verbose
            self.error = False
            self.mas2nm = 2.0

        def computeTotalResidualMatrix(self, *args, **kwargs):
            del args, kwargs
            return np.stack([np.eye(2), 4.0 * np.eye(2)])

    monkeypatch.setattr("hybrid_ao_psf.mastsel.model._load_mavis_lo", lambda: FakeMavisLO)

    ao_predict.init_dataset(
        InitDatasetRequest(
            dataset_path=dataset_path,
            simulation=SimulationConfig(
                name="Hybrid",
                base_path=str(tmp_path),
                specific_fields={
                    "config_path": ini_path.name,
                    "diagnostics_level": "debug",
                },
            ),
            setup=SetupConfig(
                ee_apertures=np.array([50.0]) * u.mas,
                specific_fields={
                    "atm_wavelength": 0.5 * u.um,
                    "atm_profiles": _setup_payload()["atm_profiles"],
                    "lgs_r": np.array([]) * u.arcsec,
                    "lgs_theta": np.array([]) * u.deg,
                    "ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s),
                    "sci_r": np.array([0.0, 1.0]) * u.arcsec,
                    "sci_theta": np.array([0.0, 0.0]) * u.deg,
                },
            ),
            options=OptionsConfig(
                option_arrays={
                    "wavelength": np.array([1.0]) * u.um,
                    "zenith_angle": np.array([20.0]) * u.deg,
                    "atm_profile_id": np.array([0]),
                    "r0": np.array([0.16]) * u.m,
                    "ngs_r": np.array([[0.0, np.nan]]) * u.arcsec,
                    "ngs_theta": np.array([[0.0, np.nan]]) * u.deg,
                    "ngs_magnitude": np.array([[14.0, np.nan]]) * u.mag,
                }
            ),
        )
    )

    summary = run_simulations_by_state(dataset_path, runtime={}, num_workers=1)

    assert summary.succeeded == 1
    runtime_ini_text = SimulationStore(dataset_path).read_simulation_diagnostics(0)["mastsel"]["effective_ini"]
    assert isinstance(runtime_ini_text, str)
    assert "[telescope]" in runtime_ini_text


def test_hybrid_debug_diagnostics_include_full_ctot_and_runtime_ini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctot_nm2 = np.stack([np.eye(2), 2.0 * np.eye(2)])
    monkeypatch.setattr(
        "hybrid_ao_psf.mastsel.model._load_mavis_lo",
        lambda: _fake_mavis_lo(ctot_nm2),
    )
    sim = HybridSimulation()
    sim.load_simulation_payload(_simulation_payload(tmp_path, diagnostics_level="debug"))
    sim.load_setup_payload(_setup_payload())
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)
    sim.run(context)
    sim.finalize(context)

    assert context.result is not None
    diagnostics = context.result.diagnostics
    assert "[telescope]" in diagnostics["mastsel/effective_ini"]
    assert diagnostics["psfs_ho"].shape == context.runtime["hybrid_result"].psfs.shape
    np.testing.assert_array_equal(
        diagnostics["psfs_ho"].to_value(u.one),
        context.runtime["hybrid_result"].diagnostics.psfs_ho,
    )
    np.testing.assert_allclose(
        diagnostics["covariance/ctot"].to_value(u.mas**2),
        np.stack([np.eye(2), 2.0 * np.eye(2)]) / 4.0,
    )


def test_hybrid_load_rejects_changed_diagnostic_field_specs(tmp_path: Path) -> None:
    payload = _simulation_payload(tmp_path, diagnostics_level="validation")
    fields = dict(payload["diagnostic_fields"])
    fields["mastsel/angle_to_wavefront_scale"] = {
        **fields["mastsel/angle_to_wavefront_scale"],
        "dtype": "float64",
    }
    payload["diagnostic_fields"] = fields

    with pytest.raises(
        ValueError,
        match="changed specs: mastsel/angle_to_wavefront_scale",
    ):
        HybridSimulation().load_simulation_payload(payload)


def test_hybrid_diagnostic_extension_fields_cannot_collide(tmp_path: Path) -> None:
    class CollidingHybrid(HybridSimulation):
        def _extend_hybrid_diagnostic_field_specs(self, diagnostics_level):
            del diagnostics_level
            return {
                "mastsel/angle_to_wavefront_scale": {
                    "dtype": "float32",
                    "shape": (),
                }
            }

    sim = CollidingHybrid()
    with pytest.raises(ValueError, match="collide"):
        prepare_simulation_payload(
            sim,
            {
                "base_path": str(tmp_path),
                "config_path": _write_hybrid_inputs(tmp_path)[0].name,
                "diagnostics_level": "validation",
            },
        )


def test_hybrid_diagnostic_extension_fields_are_appended(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ExtendedHybrid(HybridSimulation):
        def _extend_hybrid_diagnostic_field_specs(self, diagnostics_level):
            del diagnostics_level
            return {"project/custom_scalar": {"dtype": "float32", "shape": ()}}

        def _extend_hybrid_diagnostics(self, diagnostics_context):
            del diagnostics_context
            return {"project/custom_scalar": np.float32(12.5)}

    monkeypatch.setattr(
        "hybrid_ao_psf.mastsel.model._load_mavis_lo",
        lambda: _fake_mavis_lo(np.stack([np.eye(2), 2.0 * np.eye(2)])),
    )
    sim = ExtendedHybrid()
    payload = prepare_simulation_payload(
        sim,
        {
            "base_path": str(tmp_path),
            "config_path": _write_hybrid_inputs(tmp_path)[0].name,
            "diagnostics_level": "validation",
        },
    )
    assert "project/custom_scalar" in payload["diagnostic_fields"]
    sim.load_simulation_payload(payload)
    sim.load_setup_payload(_setup_payload())
    options = _options()
    sim.prepare_runtime_options([(0, options)])
    context = sim.create(0, options)
    sim.run(context)
    sim.finalize(context)

    assert context.result is not None
    assert context.result.diagnostics["project/custom_scalar"] == pytest.approx(12.5)
    assert "mastsel/angle_to_wavefront_scale" in context.result.diagnostics


def test_hybrid_rejects_missing_ngs(tmp_path) -> None:
    sim = HybridSimulation()
    sim.load_simulation_payload(_simulation_payload(tmp_path))
    sim.load_setup_payload(_setup_payload())
    with pytest.raises(ValueError, match="at least one active NGS"):
        sim.create(0, {**_options(), "ngs_used": np.array([False])})
    with pytest.raises(ValueError, match="at least one active NGS"):
        sim.create(0, {})


def _fake_mavis_lo(ctot_nm2: np.ndarray) -> type:
    class FakeMavisLO:
        def __init__(self, path2param, parameters_file, verbose=False):
            del path2param, parameters_file, verbose
            self.error = False
            self.mas2nm = 2.0

        def computeTotalResidualMatrix(self, *args, **kwargs):
            del args, kwargs
            return np.asarray(ctot_nm2, dtype=float)

    return FakeMavisLO


def _setup_payload() -> dict[str, object]:
    return {
        "ee_apertures": np.array([50.0]) * u.mas,
        "peak_method": "gaussian_fit",
        "fwhm_summary": "geom",
        "ee_geometry": "ensquared",
        "ee_center": "image",
        "atm_wavelength": 0.5 * u.um,
        "atm_profiles": {
            "0": {
                "name": "default",
                "r0": 0.16 * u.m,
                "L0": 25.0 * u.m,
                "cn2_heights": np.array([0.0, 5000.0]) * u.m,
                "cn2_weights": np.array([0.6, 0.4]) * u.one,
                "wind_speed": np.array([5.0, 10.0]) * u.m / u.s,
                "wind_direction": np.array([0.0, 90.0]) * u.deg,
            }
        },
        "lgs_r": np.array([], dtype=float) * u.arcsec,
        "lgs_theta": np.array([], dtype=float) * u.deg,
        "ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s),
        "sci_r": np.array([0.0, 1.0]) * u.arcsec,
        "sci_theta": np.array([0.0, 0.0]) * u.deg,
    }


def _setup() -> HybridSetup:
    sim = HybridSimulation()
    return sim._parse_setup_payload(_setup_payload())


def _options() -> dict[str, object]:
    return {
        "wavelength": 1.0 * u.um,
        "zenith_angle": 20.0 * u.deg,
        "atm_profile_id": 0,
        "r0": 0.16 * u.m,
        "ngs_r": np.array([0.0]) * u.arcsec,
        "ngs_theta": np.array([0.0]) * u.deg,
        "ngs_magnitude": np.array([14.0]) * u.mag,
        "ngs_used": np.array([True]),
    }


def _science_samples() -> PsfSamples:
    psfs = np.zeros((1, 2, 5, 5), dtype=np.float32)
    psfs[0, 0, 2, 2] = 0.5
    psfs[0, 1, 2, 2] = 0.75
    return PsfSamples(
        zenith_angle=np.array([20.0]) * u.deg,
        wavelength=np.array([1.0]) * u.um,
        x=np.array([0.0, 1.0]) * u.arcsec,
        y=np.array([0.0, 0.0]) * u.arcsec,
        psfs=psfs,
        pixel_scale=np.array([4.0]) * u.mas,
        tel_diameter=8.0 * u.m,
        tel_pupil=np.ones((5, 5), dtype=np.float32) * u.one,
    )


def _ngs_samples() -> PsfMetricSamples:
    return PsfMetricSamples(
        zenith_angle=np.array([20.0, 30.0]) * u.deg,
        x=np.array([0.0, 1.0, 0.0]) * u.arcsec,
        y=np.array([0.0, 0.0, 1.0]) * u.arcsec,
        ee=np.array([[0.3, 0.31, 0.32], [0.33, 0.34, 0.35]]) * u.one,
        fwhm=np.array([[80.0, 81.0, 82.0], [83.0, 84.0, 85.0]]) * u.mas,
        sr=np.array([[0.1, 0.11, 0.12], [0.13, 0.14, 0.15]]) * u.one,
    )


def test_e2e_debug_diagnostics_align_active_stars_to_batch_slots() -> None:
    fields = hybrid_ao_psf.diagnostic_fields("precomputed", "debug", psf_shape=(4, 4))
    used = np.array([True, False, True])

    gains = _slot_aligned(
        [0.8, 0.9] * u.one, used, fields["e2e_calibrated/sensing_gains"]["shape"]
    )
    np.testing.assert_array_equal(gains.value, [0.8, np.nan, 0.9])

    reconstructor = np.arange(8, dtype=float).reshape(2, 4) * u.one
    padded = _slot_aligned(
        reconstructor, used, fields["e2e_calibrated/reconstructor"]["shape"]
    )
    assert padded.shape == (2, 3, 2)
    np.testing.assert_array_equal(padded[:, used].reshape(2, 4), reconstructor)
    assert np.isnan(padded[:, ~used]).all()

    covariance = np.arange(16, dtype=float).reshape(4, 4) * u.mas**2
    padded = _slot_aligned(
        covariance, used, fields["e2e_calibrated/reconstructor_noise_covariance"]["shape"]
    )
    assert padded.shape == (3, 2, 3, 2)
    np.testing.assert_array_equal(padded[used, :, :, :][:, :, used, :].reshape(4, 4), covariance)
    assert np.isnan(padded[~used]).all()
    assert np.isnan(padded[:, :, ~used]).all()
