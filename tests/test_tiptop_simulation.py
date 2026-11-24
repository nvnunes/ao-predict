from __future__ import annotations

import configparser
from pathlib import Path
import sys
import types

import numpy as np
import pytest
from astropy import units as u

from ao_predict.simulation import SimulationResult, TiptopBaseConfig, TiptopSimulation
from ao_predict.simulation.config import add_runtime_derived_options


def _ini_text() -> str:
    return (
        "[main]\nvalue = 42\n"
        "[science]\nwavelength_um = 1.65\n"
        "[telescope]\nZenithAngle=20\nTelescopeDiameter=8.0\n"
        "[atmosphere]\nWavelength=500e-9\nr0_Value=0.16\nL0=25.0\nCn2Heights=[0,5000]\nCn2Weights=[0.6,0.4]\nWindSpeed=[5,10]\nWindDirection=[0,90]\n"
        "[RTC]\nSensorFrameRate_LO=500.0\n"
        "[sensor_science]\nTelescopeDiameterForPixelScale=9.6556\nPixelScale=8.8\n"
        "[sensor_LO]\nNumberLenslets=[16]\nNumberPhotons=[100]\n"
        "[sources_LO]\nWavelength=[710e-9]\nZenith=[1.0]\nAzimuth=[0.0]\n"
        "[sources_science]\nWavelength=[1.65e-06]\nZenith=[0.0,1.0]\nAzimuth=[0.0,90.0]\n"
    )


def _base_simulation_payload(sim: TiptopSimulation) -> dict[str, object]:
    return {
        "name": sim.name,
        "version": sim.version,
        "extra_stat_fields": {name: unit.to_string() for name, unit in sim.extra_stat_fields.items()},
        "ngs_mag_standard": sim.ngs_mag_standard,
    }


def _prepare_simulation_payload(sim: TiptopSimulation, simulation_cfg: dict[str, object]) -> dict[str, object]:
    return sim.prepare_simulation_payload(_base_simulation_payload(sim), simulation_cfg)


def test_tiptop_config_roundtrip(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    assert "base_config" in simulation_payload
    assert isinstance(simulation_payload["base_config"], str)
    assert simulation_payload["base_config"] == _ini_text()
    assert simulation_payload["config_source_path"] == str(ini_path.resolve())

    sim.load_simulation_payload(simulation_payload)
    assert sim._base_config is not None
    assert isinstance(sim.base_config, TiptopBaseConfig)
    assert sim._base_config.parser["main"]["value"] == "42"
    assert sim._base_config.parser["science"]["wavelength_um"] == "1.65"


def test_tiptop_config_path_resolves_relative_to_base_path(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(
        sim,
        {
            "base_path": str(tmp_path),
            "config_path": ini_path.name,
        },
    )

    assert simulation_payload["base_config"] == _ini_text()


def test_tiptop_validate_simulation_payload_does_not_rebind_loaded_config(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    original_base_config = sim.base_config

    invalid_payload = dict(simulation_payload)
    invalid_payload["base_config"] = "not an ini file"
    with pytest.raises(configparser.Error):
        sim.validate_simulation_payload(invalid_payload)

    assert sim.base_config is original_base_config
    assert sim.base_config.parser["main"]["value"] == "42"


def test_tiptop_load_simulation_payload_rejects_malformed_ini_without_binding():
    sim = TiptopSimulation()

    with pytest.raises(configparser.Error):
        sim.load_simulation_payload(
            {
                "name": sim.name,
                "version": sim.version,
                "extra_stat_fields": {name: unit.to_string() for name, unit in sim.extra_stat_fields.items()},
                "base_config": "not an ini file",
            }
        )

    with pytest.raises(TypeError, match="base config is not configured"):
        _ = sim.base_config


def test_tiptop_prepare_simulation_payload_requires_config_path(tmp_path: Path):
    sim = TiptopSimulation()

    with pytest.raises(ValueError, match="config_path"):
        _prepare_simulation_payload(sim, {})

    with pytest.raises(TypeError, match="config_path"):
        _prepare_simulation_payload(sim, {"config_path": 42})

    with pytest.raises(FileNotFoundError, match="TIPTOP INI file not found"):
        _prepare_simulation_payload(sim, {"config_path": str(tmp_path / "missing.ini")})


def test_tiptop_rejects_unsupported_diagnostics_level(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    with pytest.raises(ValueError, match="does not support diagnostics_level"):
        _prepare_simulation_payload(
            sim,
            {
                "config_path": str(ini_path),
                "diagnostics_level": "validation",
            },
        )


def test_tiptop_create_context(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    setup = {
        "ee_apertures": np.array([50.0, 100.0]) * u.mas,
        "ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s),
        "sci_r": np.array([0.0, 1.0]) * u.arcsec,
        "atm_profiles": {
            "0": {
                "name": "default",
                "r0": 0.16 * u.m,
                "L0": 25.0 * u.m,
                "cn2_heights": np.array([0.0, 5000.0]) * u.m,
                "cn2_weights": np.array([0.6, 0.4]) * u.one,
                "wind_speed": np.array([5.0, 10.0]) * u.m / u.s,
                "wind_direction": np.array([0.0, 90.0]) * u.deg,
            },
            "1": {
                "name": "alt",
                "r0": 0.20 * u.m,
                "L0": 30.0 * u.m,
                "cn2_heights": np.array([0.0, 4000.0, 8000.0]) * u.m,
                "cn2_weights": np.array([0.5, 0.3, 0.2]) * u.one,
                "wind_speed": np.array([4.0, 8.0, 12.0]) * u.m / u.s,
                "wind_direction": np.array([10.0, 50.0, 90.0]) * u.deg,
            },
        },
    }
    options = {
        "wavelength": 1.65 * u.um,
        "zenith_angle": 25.0 * u.deg,
        "r0": 0.12 * u.m,
        "ngs_r": np.array([10.0, np.nan, 20.0]) * u.arcsec,
        "ngs_theta": np.array([0.0, np.nan, 180.0]) * u.deg,
        "ngs_magnitude": np.array([0.0, np.nan, 14.0]) * u.mag,
        "ngs_used": np.array([True, False, True]),
        "atm_profile_id": 1,
        "sci_dx": np.array([1.0, 2.0], dtype=np.float32) * u.arcsec,
        "sci_dy": np.array([0.0, 3.0], dtype=np.float32) * u.arcsec,
    }
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload({"ee_apertures": setup["ee_apertures"]}, setup)
    sim.load_setup_payload(setup_payload)
    ctx = sim.create(index=3, options=options)

    assert ctx.index == 3
    assert ctx.setup is not None
    assert ctx.runtime["effective_parser"] is not None
    assert sim._base_config is not None
    assert ctx.runtime["effective_parser"] is not sim._base_config.parser
    assert ctx.setup.ngs_magnitude_zeropoint.to_value(u.photon / (u.m**2 * u.s)) > 0.0
    assert ctx.setup.atm_wavelength.to_value(u.um) == pytest.approx(0.5)
    assert ctx.setup is sim.setup
    np.testing.assert_allclose(ctx.setup.sci_r, np.array([0.0, 1.0]) * u.arcsec)
    np.testing.assert_allclose(ctx.setup.sci_theta, np.array([0.0, 90.0]) * u.deg)
    np.testing.assert_allclose(
        ctx.resolved_sci_r, np.array([1.0, np.sqrt(20.0)]) * u.arcsec
    )
    np.testing.assert_allclose(
        ctx.resolved_sci_theta,
        np.array([0.0, np.rad2deg(np.arctan2(4.0, 2.0))]) * u.deg,
    )
    assert ctx.runtime["effective_parser"]["sources_science"]["Wavelength"] == "[1.650000e-06]"
    np.testing.assert_allclose(
        np.fromstring(ctx.runtime["effective_parser"]["sources_science"]["Zenith"].strip("[]"), sep=","),
        ctx.resolved_sci_r.to_value(u.arcsec),
        rtol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.fromstring(ctx.runtime["effective_parser"]["sources_science"]["Azimuth"].strip("[]"), sep=","),
        ctx.resolved_sci_theta.to_value(u.deg),
        rtol=1.0e-5,
    )
    # Pixel scale remains whatever is defined in the base INI for generic TIPTOP behavior.
    assert float(ctx.runtime["effective_parser"]["sensor_science"]["PixelScale"]) == pytest.approx(8.8, abs=1e-4)
    # NGS overrides keep only active stars and compute LO photons from ngs_magnitude.
    selected = ctx.runtime["active_ngs"]
    np.testing.assert_array_equal(selected.r, [10, 20] * u.arcsec)
    np.testing.assert_array_equal(selected.theta, [0, 180] * u.deg)
    np.testing.assert_array_equal(selected.magnitude, [0, 14] * u.mag)
    assert ctx.runtime["effective_parser"]["sources_LO"]["Zenith"] == "[10,20]"
    assert ctx.runtime["effective_parser"]["sources_LO"]["Azimuth"] == "[0,180]"
    np.testing.assert_array_equal(ctx.options["ngs_used"], np.array([True, False, True]))
    photons = np.fromstring(ctx.runtime["effective_parser"]["sensor_LO"]["NumberPhotons"].strip("[]"), sep=",")
    assert photons.size == 2
    np.testing.assert_array_equal(photons, np.array([15000000.0, 38.0]))
    # Selected atmospheric profile is applied; effective config carries Seeing (not r0_Value).
    assert "r0_Value" not in ctx.runtime["effective_parser"]["atmosphere"]
    assert float(ctx.runtime["effective_parser"]["atmosphere"]["Seeing"]) > 0.0
    assert float(ctx.runtime["effective_parser"]["atmosphere"]["L0"]) == pytest.approx(30.0)
    np.testing.assert_allclose(
        np.fromstring(ctx.runtime["effective_parser"]["atmosphere"]["Cn2Heights"].strip("[]"), sep=","),
        np.array([0.0, 4000.0, 8000.0]),
    )
    np.testing.assert_allclose(
        np.fromstring(ctx.runtime["effective_parser"]["atmosphere"]["Cn2Weights"].strip("[]"), sep=","),
        np.array([0.5, 0.3, 0.2]),
    )
    np.testing.assert_allclose(
        np.fromstring(ctx.runtime["effective_parser"]["atmosphere"]["WindSpeed"].strip("[]"), sep=","),
        np.array([4.0, 8.0, 12.0]),
    )
    np.testing.assert_allclose(
        np.fromstring(ctx.runtime["effective_parser"]["atmosphere"]["WindDirection"].strip("[]"), sep=","),
        np.array([10.0, 50.0, 90.0]),
    )

    # An empty selection retains the configured low-order sources.
    empty = sim.create(4, {**options, "ngs_used": np.zeros(3, dtype=bool)})
    absent = sim.create(5, {k: v for k, v in options.items() if not k.startswith("ngs_")})
    for context in (empty, absent):
        stars = context.runtime["active_ngs"]
        np.testing.assert_array_equal(stars.r, [] * u.arcsec)
        np.testing.assert_array_equal(stars.theta, [] * u.deg)
        np.testing.assert_array_equal(stars.magnitude, [] * u.mag)
        assert context.runtime["effective_parser"]["sources_LO"]["Zenith"] == "[1.0]"


def test_tiptop_validate_setup_payload_does_not_rebind_loaded_setup(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)

    original_setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(original_setup_payload)
    original_setup = sim.setup

    candidate_setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([25.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 4.0e10 * u.photon / (u.m**2 * u.s)},
    )
    sim.validate_setup_payload(candidate_setup_payload)

    assert sim.setup is original_setup
    np.testing.assert_allclose(
        sim.setup.ee_apertures.to_value(u.mas),
        np.array([50.0, 100.0]),
    )
    assert sim.setup.ngs_magnitude_zeropoint.to_value(u.photon / (u.m**2 * u.s)) == pytest.approx(
        3.0e10
    )


def test_tiptop_create_context_leaves_ini_ngs_when_options_omit_ngs(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)

    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(setup_payload)

    ctx = sim.create(
        index=0,
        options={
            "wavelength": 1.65 * u.um,
            "zenith_angle": 25.0 * u.deg,
            "r0": 0.12 * u.m,
            "atm_profile_id": 0,
        },
    )

    assert ctx.runtime["effective_parser"]["sources_LO"]["Zenith"] == "[1.0]"
    assert ctx.runtime["effective_parser"]["sources_LO"]["Azimuth"] == "[0.0]"
    assert ctx.runtime["effective_parser"]["sensor_LO"]["NumberPhotons"] == "[100]"


@pytest.mark.parametrize("use_ini_defaults", [False, True])
def test_tiptop_prepare_options_payload_loads_defaults_from_ini(
    tmp_path: Path, use_ini_defaults: bool
):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)

    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s)},
    )

    assert setup_payload["atm_wavelength"].to_value(u.nm) == pytest.approx(500)
    assert setup_payload["atm_profiles"][0]["r0"].to_value(u.m) == pytest.approx(0.16)

    if use_ini_defaults:
        explicit_options = {}
        expected_wavelength = [1.65, 1.65]
        expected_zenith_angle = [20.0, 20.0]
        expected_r0 = [0.16, 0.16]
    else:
        expected_wavelength = [1.25, 2.2]
        expected_zenith_angle = [15.0, 25.0]
        expected_r0 = [0.10, 0.14]
        explicit_options = {
            "wavelength": np.array(expected_wavelength) * u.um,
            "zenith_angle": np.array(expected_zenith_angle) * u.deg,
            "r0": np.array(expected_r0) * u.m,
        }
    options_payload = sim.prepare_options_payload(2, setup_payload, explicit_options)

    np.testing.assert_array_equal(options_payload["atm_profile_id"], [0, 0])
    np.testing.assert_allclose(options_payload["wavelength"].to_value(u.um), expected_wavelength)
    np.testing.assert_allclose(options_payload["zenith_angle"].to_value(u.deg), expected_zenith_angle)
    np.testing.assert_allclose(options_payload["r0"].to_value(u.m), expected_r0)

    np.testing.assert_allclose(
        options_payload["ngs_r"].to_value(u.arcsec),
        np.array([[1.0], [1.0]]),
    )
    np.testing.assert_allclose(
        options_payload["ngs_theta"].to_value(u.deg),
        np.array([[0.0], [0.0]]),
    )
    assert options_payload["ngs_magnitude"].shape == (2, 1)
    np.testing.assert_allclose(
        options_payload["ngs_magnitude"].to_value(u.mag),
        np.full((2, 1), 12.940228147639203),
        rtol=0,
        atol=1e-12,
    )


def test_tiptop_writes_detector_counts_for_ini_magnitudes(tmp_path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(
        _ini_text().replace("NumberPhotons=[100]\n", "").replace(
            "Azimuth=[0.0]\n", "Azimuth=[0.0]\nMagnitude=[14.5]\n"
        )
    )
    sim.load_simulation_payload(_prepare_simulation_payload(sim, {"config_path": str(ini_path)}))
    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": [50] * u.mas},
        {"ngs_magnitude_zeropoint": 3e10 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(setup_payload)
    options = sim.prepare_options_payload(1, setup_payload, {})
    row = add_runtime_derived_options({key: value[0] for key, value in options.items()})
    context = sim.create(0, row)

    effective = context.runtime["effective_parser"]
    assert effective["sensor_LO"]["NumberPhotons"] == "[24]"
    assert "Magnitude" not in effective["sources_LO"]
    assert sim.base_config.parser["sources_LO"]["Magnitude"] == "[14.5]"


@pytest.mark.parametrize('full_flux', [False, True])
def test_tiptop_run_finalize_with_stubbed_tiptop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               full_flux: bool):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(
        (
            "[telescope]\nZenithAngle=20\nTelescopeDiameter=8.0\n"
            "[atmosphere]\nWavelength=500e-9\nr0_Value=0.16\nL0=25\nCn2Heights=[0,5000]\nCn2Weights=[0.6,0.4]\nWindSpeed=[5,10]\nWindDirection=[0,90]\n"
            "[RTC]\nSensorFrameRate_LO=500.0\n"
            "[sensor_LO]\nNumberLenslets=[16]\nNumberPhotons=[100]\n"
            "[sources_LO]\nWavelength=[710e-9]\nZenith=[10.0,20.0,30.0]\nAzimuth=[0.0,120.0,240.0]\n"
            "[sources_science]\nWavelength=[1.65e-06]\nZenith=[0.0,1.0,2.0]\nAzimuth=[0.0,90.0,180.0]\n"
        ),
        encoding="utf-8",
    )

    class _Img:
        def __init__(self, value: float):
            self.sampling = np.full((4, 4), value, dtype=np.float32)

    class FakeBaseSimulation:
        def __init__(self, *_args, **kwargs):
            self.kwargs = kwargs
            self.sr = np.array([0.1, 0.2, 0.3], dtype=np.float32)
            self.ee = np.array([0.4, 0.5, 0.6], dtype=np.float32)
            self.fwhm = np.array([50.0, 60.0, 70.0], dtype=np.float32)
            self.results = [_Img(0.1), _Img(0.2), _Img(0.3)]
            self.N = 6
            self.mask = types.SimpleNamespace(sampling=np.ones((6, 6)))
            self.wvl = np.array([1.25e-6])
            self.nWvl = 1
            self.overSamp = 1
            self.opdMap = None
            self.LOisOn = False
            self.doConvolve = True
            self.jitter_FWHM = None
            self.tel_radius = 4.0
            self.psInMas = 2.0
            self.fao = types.SimpleNamespace(
                ao=types.SimpleNamespace(
                    tel=types.SimpleNamespace(
                        pupil=np.ones((6, 6), dtype=np.float32),
                    )
                )
            )

        def doOverallSimulation(self, **_kwargs):
            return None

    class FullFluxSimulation(FakeBaseSimulation):
        def __init__(self, *args, fullFluxNormalization=False, **kwargs):
            super().__init__(*args, **kwargs)
            self.fullFluxNormalization = fullFluxNormalization
            for image in self.results:
                image.sampling /= 36.0

    tiptop_mod = types.ModuleType("tiptop.tiptop")
    tiptop_mod.baseSimulation = FullFluxSimulation if full_flux else FakeBaseSimulation
    tiptop_pkg = types.ModuleType("tiptop")
    tiptop_pkg.tiptop = tiptop_mod
    monkeypatch.setitem(sys.modules, "tiptop", tiptop_pkg)
    monkeypatch.setitem(sys.modules, "tiptop.tiptop", tiptop_mod)

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    setup = {
        "ee_apertures": np.array([50.0, 100.0]) * u.mas,
        "ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s),
        "sci_r": np.array([0.0, 1.0, 2.0]) * u.arcsec,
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
    }
    options = {
        "wavelength": 1.25 * u.um,
        "zenith_angle": 35.0 * u.deg,
        "ngs_r": np.array([10.0, 20.0, 30.0]) * u.arcsec,
        "ngs_theta": np.array([0.0, 120.0, 240.0]) * u.deg,
        "ngs_magnitude": np.array([14.0, 15.0, 16.0]) * u.mag,
        "ngs_used": np.array([True, True, True]),
        "atm_profile_id": 0,
    }
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload({"ee_apertures": setup["ee_apertures"]}, setup)
    sim.load_setup_payload(setup_payload)
    ctx = sim.create(index=0, options=options)
    sim.run(ctx)
    sim.finalize(ctx)

    assert getattr(ctx.runtime[sim.KEY_RUNTIME_SIMULATION], 'fullFluxNormalization', False) == full_flux

    assert isinstance(ctx.result, SimulationResult)
    assert ctx.result.state == 1
    assert ctx.result.psfs is not None
    assert ctx.result.psfs.shape == (3, 4, 4)
    np.testing.assert_allclose(ctx.result.psfs[:, 0, 0], np.array([0.1, 0.2, 0.3]) / 36)
    assert sim.prepare_psfs_for_stats(ctx.result.psfs, ctx.setup, ctx.result.meta) is ctx.result.psfs
    assert ctx.result.meta["pixel_scale"] == np.float32(2.0) * u.mas
    assert ctx.result.meta["tel_diameter"] == np.float32(8.0) * u.m
    assert ctx.result.meta["tel_pupil"].shape == (6, 6)
    assert ctx.result.stats == {}

    # Verify first EE aperture width (50 mas) was converted to radius in TIPTOP call.
    runtime_sim = ctx.runtime["tiptop_simulation"]
    assert runtime_sim.kwargs["eeRadiusInMas"] == 25.0


def test_tiptop_run_delegates_execution_to_hook():
    calls = []

    class FakeSimulation:
        def doOverallSimulation(self, **kwargs):
            calls.append(kwargs)

    TiptopSimulation()._run_tiptop(FakeSimulation())

    assert calls == [{}]


def test_tiptop_derives_r0_from_seeing_when_missing(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop_seeing.ini"
    ini_path.write_text(
        (
            "[telescope]\nZenithAngle=20\nTelescopeDiameter=8.0\n"
            "[atmosphere]\nWavelength=500e-9\nSeeing=0.83\nL0=25\nCn2Heights=[0,5000]\nCn2Weights=[0.6,0.4]\nWindSpeed=[5,10]\nWindDirection=[0,90]\n"
            "[RTC]\nSensorFrameRate_LO=500.0\n"
            "[sensor_LO]\nNumberLenslets=[16]\nNumberPhotons=[100]\n"
            "[sources_LO]\nWavelength=[710e-9]\nZenith=[10.0]\nAzimuth=[0.0]\n"
            "[sources_science]\nWavelength=[1.65e-06]\nZenith=[0.0]\nAzimuth=[0.0]\n"
        ),
        encoding="utf-8",
    )

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s)},
    )

    assert 0 in setup_payload["atm_profiles"]
    assert "r0" in setup_payload["atm_profiles"][0]
    assert setup_payload["atm_profiles"][0]["r0"].to_value(u.m) > 0.0


def test_tiptop_uses_only_seeing_in_effective_config_when_r0_present(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop_seeing.ini"
    ini_path.write_text(
        (
            "[telescope]\nZenithAngle=20\nTelescopeDiameter=8.0\n"
            "[atmosphere]\nWavelength=500e-9\nSeeing=0.83\nL0=25\nCn2Heights=[0,5000]\nCn2Weights=[0.6,0.4]\nWindSpeed=[5,10]\nWindDirection=[0,90]\n"
            "[RTC]\nSensorFrameRate_LO=500.0\n"
            "[sensor_LO]\nNumberLenslets=[16]\nNumberPhotons=[100]\n"
            "[sources_LO]\nWavelength=[710e-9]\nZenith=[10.0]\nAzimuth=[0.0]\n"
            "[sources_science]\nWavelength=[1.65e-06]\nZenith=[0.0]\nAzimuth=[0.0]\n"
        ),
        encoding="utf-8",
    )

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(setup_payload)

    ctx = sim.create(
        index=0,
        options={
            "wavelength": 1.65 * u.um,
            "zenith_angle": 20.0 * u.deg,
            "atm_profile_id": 0,
            "r0": 0.16 * u.m,
            "ngs_r": np.array([10.0]) * u.arcsec,
            "ngs_theta": np.array([0.0]) * u.deg,
            "ngs_magnitude": np.array([14.0]) * u.mag,
            "ngs_used": np.array([True]),
        },
    )
    atm = ctx.runtime["effective_parser"]["atmosphere"]
    assert "Seeing" in atm
    assert float(atm["Seeing"]) > 0.0
    assert "r0_Value" not in atm


def test_tiptop_accepts_seeing_arcsec_in_atm_profiles(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)

    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
        {
            "ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s),
            "atm_profiles": {
                "0": {
                    "name": "seeing_profile",
                    "seeing": 0.8 * u.arcsec,
                    "L0": 25.0 * u.m,
                    "cn2_heights": np.array([0.0, 5000.0]) * u.m,
                    "cn2_weights": np.array([0.6, 0.4]) * u.one,
                    "wind_speed": np.array([5.0, 10.0]) * u.m / u.s,
                    "wind_direction": np.array([0.0, 90.0]) * u.deg,
                }
            }
        },
    )

    profile = setup_payload["atm_profiles"][0]
    assert "seeing" not in profile
    assert "r0" in profile
    assert profile["r0"].to_value(u.m) > 0.0


def test_tiptop_requires_runtime_ngs_used_when_ngs_options_present(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 3.0e10 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(setup_payload)

    with pytest.raises(ValueError, match="ngs_used"):
        sim.create(
            index=0,
            options={
                "wavelength": 1.65 * u.um,
                "zenith_angle": 20.0 * u.deg,
                "atm_profile_id": 0,
                "r0": 0.16 * u.m,
                "ngs_r": np.array([10.0]) * u.arcsec,
                "ngs_theta": np.array([0.0]) * u.deg,
                "ngs_magnitude": np.array([14.0]) * u.mag,
            },
        )


@pytest.mark.parametrize(("field", "value"), [("r0", 0.0), ("r0", -0.1), ("L0", 0.0), ("L0", -1.0)])
def test_tiptop_rejects_non_positive_atm_profile_scalars(tmp_path: Path, field: str, value: float):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)

    profile = {
        "name": "invalid_profile",
        "r0": 0.16 * u.m,
        "L0": 25.0 * u.m,
        "cn2_heights": np.array([0.0, 5000.0]) * u.m,
        "cn2_weights": np.array([0.6, 0.4]) * u.one,
        "wind_speed": np.array([5.0, 10.0]) * u.m / u.s,
        "wind_direction": np.array([0.0, 90.0]) * u.deg,
    }
    profile[field] = value * u.m

    with pytest.raises(ValueError, match=field):
        sim.prepare_setup_payload(
            {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
            {
                "ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s),
                "atm_profiles": {"0": profile},
            },
        )


def test_tiptop_rejects_inconsistent_atm_profile_r0_and_seeing(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop.ini"
    ini_path.write_text(_ini_text(), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)

    with pytest.raises(ValueError, match="Inconsistent atmospheric profile"):
        sim.prepare_setup_payload(
            {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
            {
                "ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s),
                "atm_profiles": {
                    "1": {
                        "name": "conflict_profile",
                        "seeing": 0.8 * u.arcsec,
                        "r0": 0.16 * u.m,
                        "L0": 25.0 * u.m,
                        "cn2_heights": np.array([0.0, 5000.0]) * u.m,
                        "cn2_weights": np.array([0.6, 0.4]) * u.one,
                        "wind_speed": np.array([5.0, 10.0]) * u.m / u.s,
                        "wind_direction": np.array([0.0, 90.0]) * u.deg,
                    }
                }
            },
        )


def test_tiptop_requires_ngs_mag_zeropoint(tmp_path: Path):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop_missing_zp.ini"
    ini_path.write_text(
        (
            "[telescope]\nZenithAngle=20\nTelescopeDiameter=8.0\n"
            "[atmosphere]\nWavelength=500e-9\nr0_Value=0.16\nL0=25\nCn2Heights=[0,5000]\nCn2Weights=[0.6,0.4]\nWindSpeed=[5,10]\nWindDirection=[0,90]\n"
            "[sources_LO]\nWavelength=[850e-9]\nZenith=[10.0]\nAzimuth=[0.0]\n"
            "[sources_science]\nWavelength=[1.65e-06]\nZenith=[0.0]\nAzimuth=[0.0]\n"
            "[RTC]\nSensorFrameRate_LO=500.0\n"
            "[sensor_LO]\nNumberLenslets=[16]\nNumberPhotons=[100]\n"
        ),
        encoding="utf-8",
    )

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    with pytest.raises(ValueError, match="ngs_magnitude_zeropoint"):
        sim.prepare_setup_payload({"ee_apertures": np.array([50.0]) * u.mas}, {})


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("SensorFrameRate_LO=fast", r"RTC\.SensorFrameRate_LO must be a finite scalar"),
        ("SensorFrameRate_LO=0.0", "frame_rate must be positive"),
    ],
)
def test_tiptop_rejects_invalid_lo_frame_rate_for_ngs_mag(tmp_path: Path, line: str, match: str):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop_bad_frame_rate.ini"
    ini_path.write_text(_ini_text().replace("SensorFrameRate_LO=500.0", line), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(setup_payload)

    with pytest.raises(ValueError, match=match):
        sim.create(
            index=0,
            options={
                "wavelength": 1.65 * u.um,
                "zenith_angle": 20.0 * u.deg,
                "atm_profile_id": 0,
                "r0": 0.16 * u.m,
                "ngs_r": np.array([10.0]) * u.arcsec,
                "ngs_theta": np.array([0.0]) * u.deg,
                "ngs_magnitude": np.array([14.0]) * u.mag,
                "ngs_used": np.array([True]),
            },
        )


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("TelescopeDiameter=wide", r"telescope\.TelescopeDiameter must be a finite scalar"),
        ("TelescopeDiameter=0.0", "diameter must be positive"),
    ],
)
def test_tiptop_rejects_invalid_telescope_diameter_for_ngs_mag(tmp_path: Path, line: str, match: str):
    sim = TiptopSimulation()
    ini_path = tmp_path / "tiptop_bad_telescope.ini"
    ini_path.write_text(_ini_text().replace("TelescopeDiameter=8.0", line), encoding="utf-8")

    simulation_payload = _prepare_simulation_payload(sim, {"config_path": str(ini_path)})
    sim.load_simulation_payload(simulation_payload)
    setup_payload = sim.prepare_setup_payload(
        {"ee_apertures": np.array([50.0, 100.0]) * u.mas},
        {"ngs_magnitude_zeropoint": 1.1e13 / 368.0 * u.photon / (u.m**2 * u.s)},
    )
    sim.load_setup_payload(setup_payload)

    with pytest.raises(ValueError, match=match):
        sim.create(
            index=0,
            options={
                "wavelength": 1.65 * u.um,
                "zenith_angle": 20.0 * u.deg,
                "atm_profile_id": 0,
                "r0": 0.16 * u.m,
                "ngs_r": np.array([10.0]) * u.arcsec,
                "ngs_theta": np.array([0.0]) * u.deg,
                "ngs_magnitude": np.array([14.0]) * u.mag,
                "ngs_used": np.array([True]),
            },
        )
