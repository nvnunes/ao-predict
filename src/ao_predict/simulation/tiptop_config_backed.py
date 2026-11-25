"""TIPTOP/MASTSEL configuration-backed simulation base."""

from __future__ import annotations

import io
from collections.abc import Mapping
from configparser import ConfigParser
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from ao_core.io.ini import IniSource, parse_ini, read_ini_scalar
from ao_core.models.config import (
    AtmosphereConfig,
    DetectorConfig,
    LoopConfig,
    SourceConfig,
    TelescopeConfig,
)
from ao_core.photometry import WFSPhotometryConfig, photons_per_frame_to_magnitudes
from astropy import units as u

from .._units import quantity_value
from ..utils import as_float_vector
from . import atm, schema
from .config_backed import ConfigBackedSimulation
from .helpers import seeing_to_r0
from .interfaces import SimulationSetup


@dataclass(frozen=True)
class ActiveNgs:
    """Active guide stars for one observation, in their original slot order.

    Attributes:
        r: Field radii in arcseconds.
        theta: Position angles in degrees.
        magnitude: Magnitudes in the simulation's NGS band.
    """

    r: u.Quantity
    theta: u.Quantity
    magnitude: u.Quantity


@dataclass
class TiptopBaseConfig:
    """Parsed TIPTOP/MASTSEL-style base configuration.

    Attributes:
        ini_text: Exact persisted INI source text loaded from
            ``/simulation/base_config``.
        parser: Case-preserving parser for the same INI text. Runtime
            simulations must copy this parser before applying per-run edits.
    """

    ini_text: str
    parser: ConfigParser

    def as_ini_source(self, path: str | Path | None = None) -> IniSource:
        """Supply the parsed INI to an engine, with its original path for relative inputs."""
        return IniSource(text=self.ini_text, parser=self.parser, path=Path(path) if path else None)

    @cached_property
    def _atmosphere(self) -> AtmosphereConfig | None:
        return AtmosphereConfig.from_ini(self.parser)

    @cached_property
    def _science_sources(self) -> SourceConfig | None:
        return SourceConfig.from_ini(self.parser, "sources_science")

    @cached_property
    def _telescope(self) -> TelescopeConfig | None:
        return TelescopeConfig.from_ini(self.parser)


# INI format helpers

def _serialize_parser(parser: ConfigParser) -> str:
    """Serialize ``ConfigParser`` back to INI text."""
    buf = io.StringIO()
    parser.write(buf)
    return buf.getvalue()


def _format_ini_array(values: np.ndarray) -> str:
    """Format a numeric vector into TIPTOP bracket-array text."""
    arr = np.asarray(values).reshape(-1)
    return "[" + ",".join(f"{float(v):.6g}" for v in arr) + "]"


class TiptopConfigBackedSimulation(ConfigBackedSimulation):
    """Base for simulations that use the shared TIPTOP/MASTSEL INI dialect.

    AO Core decodes the shared fields of the case-preserving base INI.
    This class resolves AO Predict setup and option defaults from those
    fields. Subclasses edit a copy of the base parser for runtime execution
    and extract the results.

    Attributes:
        base_config: Parsed ``TiptopBaseConfig`` bound from the persisted
            simulation payload.
    """

    ATM_PROFILE_KEYS_TO_INI_FIELDS: ClassVar[dict[str, str]] = {
        atm.KEY_SETUP_ATM_PROFILE_L0: "L0",
        atm.KEY_SETUP_ATM_PROFILE_CN2_HEIGHTS: "Cn2Heights",
        atm.KEY_SETUP_ATM_PROFILE_CN2_WEIGHTS: "Cn2Weights",
        atm.KEY_SETUP_ATM_PROFILE_WIND_SPEED: "WindSpeed",
        atm.KEY_SETUP_ATM_PROFILE_WIND_DIRECTION: "WindDirection",
    }

    def __init__(self) -> None:
        """Initialize unbound TIPTOP-config-backed simulation state."""
        super().__init__()
        self._prepared_ini: IniSource | None = None
        self._base_config: TiptopBaseConfig | None = None

    @property
    def base_config(self) -> TiptopBaseConfig:
        """Return the loaded TIPTOP/MASTSEL-style base configuration.

        Returns:
            Parsed base configuration text and parser.

        Raises:
            TypeError: If ``load_simulation_payload()`` has not been called
                successfully.
        """
        base_config = self._base_config
        if not isinstance(base_config, TiptopBaseConfig):
            raise TypeError(f"{type(self).__name__} base config is not configured. Call load_simulation_payload(...) first.")
        return base_config

    # Simulation payload lifecycle

    def prepare_simulation_payload(
        self,
        base_simulation_payload: Mapping[str, Any],
        simulation_cfg: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Parse the parent's source text and expose _prepared_ini to subclasses."""
        payload = super().prepare_simulation_payload(base_simulation_payload, simulation_cfg)
        self._prepared_ini = IniSource(
            parser=parse_ini(self._prepared_config_text),
            text=self._prepared_config_text,
            path=self._prepared_config_path,
        )
        return payload

    def validate_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Check the saved INI syntax and the parent dataset requirements."""
        super().validate_simulation_payload(simulation_payload)
        self._read_base_ini(simulation_payload)

    def load_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Retain the parsed INI used to derive setup and option defaults."""
        base_config = self._read_base_ini(simulation_payload)
        super().load_simulation_payload(simulation_payload)
        self._base_config = base_config

    def _read_base_ini(self, payload: Mapping[str, Any]) -> TiptopBaseConfig:
        """Parse the candidate dataset's embedded INI independently of the current setup."""
        text = self._get_required_base_config_text(payload)
        return TiptopBaseConfig(ini_text=text, parser=parse_ini(text))

    def _payload_ini(self, payload: Mapping[str, Any], path: str | Path) -> IniSource:
        """Supply the embedded INI with its source path for relative file references."""
        text = self._get_required_base_config_text(payload)
        prepared = self._prepared_ini
        if prepared is not None and prepared.text == text and prepared.path == Path(path):
            return prepared
        return self._read_base_ini(payload).as_ini_source(path)

    # Setup payload lifecycle

    def prepare_setup_payload(
        self,
        base_setup_payload: Mapping[str, Any],
        setup_cfg: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Resolve a persisted ``/setup`` payload from user values and INI defaults.

        Args:
            base_setup_payload: Setup fields prepared by ``BaseSimulation``.
            setup_cfg: User setup mapping whose explicit values override
                defaults derived from the bound base INI.

        Returns:
            A setup payload with atmospheric, LGS, and science geometry
            defaults filled from the base INI where the user did not provide
            explicit values.

        Raises:
            TypeError: If the base configuration has not been loaded or setup
                field types are invalid.
            ValueError: If required INI fields needed for default derivation
                are missing or invalid.
        """
        config = self.base_config
        atmosphere = self._setup_atmosphere()
        if atmosphere is None or atmosphere.reference_wavelength is None:
            raise ValueError("TIPTOP atmosphere.Wavelength must be present to prepare setup payload.")
        default_atm_profile = self._get_default_atm_profile_from_ini(config.parser)

        high_order_sources = SourceConfig.from_ini(config.parser, "sources_HO")
        science_sources = config._science_sources
        lgs_zenith_offsets = (
            None if high_order_sources is None else high_order_sources.zenith
        )
        lgs_azimuths = None if high_order_sources is None else high_order_sources.azimuth
        science_zenith_offsets = (
            None if science_sources is None else science_sources.zenith
        )
        science_azimuths = None if science_sources is None else science_sources.azimuth

        return self._build_setup_payload(
            base_setup_payload,
            setup_cfg,
            default_atm_wavelength=atmosphere.reference_wavelength,
            default_atm_profile=default_atm_profile,
            default_lgs_r=(
                np.empty(0) * u.arcsec
                if lgs_zenith_offsets is None
                else lgs_zenith_offsets.copy()
            ),
            default_lgs_theta=(
                np.empty(0) * u.deg if lgs_azimuths is None else lgs_azimuths.copy()
            ),
            default_sci_r=(
                None if science_zenith_offsets is None else science_zenith_offsets.copy()
            ),
            default_sci_theta=None if science_azimuths is None else science_azimuths.copy(),
        )

    # Options payload lifecycle

    def prepare_options_payload(
        self,
        num_sims: int,
        setup_payload: Mapping[str, Any],
        base_options_payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Complete persisted per-simulation options using INI defaults.

        Args:
            num_sims: Number of option rows to prepare.
            setup_payload: Persisted setup payload used for NGS photometry
                default conversion.
            base_options_payload: User-provided option arrays and scalars.

        Returns:
            A normalized payload with wavelength, zenith angle and NGS defaults
            from the bound INI. Rows without an explicit atmospheric strength
            take ``r0`` from the selected setup profile (profile zero by default).

        Raises:
            TypeError: If the base configuration has not been loaded or option
                field types are invalid.
            ValueError: If ``num_sims`` is not positive or required INI fields
                needed for default derivation are missing or invalid.
        """
        num_sims = int(num_sims)
        if num_sims <= 0:
            raise ValueError("num_sims must be > 0.")

        config = self.base_config
        options_payload = {str(key): value.copy() if hasattr(value, "copy") else value for key, value in base_options_payload.items()}

        default_options: dict[str, Any] = {}
        if schema.KEY_OPTION_WAVELENGTH not in options_payload:
            science_sources = config._science_sources
            if science_sources is None or science_sources.wavelengths is None:
                raise ValueError("TIPTOP config missing sources_science.Wavelength for default wavelength option.")
            default_options[schema.KEY_OPTION_WAVELENGTH] = science_sources.wavelengths[0]
        if schema.KEY_OPTION_ZENITH_ANGLE not in options_payload:
            angle_deg = self._get_default_zenith_angle_deg_from_ini(config.parser)
            default_options[schema.KEY_OPTION_ZENITH_ANGLE] = angle_deg * u.deg
        if schema.KEY_OPTION_ATM_PROFILE_ID not in options_payload:
            default_options[schema.KEY_OPTION_ATM_PROFILE_ID] = np.int32(0)

        if not any(key in options_payload for key in schema.OPTION_KEYS_NGS):
            default_ngs_options = self._get_default_ngs_options_from_ini(
                config,
                setup_payload[self.KEY_SETUP_NGS_MAGNITUDE_ZEROPOINT],
            )
            if default_ngs_options is not None:
                for key, values in default_ngs_options.items():
                    values = np.asarray(values, dtype=float).reshape(1, -1)
                    options_payload[key] = np.broadcast_to(values, (num_sims, values.shape[1])).copy() * schema.OPTION_FIELD_UNITS[key]

        options_payload = self._build_options_payload(num_sims, options_payload, default_options=default_options)
        if schema.KEY_OPTION_R0 not in options_payload:
            options_payload[schema.KEY_OPTION_R0] = np.full(num_sims, np.nan) * u.m
        r0 = options_payload[schema.KEY_OPTION_R0]
        if r0.shape != (num_sims,):
            raise ValueError(f"options.r0 must be a 1D array with {num_sims} rows.")
        missing = np.isnan(r0)
        if schema.KEY_OPTION_SEEING in options_payload:
            # The array input path converts explicit seeing after simulation defaults.
            seeing = as_float_vector(options_payload[schema.KEY_OPTION_SEEING], label="seeing", length=num_sims)
            missing &= np.isnan(seeing)
        if np.any(missing):
            profiles = setup_payload[schema.KEY_SETUP_ATM_PROFILES]
            ids = options_payload[schema.KEY_OPTION_ATM_PROFILE_ID]
            for profile_id in np.unique(ids[missing]):
                profile = atm.select_atm_profile(profiles, profile_id)
                r0[missing & (ids == profile_id)] = profile[atm.KEY_SETUP_ATM_PROFILE_R0]
        return options_payload

    # Runtime lifecycle

    def _create_runtime_context(
        self, index: int, options: dict[str, Any], setup: SimulationSetup
    ) -> dict[str, Any]:
        """Select the row's active guide stars from its padded NGS vectors.

        Subclasses extend the returned mapping with their own runtime state.
        Its ``active_ngs`` entry contains empty vectors when the row omits NGS
        inputs or all slots are unused. A complete set of
        vectors requires a matching ``ngs_used`` mask and finite active values.
        """
        return {"active_ngs": self._select_active_ngs(options)}

    @staticmethod
    def _select_active_ngs(options: Mapping[str, Any]) -> ActiveNgs:
        """Select and validate guide stars in active-slot order."""
        if not all(key in options for key in schema.OPTION_KEYS_NGS):
            return ActiveNgs(r=[] * u.arcsec, theta=[] * u.deg, magnitude=[] * u.mag)
        if schema.KEY_OPTION_NGS_USED not in options:
            raise ValueError("NGS option vectors require the runtime ngs_used mask.")
        used = np.asarray(options[schema.KEY_OPTION_NGS_USED], dtype=bool).reshape(-1)

        def select(key: str, unit: u.UnitBase) -> u.Quantity:
            values = quantity_value(options[key], unit, label=key, dtype=float).reshape(-1)
            if values.shape != used.shape:
                raise ValueError(f"{key} and ngs_used must have identical shape.")
            active = values[used]
            if not np.all(np.isfinite(active)):
                raise ValueError(f"Active {key} values must be finite.")
            return active * unit

        return ActiveNgs(
            r=select(schema.KEY_OPTION_NGS_R, u.arcsec),
            theta=select(schema.KEY_OPTION_NGS_THETA, u.deg),
            magnitude=select(schema.KEY_OPTION_NGS_MAGNITUDE, u.mag),
        )

    # INI field helpers

    @classmethod
    def _write_atmosphere_profile_fields(
        cls,
        parser: ConfigParser,
        profile: Mapping[str, Any],
    ) -> None:
        """Write shared atmosphere profile fields into a TIPTOP/MASTSEL INI.

        This helper owns only the common INI dialect for profile fields such as
        ``L0`` and ``Cn2Weights``. Backend-specific strength policy, including
        whether runtime ``r0`` is represented as ``Seeing`` or ``r0_Value``,
        remains the subclass responsibility.
        """
        if not parser.has_section("atmosphere"):
            return
        atmosphere_section = parser["atmosphere"]
        for src_key, dst_key in cls.ATM_PROFILE_KEYS_TO_INI_FIELDS.items():
            if src_key not in profile:
                continue
            value = quantity_value(
                profile[src_key],
                atm.ATM_PROFILE_FIELD_UNITS[src_key],
                label=f"atmosphere profile {src_key}",
            )
            if value.ndim > 0:
                atmosphere_section[dst_key] = _format_ini_array(value)
            else:
                atmosphere_section[dst_key] = f"{float(value.item()):.6g}"

    @staticmethod
    def _write_source_geometry_fields(
        parser: ConfigParser,
        section: str,
        r: u.Quantity,
        theta: u.Quantity,
    ) -> None:
        """Write polar source geometry fields into a TIPTOP/MASTSEL INI section."""
        if not parser.has_section(section):
            return
        parser[section]["Zenith"] = _format_ini_array(quantity_value(r, u.arcsec, label=f"{section}.r"))
        parser[section]["Azimuth"] = _format_ini_array(quantity_value(theta, u.deg, label=f"{section}.theta"))

    @classmethod
    def _write_science_source_fields(
        cls,
        parser: ConfigParser,
        r: u.Quantity,
        theta: u.Quantity,
        wavelength: u.Quantity | None,
    ) -> None:
        """Write science source geometry and optional wavelength into the INI."""
        cls._write_source_geometry_fields(parser, "sources_science", r, theta)
        if wavelength is not None and parser.has_section("sources_science"):
            parser["sources_science"]["Wavelength"] = f"[{wavelength.to_value(u.m):.6e}]"

    @staticmethod
    def _get_required_atm_wavelength_m(parser: ConfigParser, purpose: str) -> float:
        """Read required atmosphere wavelength from INI in meters."""
        if not parser.has_section("atmosphere") or "Wavelength" not in parser["atmosphere"]:
            raise ValueError(f"TIPTOP atmosphere.Wavelength must be present to {purpose}.")
        try:
            atm_wavelength_m = read_ini_scalar(
                parser["atmosphere"], "Wavelength", label="atmosphere.Wavelength"
            )
        except ValueError as exc:
            raise ValueError(f"TIPTOP atmosphere.Wavelength must be numeric to {purpose}.") from exc
        if atm_wavelength_m <= 0.0:
            raise ValueError(f"TIPTOP atmosphere.Wavelength must be > 0 to {purpose}.")
        return atm_wavelength_m

    def _get_telescope_collecting_area(self, telescope_config: TelescopeConfig) -> u.Quantity:
        """Return the nominal TIPTOP aperture area for a validated telescope."""
        return telescope_config.diameter**2

    def _get_ngs_photometry_config(
        self,
        telescope_config: TelescopeConfig | None,
        low_order_detector: DetectorConfig | None,
        low_order_loop: LoopConfig | None,
        ngs_magnitude_zeropoint: u.Quantity,
    ) -> WFSPhotometryConfig:
        """Build the NGS photometry inputs from shared telescope and LO fields."""
        if telescope_config is None or telescope_config.diameter is None:
            raise ValueError("TIPTOP config missing telescope.TelescopeDiameter required for ngs_magnitude conversion.")
        if low_order_detector is None or low_order_detector.lenslet_counts is None:
            raise ValueError("TIPTOP config missing sensor_LO.NumberLenslets required for ngs_magnitude conversion.")
        if low_order_loop is None or low_order_loop.frame_rate is None:
            raise ValueError("TIPTOP config missing RTC.SensorFrameRate_LO required for ngs_magnitude conversion.")
        return WFSPhotometryConfig(
            collecting_area=self._get_telescope_collecting_area(telescope_config),
            n_channels=float(low_order_detector.lenslet_counts[0].value),
            frame_rate=low_order_loop.frame_rate,
            zeropoint=ngs_magnitude_zeropoint.to(u.photon / (u.m**2 * u.s)),
        )

    def _get_default_zenith_angle_deg_from_ini(self, parser: ConfigParser) -> float:
        """Resolve the zenith angle in degrees when the options omit it.

        Subclasses can supply an instrument default from the bound INI.
        The base implementation reads telescope.ZenithAngle and raises
        ValueError if the INI omits it.
        """
        telescope = TelescopeConfig.from_ini(parser)
        if telescope is None or telescope.zenith_angle is None:
            raise ValueError("TIPTOP config missing telescope.ZenithAngle for default zenith_angle option.")
        return float(telescope.zenith_angle.to_value(u.deg))

    @staticmethod
    def _default_r0(atmosphere_config: AtmosphereConfig | None) -> u.Quantity:
        """Resolve the default r0, preferring an explicit Fried parameter."""
        if atmosphere_config is not None and atmosphere_config.fried_parameter is not None:
            return atmosphere_config.fried_parameter
        if (
            atmosphere_config is None
            or atmosphere_config.seeing is None
            or atmosphere_config.reference_wavelength is None
        ):
            raise ValueError(
                "TIPTOP config must provide atmosphere.r0_Value, or both atmosphere.Seeing and atmosphere.Wavelength "
                "for default r0 option."
            )
        return seeing_to_r0(
            atmosphere_config.seeing, atmosphere_config.reference_wavelength
        ).to(u.m)

    # Default helpers

    def _setup_atmosphere(self) -> AtmosphereConfig | None:
        """Return the nominal atmosphere used to prepare the dataset setup."""
        return self.base_config._atmosphere

    def _get_default_atm_profile_from_ini(self, parser: ConfigParser) -> dict[str, Any]:
        """Construct the default setup profile from a TIPTOP or MASTSEL INI.

        Subclasses may complete the profile before setup validation. The bound
        base parser shares its decoded atmosphere with the setup wavelength and
        option defaults. A different parser supplies its own atmosphere.
        """
        config = self._base_config
        if config is not None and parser is config.parser:
            atmosphere_config = self._setup_atmosphere()
        else:
            atmosphere_config = AtmosphereConfig.from_ini(parser)
        r0 = self._default_r0(atmosphere_config)
        assert atmosphere_config is not None
        profile = {
            atm.KEY_SETUP_ATM_PROFILE_NAME: "ini_default",
            atm.KEY_SETUP_ATM_PROFILE_L0: atmosphere_config.outer_scale,
            atm.KEY_SETUP_ATM_PROFILE_R0: r0,
            atm.KEY_SETUP_ATM_PROFILE_CN2_HEIGHTS: atmosphere_config.layer_heights,
            atm.KEY_SETUP_ATM_PROFILE_CN2_WEIGHTS: atmosphere_config.layer_weights,
            atm.KEY_SETUP_ATM_PROFILE_WIND_SPEED: atmosphere_config.wind_speeds,
            atm.KEY_SETUP_ATM_PROFILE_WIND_DIRECTION: atmosphere_config.wind_directions,
        }
        return {key: value for key, value in profile.items() if value is not None}

    def _get_default_ngs_options_from_ini(
        self,
        config: TiptopBaseConfig,
        ngs_magnitude_zeropoint: u.Quantity,
    ) -> dict[str, np.ndarray] | None:
        """Read default NGS geometry and magnitudes or derive them from detector counts."""
        low_order_sources = SourceConfig.from_ini(config.parser, "sources_LO")
        if (
            low_order_sources is None
            or low_order_sources.zenith is None
            or low_order_sources.azimuth is None
        ):
            return None
        magnitudes = low_order_sources.magnitudes
        if magnitudes is None:
            low_order_detector = DetectorConfig.low_order_from_ini(config.parser)
            if low_order_detector is None or low_order_detector.photons_per_frame is None:
                return None
            photons = low_order_detector.photons_per_frame
            num_ngs = low_order_sources.zenith.size
            if photons.size == 1 and num_ngs > 1:
                photons = np.full(num_ngs, photons[0].value) * u.photon
            if photons.size != num_ngs:
                raise ValueError(
                    "TIPTOP sensor_LO.NumberPhotons length must match NGS count from sources_LO Zenith/Azimuth."
                )

            photometry = self._get_ngs_photometry_config(
                config._telescope,
                low_order_detector,
                LoopConfig.from_ini(config.parser, stage="LO"),
                ngs_magnitude_zeropoint,
            )
            magnitudes = photons_per_frame_to_magnitudes(photons, photometry)
        return {
            schema.KEY_OPTION_NGS_R: low_order_sources.zenith.to_value(u.arcsec),
            schema.KEY_OPTION_NGS_THETA: low_order_sources.azimuth.to_value(u.deg),
            schema.KEY_OPTION_NGS_MAGNITUDE: magnitudes.to_value(u.mag),
        }
