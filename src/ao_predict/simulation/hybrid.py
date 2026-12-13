"""Hybrid simulation implementation."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from sys import platform
from tempfile import gettempdir
from typing import TYPE_CHECKING, Any

import numpy as np
from ao_core.models import DiskCache, RamCache
from ao_core.models.config import AtmosphereConfig, TelescopeConfig
from astropy import units as u
from hybrid_ao_psf import (
    DEFAULT_LO_MODEL,
    BaseModel,
    HybridConfiguration,
    HybridRequest,
    HybridResult,
    LowOrderModel,
    diagnostic_values,
    load_model,
    load_model_configuration,
    simulate,
)

from .._precision import diagnostic_precision
from .._units import quantity_value
from . import atm, schema
from .base import BaseSimulationSetup, PsfParameters, _normalize_diagnostic_field_specs
from .config import _split_simulation_name
from .coordinates import polar_to_cartesian, resolve_science_coordinates
from .interfaces import SimulationContext, SimulationSetup
from .tiptop_config_backed import TiptopConfigBackedSimulation

if TYPE_CHECKING:
    from ao_core.models import DiskCachePath


@dataclass(frozen=True)
class HybridSetup(BaseSimulationSetup):
    """Typed setup payload for ``HybridSimulation``.

    This setup currently adds no fields beyond ``BaseSimulationSetup``. It
    gives the upstream Hybrid runtime its own type without inheriting
    from TIPTOP runtime setup.
    """


@dataclass(frozen=True)
class HybridDiagnosticsContext:
    """Upstream result and AO slot mapping available to diagnostic hooks.

    Attributes:
        result: Immutable result returned by Hybrid AO PSF.
        ngs_used: Slot-aligned mask of active NGS stars for this option row.
    """

    result: HybridResult
    ngs_used: np.ndarray


def _dataset_cache_path(dataset_path: Path | None) -> Path:
    if dataset_path is None:
        raise ValueError("An automatic disk cache requires the dataset path.")
    digest = sha256(os.fsencode(dataset_path.resolve())).hexdigest()
    temp_root = Path("/private/tmp") if platform == "darwin" else Path(gettempdir())
    user_prefix = f"{os.getuid()}-" if os.name == "posix" else ""
    return temp_root / f"ao-predict-cache-{user_prefix}{digest}"


def _ordered_cache_paths(
    values: object, dataset_path: Path | None,
) -> tuple[tuple[DiskCachePath, ...], Path | None]:
    try:
        from ao_core.models import DiskCachePath
    except ImportError as exc:
        raise RuntimeError("Ordered disk cache paths require AO Core's DiskCachePath.") from exc

    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("runtime.cache.paths must be a nonempty list.")
    paths = []
    managed_path = None
    for index, entry in enumerate(values):
        label = f"runtime.cache.paths[{index}]"
        if not isinstance(entry, Mapping):
            raise TypeError(f"{label} must be a mapping.")
        options = dict(entry)
        if "path" not in options:
            if options.get("retention") != "lru":
                raise ValueError(f"{label} may omit path only with lru retention.")
            if managed_path is not None:
                raise ValueError("runtime.cache.paths accepts only one dataset-managed cache path.")
            managed_path = _dataset_cache_path(dataset_path)
            options["path"] = managed_path
        else:
            path = options["path"]
            if not isinstance(path, (str, Path)) or (isinstance(path, str) and not path.strip()):
                raise TypeError(f"{label}.path must be a nonempty path.")
        try:
            paths.append(DiskCachePath(**options))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: {exc}") from exc
    return tuple(paths), managed_path


@dataclass(frozen=True)
class _CacheSettings:
    ram_bytes: int | None
    disk_bytes: int | None = None
    disk_path: str | Path | None = None
    paths: tuple[DiskCachePath, ...] = ()
    cleanup_path: Path | None = None

    @classmethod
    def from_mapping(cls, values: object, dataset_path: Path | None) -> _CacheSettings:
        if not isinstance(values, Mapping):
            raise TypeError("runtime.cache must be a mapping.")
        unknown = values.keys() - {"ram_bytes", "disk_bytes", "disk_path", "paths", "clear_on_success"}
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown runtime.cache settings: {names}.")
        ram_bytes = values.get("ram_bytes")
        if ram_bytes is not None and (type(ram_bytes) is not int or ram_bytes < 0):
            raise ValueError("runtime.cache.ram_bytes must be a nonnegative integer.")
        clear_on_success = values.get("clear_on_success", False)
        if not isinstance(clear_on_success, bool):
            raise TypeError("runtime.cache.clear_on_success must be a boolean.")

        if "paths" in values:
            if "disk_path" in values or "disk_bytes" in values:
                raise ValueError("Choose runtime.cache.paths or the single-path cache settings.")
            paths, managed_path = _ordered_cache_paths(values["paths"], dataset_path)
            if clear_on_success and managed_path is None:
                raise ValueError("runtime.cache.clear_on_success requires a dataset-managed writable path.")
            return cls(ram_bytes, paths=paths, cleanup_path=managed_path if clear_on_success else None)

        disk_bytes = values.get("disk_bytes")
        disk_path = values.get("disk_path")
        if disk_bytes is not None and (type(disk_bytes) is not int or disk_bytes < 1):
            raise ValueError("runtime.cache.disk_bytes must be a positive integer.")
        if disk_path is not None and (not isinstance(disk_path, (str, Path)) or disk_path == ""):
            raise TypeError("runtime.cache.disk_path must be a nonempty path.")
        if clear_on_success and (disk_path is not None or disk_bytes is None):
            raise ValueError("runtime.cache.clear_on_success requires disk_bytes and an omitted disk_path.")
        if disk_path is not None and disk_bytes is None:
            raise ValueError("runtime.cache.disk_path requires disk_bytes.")

        if disk_bytes is not None and disk_path is None:
            disk_path = _dataset_cache_path(dataset_path)
        return cls(ram_bytes, disk_bytes, disk_path, cleanup_path=disk_path if clear_on_success else None)

    def create_cache(self) -> RamCache:
        ram_options = {} if self.ram_bytes is None else {"max_bytes": self.ram_bytes}
        cleanup_path = self.cleanup_path
        if cleanup_path is not None and cleanup_path.is_symlink():
            raise ValueError(f"Automatic cache cleanup requires a real directory at {cleanup_path}.")
        if self.paths:
            cache = DiskCache(paths=self.paths, **ram_options)
        elif self.disk_path is not None and self.disk_bytes is not None:
            cache = DiskCache(path=self.disk_path, max_disk_bytes=self.disk_bytes, **ram_options)
        else:
            return RamCache(**ram_options)
        if cleanup_path is not None and cache.directory != cleanup_path.parent.resolve() / cleanup_path.name:
            raise ValueError(f"Automatic cache cleanup requires a real directory at {cleanup_path}.")
        return cache


class HybridSimulation(TiptopConfigBackedSimulation):
    """AO Predict adapter over the standalone Hybrid AO PSF engine.

    AO Predict owns payload binding, per-row option and photometry resolution,
    result persistence, statistics, and batch slot alignment. Hybrid AO PSF
    owns provider evaluation, low-order prediction, Ctot handling, finite-field
    blur, jitter, and the scientific diagnostics for each level.

    The INI at ``config_path`` supplies Hybrid's model settings and library paths.
    The dataset selects prediction precision when the model is loaded.
    """

    _VERSION = "0.0.3"
    accepts_name_selector = True

    EXTRA_STAT_JITTER = "jitter"
    KEY_LO_MODEL = "lo_model"
    KEY_HO_MODEL = "ho_model"
    KEY_PREDICTION_INPUTS_CHECKSUM = "prediction_inputs_checksum"
    KEY_RUNTIME_RESULT = "hybrid_result"

    @property
    def extra_stat_fields(self) -> Mapping[str, u.UnitBase]:
        """Return Hybrid extra-stat units persisted under ``/stats``."""
        return {self.EXTRA_STAT_JITTER: u.mas}

    @property
    def supported_extra_diagnostics_levels(self) -> tuple[str, ...]:
        """Return non-``none`` diagnostics levels implemented by Hybrid."""
        return (schema.DIAGNOSTICS_LEVEL_VALIDATION, schema.DIAGNOSTICS_LEVEL_DEBUG)

    def __init__(self) -> None:
        """Initialize unbound Hybrid simulation state."""
        super().__init__()
        self._model: BaseModel | None = None
        self._cache_settings: _CacheSettings | None = None
        self._disk_cache_to_clear: DiskCache | None = None
        self._prepared_requests: dict[int, HybridRequest] | None = None
        self._diagnostic_fields = {}

    @property
    def _bound_model(self) -> BaseModel:
        """Return the active model after the simulation payload has loaded."""
        if self._model is None:
            raise TypeError("Hybrid model is not configured. Call load_simulation_payload() first.")
        return self._model

    # Simulation payload lifecycle

    def prepare_simulation_payload(
        self,
        base_simulation_payload: Mapping[str, Any],
        simulation_cfg: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record the selected model and its prediction inputs checksum."""
        supported = {
            schema.KEY_SIMULATION_NAME, schema.KEY_CFG_SIMULATION_BASE_PATH, self.KEY_SETUP_CONFIG_PATH,
            schema.KEY_SIMULATION_PRECISION, schema.KEY_SIMULATION_DIAGNOSTICS_LEVEL,
            self.KEY_HO_MODEL,
        }
        unsupported = simulation_cfg.keys() - supported
        if unsupported:
            raise ValueError(
                f"Unsupported Hybrid simulation settings: {', '.join(sorted(unsupported))}. "
                "Select the model with simulation.name='hybrid[model]' and set library paths "
                "and model settings in the INI at config_path."
            )
        payload = super().prepare_simulation_payload(base_simulation_payload, simulation_cfg)
        _, selector = _split_simulation_name(simulation_cfg.get("name", self.name))
        payload[self.KEY_LO_MODEL] = selector or DEFAULT_LO_MODEL
        payload[self.KEY_HO_MODEL] = simulation_cfg.get(self.KEY_HO_MODEL)
        configuration = self._load_model_configuration(payload)
        payload[self.KEY_HO_MODEL] = configuration.ho_model
        payload[self.KEY_PREDICTION_INPUTS_CHECKSUM] = configuration.prediction_inputs_checksum()
        return payload

    def validate_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Validate the dataset and compare the configured input file checksums."""
        super().validate_simulation_payload(simulation_payload)
        configuration = self._load_model_configuration(simulation_payload)
        expected = simulation_payload.get(self.KEY_PREDICTION_INPUTS_CHECKSUM)
        if expected is None:
            raise ValueError("Missing Hybrid prediction_inputs_checksum in the simulation payload.")
        if configuration.prediction_inputs_checksum() != expected:
            raise ValueError("Hybrid prediction inputs have changed since dataset preparation.")

    def configure_runtime(
        self, settings: Mapping[str, object], *, dataset_path: Path | None = None,
    ) -> None:
        """Resolve cache settings for the dataset before loading the model."""
        options = dict(settings)
        cache_settings = None
        if "cache" in options:
            cache_settings = _CacheSettings.from_mapping(options.pop("cache"), dataset_path)
        super().configure_runtime(options, dataset_path=dataset_path)
        self._cache_settings = cache_settings

    def complete_runtime(self) -> None:
        """Remove the managed disk cache after successful dataset completion."""
        if self._disk_cache_to_clear is not None:
            self._disk_cache_to_clear.clear_disk_cache()

    def load_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Load and validate the prediction libraries and bind the configured model."""
        configuration = self._load_model_configuration(simulation_payload)
        cache = None
        disk_cache_to_clear = None
        if self._cache_settings is not None:
            if configuration.lo_model is LowOrderModel.MASTSEL:
                raise ValueError("runtime.cache requires Analytical or Precomputed Hybrid LO.")
            cache = self._cache_settings.create_cache()
            if self._cache_settings.cleanup_path is not None and isinstance(cache, DiskCache):
                disk_cache_to_clear = cache
        model = self._load_model(configuration, cache=cache)
        model = self._customize_model(model, simulation_payload)
        if not isinstance(model, BaseModel):
            raise TypeError("_customize_model() must return a Hybrid model.")
        if model.dtype != configuration.dtype:
            raise ValueError("_customize_model() must preserve the dataset precision.")

        fields = _normalize_diagnostic_field_specs(simulation_payload.get(schema.KEY_SIMULATION_DIAGNOSTIC_FIELDS, {}))
        super().load_simulation_payload(simulation_payload)
        self._model = model
        self._disk_cache_to_clear = disk_cache_to_clear
        self._prepared_requests = None
        self._diagnostic_fields = fields

    def _load_model_configuration(self, payload: Mapping[str, Any]) -> HybridConfiguration:
        """Resolve the selected model's configuration from the saved simulation payload."""
        lo_model = payload[self.KEY_LO_MODEL]
        ini = self._payload_ini(payload, payload[self.KEY_CONFIG_SOURCE_PATH])
        dtype = payload.get(schema.KEY_SIMULATION_PRECISION, "float32")
        return load_model_configuration(
            ini, ho_model=payload.get(self.KEY_HO_MODEL, "interpolated"), lo_model=lo_model, dtype=dtype,
        )

    def _load_model(
        self, configuration: HybridConfiguration, *, cache: RamCache | None,
    ) -> BaseModel:
        """Construct a Hybrid model from the resolved configuration and runtime cache.

        Override to use instrument-owned artifact readers. Return a model at
        the configured precision. AO Predict binds the model after customization
        and payload validation.
        """
        return load_model(configuration, cache=cache)

    def _customize_model(self, model: BaseModel, simulation_payload: Mapping[str, Any]) -> BaseModel:
        """Return the newly constructed model with any instrument-specific adjustments.

        Attach instrument state to the returned model and preserve its dtype.
        The simulation keeps its current model until the new model and payload
        have been validated and bound.
        """
        return model

    def _config_file_description(self) -> str:
        """Return the user-facing description for missing Hybrid INI errors."""
        return "Hybrid INI file"

    # Setup payload lifecycle

    def prepare_setup_payload(
        self, base_setup_payload: Mapping[str, Any], setup_cfg: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Prepare setup from the INI and reject explicit profiles for a fixed-atmosphere model."""
        if schema.KEY_SETUP_ATM_PROFILES in setup_cfg:
            self._check_atmosphere_override("setup.atm_profiles")
        model = self._bound_model
        key = self.KEY_SETUP_NGS_MAGNITUDE_ZEROPOINT
        if key not in base_setup_payload and key not in setup_cfg and model.fixed_ngs_magnitude_zeropoint is not None:
            base_setup_payload = {**base_setup_payload, key: model.fixed_ngs_magnitude_zeropoint}
        payload = super().prepare_setup_payload(base_setup_payload, setup_cfg)
        if schema.KEY_SETUP_ATM_WAVELENGTH in setup_cfg and not model.accepts_observation_atmosphere:
            wavelength = payload[schema.KEY_SETUP_ATM_WAVELENGTH]
            nominal = self._setup_atmosphere().reference_wavelength
            if not u.isclose(wavelength, nominal, rtol=1e-7, atol=0 * u.m):
                raise ValueError(
                    f"{model.kind.value} uses a fixed atmosphere at {nominal}. "
                    "setup.atm_wavelength must match the model atmosphere."
                )
        return payload

    def _setup_atmosphere(self) -> AtmosphereConfig | None:
        """Use the model's nominal atmosphere when its inputs provide one."""
        if self._model is not None:
            atmosphere = self._model.nominal_atmosphere
            if atmosphere is not None:
                return atmosphere
        return super()._setup_atmosphere()

    def _check_atmosphere_override(self, field: str) -> None:
        """Reject an explicit atmosphere input before INI defaults are applied."""
        model = self._bound_model
        if not model.accepts_observation_atmosphere:
            raise ValueError(f"{model.kind.value} uses a fixed atmosphere. Omit {field} from the dataset request.")

    def _parse_setup_payload(self, setup_payload: Mapping[str, Any]) -> HybridSetup:
        """Parse and validate Hybrid persisted ``/setup`` without binding it.

        Args:
            setup_payload: Candidate persisted setup payload.

        Returns:
            Parsed ``HybridSetup`` instance ready to be bound by
            ``load_setup_payload()``.

        Raises:
            TypeError: If persisted setup field types are invalid.
            ValueError: If required setup fields are missing or invalid.
        """
        return self._parse_base_setup_payload(setup_payload, HybridSetup)

    def load_setup_payload(self, setup_payload: Mapping[str, Any]) -> None:
        """Bind typed Hybrid setup from persisted ``/setup`` payload.

        Args:
            setup_payload: Persisted setup payload read from dataset storage.

        Raises:
            TypeError: If persisted setup field types are invalid.
            ValueError: If required setup fields are missing or invalid.
        """
        self._setup = self._parse_setup_payload(setup_payload)
        self._prepared_requests = None

    # Options payload lifecycle

    def prepare_options_payload(
        self,
        num_sims: int,
        setup_payload: Mapping[str, Any],
        base_options_payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Apply INI defaults and check the atmosphere and active NGS requirements."""
        for key in (schema.KEY_OPTION_R0, schema.KEY_OPTION_SEEING, schema.KEY_OPTION_ATM_PROFILE_ID):
            if key in base_options_payload:
                self._check_atmosphere_override(f"options.{key}")
        fixed_zeropoint = self._bound_model.fixed_ngs_magnitude_zeropoint
        if fixed_zeropoint is not None:
            setup_payload = {**setup_payload, self.KEY_SETUP_NGS_MAGNITUDE_ZEROPOINT: fixed_zeropoint}
        options_payload = super().prepare_options_payload(num_sims, setup_payload, base_options_payload)
        magnitudes = options_payload.get(schema.KEY_OPTION_NGS_MAGNITUDE)
        if (
            magnitudes is not None
            and magnitudes.ndim == 2
            and not np.isfinite(magnitudes).any(axis=1).all()
        ):
            raise ValueError("HybridSimulation requires at least one active NGS per row.")
        return options_payload

    def _get_telescope_collecting_area(self, telescope_config: TelescopeConfig) -> u.Quantity:
        """Use the bound model's NGS collecting area when it prescribes one."""
        area = self._bound_model.ngs_collecting_area
        if area is None:
            return super()._get_telescope_collecting_area(telescope_config)
        return area

    # Runtime lifecycle

    def prepare_runtime_options(self, work_items: Sequence[tuple[int, Mapping[str, Any]]]) -> None:
        """Prepare and store Hybrid requests by dataset row index.

        Args:
            work_items: Dataset indices and resolved option mappings.

        Raises:
            TypeError: If an option has an invalid type.
            ValueError: If any row has missing or invalid options.
        """
        self._prepared_requests = None

        setup = self.setup
        model = self._bound_model

        row_indices = []
        science_positions = []
        ngs_positions = []
        ngs_magnitudes = []
        wavelengths = []
        zenith_angles = []
        atmospheres = []

        base_science_positions = np.column_stack(polar_to_cartesian(setup.sci_r, setup.sci_theta))

        for index, options in work_items:
            row_indices.append(index)

            active_ngs = self._select_active_ngs(options)
            if active_ngs.r.size == 0:
                raise ValueError("HybridSimulation requires at least one active NGS.")

            ngs_x, ngs_y = polar_to_cartesian(active_ngs.r, active_ngs.theta)
            ngs_positions.append(np.column_stack((ngs_x, ngs_y)))
            ngs_magnitudes.append(active_ngs.magnitude)

            if any(key in options for key in schema.OPTION_KEYS_SCI_OFFSETS):
                science_coordinates = resolve_science_coordinates(setup, options)
                science_positions.append(np.column_stack(polar_to_cartesian(science_coordinates.r, science_coordinates.theta)))
            else:
                science_positions.append(base_science_positions)

            wavelengths.append(_require_option_scalar(options, schema.KEY_OPTION_WAVELENGTH))
            zenith_angles.append(_require_option_scalar(options, schema.KEY_OPTION_ZENITH_ANGLE))
            atmospheres.append(self._resolve_atmosphere(setup, options) if model.accepts_observation_atmosphere else None)

        requests = model.prepare_requests(
            science_positions=science_positions,
            ngs_positions=ngs_positions,
            ngs_magnitude=ngs_magnitudes,
            wavelength=wavelengths,
            zenith_angle=zenith_angles,
            atmosphere=atmospheres,
        )

        self._prepared_requests = dict(zip(row_indices, requests, strict=True))

    def _create_runtime_context(self, index: int, options: dict[str, Any], setup: SimulationSetup) -> dict[str, Any]:
        """Create runtime scratch state for one Hybrid simulation.

        Select the active stars and retain the model bound for this setup.
        Hybrid checks provider coverage when evaluating the observation in run().

        Args:
            index: Zero-based simulation index.
            options: Copied per-simulation options mapping.
            setup: Bound typed setup object for this simulation instance.

        Returns:
            Runtime scratch mapping with active NGS coordinates and magnitudes,
            plus the model that will evaluate the observation.

        Raises:
            TypeError: If ``setup`` is not ``HybridSetup``.
            ValueError: If required row options are missing or malformed.
        """
        if not isinstance(setup, HybridSetup):
            raise TypeError("HybridSimulation setup must be HybridSetup.")
        model = self._bound_model
        runtime = super()._create_runtime_context(index, options, setup)
        if runtime["active_ngs"].r.size == 0:
            raise ValueError("HybridSimulation requires at least one active NGS.")
        runtime["model"] = model
        return runtime

    def run(self, context: SimulationContext) -> None:
        """Execute one prepared AO option row through Hybrid AO PSF.

        Call ``prepare_runtime_options()`` before running the row.

        Args:
            context: Simulation context produced by ``create()``.

        Raises:
            KeyError: If the row has no prepared request.
            ValueError: If the request or prediction inputs are invalid.
            RuntimeError: If preparation has not completed or Hybrid prediction fails.
        """
        if self._prepared_requests is None:
            raise RuntimeError("Call prepare_runtime_options() before run().")
        if context.index not in self._prepared_requests:
            raise KeyError(f"No Hybrid request was prepared for row {context.index}.")

        request = self._prepared_requests[context.index]
        context.runtime[self.KEY_RUNTIME_RESULT] = simulate(
            request, lo_model=context.runtime["model"], diagnostics=self.diagnostics_level
        )

    def _extract_psfs(self, context: SimulationContext) -> np.ndarray | None:
        """Extract full-plane-normalized PSFs for storage and statistics.

        Args:
            context: Completed simulation context.

        Returns:
            PSF cube with shape ``[M, Ny, Nx]``.

        Raises:
            ValueError: If Hybrid runtime did not produce a result.
        """
        result = _require_hybrid_result(context)
        psfs = np.asarray(result.psfs, dtype=self.dtype)
        if result.full_flux != 1.0:
            psfs = psfs / result.full_flux
        return psfs

    def prepare_psfs_for_stats(
        self,
        psfs: np.ndarray,
        setup: Mapping[str, Any] | SimulationSetup,
        meta: Mapping[str, Any],
    ) -> np.ndarray:
        """Validate metric-ready Hybrid PSFs without renormalizing them.

        PSF extraction supplies pixels in units of full-plane flux.
        Finite-FOV blur can move energy outside the retained image, so
        metric preprocessing preserves the resulting pixel values.
        """
        del setup, meta
        psfs_array = np.asarray(psfs)
        if psfs_array.ndim != 3:
            raise ValueError(f"Hybrid PSFs must have shape (N, y, x); got {psfs_array.shape}.")
        if not np.all(np.isfinite(psfs_array)):
            raise ValueError("Hybrid PSFs must contain only finite values.")
        if np.any(psfs_array < 0.0):
            raise ValueError("Hybrid PSFs must be non-negative.")
        flux = np.sum(psfs_array, axis=(-2, -1), dtype=self.dtype)
        if not np.all(np.isfinite(flux)) or np.any(flux <= 0.0):
            raise ValueError("Hybrid PSFs must have positive finite flux.")
        return psfs

    def _extract_psf_parameters(self, context: SimulationContext) -> PsfParameters:
        """Extract provider-backed PSF metadata from runtime state.

        Args:
            context: Completed simulation context.

        Returns:
            Pixel scale, telescope diameter, and telescope pupil associated
            with the Hybrid provider PSFs.

        Raises:
            ValueError: If Hybrid runtime did not produce a result.
        """
        result = _require_hybrid_result(context)
        return PsfParameters(
            pixel_scale=result.metadata.pixel_scale,
            tel_diameter=result.metadata.tel_diameter,
            tel_pupil=result.metadata.tel_pupil,
        )

    def build_extra_stats(self, context: SimulationContext) -> Mapping[str, Any]:
        """Return Hybrid jitter from the selected low-order model.

        Args:
            context: Completed simulation context.

        Returns:
            Mapping containing the declared ``jitter`` extra stat in
            milliarcseconds, one value per science point.

        Raises:
            ValueError: If Hybrid runtime did not produce a result.
        """
        return {self.EXTRA_STAT_JITTER: _require_hybrid_result(context).jitter}

    def _diagnostic_field_specs_for_payload(
        self, level: str, simulation_payload: Mapping[str, Any]
    ) -> Mapping[str, Mapping[str, Any]]:
        """Declare Hybrid fields and the batch NGS-slot mask before allocation."""
        configuration = self._load_model_configuration(simulation_payload)
        specs = configuration.diagnostic_fields(level)
        if level == schema.DIAGNOSTICS_LEVEL_NONE:
            return specs
        specs["hybrid/ngs_used"] = {"dtype": "bool", "shape": ("num_ngs",)}
        extension = dict(self._extend_hybrid_diagnostic_field_specs(level))
        collisions = sorted(set(specs) & set(extension))
        if collisions:
            raise ValueError(f"Hybrid diagnostic extension fields collide with upstream fields: {', '.join(collisions)}")
        specs.update(diagnostic_precision(extension, configuration.dtype))
        return specs

    def _extend_hybrid_diagnostic_field_specs(self, diagnostics_level: str) -> Mapping[str, Mapping[str, Any]]:
        """Return subclass-specific Hybrid diagnostic field specs.

        Subclasses may declare additional slash-delimited fields persisted
        under ``/diagnostics`` for the selected level. Returned specs must use
        the same schema as upstream specs: a ``dtype`` and a shape excluding the
        leading simulation dimension ``N``. This hook must not mutate instance
        state and must not return keys owned by upstream Hybrid diagnostics.

        Args:
            diagnostics_level: Bound diagnostics level for this run family.

        Returns:
            Additional field specs keyed by slash-delimited diagnostics paths.
            Keys must not collide with upstream Hybrid diagnostic fields.
        """
        del diagnostics_level
        return {}

    def _extract_diagnostics(self, context: SimulationContext) -> Mapping[str, Any]:
        """Extract optional Hybrid diagnostics from completed runtime state.

        The base Hybrid implementation returns no diagnostics when
        ``diagnostics_level`` is ``none``. For ``validation`` and ``debug`` it
        returns values matching the field specs declared by
        ``_diagnostic_field_specs_for_payload()`` and merges subclass extension values after
        checking that extension keys do not overwrite upstream keys.

        Args:
            context: Completed simulation context whose runtime contains a
                Hybrid result.

        Returns:
            Flat mapping keyed by slash-delimited ``/diagnostics`` paths.

        Raises:
            ValueError: If runtime state is incomplete or extension diagnostics
                collide with upstream fields.
        """
        if self.diagnostics_level == schema.DIAGNOSTICS_LEVEL_NONE:
            return {}
        diagnostics_context = HybridDiagnosticsContext(
            result=_require_hybrid_result(context),
            ngs_used=_ngs_used_mask(context.options),
        )
        diagnostics = dict(self._build_hybrid_diagnostics(diagnostics_context))
        extension = dict(self._extend_hybrid_diagnostics(diagnostics_context))
        collisions = sorted(set(diagnostics) & set(extension))
        if collisions:
            raise ValueError(f"Hybrid diagnostic extension fields collide with upstream fields: {', '.join(collisions)}")
        diagnostics.update(extension)
        return diagnostics

    def _extend_hybrid_diagnostics(self, diagnostics_context: HybridDiagnosticsContext) -> Mapping[str, Any]:
        """Return subclass-specific diagnostics for a completed Hybrid run.

        Subclasses should return only values declared by
        ``_extend_hybrid_diagnostic_field_specs()`` for the active diagnostics
        level. Keys are slash-delimited ``/diagnostics`` paths and values must
        match the declared dtype and per-simulation shape. This hook receives a
        narrow immutable diagnostics context and must not mutate Hybrid runtime
        state.

        Args:
            diagnostics_context: Runtime values already produced by the generic
                Hybrid execution path.

        Returns:
            Additional per-run diagnostic values. The default returns no
            subclass diagnostics.
        """
        del diagnostics_context
        return {}

    def _build_hybrid_diagnostics(self, diagnostics_context: HybridDiagnosticsContext) -> Mapping[str, Any]:
        """Align Hybrid's per-star diagnostic values to the persisted NGS slots."""
        upstream = diagnostics_context.result.diagnostics
        if upstream is None:
            raise ValueError("HybridSimulation requires diagnostics at the requested level.")
        used = np.asarray(diagnostics_context.ngs_used, dtype=bool)
        diagnostics = diagnostic_values(upstream, fields=self._diagnostic_fields)
        full_flux = diagnostics_context.result.full_flux
        if full_flux != 1.0 and "psfs_ho" in diagnostics:
            diagnostics["psfs_ho"] = diagnostics["psfs_ho"] / full_flux
        for name, value in diagnostics.items():
            shape = self._diagnostic_fields[name]["shape"]
            if "num_ngs" in shape:
                diagnostics[name] = _slot_aligned(value, used, shape)
        diagnostics["hybrid/ngs_used"] = used
        return diagnostics

    def _resolve_atmosphere(
        self, setup: HybridSetup, options: Mapping[str, Any]
    ) -> AtmosphereConfig:
        """Select the row profile and apply its optional Fried-parameter override.

        Return physical quantities in AO Core's atmosphere contract. Fields
        omitted from a profile retain their values in the model configuration.
        """
        profile_id = int(np.asarray(options.get(schema.KEY_OPTION_ATM_PROFILE_ID, 0)).item())
        profile = atm.select_atm_profile(setup.atm_profiles, profile_id)
        r0 = (
            _require_option_scalar(options, schema.KEY_OPTION_R0)
            if schema.KEY_OPTION_R0 in options else profile[atm.KEY_SETUP_ATM_PROFILE_R0]
        )
        return AtmosphereConfig(
            reference_wavelength=setup.atm_wavelength,
            fried_parameter=r0,
            outer_scale=profile.get(atm.KEY_SETUP_ATM_PROFILE_L0),
            layer_heights=profile.get(atm.KEY_SETUP_ATM_PROFILE_CN2_HEIGHTS),
            layer_weights=profile.get(atm.KEY_SETUP_ATM_PROFILE_CN2_WEIGHTS),
            wind_speeds=profile.get(atm.KEY_SETUP_ATM_PROFILE_WIND_SPEED),
            wind_directions=profile.get(atm.KEY_SETUP_ATM_PROFILE_WIND_DIRECTION),
        )


def _require_hybrid_result(context: SimulationContext) -> HybridResult:
    result = context.runtime.get(HybridSimulation.KEY_RUNTIME_RESULT)
    if not isinstance(result, HybridResult):
        raise ValueError(  # noqa: TRY004 - incomplete runtime state is a lifecycle error
            "Missing Hybrid runtime result. Did run(...) complete?"
        )
    return result


def _ngs_used_mask(options: Mapping[str, Any]) -> np.ndarray:
    """Return a read-only snapshot of the row mask for diagnostic alignment."""
    if schema.KEY_OPTION_NGS_USED not in options:
        raise ValueError("Hybrid diagnostics require runtime option 'ngs_used'.")
    used = np.asarray(options[schema.KEY_OPTION_NGS_USED], dtype=bool).reshape(-1).copy()
    used.setflags(write=False)
    return used


def _slot_aligned(
    active_values: u.Quantity, used: np.ndarray, shape: tuple[int | str, ...],
) -> u.Quantity:
    """Expand active vectors or per-star matrix blocks to the batch NGS slots."""
    active_slots = np.flatnonzero(used)
    active_shape = tuple(len(active_slots) if axis == "num_ngs" else axis for axis in shape)
    output_shape = tuple(len(used) if axis == "num_ngs" else axis for axis in shape)
    active = np.asarray(active_values.value).reshape(active_shape)
    output = np.full(output_shape, np.nan, dtype=active.dtype)
    indices = np.ix_(*(active_slots if axis == "num_ngs" else np.arange(axis) for axis in shape))
    output[indices] = active
    return output * active_values.unit


def _require_option_scalar(options: Mapping[str, Any], key: str) -> u.Quantity:
    if key not in options:
        raise ValueError(f"HybridSimulation options require '{key}'.")
    unit = schema.OPTION_FIELD_UNITS[key]
    values = quantity_value(options[key], unit, label=f"options.{key}", dtype=float)
    if values.ndim != 0:
        raise ValueError(f"HybridSimulation option '{key}' must be scalar.")
    value = float(values.item())
    if not np.isfinite(value):
        raise ValueError(f"HybridSimulation option '{key}' must be finite.")
    return value * unit


__all__ = [
    "HybridDiagnosticsContext",
    "HybridSetup",
    "HybridSimulation",
    "polar_to_cartesian",
]
