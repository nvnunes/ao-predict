"""Simulation base interface and execution context contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
from astropy import units as u

from . import schema


# Status model

class SimulationState(IntEnum):
    """Canonical simulation status values persisted in ``/status/state``."""

    PENDING = 0
    SUCCEEDED = 1
    FAILED = 2


@dataclass(frozen=True)
class SimulationSetup:
    """Typed normalized setup payload persisted under `/setup`.

    Core fields are defined here because they are used by ao-predict itself
    (validation, option normalization, and persistence shape checks).
    Simulation subclasses may extend this dataclass to add additional setup
    fields, but should keep these core fields present. Values are normalized
    after setup preparation/loading, so vector fields are concrete arrays
    rather than optional placeholders.

    Attributes:
        ee_apertures: EE aperture diameters (mas).
        peak_method: Dataset-level peak estimator shared by Strehl and
            enclosed-energy calculations.
        fwhm_summary: Dataset-level FWHM contour summary selector.
        ee_geometry: Dataset-level EE aperture geometry selector.
        ee_center: Dataset-level EE aperture center resolved from the setup.
        atm_wavelength: Atmospheric reference wavelength (um).
        atm_profiles: Atmospheric profile mapping keyed by profile id.
        lgs_r: Invariant LGS radial coordinates (arcsec).
        lgs_theta: Invariant LGS angular coordinates (deg).
        sci_r: Invariant science radial coordinates (arcsec).
        sci_theta: Invariant science angular coordinates (deg).
    """

    ee_apertures: u.Quantity
    peak_method: str
    fwhm_summary: str
    ee_geometry: str
    ee_center: str
    atm_wavelength: u.Quantity
    atm_profiles: dict[int, dict[str, Any]]
    lgs_r: u.Quantity
    lgs_theta: u.Quantity
    sci_r: u.Quantity
    sci_theta: u.Quantity


# Runtime payloads

@dataclass
class SimulationResult:
    """Output payload for one simulation.

    Attributes:
        state: Final state (`SimulationState.SUCCEEDED` or `SimulationState.FAILED`).
        psfs: Optional PSF cube for this simulation.
        meta: Per-simulation metadata used by persistence.
        stats: Final per-simulation persisted stats assembled by ao-predict.
            This field is initialized empty by default. Successful
            simulations should not populate it directly; ao-predict computes
            the core stats (`sr`, `ee`, and `fwhm`) later from the PSFs
            and merges in simulation-provided declared extra stats returned
            by `build_extra_stats(...)`.
        diagnostics: Optional per-simulation diagnostics persisted only when
            the simulation payload declares diagnostics fields.
        errors: Failure details when ``state=SimulationState.FAILED``.
        runtime: Non-persisted diagnostics for API-side inspection.

    Notes:
    - `state=SimulationState.SUCCEEDED`: simulation succeeded; `meta` should
      include the required persisted fields. `stats` starts empty and is
      assembled later by ao-predict from core PSF-derived stats plus
      declared extra stats.
    - `state=SimulationState.FAILED`: simulation failed; `errors` should describe the failure.
    """

    state: SimulationState
    psfs: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, u.Quantity] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    runtime: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationContext:
    """Runtime context for one simulation during execution.

    Attributes:
        index: Index of this simulation in the dataset.
        setup: Bound typed setup payload containing the invariant persisted
            science coordinates.
        options: Resolved per-simulation options. May include runtime-derived
            non-persisted fields such as ``ngs_used``.
        result: Populated in ``finalize``.
        runtime: Scratch space shared across lifecycle steps.
        resolved_sci_r: Effective per-simulation science radial
            coordinates. ``BaseSimulation`` populates this without changing
            ``setup``.
        resolved_sci_theta: Effective per-simulation science angular
            coordinates. ``BaseSimulation`` populates this without changing
            ``setup``.
    """

    index: int
    setup: SimulationSetup
    options: dict[str, Any]
    result: SimulationResult | None = None
    runtime: dict[str, Any] = field(default_factory=dict)
    resolved_sci_r: u.Quantity | None = None
    resolved_sci_theta: u.Quantity | None = None


# Simulation contract

class Simulation(ABC):
    """Abstract simulation interface used by ao-predict runners.

    During initialization the runner prepares the simulation payload, obtains
    enabled diagnostics through ``prepare_diagnostic_fields(payload)``, then
    validates and loads the simulation. Setup and option preparation can use
    the bound simulation state. File-backed implementations read their inputs
    during preparation and validation. Keep the active model intact while
    preparing or validating another candidate dataset.

    During execution the runner validates the stored simulation and setup,
    then calls their load hooks to bind reusable engine state. The runner
    resolves row options and calls ``prepare_runtime_options`` before it calls
    ``create``, ``run``, ``finalize`` and ``build_extra_stats`` for each row.
    Row-specific inputs and intermediate results belong to the row context.

    Classes that interpret a bracketed selector in ``simulation.name`` must
    set ``accepts_name_selector`` and consume the selector during preparation.
    """

    _NAME: str = ""
    _VERSION: str = ""
    accepts_name_selector: ClassVar[bool] = False

    @property
    def name(self) -> str:
        value = str(getattr(type(self), "_NAME", "")).strip()
        if value:
            return value
        return f"{type(self).__module__}:{type(self).__name__}"

    @property
    def dtype(self) -> np.dtype:
        """Real precision for shared output/statistics; engines retain native arithmetic.

        Direct implementations that support precision selection must bind and
        return their persisted simulation.precision. BaseSimulation owns this
        binding for its subclasses. The existing unconfigured default is float32.
        """
        return np.dtype(np.float32)

    @property
    def version(self) -> str:
        return str(type(self)._VERSION)

    @property
    def extra_stat_fields(self) -> Mapping[str, u.UnitBase]:
        """Return simulation-specific extra-stat units persisted under ``/stats``.

        Keys must start with a letter or underscore, contain only letters,
        digits, and underscores, and must not collide with the core ``sr``,
        ``ee``, or ``fwhm`` statistics. Values are Astropy units, including
        ``u.dimensionless_unscaled`` for dimensionless scientific statistics.
        These declarations are part of the core ``/simulation`` payload
        assembled by ao-predict before ``prepare_simulation_payload(...)`` is
        called.
        """
        return {}

    @property
    @abstractmethod
    def ngs_mag_standard(self) -> str:
        """Return the photometric standard of persisted ``/options/ngs_magnitude``.

        The value is persisted as ``/simulation/ngs_mag_standard`` for newly
        prepared datasets. Direct implementations must return a stable,
        non-empty string; ``BaseSimulation`` supplies the default ``R`` value
        for its subclasses. The vocabulary is intentionally open to additional
        standards.
        """

    @abstractmethod
    def prepare_simulation_payload(
        self,
        base_simulation_payload: Mapping[str, Any],
        simulation_cfg: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Build persisted `/simulation` payload from core base fields plus config.

        For file-backed simulations, this is where external config paths are
        converted into serialized content suitable for persistence.

        Args:
            base_simulation_payload: Core-prepared simulation payload containing
                the shared persisted `/simulation` contract fields.
            simulation_cfg: Raw simulation section from API/CLI config.

        Returns:
            Simulation settings, including the fields inherited from
            ``base_simulation_payload``. The runner adds diagnostic declarations
            after the complete settings are available.
        """

    def prepare_diagnostic_fields(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return diagnostic field declarations for the completed simulation settings.

        Called for enabled diagnostics after all payload preparation overrides
        have returned. Direct implementations can supply their declarations in
        the payload. BaseSimulation derives them from the final settings.
        """
        return payload[schema.KEY_SIMULATION_DIAGNOSTIC_FIELDS]

    def configure_runtime(
        self, settings: Mapping[str, object], *, dataset_path: Path | None = None,
    ) -> None:
        """Apply adapter-specific execution settings before loading its payload.

        The default implementation accepts an empty mapping. Adapters may
        validate and retain settings for subsequent model loading.

        Args:
            settings: Runtime settings for the selected adapter.
            dataset_path: Dataset location for execution. Available in the
                parent process and workers.
        """
        if settings:
            names = ", ".join(sorted(settings))
            raise ValueError(f"{self.name} does not support runtime settings: {names}.")

    def complete_runtime(self) -> None:
        """Finish adapter runtime work after every dataset row has succeeded.

        The parent calls this hook after saving the results when the run
        supplied adapter-specific settings.
        """

    @abstractmethod
    def load_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Load simulation-level metadata from persisted `/simulation` payload.

        Called before setup/options preparation and before run/retry execution.
        Use this to deserialize and cache simulation-level configuration that
        will be needed by later lifecycle methods.

        Args:
            simulation_payload: Persisted simulation mapping read from dataset.
        """

    @abstractmethod
    def validate_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Validate persisted `/simulation` payload without mutating runtime state.

        Args:
            simulation_payload: Candidate persisted simulation payload.

        Raises:
            ValueError: If payload content is invalid.
            TypeError: If payload types are invalid.
        """

    @abstractmethod
    def prepare_setup_payload(self, base_setup_payload: Mapping[str, Any], setup_cfg: Mapping[str, Any]) -> Mapping[str, Any]:
        """Build full persisted `/setup` payload.

        Args:
            base_setup_payload: Normalized core setup values from runner.
            setup_cfg: Raw setup mapping from API/CLI config.

        Returns:
            Complete mapping to persist under ``/setup``.
        """

    @abstractmethod
    def validate_setup_payload(self, setup_payload: Mapping[str, Any]) -> None:
        """Validate persisted `/setup` payload without mutating bound state.

        Args:
            setup_payload: Candidate persisted setup payload.
        """

    @abstractmethod
    def load_setup_payload(self, setup_payload: Mapping[str, Any]) -> None:
        """Bind typed setup from persisted `/setup` payload.

        This is the canonical place to convert the persisted mapping into a
        typed setup object and cache it in the simulation instance.

        Args:
            setup_payload: Persisted setup mapping read from dataset.

        """

    @abstractmethod
    def prepare_options_payload(
        self,
        num_sims: int,
        setup_payload: Mapping[str, Any],
        base_options_payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Complete partial `/options` payload to full per-simulation options.

        `base_options_payload` may omit keys that can be defaulted from
        simulation/base configuration. Return value must include all required
        core option keys for `num_sims` simulations.

        Args:
            num_sims: Number of simulations in this dataset.
            setup_payload: Persisted setup payload for setup-dependent defaults.
            base_options_payload: Partial options payload.

        Returns:
            Complete per-simulation options payload.
        """

    def prepare_runtime_options(self, work_items: Sequence[tuple[int, Mapping[str, Any]]]) -> None:
        """Prepare shared runtime state before creating the selected simulations.

        The runner calls this optional hook after setup is loaded and row
        options are resolved. Serial execution calls it once per pass.
        Parallel execution calls it on the worker before each assigned chunk.

        Args:
            work_items: Dataset indices paired with read-only, resolved row
                options in execution order.
        """
        return None

    @abstractmethod
    def create(self, index: int, options: Mapping[str, Any]) -> SimulationContext:
        """Create execution context for one simulation.

        Build any per-simulation runtime artifacts needed by `run`.
        Should not mutate persisted data directly.

        Args:
            index: Simulation index.
            options: Per-simulation options.

        Returns:
            Runtime context used by ``run`` and ``finalize``.
        """

    @abstractmethod
    def run(self, context: SimulationContext) -> None:
        """Run the simulation for this context.

        Heavy external calls and simulator execution belong here.
        Intermediate non-persisted artifacts can be stored in `context.runtime`.

        Args:
            context: Runtime context for one simulation.
        """

    @abstractmethod
    def finalize(self, context: SimulationContext) -> None:
        """Finalize outputs by populating `context.result`.

        Must set `context.result` to a `SimulationResult` with:
        - `state=SimulationState.SUCCEEDED` and required output fields on success, or
        - `state=SimulationState.FAILED` plus error information on simulation-level failure.

        Successful results should expose core-readable outputs such as PSFs and
        metadata. Successful simulations must not populate `result.stats`
        directly. ao-predict assembles `result.stats` later from core
        PSF-derived stats plus any declared extra stats returned by
        `build_extra_stats(...)`.

        Args:
            context: Runtime context for one simulation.
        """

    @abstractmethod
    def prepare_psfs_for_stats(
        self,
        psfs: np.ndarray,
        setup: Mapping[str, Any] | SimulationSetup,
        meta: Mapping[str, Any],
    ) -> np.ndarray:
        """Prepare PSFs for core stats computation.

        This hook owns simulation-specific PSF preprocessing used by the core
        stats pipeline. Implementations may apply alternate normalization,
        centering, or compatibility preprocessing, but they must return a PSF
        cube with the same ``[M, Ny, Nx]`` shape as the input.

        Args:
            psfs: Validated PSF cube with shape ``[M, Ny, Nx]``.
            setup: Bound setup payload used for stats computation.
            meta: Per-simulation PSF metadata mapping.

        Returns:
            Preprocessed PSF cube ready for core Strehl, EE, and FWHM stages.
        """

    def build_extra_stats(self, context: SimulationContext) -> Mapping[str, Any]:
        """Build declared simulation-specific extra stats for one completed result.

        This hook runs after `finalize(...)` for successful simulations.
        Implementations should return only declared simulation-owned extra
        stats with per-simulation shape `[M]`. Successful simulations should
        leave `context.result.stats` empty; core stats are computed later by
        ao-predict and must not be returned here.

        Args:
            context: Completed runtime context with a successful result.

        Returns:
            Mapping of declared extra stat name to per-science-target values.
        """
        del context
        return {}

    def warmup_worker(self) -> None:
        """Prepare the bound simulation before a worker executes its first chunk.

        The runner loads the simulation and setup payloads before calling this
        optional hook. After successful warmup, the worker reuses that instance
        across chunks in the same execution pass. A later pass can reuse the
        process and call this hook on a fresh simulation. Implementations may
        populate process-local caches or instance state. The default is a no-op.
        """
        return None
