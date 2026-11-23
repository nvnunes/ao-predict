"""Configuration-backed simulation lifecycle base."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import schema
from .base import BaseSimulation


class ConfigBackedSimulation(BaseSimulation):
    """Base class for simulations that persist a source configuration file.

    ``ConfigBackedSimulation`` owns the generic lifecycle for reading an input
    ``config_path`` and persisting its text under ``/simulation/base_config``.
    Subclasses interpret that text according to their configuration format.

    Attributes:
        base_config_text: Persisted source configuration text loaded from a
            simulation payload.
    """

    KEY_SETUP_CONFIG_PATH = "config_path"
    KEY_CONFIG_SOURCE_PATH = "config_source_path"
    KEY_SETUP_BASE_CONFIG = "base_config"

    def __init__(self) -> None:
        """Initialize unbound configuration-backed simulation state."""
        super().__init__()
        self._prepared_config_path: Path
        self._prepared_config_text: str
        self._base_config_text: str | None = None

    @property
    def base_config_text(self) -> str:
        """Return loaded base configuration text.

        Returns:
            The exact serialized source configuration text from the bound
            ``/simulation/base_config`` payload field.

        Raises:
            TypeError: If ``load_simulation_payload()`` has not been called
                successfully.
        """
        if self._base_config_text is None:
            raise TypeError(f"{type(self).__name__} base config is not configured. Call load_simulation_payload(...) first.")
        return self._base_config_text

    def prepare_simulation_payload(
        self,
        base_simulation_payload: Mapping[str, Any],
        simulation_cfg: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build a persisted ``/simulation`` payload from a config file path.

        Subclasses can use _prepared_config_text and _prepared_config_path
        after calling super(). Loading the payload binds the active text.

        Args:
            base_simulation_payload: Core fields supplied by the runner.
            simulation_cfg: User configuration mapping containing
                ``config_path`` and, optionally, ``base_path`` for relative
                path resolution.

        Returns:
            A new simulation payload with ``config_path`` removed and the
            source file stored as ``base_config`` (text) and ``config_source_path``
            (absolute path).

        Raises:
            TypeError: If ``config_path`` or ``base_path`` have invalid types.
            ValueError: If ``config_path`` is missing.
            FileNotFoundError: If the resolved configuration file does not
                exist.
        """
        payload = super().prepare_simulation_payload(base_simulation_payload, simulation_cfg)
        path = self._resolve_config_path(simulation_cfg).resolve()
        text = path.read_text(encoding="utf-8")
        self._prepared_config_path = path
        self._prepared_config_text = text
        del payload[self.KEY_SETUP_CONFIG_PATH]
        payload[self.KEY_SETUP_BASE_CONFIG] = text
        payload[self.KEY_CONFIG_SOURCE_PATH] = str(path)
        return payload

    def validate_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Check the persisted source text and the common dataset settings."""
        self._get_required_base_config_text(simulation_payload)
        super().validate_simulation_payload(simulation_payload)

    def load_simulation_payload(self, simulation_payload: Mapping[str, Any]) -> None:
        """Retain the source text once the common dataset settings have loaded."""
        text = self._get_required_base_config_text(simulation_payload)
        super().load_simulation_payload(simulation_payload)
        self._base_config_text = text

    def _resolve_config_path(self, simulation_cfg: Mapping[str, Any]) -> Path:
        """Resolve ``simulation.config_path`` against optional ``simulation.base_path``."""
        source_path = simulation_cfg.get(self.KEY_SETUP_CONFIG_PATH)
        if source_path is None:
            raise ValueError(
                f"{type(self).__name__}.prepare_simulation_payload requires "
                f"simulation['{self.KEY_SETUP_CONFIG_PATH}'] in YAML input."
            )
        if not isinstance(source_path, str):
            raise TypeError(f"simulation['{self.KEY_SETUP_CONFIG_PATH}'] must be a string.")

        config_path = Path(source_path)
        if not config_path.is_absolute():
            base_path = simulation_cfg.get(schema.KEY_CFG_SIMULATION_BASE_PATH)
            if base_path is not None:
                if not isinstance(base_path, str):
                    raise TypeError(f"simulation['{schema.KEY_CFG_SIMULATION_BASE_PATH}'] must be a string when provided.")
                config_path = Path(base_path) / config_path

        if not config_path.is_file():
            raise FileNotFoundError(f"{self._config_file_description()} not found: {config_path}")
        return config_path

    def _get_required_base_config_text(self, simulation_payload: Mapping[str, Any]) -> str:
        """Read required serialized base config text from ``/simulation``."""
        if self.KEY_SETUP_BASE_CONFIG not in simulation_payload:
            raise ValueError(f"{type(self).__name__} requires simulation['{self.KEY_SETUP_BASE_CONFIG}'].")
        base_config_text = simulation_payload[self.KEY_SETUP_BASE_CONFIG]
        if not isinstance(base_config_text, str):
            raise TypeError(f"simulation['{self.KEY_SETUP_BASE_CONFIG}'] must be a string for {type(self).__name__}.")
        return base_config_text

    def _config_file_description(self) -> str:
        """Return the user-facing description for missing config-file errors."""
        return f"{type(self).__name__} config file"
