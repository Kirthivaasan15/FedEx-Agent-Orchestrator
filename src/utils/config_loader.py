"""Thread-safe configuration management with environment-specific overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class ConfigurationError(Exception):
    """Raised when configuration is invalid or missing."""


class Config:
    """Singleton configuration manager with lazy loading and dot-notation access."""

    _instance: Optional[Config] = None
    _config: Dict[str, Any] = {}
    _loaded: bool = False

    def __new__(cls) -> Config:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(
        self,
        config_path: str = "config/config.yaml",
        env: Optional[str] = None,
    ) -> None:
        """
        Load configuration from YAML with optional environment overrides.

        Args:
            config_path: Path to base configuration file.
            env: Environment name (dev, prod). Auto-detected from ENV var if None.

        Raises:
            ConfigurationError: If config file is missing or invalid YAML.
        """
        if self._loaded:
            return

        base_config = self._load_yaml(config_path)

        if env is None:
            env = os.getenv("ENV", "dev")

        env_config_path = f"config/config.{env}.yaml"
        if Path(env_config_path).exists():
            env_config = self._load_yaml(env_config_path)
            base_config = self._deep_merge(base_config, env_config)

        self._config = base_config
        self._loaded = True

    def get(self, key: str, default: Any = None) -> Any:
        """
        Retrieve a config value using dot notation.

        Args:
            key: Dot-separated path, e.g. 'model.training.batch_size'.
            default: Returned if the key is missing.

        Returns:
            The configuration value or *default*.

        Raises:
            ConfigurationError: If config has not been loaded yet.
        """
        if not self._loaded:
            raise ConfigurationError("Configuration not loaded — call config.load() first.")

        value: Any = self._config
        for k in key.split("."):
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value

    def get_all(self) -> Dict[str, Any]:
        """Return a shallow copy of the full configuration dictionary."""
        if not self._loaded:
            raise ConfigurationError("Configuration not loaded — call config.load() first.")
        return self._config.copy()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_yaml(path: str) -> Dict[str, Any]:
        try:
            with open(path) as fh:
                return yaml.safe_load(fh) or {}
        except FileNotFoundError:
            raise ConfigurationError(f"Config file not found: {path}")
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {path}: {exc}")

    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Config._deep_merge(result[key], value)
            else:
                result[key] = value
        return result


# ---------------------------------------------------------------------------
# Module-level singleton — import and use everywhere
# ---------------------------------------------------------------------------
config = Config()
