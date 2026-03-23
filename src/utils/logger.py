"""Centralised logging factory for the entire application."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    level: str = "INFO",
    log_to_file: bool = False,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
    max_bytes: int = 10_485_760,   # 10 MB
    backup_count: int = 5,
) -> logging.Logger:
    """
    Create and configure a named logger.

    Args:
        name: Logger name — use ``__name__`` in every module.
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_to_file: Enable rotating-file handler.
        log_file: Destination file path (required when *log_to_file* is True).
        format_string: Custom log format; defaults to a rich timestamped format.
        max_bytes: Maximum file size before rotation.
        backup_count: Number of rotated backup files to keep.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Avoid duplicate handlers when modules are reloaded.
    if logger.handlers:
        return logger

    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "%(funcName)s:%(lineno)d - %(message)s"
        )

    formatter = logging.Formatter(format_string)

    # Always write to stdout.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optionally write to a rotating file.
    if log_to_file and log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger configured from ``config/config.yaml``.

    Falls back gracefully to INFO-level console logging when the config has
    not yet been loaded (e.g. during pytest module collection).

    Args:
        name: Module name — pass ``__name__``.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    from src.utils.config_loader import config, ConfigurationError  # noqa: PLC0415

    try:
        return setup_logger(
            name=name,
            level=config.get("logging.level", "INFO"),
            log_to_file=config.get("logging.file.enabled", False),
            log_file=config.get("logging.file.path"),
            format_string=config.get("logging.format"),
            max_bytes=config.get("logging.file.max_bytes", 10_485_760),
            backup_count=config.get("logging.file.backup_count", 5),
        )
    except ConfigurationError:
        # Config not yet loaded — return a plain console logger so
        # module-level logger = get_logger(__name__) never crashes.
        return setup_logger(name=name, level="INFO")
