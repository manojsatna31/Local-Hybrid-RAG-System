"""Configure shared console and rotating-file logging for the application.

Call :func:`setup_logging` once after environment variables are loaded. Named
loggers created with :func:`get_logger` propagate to the shared root logger.
Relative log-file paths are resolved from the project root.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

PathLike = str | os.PathLike[str]
PROJECT_ROOT = Path(__file__).resolve().parent

# Fix the accidental extra space in the original format before constructing
# the formatter used by all shared handlers.
LOG_FORMAT = "% (asctime)s | %(levelname)-8s | %(name)s | %(message)s".replace(
    "% ", "%"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_FILE = "logs/agent.log"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_BACKUP_COUNT = 5
_HANDLER_MARKER = "_localai_shared_handler"
_CONFIG_MARKER = "_localai_shared_config"
_LOCK = threading.RLock()

# These libraries can install their own handlers. They are normalized so
# every application record uses the same console and file format.
_EXTERNAL_LOGGER_NAMES = (
    "uvicorn",
    "httpx",
    "httpx2",
    "httpcore",
    "openai",
)


class _LoggerNameFilter(logging.Filter):
    """Keep logger-name formatting behavior explicit for shared handlers."""

    def filter(self, record: logging.LogRecord) -> bool:
        # The root formatter already supplies ``record.name``. Returning True
        # accepts the record and leaves it available for future filter rules.
        return True


def _level_number(level: str | int | None) -> int:
    """Convert a configured log level to its integer logging constant.

    Args:
        level: A logging constant or a case-insensitive level name.

    Returns:
        int: Numeric logging level accepted by logging handlers and loggers.

    Raises:
        TypeError: If the value is not a string or integer, or is not valid.
    """
    if level is not None and not isinstance(level, (str, int)):
        raise TypeError("level must be a string or integer")
    if isinstance(level, int):
        return level
    name = str(level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    value = getattr(logging, name, None)
    if not isinstance(value, int):
        raise TypeError(f"Invalid LOG_LEVEL: {name!r}")
    return value


def resolve_log_path(
    log_file: PathLike | None = None,
    *,
    project_root: PathLike | None = None,
) -> Path:
    """Resolve a log path without depending on the current working directory.

    Args:
        log_file: Explicit file path, or ``None`` to read ``LOG_FILE``.
        project_root: Optional base directory for relative paths.

    Returns:
        Path: Absolute, normalized log-file path.

    Raises:
        ValueError: If the resolved file name is empty.
    """
    raw = os.getenv("LOG_FILE", DEFAULT_LOG_FILE) if log_file is None else str(log_file)
    if not str(raw).strip():
        raise ValueError("log_file cannot be empty; pass None to use LOG_FILE/default")

    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()

    root = Path(project_root).expanduser().resolve() if project_root else PROJECT_ROOT
    return (root / path).resolve()


def _clear_handlers(logger: logging.Logger) -> None:
    """Detach and close handlers owned by one logger.

    Args:
        logger: Logger whose existing handlers should be removed.
    """
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        # Closing an attached resource is safe after detaching the handler.
        # Standard stream handlers do not close process-wide stdout or stderr.
        try:
            handler.close()
        except Exception:
            logging.getLogger(__name__).warning(
                "Failed to close logging handler", exc_info=True
            )


def _normalize_external_loggers(level: int) -> None:
    """Route known third-party loggers through the shared root handlers.

    Args:
        level: Numeric level retained for API compatibility and future use.
    """
    logger_names: set[str] = set(_EXTERNAL_LOGGER_NAMES)

    # Include any Uvicorn sub-loggers already created by Uvicorn's CLI config.
    for name, candidate in logging.root.manager.loggerDict.items():
        if isinstance(candidate, logging.Logger) and name.startswith("uvicorn."):
            logger_names.add(name)

    for name in logger_names:
        logger = logging.getLogger(name)
        _clear_handlers(logger)
        logger.disabled = False
        logger.setLevel(logging.NOTSET)
        logger.propagate = True


def setup_logging(
    level: str | int | None = None,
    log_file: PathLike | None = None,
    *,
    project_root: PathLike | None = None,
    console: bool = True,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> logging.Logger:
    """Configure one shared root handler set for the whole process.

    Args:
        level: Logging level name or integer.
        log_file: Console and file settings, or ``None`` to use environment.
        project_root: Base directory used to resolve relative log paths.
        console: Whether to write log messages to standard output.
        max_bytes: Maximum size of the log file before rotation.
        backup_count: Number of older log files to retain.

    Returns:
        logging.Logger: Configured process root logger.

    Notes:
        Repeated calls with identical settings reuse the existing handlers.
    """
    numeric_level = _level_number(level)
    raw_log_file = (
        os.getenv("LOG_FILE", DEFAULT_LOG_FILE)
        if log_file is None
        else str(log_file).strip()
    )
    target_path = (
        resolve_log_path(raw_log_file, project_root=project_root)
        if raw_log_file
        else None
    )
    config_key = (
        numeric_level,
        str(target_path) if target_path else None,
        bool(console),
        int(max_bytes),
        int(backup_count),
    )

    root = logging.getLogger()

    with _LOCK:
        current_key = getattr(root, _CONFIG_MARKER, None)
        owned_handlers = [
            h for h in root.handlers if getattr(h, _HANDLER_MARKER, False)
        ]

        if current_key == config_key and owned_handlers:
            root.setLevel(numeric_level)
            _normalize_external_loggers(numeric_level)
            return root

        # Remove all root handlers. This is intentional: Uvicorn CLI may have
        # installed its default handlers before importing main.py. Leaving them
        # would produce mixed formats or duplicate log lines.
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                logging.getLogger(__name__).warning(
                    "Failed to close logging handler", exc_info=True
                )

        formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
        record_filter = _LoggerNameFilter()

        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(numeric_level)
            console_handler.setFormatter(formatter)
            console_handler.addFilter(record_filter)
            setattr(console_handler, _HANDLER_MARKER, True)
            root.addHandler(console_handler)

        if target_path is not None:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                target_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
                delay=True,
            )
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(record_filter)
            setattr(file_handler, _HANDLER_MARKER, True)
            root.addHandler(file_handler)

        root.setLevel(numeric_level)
        root.disabled = False
        setattr(root, _CONFIG_MARKER, config_key)
        _normalize_external_loggers(numeric_level)

    return root


def get_logger(name: str) -> logging.Logger:
    """Return a named logger that sends records to the shared root logger.

    Args:
        name: Python module or component name.

    Returns:
        logging.Logger: Logger configured to propagate to the process root.

    Raises:
        ValueError: If ``name`` is empty or contains only whitespace.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Logger name must be a non-empty string")

    root = logging.getLogger()
    if not getattr(root, _CONFIG_MARKER, None):
        setup_logging()

    logger = logging.getLogger(name.strip())
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
    return logger


def configure_logging(*args, **kwargs) -> logging.Logger:
    """Provide a backward-compatible alias for :func:`setup_logging`.

    Args:
        *args: Positional arguments forwarded to ``setup_logging``.
        **kwargs: Keyword arguments forwarded to ``setup_logging``.

    Returns:
        logging.Logger: Configured process root logger.
    """
    return setup_logging(*args, **kwargs)
