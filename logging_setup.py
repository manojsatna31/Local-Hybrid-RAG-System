"""Centralized application logging for FastAPI, Uvicorn, HTTPX and MCP.

Place this module in the project root (next to main.py). Configure it once in
main.py after loading .env and before importing/starting the application.

All loggers (agent-ui, MCPManager, uvicorn.*, httpx/httpx2, openai, etc.)
propagate to the root logger, which owns one console handler and one rotating
file handler. Relative log paths are resolved against PROJECT_ROOT.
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

# These loggers normally install their own handlers (especially Uvicorn).
# Clear those handlers so their records flow to the same root handlers.
_EXTERNAL_LOGGER_NAMES = (
    "uvicorn",
    "httpx",
    "httpx2",
    "httpcore",
    "openai",
)


class _LoggerNameFilter(logging.Filter):
    """Ensure the formatter always has the logger name available."""

    def filter(self, record: logging.LogRecord) -> bool:
        # %(name)s is used directly by the formatter; this filter also makes
        # this module easy to extend with additional record metadata later.
        return True


def _level_number(level: str | int | None) -> int:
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
    """Resolve relative log paths from the project root, never CWD."""
    raw = os.getenv("LOG_FILE", DEFAULT_LOG_FILE) if log_file is None else str(log_file)
    if not str(raw).strip():
        raise ValueError("log_file cannot be empty; pass None to use LOG_FILE/default")

    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()

    root = Path(project_root).expanduser().resolve() if project_root else PROJECT_ROOT
    return (root / path).resolve()


def _clear_handlers(logger: logging.Logger) -> None:
    """Detach existing handlers without closing process-wide stdio streams."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        # StreamHandler.close() does not close sys.stdout/sys.stderr, but custom
        # handlers may own resources. Closing is appropriate after detaching.
        try:
            handler.close()
        except Exception:
            logging.getLogger(__name__).warning(
                "Failed to close logging handler", exc_info=True
            )


def _normalize_external_loggers(level: int) -> None:
    """Route Uvicorn/HTTP client records to root using our common handlers."""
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

    Call once from main.py after load_dotenv(). Subsequent calls with identical
    settings are safe and will not add duplicate handlers.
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
    """Return a named logger; it inherits the shared root configuration."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Logger name must be a non-empty string")

    root = logging.getLogger()
    if not getattr(root, _CONFIG_MARKER, None):
        setup_logging()

    logger = logging.getLogger(name.strip())
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
    return logger


# Backward-compatible alias.
def configure_logging(*args, **kwargs) -> logging.Logger:
    return setup_logging(*args, **kwargs)
