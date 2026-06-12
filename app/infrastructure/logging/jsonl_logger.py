import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

correlation_id_ctx: ContextVar[str] = ContextVar("correlation_id", default="SYS-INIT")

SENSITIVE_PATTERNS = [
    (re.compile(r"(password\s*[=:]\s*)(\S+)", re.I), r"\1********"),
    (re.compile(r"(token\s*[=:]\s*)(\S+)", re.I), r"\1********"),
    (re.compile(r"(\w+:\/\/\w+:)([^@]+)(@)"), r"\1********\3"),
]


class JsonlFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "correlation_id": getattr(record, "correlation_id", correlation_id_ctx.get()),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "log"),
            "message": record.getMessage(),
            "context": getattr(record, "context", {}),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class CorrelationFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = correlation_id_ctx.get()
        return True


class MaskingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        for pattern, replacement in SENSITIVE_PATTERNS:
            message = pattern.sub(replacement, message)
        record.msg = message
        record.args = ()
        return True


def _setup_logger(name: str, log_file: Path, level: int = logging.INFO) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    handler.setFormatter(JsonlFormatter())

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(
        logging.Formatter("%(asctime)s [%(correlation_id)s] %(name)s %(levelname)s %(message)s")
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.addHandler(console)
    logger.addFilter(CorrelationFilter())
    logger.addFilter(MaskingFilter())
    logger.propagate = False
    return logger


class JsonlLogger:
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def info(self, event: str, message: str, **context: Any) -> None:
        self._log(logging.INFO, event, message, context)

    def warning(self, event: str, message: str, **context: Any) -> None:
        self._log(logging.WARNING, event, message, context)

    def error(
        self,
        event: str,
        message: str,
        *,
        exc: Exception | None = None,
        **context: Any,
    ) -> None:
        self._log(logging.ERROR, event, message, context, exc=exc)

    def _log(
        self,
        level: int,
        event: str,
        message: str,
        context: dict[str, Any],
        *,
        exc: Exception | None = None,
    ) -> None:
        record = self._logger.makeRecord(
            self._logger.name,
            level,
            "(jsonl)",
            0,
            message,
            (),
            exc_info=(type(exc), exc, exc.__traceback__) if exc else None,
        )
        record.event = event
        record.context = context
        self._logger.handle(record)


class LoggerFactory:
    def __init__(self, log_dir: Path) -> None:
        self._log_dir = log_dir
        self.app = JsonlLogger(_setup_logger("app", log_dir / "app.jsonl"))
        self.audit = JsonlLogger(_setup_logger("audit", log_dir / "audit.jsonl"))
        self.error = JsonlLogger(_setup_logger("error", log_dir / "error.jsonl"))
