from typing import Any, Protocol


class IJsonlLogger(Protocol):
    def info(self, event: str, message: str, **context: Any) -> None:
        ...

    def warning(self, event: str, message: str, **context: Any) -> None:
        ...

    def error(self, event: str, message: str, *, exc: Exception | None = None, **context: Any) -> None:
        ...
