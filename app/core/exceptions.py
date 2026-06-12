class DomainError(Exception):
    """Base domain exception."""

    def __init__(self, message: str, code: str = "domain_error") -> None:
        self.message = message
        self.code = code
        super().__init__(message)


class ModelLoadError(DomainError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_load_error")


class PreprocessingError(DomainError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="preprocessing_error")


class ValidationError(DomainError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="validation_error")


class PredictionError(DomainError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="prediction_error")
