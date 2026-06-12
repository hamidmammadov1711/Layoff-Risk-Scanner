from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.bootstrap import get_container
from app.core.exceptions import DomainError
from app.core.schemas.prediction import ErrorResponse
from app.infrastructure.logging.jsonl_logger import correlation_id_ctx


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
        container = get_container()
        request_id = getattr(request.state, "correlation_id", correlation_id_ctx.get())
        container.loggers.error.error(
            "domain_error",
            exc.message,
            exc=exc,
            code=exc.code,
            path=str(request.url.path),
        )
        status = 422 if exc.code in {"validation_error", "preprocessing_error"} else 500
        return JSONResponse(
            status_code=status,
            content=ErrorResponse(
                error=exc.message,
                code=exc.code,
                request_id=request_id,
            ).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        container = get_container()
        request_id = getattr(request.state, "correlation_id", correlation_id_ctx.get())
        container.loggers.error.error(
            "request_validation_error",
            "Invalid request payload",
            exc=exc,
            path=str(request.url.path),
        )
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="Invalid request payload",
                code="request_validation_error",
                request_id=request_id,
                detail=str(exc.errors()),
            ).model_dump(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = getattr(request.state, "correlation_id", correlation_id_ctx.get())
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error=str(exc.detail),
                code="http_error",
                request_id=request_id,
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        container = get_container()
        request_id = getattr(request.state, "correlation_id", correlation_id_ctx.get())
        container.loggers.error.error(
            "unhandled_error",
            "Internal server error",
            exc=exc,
            path=str(request.url.path),
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="Internal server error",
                code="internal_error",
                request_id=request_id,
            ).model_dump(),
        )
