from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.bootstrap import AppContainer, get_container
from app.config.settings import PROJECT_ROOT
from app.core.schemas.prediction import HealthResponse

router = APIRouter(tags=["web"])
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))


def get_app_container() -> AppContainer:
    return get_container()


@router.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    container = get_container()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "app_name": container.settings.app_name,
            "app_version": container.settings.app_version,
        },
    )


@router.get("/health", response_model=HealthResponse)
def health(container: AppContainer = Depends(get_app_container)) -> HealthResponse:
    return HealthResponse(
        status="ok" if container.predictor.is_ready else "degraded",
        model_loaded=container.predictor.is_ready,
        version=container.settings.app_version,
    )
