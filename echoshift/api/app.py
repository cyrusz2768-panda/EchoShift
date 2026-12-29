"""HTTP boundary. Run with python -m echoshift.api or Uvicorn's --factory."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal, Optional

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from ..answer import strict_json
from .config import Settings
from .reports import analyze, timeline
from .schemas import (
    Analysis,
    APIError,
    Call,
    CreateRun,
    Detail,
    Error,
    Estimate,
    Health,
    Page,
    Plan,
    Report,
    RequestId,
    Result,
    ResultPage,
    Run,
    RunId,
    Sample,
    Session,
    Timeline,
)
from .service import RunService

MAX_BODY = 16384
_ERRORS = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "body_too_large",
    422: "invalid_request",
    429: "queue_full",
    500: "internal_error",
    503: "unavailable",
}


def _error(status: int, code: Optional[str] = None):
    headers = {}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        Error(error=code or _ERRORS.get(status, "request_failed")).model_dump(),
        status_code=status,
        headers=headers,
    )


class Boundary:
    """Limit chunked bodies before JSON parsing. Never forward exception text to logs."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def safe_send(event):
            nonlocal started
            if event["type"] == "http.response.start":
                started = True
                event["headers"].extend(
                    [
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                    ]
                )
            await send(event)

        try:
            if scope["method"] == "POST":
                data = bytearray()
                async for chunk in Request(scope, receive).stream():
                    if len(data) + len(chunk) > MAX_BODY:
                        return await _error(413)(scope, receive, safe_send)
                    data.extend(chunk)
                if data:
                    try:
                        strict_json(data.decode("utf-8"))
                    except (ValueError, RecursionError):
                        return await _error(422)(scope, receive, safe_send)

                async def buffered():
                    nonlocal data
                    if data is None:
                        return await receive()
                    body, data = bytes(data), None
                    return {"type": "http.request", "body": body, "more_body": False}

                await self.app(scope, buffered, safe_send)
            else:
                await self.app(scope, receive, safe_send)
        except Exception:  # noqa: BLE001 - sanitize before the ASGI server logs an exception
            if not started:
                return await _error(500)(scope, receive, safe_send)
            # Once a stream starts, only an incomplete response is safe.
            raise RuntimeError("response interrupted") from None


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    service = RunService(settings or Settings.from_env())
    store = service.store

    @asynccontextmanager
    async def lifespan(app):
        with service.lifespan():
            yield

    app = FastAPI(
        title="EchoShift",
        version="5.0",
        lifespan=lifespan,
        redirect_slashes=False,
        responses={n: {"model": Error} for n in _ERRORS},
    )
    app.add_middleware(Boundary)

    @app.exception_handler(APIError)
    async def application_error(request, exc):
        return _error(exc.status, exc.code)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        return _error(422)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return _error(exc.status_code)

    bearer = HTTPBearer(auto_error=False)

    def authenticate(
        request: Request,
        auth: Annotated[Optional[HTTPAuthorizationCredentials], Depends(bearer)],
    ):
        if not auth or len(request.headers.getlist("authorization")) != 1:
            raise APIError(401, "unauthorized")
        return store.authenticate(auth.credentials)

    Owner = Annotated[str, Depends(authenticate)]

    @app.get("/health")
    def health() -> Health:
        store.check_health()
        return Health()

    @app.post("/sessions", status_code=201)
    def new_session() -> Session:
        return Session(token=store.session())

    @app.post("/estimate")
    def estimate(owner: Owner, body: Plan) -> Estimate:
        return service.estimate(body.to_plan())

    @app.post("/runs", status_code=202)
    def submit(
        owner: Owner, body: CreateRun, x_paid_token: Annotated[str, Header()] = ""
    ) -> Run:
        return service.submit(owner, body, x_paid_token)

    @app.get("/runs")
    def history(owner: Owner, page: Annotated[Page, Query()]) -> list[Run]:
        return store.history(owner, page)

    @app.get("/runs/{run_id}")
    def status(owner: Owner, run_id: RunId) -> Run:
        return store.status(owner, run_id)

    @app.post("/runs/{run_id}/cancel")
    def cancel(owner: Owner, run_id: RunId) -> Run:
        return store.cancel(owner, run_id)

    @app.delete("/runs/{run_id}", status_code=204)
    def delete(owner: Owner, run_id: RunId) -> Response:
        store.delete(owner, run_id)
        return Response(status_code=204)

    @app.get("/runs/{run_id}/summary")
    def summary(owner: Owner, run_id: RunId) -> Report:
        return store.report(owner, run_id)

    @app.get("/runs/{run_id}/analysis")
    def analysis(owner: Owner, run_id: RunId) -> Analysis:
        return analyze(store.observations(owner, run_id))

    @app.get("/runs/{run_id}/timeline/{request_id}", response_model_exclude_unset=True)
    def replay(owner: Owner, run_id: RunId, request_id: RequestId) -> Timeline:
        detail = store.detail(owner, run_id, request_id)
        if not detail["result"]:
            raise APIError(404, "not_found")
        case, calls = store.transcript(owner, run_id, detail["result"]["case_id"])
        return timeline(detail, case, calls)

    @app.get("/runs/{run_id}/results")
    def results(
        owner: Owner, run_id: RunId, page: Annotated[ResultPage, Query()]
    ) -> list[Result]:
        return store.records(
            owner, run_id, "results", page, errors_only=page.errors_only
        )

    @app.get("/runs/{run_id}/cases")
    def cases(
        owner: Owner, run_id: RunId, page: Annotated[Page, Query()]
    ) -> list[Sample]:
        return store.records(owner, run_id, "cases", page)

    @app.get("/runs/{run_id}/calls")
    def calls(
        owner: Owner, run_id: RunId, page: Annotated[Page, Query()]
    ) -> list[Call]:
        return store.records(owner, run_id, "calls", page)

    @app.get("/runs/{run_id}/trace/{request_id}", response_model_exclude_unset=True)
    def detail(owner: Owner, run_id: RunId, request_id: RequestId) -> Detail:
        return store.detail(owner, run_id, request_id)

    @app.get(
        "/runs/{run_id}/export/{kind}",
        response_class=StreamingResponse,
        responses={
            200: {"content": {"application/json": {"schema": {"type": "object"}}}}
        },
    )
    def export(owner: Owner, run_id: RunId, kind: Literal["trace", "results"]):
        chunks = store.export(owner, run_id, kind)
        return StreamingResponse(
            chunks,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{run_id}.{kind}.json"'
            },
        )

    return app
