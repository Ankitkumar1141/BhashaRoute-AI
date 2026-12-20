"""Single-worker private routing API. Start with uvicorn api:app --no-access-log."""
import asyncio
import hmac
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST
from starlette.concurrency import run_in_threadpool

from inference import LABELS, load_model

MAX_BODY = 8192


def secret(name):
    data = Path(os.environ[name + "_FILE"]).read_bytes().strip()
    if len(data) < 32 or len(data) > 256 or any(c < 33 or c > 126 for c in data):
        raise RuntimeError("Invalid secret file")
    return b"Bearer " + data


def authorized(request, expected):
    values = request.headers.getlist("authorization")
    return len(values) == 1 and hmac.compare_digest(values[0].encode("latin1"), expected)


def error(status, code, **headers):
    return JSONResponse({"error": code}, status_code=status, headers=headers)


def single_field(pairs):
    if len(pairs) != 1 or pairs[0][0] != "message":
        raise ValueError
    return dict(pairs)


async def read_message(request):
    data = bytearray()
    async with asyncio.timeout(5):
        async for block in request.stream():
            if len(data) + len(block) > MAX_BODY:
                raise OverflowError
            data.extend(block)
    obj = json.loads(data.decode("utf8"), object_pairs_hook=single_field)
    if not isinstance(obj, dict) or not isinstance(obj.get("message"), str):
        raise ValueError
    text = obj["message"].strip()
    if not 1 <= len(text) <= 512 or not any(c.isalnum() for c in text) or "\0" in text:
        raise ValueError
    text.encode("utf8")
    return text


def create_app(loader=load_model):
    registry = CollectorRegistry()
    requests = Counter("routing_requests", "Classify requests", ["status"], registry=registry)
    latency = Histogram("routing_duration_seconds", "End to end classify time",
                        buckets=(.05, .1, .25, .5, 1, 2, 5, 10, 30, 60), registry=registry)
    decisions = Counter("routing_decisions", "Suggested queues", ["queue"], registry=registry)
    invalid = Counter("routing_invalid_outputs", "Invalid responses sent to review", registry=registry)
    ready = Gauge("routing_ready", "Model available", registry=registry)
    busy = Gauge("routing_busy", "Inference in progress", registry=registry)
    hits = deque()

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.ready = state.busy = False
        state.api = secret("ROUTING_TOKEN")
        state.metrics = secret("METRICS_TOKEN")
        if hmac.compare_digest(state.api, state.metrics):
            raise RuntimeError("Use independent credentials")
        state.limit = int(os.getenv("REQUESTS_PER_MINUTE", "60"))
        if not 1 <= state.limit <= 10000:
            raise RuntimeError("Invalid request limit")
        state.backend = os.getenv("BACKEND", "v2")
        state.classify = loader(state.backend)
        if state.classify("I cannot sign in to mobile banking") not in LABELS:
            raise RuntimeError("Model warmup failed")
        state.ready = True
        ready.set(1)
        try:
            yield
        finally:
            state.ready = False
            ready.set(0)

    app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None,
                  redirect_slashes=False)

    @app.middleware("http")
    async def observe(request, call_next):
        start = time.monotonic()
        try:
            response = await call_next(request)
        except Exception:
            response = error(500, "internal_error")
        if request.url.path == "/v1/classify":
            requests.labels(str(response.status_code)).inc()
            latency.observe(time.monotonic() - start)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = uuid4().hex
        return response

    @app.get("/livez")
    async def live():
        return {"live": True}

    @app.get("/readyz")
    async def readiness():
        ok = app.state.ready
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics(request: Request):
        if not authorized(request, app.state.metrics):
            return error(401, "unauthorized", **{"WWW-Authenticate": "Bearer"})
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/v1/classify")
    async def classify(request: Request):
        state = app.state
        if not authorized(request, state.api):
            return error(401, "unauthorized", **{"WWW-Authenticate": "Bearer"})
        if not state.ready:
            return error(503, "model_unavailable")
        now = time.monotonic()
        while hits and hits[0] <= now - 60:
            hits.popleft()
        if len(hits) >= state.limit:
            return error(429, "rate_limited", **{"Retry-After": str(int(60 - now + hits[0]) + 1)})
        hits.append(now)
        if request.url.query:
            return error(400, "query_not_allowed")
        if (request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"
                or "content-encoding" in request.headers):
            return error(415, "json_required")
        try:
            message = await read_message(request)
        except TimeoutError:
            return error(408, "read_timeout")
        except OverflowError:
            return error(413, "too_large")
        except (ValueError, RecursionError):
            return error(422, "invalid_message")
        if not state.ready:
            return error(503, "model_unavailable")
        if state.busy:
            return error(503, "busy", **{"Retry-After": "1"})
        state.busy = True
        busy.set(1)
        try:
            label = await run_in_threadpool(state.classify, message)
            if not isinstance(label, str) or label not in LABELS:
                invalid.inc()
                label = "review"
        except Exception:
            state.ready = False
            ready.set(0)
            return error(503, "model_unavailable")
        finally:
            state.busy = False
            busy.set(0)
        decisions.labels(label).inc()
        return {"label": label, "model": state.backend, "human_review_required": True}

    return app


app = create_app()
