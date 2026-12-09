# -*- coding: utf-8 -*-
"""
server/server.py

Extensible HTTP POST server supporting function type configuration via
environment variables and dynamic processor class loading.

== Environment Variables ==

    FUNC_TYPE           Function type, current supported values:
    "reward"/"rollout" (required)
    PROCESSOR_CLASS     Full Python path to processor class, e.g.:
dashscope.finetune.reinforcement.component.demo.reward_processor_demo.DemoRewardProcessor
                        (required, processor instantiated using this class)
    SERVER_PORT         Server port, default 8000
    ENABLE_LOGGING      Enable verbose logging, "true"/"1" to enable,
    default enabled
    THREAD_POOL_WORKERS Max worker threads, default 4
    THREAD_POOL_QUEUE   Max internal queue size (returns 503 when exceeded),
      default 100

== Startup Methods ==

    # Recommended: Run with python -m
    FUNC_TYPE=reward PROCESSOR_CLASS=dashscope.finetune.reinforcement.component.demo.
    reward_processor_demo.DemoRewardProcessor python -m
    dashscope.finetune.reinforcement.component.server.server

    # Using uvicorn
    FUNC_TYPE=reward PROCESSOR_CLASS=dashscope.finetune.reinforcement.component.demo.
    reward_processor_demo.DemoRewardProcessor uvicorn
    dashscope.finetune.reinforcement.component.server.server:app \
        --host 0.0.0.0 --port 8000

== Endpoints ==

  POST /api/v Execute business logic (request body parsing based on FUNC_TYPE)
  GET  /health Health check
"""

import asyncio
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
except ImportError as _server_dep_err:
    raise ImportError(
        "The Agentic RL function server requires the 'agentic-rl' extra. "
        "Install it with: pip install 'dashscope[agentic-rl]'",
    ) from _server_dep_err

from ...common.constants import LOG_LEVEL
from ...common.log import logger
from ...common.utils import (
    deep_mask,
    get_fc_request_id,
    get_business_summary,
)
from ...common.model_types import (
    FunctionType as FuncType,
)
from .. import (
    BaseDataModel,
)
from ..func_manager import (
    FuncManager,
)
from ..observability.tracing import (
    ensure_agentic_rl_baggage_span_processor,
    is_tracing_enabled,
    maybe_force_flush_async,
    reset_upstream_trace_linkage,
    set_upstream_trace_linkage,
)

# ========================================================================== #
#                             Environment Config                             #
# ========================================================================== #

_FUNC_TYPE_ENV = os.getenv("FUNC_TYPE", "").strip().lower()
_PROCESSOR_CLASS_ENV = os.getenv("PROCESSOR_CLASS", "").strip()
_SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))
_ENABLE_LOGGING = os.getenv("ENABLE_LOGGING", "true").strip().lower() not in (
    "false",
    "0",
    "no",
)
_THREAD_POOL_WORKERS = int(os.getenv("THREAD_POOL_WORKERS", "32"))
_THREAD_POOL_QUEUE = int(os.getenv("THREAD_POOL_QUEUE", "100"))

if not _ENABLE_LOGGING:
    logging.disable(logging.INFO)


# ========================================================================== #
#                          Func Type Resolution                              #
# ========================================================================== #


def _resolve_func_type(raw: str) -> FuncType:
    """Parse string to FuncType, raises ValueError for invalid types."""
    try:
        return FuncType(raw)
    except ValueError as exc:
        valid = [t.value for t in FuncType]
        raise ValueError(
            f"Unsupported FUNC_TYPE='{raw}'. Valid values: {valid}",
        ) from exc


# ========================================================================== #
#                          Server Initialization                             #
# ========================================================================== #

# Validate FUNC_TYPE
if not _FUNC_TYPE_ENV:
    raise RuntimeError(
        "Environment variable FUNC_TYPE is required. "
        "Example: FUNC_TYPE=reward",
    )

func_type: FuncType = _resolve_func_type(_FUNC_TYPE_ENV)
logger.info(f"[Server] FUNC_TYPE={func_type.value}")

# Validate PROCESSOR_CLASS (required)
if not _PROCESSOR_CLASS_ENV:
    raise RuntimeError(
        "Environment variable PROCESSOR_CLASS is required. "
        "Example: PROCESSOR_CLASS=dashscope.finetune.reinforcement.component.demo."
        "reward_processor_demo.DemoRewardProcessor",
    )

logger.info(f"[Server] PROCESSOR_CLASS={_PROCESSOR_CLASS_ENV}")

# Thread pool configuration (used for sync processors to avoid blocking
# event loop)
executor = ThreadPoolExecutor(max_workers=_THREAD_POOL_WORKERS)

# Admission control: bound total in-flight requests to
# workers + queue capacity. The semaphore is acquired atomically inside the
# event loop, so unlike probing ``executor._work_queue.qsize()`` it cannot be
# passed by multiple concurrent requests between check and submit.
_MAX_INFLIGHT = _THREAD_POOL_WORKERS + _THREAD_POOL_QUEUE
_admission_semaphore = asyncio.Semaphore(_MAX_INFLIGHT)

# Initialize FuncManager for unified parsing and processing
func_manager: FuncManager = FuncManager.create_from_env(
    func_type=func_type,
    processor_class_path=_PROCESSOR_CLASS_ENV,
)
# Use the server's executor for sync processor offload so queue control and
# capacity
# checks remain accurate.
func_manager.set_executor(executor)
logger.info(
    f"[Server] FuncManager initialized | "
    f"parser={type(func_manager.parser).__name__} | "
    f"processor={type(func_manager.processor).__name__}",
)

# ========================================================================== #
#                              FastAPI App                                   #
# ========================================================================== #
app = FastAPI(
    title="AgenticRL Func Server",
    version="1.0.0",
    description=(
        f"Extensible AgenticRL function service. "
        f"Current function type: {func_type.value} | "
        f"Processor class: {type(func_manager.processor).__name__}"
    ),
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Handles request validation errors, logs details and returns 422.

    The raw request body may contain prompts, ground truth, agent output or
    user conversations, so it is never logged or echoed by default. Only the
    request id, body size and the failing field locations are recorded; the
    full body (deep-masked and truncated) is emitted at DEBUG level only.
    """
    errors = exc.errors()
    error_details = [
        {
            "loc": e.get("loc"),
            "msg": e.get("msg"),
            "type": e.get("type"),
            "input": str(e.get("input", ""))[:200],
        }
        for e in errors
    ]

    fc_req_id = get_fc_request_id(request)
    try:
        body_bytes = await request.body()
        body_size = len(body_bytes)
    except Exception:
        body_bytes = None
        body_size = -1

    logger.error(
        f"[Server] Request validation error: {error_details} | "
        f"fc_request_id={fc_req_id} | body_size={body_size}",
    )
    if body_bytes is not None and LOG_LEVEL == "DEBUG":
        try:
            body_preview = str(deep_mask(json.loads(body_bytes)))[:2000]
        except Exception:
            body_preview = "<non-JSON body omitted>"
        logger.debug(f"[Server] Request body (masked): {body_preview}")

    return JSONResponse(
        status_code=422,
        content={"detail": error_details},
    )


@app.on_event("startup")
async def startup_event():
    """
    FastAPI startup event handler.

    Calls the processor's setup() method to initialize workspace
    before the server starts processing requests.
    Also registers BaggageSpanProcessor for OTel tracing if enabled.
    """
    logger.info("[Server] Starting up... calling processor.setup()")
    try:
        await func_manager.setups()

        logger.info("[Server] Processor setup completed successfully")
    except Exception as ex:
        logger.error(f"[Server] Processor setup failed: {ex}", exc_info=True)
        raise RuntimeError(f"Processor setup failed: {ex}") from ex

    if is_tracing_enabled():
        ensure_agentic_rl_baggage_span_processor()
        logger.info("[Server] OTel BaggageSpanProcessor registered")


@app.on_event("shutdown")
async def shutdown_event():
    """FastAPI shutdown event handler.

    Best-effort force flush spans during graceful worker shutdown to reduce
    tail-span loss during graceful worker shutdown. Force flush is controlled
    by platform/internal runtime configuration (see
    AGENTIC_RL_FORCE_FLUSH_MODE).
    """

    await maybe_force_flush_async(reason="shutdown")


async def _extract_trace_context(request: Request):
    """
    Extract and set OpenTelemetry trace context.

    Args:
        request: FastAPI Request object

    Returns:
        Tuple of (otel_context_token, upstream_tokens)
    """
    if not is_tracing_enabled():
        return None, None

    _otel_ctx_token = None
    _upstream_tokens = None

    has_traceparent = "traceparent" in request.headers
    upstream_trace_id = request.headers.get("x-request-id")
    extracted_ok = False

    try:
        from opentelemetry import context as otel_context
        from opentelemetry.propagate import extract as otel_extract

        # Convert Starlette Headers to plain dict for OTel extraction
        headers_dict = dict(request.headers.items())
        ctx = otel_extract(headers_dict)
        _otel_ctx_token = otel_context.attach(ctx)
        extracted_ok = True
    except ImportError:
        logger.warning("OpenTelemetry not installed, tracing disabled")
        _otel_ctx_token = None
    except Exception as e:
        logger.debug(f"Failed to extract trace context: {e}")
        _otel_ctx_token = None

    linked = bool(has_traceparent and extracted_ok)
    _upstream_tokens = set_upstream_trace_linkage(
        traceparent_present=linked,
        upstream_trace_id=upstream_trace_id,
    )
    return _otel_ctx_token, _upstream_tokens


async def _cleanup_trace_context(_otel_ctx_token, _upstream_tokens):
    """
    Clean up trace context after request processing.

    Args:
        _otel_ctx_token: OpenTelemetry context token to detach
        _upstream_tokens: Upstream trace linkage tokens to reset
    """
    if _otel_ctx_token is not None:
        try:
            from opentelemetry import context as otel_context

            otel_context.detach(_otel_ctx_token)
        except ImportError:
            pass
        except Exception:
            pass

    if _upstream_tokens is not None:
        try:
            reset_upstream_trace_linkage(_upstream_tokens)
        except Exception:
            pass


async def _parse_request_body(request: Request) -> Dict:
    """
    Parse and validate request JSON body.

    Args:
        request: FastAPI Request object

    Returns:
        Parsed JSON body as dictionary

    Raises:
        HTTPException: If JSON parsing fails
    """
    try:
        raw_body = await request.json()
        return raw_body
    except Exception as ex:
        logger.error(f"[Server] Failed to parse JSON body: {ex}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid JSON body: {str(ex)}",
        ) from ex


async def _parse_processor_input(raw_body: Dict) -> BaseDataModel:
    """
    Parse raw request body using FuncManager.

    Args:
        raw_body: Raw request body dictionary

    Returns:
        Parsed ProcessorInput object

    Raises:
        HTTPException: If parsing fails
    """
    try:
        processor_input = func_manager.parses(raw_body)
        return processor_input
    except Exception as ex:
        logger.error(f"[Server] Request parsing failed: {ex}")
        raise HTTPException(
            status_code=422,
            detail=f"Request parsing error: {str(ex)}",
        ) from ex


async def _check_queue_capacity():
    """
    Acquire one admission slot for a new request.

    Admission is bounded by ``_admission_semaphore``
    (workers + queue capacity). The caller MUST release the slot via
    ``_release_admission()`` in a ``finally`` block once admitted.

    Raises:
        HTTPException: If the in-flight limit is reached (503)
    """
    if _admission_semaphore.locked():
        error_msg = (
            f"Too many concurrent requests. "
            f"In-flight limit reached (max={_MAX_INFLIGHT})"
        )
        logger.error(f"[Server] {error_msg}")
        raise HTTPException(
            status_code=503,
            detail="Server is busy, please try again later.",
        )
    await _admission_semaphore.acquire()


def _release_admission() -> None:
    """Release an admission slot acquired by ``_check_queue_capacity``."""
    try:
        _admission_semaphore.release()
    except ValueError:
        # Semaphore released more times than acquired; ignore.
        pass


def _serialize_result(result: Any) -> Dict:
    """
    Serialize processor result to dictionary.

    Args:
        result: Processor output object

    Returns:
        Dictionary representation of the result
    """
    if hasattr(result, "model_dump"):
        return result.model_dump()
    elif isinstance(result, Dict):
        return result
    else:
        return {"result": result}


async def _cancel_task_on_disconnect(
    process_task: "asyncio.Task",
    disconnect_listener: "asyncio.Task",
    disconnected: "asyncio.Event",
) -> bool:
    """Wait for processing or disconnect, cancel task if disconnected.

    Returns True if disconnected, False if processing completed normally.
    """
    _done, _pending = await asyncio.wait(
        [process_task, disconnect_listener],
        return_when=asyncio.FIRST_COMPLETED,
    )

    if disconnected.is_set():
        process_task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.shield(process_task),
                timeout=5.0,
            )
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        if not process_task.done():
            # asyncio cancellation cannot interrupt a sync processor that
            # already started running inside a worker thread; surface it so
            # the "HTTP cancelled but worker still busy" case is observable.
            logger.warning(
                "[Server] HTTP request cancelled but the worker is still "
                "running (sync processors cannot be interrupted by "
                "asyncio cancel); in-flight capacity remains held until "
                "it completes.",
            )
        return True

    return False


async def _cancel_disconnect_listener(disconnect_listener) -> None:
    if disconnect_listener is None:
        return
    disconnect_listener.cancel()
    try:
        await disconnect_listener
    except asyncio.CancelledError:
        pass


def _client_disconnect_response(request: "Request") -> JSONResponse:
    """Build the 499 response returned when the client disconnects."""
    logger.warning(
        "[Server] Client disconnected during processing, "
        "task cancelled. x-fc-request-id: %s",
        get_fc_request_id(request),
    )
    return JSONResponse(
        status_code=499,
        content={"message": "Client disconnected, request cancelled."},
    )


async def _log_request_metrics(
    request: "Request",
    processor_input,
    start_time: float,
    success: bool,
    cancelled: bool,
) -> None:
    """Log request metrics and force flush if configured."""
    elapsed = round(time.time() - start_time, 4)
    fc_req_id = get_fc_request_id(request)
    biz_summary = get_business_summary(processor_input)
    biz_part = f" | {biz_summary}" if biz_summary else ""
    logger.info(
        f"[Server] /api/v1 | func_type={func_type.value} | "
        f"fc_request_id={fc_req_id} | "
        f"success={success} | cancelled={cancelled} | "
        f"elapsed={elapsed}s{biz_part}",
    )
    await maybe_force_flush_async(reason="request")


@app.post("/api/v1")
async def handle_endpoint(request: Request) -> JSONResponse:
    """
    Unified business processing endpoint.

    Automatically selects appropriate parser based on FUNC_TYPE to process
    request body, executes business logic using configured processor,
    and returns serialized result.

    Monitors client connection state via ASGI disconnect messages. If the
    client disconnects before processing completes, the processing task is
    cancelled to avoid wasting resources.

    Request body format: JSON, fields determined by FuncType:
    - reward: See RewardInput
    - rollout: See RolloutInput

    Args:
        request: FastAPI Request object

    Returns:
        JSONResponse with processing result
    """
    start_time = time.time()
    success = False
    cancelled = False
    processor_input = None
    admitted = False

    disconnect_listener = None
    disconnected = asyncio.Event()

    async def _listen_for_disconnect():
        """Background listener for ASGI disconnect messages."""
        try:
            while True:
                message = await request.receive()
                if message.get("type") == "http.disconnect":
                    disconnected.set()
                    break
        except Exception:
            # If receive() raises (e.g. connection already closed),
            # treat as disconnected.
            disconnected.set()

    # Extract trace context from request headers
    _otel_ctx_token, _upstream_tokens = await _extract_trace_context(request)

    try:
        # Parse request JSON body
        raw_body = await _parse_request_body(request)

        # Parse request using FuncManager
        processor_input = await _parse_processor_input(raw_body)

        # Admission control: acquire an in-flight slot (atomic within the
        # event loop) before creating the processing task
        await _check_queue_capacity()
        admitted = True

        # Start listening for disconnect only AFTER the request body has been
        # fully read.  Otherwise the background listener competes with the body
        # reader for ASGI receive() messages, causing hung requests or parse
        # failures.
        disconnect_listener = asyncio.create_task(_listen_for_disconnect())

        # Execute processor as a task so we can cancel it on disconnect
        process_task = asyncio.create_task(
            func_manager.processes(processor_input),
        )

        # Wait for either the processing to finish or client disconnect
        disconnected_flag = await _cancel_task_on_disconnect(
            process_task,
            disconnect_listener,
            disconnected,
        )

        if disconnected_flag:
            cancelled = True
            if admitted and not process_task.done():
                process_task.add_done_callback(
                    lambda _task: _release_admission(),
                )
                admitted = False
            return _client_disconnect_response(request)

        # Processing completed normally
        result = process_task.result()
        success = True

        # Serialize result
        response_data = _serialize_result(result)

        return JSONResponse(status_code=200, content=response_data)

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except asyncio.CancelledError:
        cancelled = True
        logger.warning("[Server] Request processing was cancelled.")
        return JSONResponse(
            status_code=499,
            content={"message": "Request cancelled."},
        )
    except Exception as ex:
        logger.error(f"[Server] Unexpected error: {ex}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"message": str(ex)},
        )
    finally:
        # Release the admission slot held by this request
        if admitted:
            _release_admission()

        await _cancel_disconnect_listener(disconnect_listener)

        # Clean up trace context
        await _cleanup_trace_context(_otel_ctx_token, _upstream_tokens)

        # Log request metrics
        await _log_request_metrics(
            request,
            processor_input,
            start_time,
            success,
            cancelled,
        )


@app.get("/health")
async def health_check_endpoint() -> JSONResponse:
    """
    Health check endpoint.

    Returns service status, current function type and processor information.
    """
    return JSONResponse(
        status_code=200,
        content={
            "status": "healthy",
            "func_type": func_type.value,
            "processor": type(func_manager.processor).__name__,
            "parser": type(func_manager.parser).__name__,
        },
    )


# ========================================================================== #
#                                  Entry Point                               #
# ========================================================================== #

if __name__ == "__main__":
    # Direct execution entry point for FastAPI server.
    # Alternative startup using uvicorn:
    # uvicorn dashscope.finetune.reinforcement.component.server.server:app \
    #     --host 0.0.0.0 --port 8000
    import uvicorn
    import sys
    import argparse
    import multiprocessing

    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    args, remaining = parser.parse_known_args()

    # Get port from environment or use default
    _SERVER_PORT = int(
        os.getenv("SERVER_PORT", "8000"),
    )

    # Calculate worker count (half of CPU cores, max 8)
    cpu_count = multiprocessing.cpu_count() or 1  # Fallback to 1 if None
    if "WORKERS_COUNT" in os.environ:
        worker_count = max(int(os.environ.get("WORKERS_COUNT", "1")), 1)
    else:
        worker_count = cpu_count

    logger.info(f"[Server] Starting server on port {_SERVER_PORT}")
    # logger.info(f"[Server] Trajectory logging enabled: {
    # is_tracing_enabled()}")
    logger.info(
        f"[Server] Using {worker_count} workers (CPU cores: {cpu_count})",
    )

    # Pass remaining arguments to uvicorn
    sys.argv = [sys.argv[0]] + remaining

    # Start uvicorn with calculated worker count
    uvicorn.run(
        # uvicorn resolves this import string inside its own worker
        # process, so it must stay the public path used by
        # examples/workspace/scripts/start_local_*.sh's ``python3 -m``.
        "dashscope.finetune.reinforcement.component.server.server:app",
        host="0.0.0.0",
        port=_SERVER_PORT,
        workers=worker_count,
        reload=False,
    )
