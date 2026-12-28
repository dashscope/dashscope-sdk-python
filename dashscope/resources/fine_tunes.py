# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""client.fine_tunes resource (design doc M3 3.6).

Wire contract follows the 1.x ``FineTunes`` REST surface, except that
``create`` names the produced model with ``model_name`` (1.x sent the
response-only ``finetuned_output``, which current servers reject):
``POST /fine-tunes``, ``GET /fine-tunes``, ``GET /fine-tunes/{id}``,
``POST /fine-tunes/{id}/cancel``, ``DELETE /fine-tunes/{id}``,
``GET /fine-tunes/{id}/logs``, ``GET /fine-tunes/{id}/stream`` (SSE job
events).
"""

from __future__ import annotations

import asyncio
import time
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Union,
    overload,
)

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from dashscope.errors import (
    DashScopeError,
    error_from_business_code,
)
from dashscope.resources._jobs import (
    CANCELED,
    DEFAULT_MAX_INTERVAL,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_WAIT_TIMEOUT,
    FAILED,
    SUCCEEDED,
)
from dashscope.resources._sse import (
    _aiter_sse,
    _iter_sse,
    _log_stream_error,
    _stream_error,
    _try_json,
)
from dashscope.transport._deadline import PollDeadline
from dashscope.transport._options import request_options
from dashscope.types._parse import parse_model
from dashscope.types.common import (
    JobStatus,
    ResponseBase,
    Usage,
    flatten_envelope,
    response_envelope,
    with_headers,
)

if TYPE_CHECKING:
    import httpx

    from dashscope.transport._response import APIResponse

_BASE_PATH = "/fine-tunes"

MODULE = "finetune"

__all__ = [
    "AsyncFineTunes",
    "FineTune",
    "FineTuneEvent",
    "FineTuneList",
    "FineTunes",
    "JobLogs",
]

_TERMINAL = frozenset({SUCCEEDED, FAILED, CANCELED})


class FineTune(ResponseBase):
    """One fine-tune job.

    The same type comes back from ``create`` / ``get`` and is nested in
    ``FineTuneList.jobs``, so there is one shape to learn. The server reports
    a failure ``code`` per job, so the envelope is meaningful in both roles:
    a failed job in a list flags itself through ``is_error`` as well.
    """

    job_id: Optional[str] = None
    job_name: Optional[str] = None
    status: Optional[str] = None
    model: Optional[str] = None
    base_model: Optional[str] = None
    finetuned_model: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("finetuned_model", "finetuned_output"),
    )
    training_file_ids: List[str] = []
    validation_file_ids: List[str] = []
    hyper_parameters: Dict[str, Any] = {}
    training_type: Optional[str] = None
    created_at: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("created_at", "create_time"),
    )
    finished_at: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("finished_at", "end_time"),
    )
    user_identity: Optional[str] = None
    modifier: Optional[str] = None
    creator: Optional[str] = None
    group: Optional[str] = None
    usage: Optional[Usage] = None

    @property
    def task_id(self) -> Optional[str]:
        """``Job`` spells the same identifier ``task_id``."""
        return self.job_id

    @property
    def succeeded(self) -> bool:
        return self.status == SUCCEEDED

    @property
    def finished(self) -> bool:
        return self.status in _TERMINAL

    @field_validator("usage", mode="before")
    @classmethod
    def _usage_from_count(cls, value: Any) -> Any:
        # Fine-tune jobs may report usage as a bare token count rather than
        # the usual object.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {"total_tokens": int(value)}
        return value


class FineTuneList(ResponseBase):
    page_no: int = 1
    page_size: int = 10
    total_count: int = 0
    jobs: List[FineTune] = []


class JobLogs(ResponseBase):
    """Training logs of one job, from ``fine_tunes.logs``."""

    job_id: Optional[str] = None
    content: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def _content_from_lines(cls, value: Any) -> Any:
        # The server may return logs either as a single string or as an
        # array of lines; normalize the array form into newline-joined text
        # so the public ``content`` contract stays a plain string.
        if isinstance(value, (list, tuple)):
            return "\n".join(
                "" if item is None else str(item) for item in value
            )
        return value


class FineTuneEvent(BaseModel):
    """One SSE frame from ``/fine-tunes/{id}/stream``."""

    model_config = ConfigDict(extra="allow")

    output: Union[Dict[str, Any], str, None] = None
    is_error: bool = False


def _parse_job(
    body: Dict[str, Any],
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> FineTune:
    return parse_model(
        FineTune,
        flatten_envelope(body),
        strict=strict,
        response=response,
    )


def _parse_list(
    body: Dict[str, Any],
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> FineTuneList:
    data = flatten_envelope(body)
    jobs = data.get("jobs")
    if not isinstance(jobs, list):
        # A retyped ``jobs`` would poison the ``len()`` below (a string's
        # length is not a page total). Empty is the honest reading of
        # "not a list", matching ``models._parse_list``.
        jobs = []
    return parse_model(
        FineTuneList,
        {
            "page_no": data.get("page_no", 1),
            "page_size": data.get("page_size", 10),
            "total_count": data.get("total", len(jobs)),
            "jobs": jobs,
            **response_envelope(data),
        },
        strict=strict,
        response=response,
    )


def _parse_status(
    body: Dict[str, Any],
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> JobStatus:
    return parse_model(
        JobStatus,
        flatten_envelope(body),
        strict=strict,
        response=response,
    )


def _parse_logs(
    job_id: str,
    body: Dict[str, Any],
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> JobLogs:
    data = flatten_envelope(body)
    return parse_model(
        JobLogs,
        {
            "job_id": job_id,
            "content": data.get("logs") or "",
            **response_envelope(data),
        },
        strict=strict,
        response=response,
    )


def _parse_event(
    data: Any,
    *,
    is_error: bool = False,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> FineTuneEvent:
    """One SSE frame, degrading rather than breaking the iteration.

    A drifted frame used to raise a bare ``ValidationError`` partway
    through the generator -- earlier frames were already consumed and
    ``except DashScopeError`` could not catch it. ``response`` is the
    stream itself, which is the only response a frame belongs to.
    """
    return parse_model(
        FineTuneEvent,
        {"output": _try_json(data), "is_error": is_error},
        strict=strict,
        response=response,
    )


def _job_id(job: Union[FineTune, str]) -> str:
    job_id = job.job_id if isinstance(job, FineTune) else job
    if not job_id:
        raise DashScopeError("fine-tune job id required")
    return job_id


def _build_create_body(
    model: str,
    training_file_ids: Union[List[str], str],
    validation_file_ids: Union[List[str], str, None],
    mode: Optional[str],
    hyper_parameters: Optional[Dict[str, Any]],
    finetuned_model: Optional[str],
) -> Dict[str, Any]:
    if isinstance(training_file_ids, str):
        training_file_ids = [training_file_ids]
    if validation_file_ids and isinstance(validation_file_ids, str):
        validation_file_ids = [validation_file_ids]
    body: Dict[str, Any] = {
        "model": model,
        "training_file_ids": training_file_ids,
        "validation_file_ids": validation_file_ids,
        "hyper_parameters": hyper_parameters or {},
    }
    if mode is not None:
        body["training_type"] = mode
    if finetuned_model is not None:
        # The server names the produced model via ``model_name``; the
        # response-only ``finetuned_output`` cannot be specified on create.
        body["model_name"] = finetuned_model
    return body


class FineTunes:
    def __init__(self, client) -> None:
        self._client = client
        # Lazy import: fine_tunes_compress imports JobLogs from this module,
        # so a top-level import here would be circular.
        from dashscope.resources.fine_tunes_compress import Compress

        self.compress = Compress(client)

    @overload
    def create(
        self,
        *,
        model: str,
        training_file_ids: Union[List[str], str],
        validation_file_ids: Union[List[str], str, None] = None,
        mode: Optional[str] = None,
        hyper_parameters: Optional[Dict[str, Any]] = None,
        finetuned_model: Optional[str] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> FineTune:
        ...

    @overload
    def create(
        self,
        *,
        model: str,
        training_file_ids: Union[List[str], str],
        validation_file_ids: Union[List[str], str, None] = None,
        mode: Optional[str] = None,
        hyper_parameters: Optional[Dict[str, Any]] = None,
        finetuned_model: Optional[str] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    def create(
        self,
        *,
        model: str,
        training_file_ids: Union[List[str], str],
        validation_file_ids: Union[List[str], str, None] = None,
        mode: Optional[str] = None,
        hyper_parameters: Optional[Dict[str, Any]] = None,
        finetuned_model: Optional[str] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[FineTune, "APIResponse"]:
        """Create a fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        body = _build_create_body(
            model,
            training_file_ids,
            validation_file_ids,
            mode,
            hyper_parameters,
            finetuned_model,
        )
        resp = self._client.transport.request_api(
            "POST",
            _BASE_PATH,
            json=body,
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_job(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    def get(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
        _deadline: Optional[PollDeadline] = None,
    ) -> FineTune:
        ...

    @overload
    def get(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
        _deadline: Optional[PollDeadline] = None,
    ) -> "APIResponse":
        ...

    def get(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
        _deadline: Optional[PollDeadline] = None,
    ) -> Union[FineTune, "APIResponse"]:
        """Fetch one fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.

        ``_deadline`` is the wait budget threaded in from :meth:`wait`;
        it caps each attempt's HTTP I/O phase timeouts, including retries.
        """
        resp = self._client.transport.request_api(
            "GET",
            f"{_BASE_PATH}/{job_id}",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
                _deadline=_deadline,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_job(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    def list(
        self,
        *,
        page_no: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> FineTuneList:
        ...

    @overload
    def list(
        self,
        *,
        page_no: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    def list(
        self,
        *,
        page_no: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[FineTuneList, "APIResponse"]:
        """List fine-tune jobs, one page at a time.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = self._client.transport.request_api(
            "GET",
            _BASE_PATH,
            params={"page_no": page_no, "page_size": page_size},
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_list(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    def cancel(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> JobStatus:
        ...

    @overload
    def cancel(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    def cancel(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[JobStatus, "APIResponse"]:
        """Cancel a running fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = self._client.transport.request_api(
            "POST",
            f"{_BASE_PATH}/{job_id}/cancel",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_status(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    def delete(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> JobStatus:
        ...

    @overload
    def delete(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    def delete(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[JobStatus, "APIResponse"]:
        """Delete a fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = self._client.transport.request_api(
            "DELETE",
            f"{_BASE_PATH}/{job_id}",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_status(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    def logs(
        self,
        job_id: str,
        *,
        offset: int = 1,
        lines: int = 1000,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> JobLogs:
        ...

    @overload
    def logs(
        self,
        job_id: str,
        *,
        offset: int = 1,
        lines: int = 1000,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    def logs(
        self,
        job_id: str,
        *,
        offset: int = 1,
        lines: int = 1000,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[JobLogs, "APIResponse"]:
        """Fetch training logs of one fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = self._client.transport.request_api(
            "GET",
            f"{_BASE_PATH}/{job_id}/logs",
            # The wire parameter is singular "line".
            params={"offset": offset, "line": lines},
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_logs(
                job_id,
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    def stream_events(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
    ) -> Iterator[FineTuneEvent]:
        response = self._client.transport.open_stream(
            "GET",
            f"{_BASE_PATH}/{job_id}/stream",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
        )
        try:
            for is_error, status_code, data in _iter_sse(response):
                if is_error:
                    if self._client.raise_on_error:
                        raise _stream_error(
                            status_code,
                            data,
                            response.headers,
                        )
                    _log_stream_error(data, response.headers)
                    yield _parse_event(
                        data,
                        is_error=True,
                        strict=self._client.config.strict_validation,
                        response=response,
                    )
                    return
                yield _parse_event(
                    data,
                    strict=self._client.config.strict_validation,
                    response=response,
                )
        finally:
            response.close()

    def wait(
        self,
        job: Union[FineTune, str],
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_interval: float = DEFAULT_MAX_INTERVAL,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        _sleep: Optional[Callable[[float], Any]] = None,
    ) -> FineTune:
        """Poll until the job reaches a terminal status.

        ``timeout`` sets a shared budget for the initial read, polling,
        and retries. Before each HTTP attempt, its I/O phase timeouts are
        capped to the time left. The waiter does not start a new poll once
        the budget expires, but it cannot interrupt a blocking request
        and may raise after the budget expires.

        With ``raise_on_error=False`` a transport-level failure comes
        back as the :class:`FineTune` envelope instead of raising.
        ``_sleep`` is a test seam — it replaces the pause between polls.
        """
        job_id = _job_id(job)
        sleep_fn = _sleep or time.sleep
        deadline = PollDeadline(timeout, f"fine-tune job {job_id}")

        def poll() -> FineTune:
            deadline.remaining()
            current = self.get(
                job_id,
                api_key=api_key,
                workspace=workspace,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                max_retries=max_retries,
                _deadline=deadline,
            )
            deadline.remaining()
            return current

        current = job if isinstance(job, FineTune) else poll()
        interval = poll_interval
        while not current.finished:
            # Compat mode (raise_on_error=False): a transport-level failure
            # comes back as an error envelope with no job status, which
            # would otherwise poll until the timeout.
            if current.is_error:
                return current
            sleep_fn(min(interval, deadline.remaining()))
            interval = min(interval * 2, max_interval)
            current = poll()
        return self._check_terminal(current, job_id)

    def _check_terminal(self, job: FineTune, job_id: str) -> FineTune:
        if job.status == FAILED and self._client.raise_on_error:
            raise error_from_business_code(
                message=job.message or f"fine-tune job {job_id} failed",
                code=job.code,
                # ``headers`` is transport metadata, not wire body.
                body=job.model_dump(exclude={"headers"}),
                headers=job.headers,
            )
        if job.status == CANCELED and self._client.raise_on_error:
            raise DashScopeError(
                f"fine-tune job {job_id} was canceled while waiting",
                request_id=job.request_id,
            )
        return job


class AsyncFineTunes:
    def __init__(self, client) -> None:
        self._client = client
        from dashscope.resources.fine_tunes_compress import AsyncCompress

        self.compress = AsyncCompress(client)

    @overload
    async def create(
        self,
        *,
        model: str,
        training_file_ids: Union[List[str], str],
        validation_file_ids: Union[List[str], str, None] = None,
        mode: Optional[str] = None,
        hyper_parameters: Optional[Dict[str, Any]] = None,
        finetuned_model: Optional[str] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> FineTune:
        ...

    @overload
    async def create(
        self,
        *,
        model: str,
        training_file_ids: Union[List[str], str],
        validation_file_ids: Union[List[str], str, None] = None,
        mode: Optional[str] = None,
        hyper_parameters: Optional[Dict[str, Any]] = None,
        finetuned_model: Optional[str] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    async def create(
        self,
        *,
        model: str,
        training_file_ids: Union[List[str], str],
        validation_file_ids: Union[List[str], str, None] = None,
        mode: Optional[str] = None,
        hyper_parameters: Optional[Dict[str, Any]] = None,
        finetuned_model: Optional[str] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[FineTune, "APIResponse"]:
        """Create a fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        body = _build_create_body(
            model,
            training_file_ids,
            validation_file_ids,
            mode,
            hyper_parameters,
            finetuned_model,
        )
        resp = await self._client.transport.request_api(
            "POST",
            _BASE_PATH,
            json=body,
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_job(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    async def get(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
        _deadline: Optional[PollDeadline] = None,
    ) -> FineTune:
        ...

    @overload
    async def get(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
        _deadline: Optional[PollDeadline] = None,
    ) -> "APIResponse":
        ...

    async def get(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
        _deadline: Optional[PollDeadline] = None,
    ) -> Union[FineTune, "APIResponse"]:
        """Async twin of :meth:`FineTunes.get`."""
        resp = await self._client.transport.request_api(
            "GET",
            f"{_BASE_PATH}/{job_id}",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
                _deadline=_deadline,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_job(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    async def list(
        self,
        *,
        page_no: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> FineTuneList:
        ...

    @overload
    async def list(
        self,
        *,
        page_no: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    async def list(
        self,
        *,
        page_no: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[FineTuneList, "APIResponse"]:
        """List fine-tune jobs, one page at a time.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = await self._client.transport.request_api(
            "GET",
            _BASE_PATH,
            params={"page_no": page_no, "page_size": page_size},
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_list(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    async def cancel(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> JobStatus:
        ...

    @overload
    async def cancel(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    async def cancel(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[JobStatus, "APIResponse"]:
        """Cancel a running fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = await self._client.transport.request_api(
            "POST",
            f"{_BASE_PATH}/{job_id}/cancel",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_status(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    async def delete(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> JobStatus:
        ...

    @overload
    async def delete(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    async def delete(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[JobStatus, "APIResponse"]:
        """Delete a fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = await self._client.transport.request_api(
            "DELETE",
            f"{_BASE_PATH}/{job_id}",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_status(
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    @overload
    async def logs(
        self,
        job_id: str,
        *,
        offset: int = 1,
        lines: int = 1000,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> JobLogs:
        ...

    @overload
    async def logs(
        self,
        job_id: str,
        *,
        offset: int = 1,
        lines: int = 1000,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    async def logs(
        self,
        job_id: str,
        *,
        offset: int = 1,
        lines: int = 1000,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[JobLogs, "APIResponse"]:
        """Fetch training logs of one fine-tune job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself.
        """
        resp = await self._client.transport.request_api(
            "GET",
            f"{_BASE_PATH}/{job_id}/logs",
            # The wire parameter is singular "line".
            params={"offset": offset, "line": lines},
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return resp
        resp.raise_for_status()
        return with_headers(
            _parse_logs(
                job_id,
                resp.json(),
                strict=self._client.config.strict_validation,
                response=resp.http_response,
            ),
            resp.http_response,
        )

    async def stream_events(
        self,
        job_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
    ) -> AsyncIterator[FineTuneEvent]:
        response = await self._client.transport.open_stream(
            "GET",
            f"{_BASE_PATH}/{job_id}/stream",
            sdk_module=MODULE,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            options=request_options(
                extra_headers,
                extra_query,
                extra_body,
                max_retries=max_retries,
            ),
        )
        try:
            async for is_error, status_code, data in _aiter_sse(response):
                if is_error:
                    if self._client.raise_on_error:
                        raise _stream_error(
                            status_code,
                            data,
                            response.headers,
                        )
                    _log_stream_error(data, response.headers)
                    yield _parse_event(
                        data,
                        is_error=True,
                        strict=self._client.config.strict_validation,
                        response=response,
                    )
                    return
                yield _parse_event(
                    data,
                    strict=self._client.config.strict_validation,
                    response=response,
                )
        finally:
            await response.aclose()

    async def wait(
        self,
        job: Union[FineTune, str],
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_interval: float = DEFAULT_MAX_INTERVAL,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        _sleep: Optional[Callable[[float], Awaitable[None]]] = None,
    ) -> FineTune:
        """Poll under the same budget as :meth:`FineTunes.wait`.

        Unlike the synchronous waiter, this requests cancellation of an
        in-flight poll when the budget expires. Cancellation cleanup can
        take additional time. Error handling is otherwise the same.
        """
        job_id = _job_id(job)
        sleep_fn = _sleep or asyncio.sleep
        deadline = PollDeadline(timeout, f"fine-tune job {job_id}")

        async def poll() -> FineTune:
            async def fetch() -> FineTune:
                return await self.get(
                    job_id,
                    api_key=api_key,
                    workspace=workspace,
                    extra_headers=extra_headers,
                    extra_query=extra_query,
                    extra_body=extra_body,
                    max_retries=max_retries,
                    _deadline=deadline,
                )

            # ``run_async`` bounds the whole poll, not just its
            # individual I/O phases.
            return await deadline.run_async(fetch)

        current = job if isinstance(job, FineTune) else await poll()
        interval = poll_interval
        while not current.finished:
            # Compat mode (raise_on_error=False): a transport-level failure
            # comes back as an error envelope with no job status, which
            # would otherwise poll until the timeout.
            if current.is_error:
                return current
            await sleep_fn(min(interval, deadline.remaining()))
            interval = min(interval * 2, max_interval)
            current = await poll()
        return self._check_terminal(current, job_id)

    def _check_terminal(self, job: FineTune, job_id: str) -> FineTune:
        if job.status == FAILED and self._client.raise_on_error:
            raise error_from_business_code(
                message=job.message or f"fine-tune job {job_id} failed",
                code=job.code,
                # ``headers`` is transport metadata, not wire body.
                body=job.model_dump(exclude={"headers"}),
                headers=job.headers,
            )
        if job.status == CANCELED and self._client.raise_on_error:
            raise DashScopeError(
                f"fine-tune job {job_id} was canceled while waiting",
                request_id=job.request_id,
            )
        return job
