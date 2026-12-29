# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""HTTP one-shot and streaming speech synthesis (real HTTP POST, no ws).

V2 form of the two 1.x HTTP TTS families, sharing one entry:

- qwen-audio / cosyvoice -> ``services/audio/tts/SpeechSynthesizer``
- qwen-tts family (1.x qwen ``SpeechSynthesizer``: qwen-tts,
  qwen3-tts-flash) -> ``services/aigc/multimodal-generation/generation``

Both POST the same ``{model, input}`` envelope and answer with
``output.audio``; streaming rides SSE via the ``X-DashScope-SSE: enable``
header. Audio uses standard SSE framing and strict error handling locally,
without changing the legacy job-event stream contract.
"""

from __future__ import annotations

import base64
import json
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Dict,
    Generator,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    overload,
)

from typing_extensions import NotRequired, TypedDict

from dashscope._logging import get_logger, request_id_from_headers
from dashscope.errors import (
    APIResponseValidationError,
    APIStatusError,
    DashScopeError,
    error_from_business_code,
    error_from_status,
)
from dashscope.resources._sse import _try_json
from dashscope.transport._options import request_options
from dashscope.types._parse import parse_model
from dashscope.types.common import ResponseBase, response_body, with_headers

if TYPE_CHECKING:
    import httpx

    from dashscope.transport._response import APIResponse

__all__ = [
    "AudioReference",
    "HttpSynthesis",
    "HttpSynthesisChunk",
    "HttpSynthesisStream",
    "HttpTts",
]

MODULE = "audio"
_logger = get_logger("audio.http_tts")

_SSE_HEADER = {"X-DashScope-SSE": "enable"}
_DEFAULT_PATH = "/services/audio/tts/SpeechSynthesizer"
_QWEN_PATH = "/services/aigc/multimodal-generation/generation"


def _audio_body_request_id(body: Any) -> Optional[str]:
    if not isinstance(body, dict):
        return None
    output = body.get("output")
    for source in (body, output):
        if isinstance(source, dict):
            value = source.get("request_id")
            if isinstance(value, str) and value.strip():
                return value
    return None


def _log_audio_error(
    error: Exception,
    request_id: Optional[str] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> None:
    # Exception text may contain raw SSE/audio or credentials. Log metadata only.
    body_request_id = _audio_body_request_id(getattr(error, "body", None))
    if isinstance(error, APIResponseValidationError) and request_id:
        body_request_id = request_id
    request_id = (
        body_request_id
        or request_id
        or request_id_from_headers(headers)
        or request_id_from_headers(getattr(error, "headers", None))
        or getattr(error, "request_id", None)
    )
    if not isinstance(request_id, str) or not request_id.strip():
        request_id = None
    _logger.error(
        "HTTP TTS request failed: %s, request_id=%s",
        type(error).__name__,
        request_id or "unknown",
    )


_Frame = Tuple[bool, Optional[int], str]


class _SSEDecoder:
    """Standard SSE framing for synchronous HTTP audio only."""

    def __init__(self) -> None:
        self.is_error = False
        self.status_code: Optional[int] = None
        self.data: List[str] = []

    def feed(self, line: str) -> Optional[_Frame]:
        if not line:
            frame = None
            if self.data:
                data = "\n".join(self.data)
                body = _try_json(data)
                is_error = self.is_error or (
                    isinstance(body, dict) and bool(body.get("code"))
                )
                frame = (is_error, self.status_code, data)
            self.is_error = False
            self.status_code = None
            self.data = []
            return frame
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self.is_error = value == "error"
        elif field == "status":
            self.status_code = int(value.strip())
        elif field == "data":
            self.data.append(value)
        return None


def _iter_audio_sse(response) -> Iterator[_Frame]:
    # Non-2xx audio bodies can look like valid SSE but are still failures.
    if not 200 <= response.status_code < 300:
        response.read()
        response_body(response)
        return
    media_type = response.headers.get("content-type", "").split(";", 1)[0]
    media_type = media_type.strip().lower()
    if media_type == "application/json" or media_type.endswith("+json"):
        response.read()
        response_body(response)
        return
    decoder = _SSEDecoder()
    for line in response.iter_lines():
        frame = decoder.feed(line)
        if frame is not None:
            yield frame
            if frame[0]:
                return
    # Some services omit the final blank line; retain the final audio/error part.
    frame = decoder.feed("")
    if frame is not None:
        yield frame


def _with_audio_request_id(error: DashScopeError) -> DashScopeError:
    """Keep audio's outer/output/header precedence out of shared errors."""
    body = error.body if isinstance(error.body, dict) else {}
    output = body.get("output")
    output = output if isinstance(output, dict) else {}
    error.request_id = (
        body.get("request_id")
        or output.get("request_id")
        or request_id_from_headers(error.headers)
        or error.request_id
    )
    return error


def _audio_stream_error(
    status_code: Optional[int],
    data: str,
    headers: Mapping[str, str],
) -> DashScopeError:
    body = _try_json(data)
    message = (body.get("message") or data) if isinstance(body, dict) else data
    if status_code is None:
        error = error_from_business_code(
            message=message,
            body=body,
            headers=headers,
        )
    else:
        error = error_from_status(
            status_code,
            message=message,
            body=body,
            headers=headers,
        )
    return _with_audio_request_id(error)


def _path_for(model: str) -> str:
    if model.startswith("qwen-audio-"):
        return _DEFAULT_PATH
    if model.startswith("qwen"):
        return _QWEN_PATH
    return _DEFAULT_PATH


def _build_body(
    text: str,
    *,
    model: str,
    voice: str,
    format: Optional[str],  # pylint: disable=redefined-builtin
    sample_rate: Optional[int],
    language_type: Optional[str],
    parameters: Optional[Dict[str, Any]],
    extra_input: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    input_: Dict[str, Any] = dict(extra_input or {})
    # Named arguments win over the ``extra_input=`` escape hatch; the
    # keys match the 1.x wire names.
    input_["text"] = text
    input_["voice"] = voice
    if format is not None:
        input_["format"] = format
    if sample_rate is not None:
        input_["sample_rate"] = sample_rate
    if language_type is not None:
        input_["language_type"] = language_type
    body: Dict[str, Any] = {"model": model, "input": input_}
    if parameters is not None:
        body["parameters"] = parameters
    return body


class AudioReference(TypedDict):
    """One reference clip: provide exactly one of audio_url or audio_data."""

    audio_url: NotRequired[str]
    audio_data: NotRequired[str]


def _build_generation_body(
    model: str,
    text_prompt: str,
    references: Optional[Sequence[AudioReference]],
    format: Optional[str],  # pylint: disable=redefined-builtin
    sample_rate: Optional[int],
    channels: Optional[int],
    extra_input: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not text_prompt.strip():
        raise ValueError("text_prompt must not be empty")
    input_ = dict(extra_input or {})
    input_["text_prompt"] = text_prompt
    for key, value in (
        ("format", format),
        ("sample_rate", sample_rate),
        ("channels", channels),
        ("references", references),
    ):
        if value is not None:
            input_[key] = value
    if "references" in input_:
        clips = input_["references"]
        if len(clips) > 3 or any(
            bool(clip.get("audio_url")) == bool(clip.get("audio_data"))
            for clip in clips
        ):
            raise ValueError(
                "provide up to 3 references, each with one audio_url or audio_data",
            )
        input_["references"] = [dict(clip) for clip in clips]
    return {"model": model, "input": input_}


def _audio_dict(output: Dict[str, Any]) -> Dict[str, Any]:
    audio = output.get("audio")
    return audio if isinstance(audio, dict) else {}


def _usage_dict(body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    usage = body.get("usage")
    return usage if isinstance(usage, dict) else None


class HttpSynthesis(ResponseBase):
    """Non-streaming result: a URL reference to the rendered audio."""

    output: Dict[str, Any] = {}
    usage: Optional[Dict[str, Any]] = None
    request_id: str = ""

    @property
    def audio_url(self) -> Optional[str]:
        """Temporary URL of the rendered audio."""
        return _audio_dict(self.output).get("url")

    @property
    def audio_duration(self) -> Optional[float]:
        """Duration in seconds, when returned by the model."""
        return _audio_dict(self.output).get("duration")

    @property
    def audio_id(self) -> Optional[str]:
        return _audio_dict(self.output).get("id")

    @property
    def expires_at(self) -> Optional[int]:
        """Expiry timestamp of :attr:`audio_url`."""
        return _audio_dict(self.output).get("expires_at")


class HttpSynthesisChunk(ResponseBase):
    """One SSE part of a streaming synthesis."""

    output: Dict[str, Any] = {}
    audio: Optional[bytes] = None
    usage: Optional[Dict[str, Any]] = None
    request_id: str = ""

    @property
    def sentence(self) -> Optional[Dict[str, Any]]:
        """Sentence metadata of cosyvoice ``sentence-*`` parts."""
        sentence = self.output.get("sentence")
        return sentence if isinstance(sentence, dict) else None

    @property
    def finish_reason(self) -> Optional[str]:
        return self.output.get("finish_reason")

    @property
    def is_final(self) -> bool:
        """True on the closing part (``finish_reason == "stop"``)."""
        return self.finish_reason == "stop"

    @property
    def audio_url(self) -> Optional[str]:
        """Temporary URL of the whole audio; final part only."""
        return _audio_dict(self.output).get("url")

    @property
    def audio_id(self) -> Optional[str]:
        return _audio_dict(self.output).get("id")

    @property
    def expires_at(self) -> Optional[int]:
        return _audio_dict(self.output).get("expires_at")


def _synthesis_from_body(
    body: Dict[str, Any],
    header_request_id: str,
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> HttpSynthesis:
    output = body.get("output")
    return parse_model(
        HttpSynthesis,
        {
            **body,
            "output": output if isinstance(output, dict) else {},
            "usage": _usage_dict(body),
            "request_id": body.get("request_id") or header_request_id,
        },
        strict=strict,
        response=response,
    )


def _chunk_from_data(
    data: str,
    header_request_id: str,
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> HttpSynthesisChunk:
    try:
        body = json.loads(data)
    except ValueError as error:
        raise DashScopeError(
            f"invalid synthesis stream data: {data!r}",
            request_id=header_request_id or None,
        ) from error
    if not isinstance(body, dict):
        raise DashScopeError(
            f"invalid synthesis stream data: {data!r}",
            request_id=header_request_id or None,
        )
    output = body.get("output")
    output = output if isinstance(output, dict) else {}
    payload = _audio_dict(output).get("data")
    chunk = parse_model(
        HttpSynthesisChunk,
        {
            **body,
            "output": output,
            "audio": (
                base64.b64decode(payload, validate=True) if payload else None
            ),
            "usage": _usage_dict(body),
            "request_id": body.get("request_id") or header_request_id,
        },
        strict=strict,
        response=response,
    )
    if chunk.status_code is not None and not 200 <= chunk.status_code < 300:
        chunk.is_error = True
    return chunk


def _parse_stream_chunk(
    data: str,
    header_request_id: str,
    request_id: Optional[str],
    *,
    strict: bool = False,
    response: Optional["httpx.Response"] = None,
) -> HttpSynthesisChunk:
    chunk = _chunk_from_data(
        data,
        header_request_id,
        strict=strict,
        response=response,
    )
    if chunk.is_error:
        _logger.error(
            "HTTP TTS business error, request_id=%s",
            request_id or "unknown",
        )
    return chunk


def _synthesis_from_response(
    response,
    *,
    raise_on_error: bool,
    strict: bool = False,
) -> HttpSynthesis:
    request_id = request_id_from_headers(response.headers)
    try:
        body = response_body(response, raise_on_error=raise_on_error)
        request_id = _audio_body_request_id(body) or request_id
        result = with_headers(
            _synthesis_from_body(
                body,
                response.headers.get("x-request-id", ""),
                strict=strict,
                response=response,
            ),
            response,
        )
        if result.is_error:
            _logger.error(
                "HTTP TTS business error, request_id=%s",
                request_id or "unknown",
            )
        return result
    except Exception as error:
        _log_audio_error(error, request_id, response.headers)
        raise


class HttpSynthesisStream:
    """Typed iterator over streaming synthesis parts, mirroring AppStream."""

    def __init__(
        self,
        inner: Generator[HttpSynthesisChunk, None, None],
        response: Any,
    ) -> None:
        self._inner = inner
        self._response = response

    def __iter__(self) -> "HttpSynthesisStream":
        return self

    def __next__(self) -> HttpSynthesisChunk:
        return next(self._inner)

    @property
    def headers(self) -> Dict[str, str]:
        """Raw HTTP response headers of the stream's envelope."""
        return dict(self._response.headers)

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            self._response.close()


class AsyncHttpSynthesisStream:
    """Async typed iterator over HTTP synthesis SSE parts."""

    def __init__(
        self,
        inner: AsyncIterator[HttpSynthesisChunk],
        response,
    ) -> None:
        self._inner: Optional[AsyncIterator[HttpSynthesisChunk]] = inner
        self._response = response

    def __aiter__(self) -> AsyncHttpSynthesisStream:
        return self

    async def __anext__(self) -> HttpSynthesisChunk:
        inner = self._inner
        if inner is None:
            raise StopAsyncIteration

        chunk = await inner.__anext__()
        # An in-flight read can still yield after the HTTP response closes.
        if self._inner is None:
            raise StopAsyncIteration
        return chunk

    @property
    def headers(self) -> Dict[str, str]:
        return dict(self._response.headers)

    async def aclose(self) -> None:
        """Close the HTTP response and stop delivering audio chunks."""
        self._inner = None
        await self._response.aclose()


class AsyncHttpTts:
    """Async HTTP TTS using the AsyncClient's own connection pool."""

    def __init__(self, client) -> None:
        self._client = client

    async def generate(
        self,
        text_prompt: str,
        *,
        model: str = "qwen-audio-3.1-tts-next",
        references: Optional[Sequence[AudioReference]] = None,
        format: Optional[str] = None,  # pylint: disable=redefined-builtin
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
        extra_input: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[HttpSynthesis, "APIResponse"]:
        """Generate audio from a prompt and optional reference clips (non-streaming)."""
        response = await self._client.transport.request_api(
            "POST",
            _DEFAULT_PATH,
            json=_build_generation_body(
                model,
                text_prompt,
                references,
                format,
                sample_rate,
                channels,
                extra_input,
            ),
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            sdk_module=MODULE,
            options=request_options(
                extra_headers,
                extra_query,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return response
        return _synthesis_from_response(
            response.http_response,
            raise_on_error=self._client.raise_on_error,
            strict=self._client.config.strict_validation,
        )

    async def synthesize(
        self,
        text: str,
        **kwargs,
    ) -> Union[HttpSynthesis, "APIResponse"]:
        """Async twin of :meth:`HttpTts.synthesize`, ``raw`` included."""
        model = kwargs.pop("model")
        voice = kwargs.pop("voice")
        raw = kwargs.pop("raw", False)
        resp = await self._client.transport.request_api(
            "POST",
            _path_for(model),
            json=_build_body(
                text,
                model=model,
                voice=voice,
                **{
                    key: kwargs.pop(key, None)
                    for key in (
                        "format",
                        "sample_rate",
                        "language_type",
                        "parameters",
                        "extra_input",
                    )
                },
            ),
            headers=kwargs.pop("headers", None),
            timeout=kwargs.pop("timeout", None),
            sdk_module=MODULE,
            api_key=kwargs.pop("api_key", None),
            workspace=kwargs.pop("workspace", None),
            options=request_options(
                kwargs.pop("extra_headers", None),
                kwargs.pop("extra_query", None),
                kwargs.pop("extra_body", None),
                max_retries=kwargs.pop("max_retries", None),
            ),
            client=self._client,
        )
        if raw:
            return resp
        response = resp.http_response
        return _synthesis_from_response(
            response,
            raise_on_error=self._client.raise_on_error,
            strict=self._client.config.strict_validation,
        )

    async def stream(self, text: str, **kwargs) -> AsyncHttpSynthesisStream:
        model = kwargs.pop("model")
        voice = kwargs.pop("voice")
        headers = dict(_SSE_HEADER)
        headers.update(kwargs.pop("headers", None) or {})
        try:
            response = await self._client.transport.open_stream(
                "POST",
                _path_for(model),
                json=_build_body(
                    text,
                    model=model,
                    voice=voice,
                    **{
                        key: kwargs.pop(key, None)
                        for key in (
                            "format",
                            "sample_rate",
                            "language_type",
                            "parameters",
                            "extra_input",
                        )
                    },
                ),
                headers=headers,
                timeout=kwargs.pop("timeout", None),
                sdk_module=MODULE,
                api_key=kwargs.pop("api_key", None),
                workspace=kwargs.pop("workspace", None),
                options=request_options(
                    kwargs.pop("extra_headers", None),
                    kwargs.pop("extra_query", None),
                    kwargs.pop("extra_body", None),
                    max_retries=kwargs.pop("max_retries", None),
                ),
            )
        except APIStatusError as error:
            _with_audio_request_id(error)
            _log_audio_error(error)
            raise

        async def events():
            decoder = _SSEDecoder()
            header_id = response.headers.get("x-request-id", "")
            request_id = request_id_from_headers(response.headers)
            try:
                media_type = response.headers.get("content-type", "")
                media_type = media_type.split(";", 1)[0].strip().lower()
                if media_type == "application/json" or media_type.endswith(
                    "+json",
                ):
                    # A 200 JSON envelope is a service failure, not audio
                    # SSE; mirror _iter_audio_sse so the error surfaces
                    # instead of yielding zero chunks silently.
                    await response.aread()
                    response_body(response)
                    return
                async for line in response.aiter_lines():
                    frame = decoder.feed(line)
                    if frame is None:
                        continue
                    is_error, status, data = frame
                    request_id = (
                        _audio_body_request_id(_try_json(data)) or request_id
                    )
                    if is_error:
                        raise _audio_stream_error(
                            status,
                            data,
                            response.headers,
                        )
                    yield _parse_stream_chunk(
                        data,
                        header_id,
                        request_id,
                        strict=self._client.config.strict_validation,
                        response=response,
                    )
                frame = decoder.feed("")
                if frame is not None:
                    is_error, status, data = frame
                    request_id = (
                        _audio_body_request_id(_try_json(data)) or request_id
                    )
                    if is_error:
                        raise _audio_stream_error(
                            status,
                            data,
                            response.headers,
                        )
                    yield _parse_stream_chunk(
                        data,
                        header_id,
                        request_id,
                        strict=self._client.config.strict_validation,
                        response=response,
                    )
            except Exception as error:
                if isinstance(error, DashScopeError):
                    _with_audio_request_id(error)
                _log_audio_error(error, request_id, response.headers)
                raise
            finally:
                await response.aclose()

        return AsyncHttpSynthesisStream(events(), response)


class HttpTts:
    """``client.audio.tts.http`` -- HTTP synthesis for both families."""

    def __init__(self, client) -> None:
        self._client = client

    def generate(
        self,
        text_prompt: str,
        *,
        model: str = "qwen-audio-3.1-tts-next",
        references: Optional[Sequence[AudioReference]] = None,
        format: Optional[str] = None,  # pylint: disable=redefined-builtin
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
        extra_input: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[HttpSynthesis, "APIResponse"]:
        """Generate audio from a prompt and optional reference clips (non-streaming)."""
        response = self._client.transport.request_api(
            "POST",
            _DEFAULT_PATH,
            json=_build_generation_body(
                model,
                text_prompt,
                references,
                format,
                sample_rate,
                channels,
                extra_input,
            ),
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            sdk_module=MODULE,
            options=request_options(
                extra_headers,
                extra_query,
                max_retries=max_retries,
            ),
            client=self._client,
        )
        if raw:
            return response
        return _synthesis_from_response(
            response.http_response,
            raise_on_error=self._client.raise_on_error,
            strict=self._client.config.strict_validation,
        )

    @overload
    def synthesize(
        self,
        text: str,
        *,
        model: str,
        voice: str,
        format: Optional[str] = None,  # pylint: disable=redefined-builtin
        sample_rate: Optional[int] = None,
        language_type: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        headers: Optional[Mapping[str, str]] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> HttpSynthesis:
        ...

    @overload
    def synthesize(
        self,
        text: str,
        *,
        model: str,
        voice: str,
        format: Optional[str] = None,  # pylint: disable=redefined-builtin
        sample_rate: Optional[int] = None,
        language_type: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        headers: Optional[Mapping[str, str]] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[True],
    ) -> "APIResponse":
        ...

    def synthesize(
        self,
        text: str,
        *,
        model: str,
        voice: str,
        format: Optional[str] = None,  # pylint: disable=redefined-builtin
        sample_rate: Optional[int] = None,
        language_type: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        headers: Optional[Mapping[str, str]] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[HttpSynthesis, "APIResponse"]:
        """Synthesize in one POST; the audio comes back as a URL.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        before any error check, so a caller can read the status, headers and
        ``elapsed`` of the response or re-parse it itself. The non-raw path
        keeps ``response_body``'s envelope: it preserves non-JSON failure
        bodies and injects ``status_code``/``request_id``/``is_error``.
        :meth:`stream` has no ``raw`` -- a streaming body is never
        materialized.
        """
        resp = self._client.transport.request_api(
            "POST",
            _path_for(model),
            json=_build_body(
                text,
                model=model,
                voice=voice,
                format=format,
                sample_rate=sample_rate,
                language_type=language_type,
                parameters=parameters,
                extra_input=extra_input,
            ),
            headers=headers,
            timeout=timeout,
            sdk_module=MODULE,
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
        response = resp.http_response
        return _synthesis_from_response(
            response,
            raise_on_error=self._client.raise_on_error,
            strict=self._client.config.strict_validation,
        )

    def stream(
        self,
        text: str,
        *,
        model: str,
        voice: str,
        format: Optional[str] = None,  # pylint: disable=redefined-builtin
        sample_rate: Optional[int] = None,
        language_type: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        headers: Optional[Mapping[str, str]] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
    ) -> HttpSynthesisStream:
        """Stream the synthesis over SSE, one chunk per part.

        Audio frames arrive base64-decoded on :attr:`HttpSynthesisChunk.audio`;
        the final chunk (``is_final``) carries the whole-audio URL reference.
        The envelope's raw HTTP headers are on
        :attr:`HttpSynthesisStream.headers`.
        """
        sse_headers = dict(_SSE_HEADER)
        if headers:
            sse_headers.update(headers)
        try:
            response = self._client.transport.open_stream(
                "POST",
                _path_for(model),
                json=_build_body(
                    text,
                    model=model,
                    voice=voice,
                    format=format,
                    sample_rate=sample_rate,
                    language_type=language_type,
                    parameters=parameters,
                    extra_input=extra_input,
                ),
                headers=sse_headers,
                timeout=timeout,
                sdk_module=MODULE,
                api_key=api_key,
                workspace=workspace,
                options=request_options(
                    extra_headers,
                    extra_query,
                    extra_body,
                    max_retries=max_retries,
                ),
            )
        except APIStatusError as error:
            # >=400 is raised (and closed) before open_stream returns a response.
            _with_audio_request_id(error)
            _log_audio_error(error)
            raise
        return HttpSynthesisStream(self._events(response), response)

    def _events(self, response) -> Generator[HttpSynthesisChunk, None, None]:
        header_request_id = response.headers.get("x-request-id", "")
        request_id = request_id_from_headers(response.headers)
        try:
            for is_error, status, data in _iter_audio_sse(response):
                request_id = (
                    _audio_body_request_id(_try_json(data)) or request_id
                )
                if is_error:
                    raise _audio_stream_error(status, data, response.headers)
                yield _parse_stream_chunk(
                    data,
                    header_request_id,
                    request_id,
                    strict=self._client.config.strict_validation,
                    response=response,
                )
        except Exception as error:
            if isinstance(error, DashScopeError):
                _with_audio_request_id(error)
            _log_audio_error(error, request_id, response.headers)
            raise
        finally:
            response.close()
