# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""client.images resource (design doc M3 3.3).

Two wire protocols hide behind one resource, picked by model name:

* legacy text2image — ``/services/aigc/text2image/image-synthesis``,
  async tasks only, ``prompt`` input, ``results`` output. The endpoint
  serves wan2.5 and below (wan2.5-t2i-preview, wan2.2-t2i-*,
  wanx2.1-t2i-*, ...).
* multimodal-generation — one-shot sync calls hit
  ``/services/aigc/multimodal-generation/generation``, async tasks hit
  ``/services/aigc/image-generation/generation``; ``messages`` input,
  ``choices`` output. wan2.6/wan2.7, kling-image, vidu-image and
  z-image models only answer here.

The split follows the same convention as ``chat.completions`` routing
media messages to the multimodal endpoint on its own: the caller passes
a model, the resource picks the protocol. Either way ``generate``
returns the unified ``Job`` — ``results`` / ``image_urls`` read the
same for both output shapes.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    Union,
    overload,
)

from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from dashscope._config import compatible_mode_base_url
from dashscope.resources._compatible import parse_compatible
from dashscope.resources._blocking import run_blocking
from dashscope.resources._jobs import (
    DEFAULT_MAX_INTERVAL,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_WAIT_TIMEOUT,
    SUCCEEDED,
    AsyncJobs,
    Job,
    JobList,
    Jobs,
)
from dashscope.resources._oss import (
    OSS_RESOLVE_HEADERS,
    upload_media_value,
)
from dashscope.transport._options import request_options
from dashscope.transport._response import APIResponse
from dashscope.types.common import (
    ResponseBase,
    Usage,
    response_body,
    with_headers,
)

if TYPE_CHECKING:
    import httpx


__all__ = [
    "AsyncImages",
    "Images",
    "OpenAIImage",
    "OpenAIImageResponse",
]

SERVICE = "aigc/text2image/image-synthesis"
MULTIMODAL_SERVICE = "aigc/multimodal-generation/generation"
TASK_SERVICE = "aigc/image-generation/generation"
EDIT_SERVICE = "aigc/image2image/image-synthesis"
# Functional-area tag for x-dashscope-sdk-client (1.x ImageSynthesis lives
# under the ``aigc`` package).
MODULE = "aigc"

# Models that only answer on the multimodal-generation protocol. Prefix
# match so ``-pro`` / dated variants route the same way.
MULTIMODAL_MODEL_PREFIXES = (
    "wan2.6-t2i",
    "wan2.6-image",
    "wan2.7-image",
    "kling-image",
    "vidu-image",
    "vidu/vidu-image",
    "qwen-image",
    "z-image",
)


class OpenAIImage(BaseModel):
    """An image returned as a URL or a base64 string, without downloading it."""

    model_config = ConfigDict(extra="allow")

    url: Optional[str] = None
    b64_json: Optional[str] = None


class OpenAIImageResponse(ResponseBase):
    """OpenAI-compatible image response (`data`, not a DashScope task)."""

    created: Optional[int] = None
    data: List[OpenAIImage] = []
    usage: Optional[Usage] = None


def _is_openai_image_source(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    if value.startswith("data:image/"):
        header, comma, payload = value.partition(",")
        return bool(comma and payload and header.endswith(";base64"))
    try:
        url = urlsplit(value)
    except ValueError:
        return False
    return bool(
        url.scheme in ("http", "https")
        and url.hostname
        and url.username is None,
    )


def _openai_image_body(
    model,
    prompt,
    image,
    n,
    size,
    response_format,
    extra_body,
) -> Dict[str, Any]:
    body = dict(extra_body or {})
    for key, value in (
        ("image", image),
        ("n", n),
        ("size", size),
        ("response_format", response_format),
    ):
        if value is not None:
            body[key] = value
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if "image" in body:
        source = body["image"]
        sources = source if isinstance(source, list) else [source]
        if not sources or not all(
            _is_openai_image_source(item) for item in sources
        ):
            raise ValueError(
                "image must contain HTTP(S) URLs or base64 image data URIs",
            )
    if "n" in body and (type(body["n"]) is not int or not 1 <= body["n"] <= 6):
        raise ValueError("n must be an integer from 1 to 6")
    if "response_format" in body and body["response_format"] not in (
        "url",
        "b64_json",
    ):
        raise ValueError("response_format must be url or b64_json")
    return {**body, "model": model, "prompt": prompt}


def _uses_multimodal_protocol(model: str) -> bool:
    return model.startswith(MULTIMODAL_MODEL_PREFIXES)


def _supports_sync_generation(model: str) -> bool:
    # The official Vidu ID uses tasks only. Keep legacy alias routing.
    return (
        _uses_multimodal_protocol(model)
        and not model.startswith("vidu/vidu-image")
    ) or model == "qwen-mt-image-2.0"


def _uses_edit_service(model: str) -> bool:
    return model.startswith(
        (
            "qwen-mt-image",
            "wan2.5-i2i",
            "wanx2.1-imageedit",
            "image-erase-completion",
        ),
    )


def _edit_input(
    model,
    prompt,
    negative_prompt,
    image_urls,
    extra_input,
    function,
):
    """Adapt reference shorthand to the documented legacy input keys."""
    body = _build_input(prompt, negative_prompt, extra_input, function)
    if not image_urls:
        return body
    if model.startswith("wan2.5-i2i"):
        body.setdefault("images", image_urls)
    else:
        if len(image_urls) != 1:
            raise ValueError(
                f"{model} accepts one image in image_urls; "
                "pass additional assets via extra_input",
            )
        body.setdefault(
            "base_image_url"
            if model.startswith("wanx2.1-imageedit")
            else "image_url",
            image_urls[0],
        )
    return body


def _upload_inputs(
    client,
    model: str,
    image_urls: Optional[List[str]],
    extra_input: Optional[Dict[str, Any]],
    api_key: Optional[str],
    workspace: Optional[str],
) -> Tuple[Optional[List[str]], Optional[Dict[str, Any]], bool]:
    """Upload local/oss reference images before the body is built."""
    has_upload = False
    if image_urls:
        image_urls, is_up = upload_media_value(
            client,
            list(image_urls),
            model,
            api_key,
            workspace,
        )
        has_upload = has_upload or is_up
    if extra_input:
        extra_input, is_up = upload_media_value(
            client,
            dict(extra_input),
            model,
            api_key,
            workspace,
        )
        has_upload = has_upload or is_up
    return image_urls, extra_input, has_upload


def _build_input(
    prompt: Optional[str],
    negative_prompt: Optional[str],
    extra_input: Optional[Dict[str, Any]],
    function: Optional[str] = None,
) -> Dict[str, Any]:
    input_data: Dict[str, Any] = {}
    if prompt is not None:
        input_data["prompt"] = prompt
    if negative_prompt is not None:
        input_data["negative_prompt"] = negative_prompt
    if extra_input:
        input_data.update(extra_input)
    if function is not None:
        input_data["function"] = function
    return input_data


def _build_multimodal_input(
    prompt: Optional[str],
    image_urls: Optional[List[str]],
    extra_input: Optional[Dict[str, Any]],
    function: Optional[str] = None,
) -> Dict[str, Any]:
    """Messages-style input: text part plus one part per reference image."""
    content: List[Dict[str, Any]] = []
    if prompt is not None:
        content.append({"text": prompt})
    for url in image_urls or []:
        content.append({"image": url})
    input_data: Dict[str, Any] = {}
    if content:
        input_data["messages"] = [{"role": "user", "content": content}]
    if extra_input:
        input_data.update(extra_input)
    if function is not None:
        input_data["function"] = function
    return input_data


def _normalize_size(size: str) -> str:
    """Accept ``1024x1024`` as well as the wire form ``1024*1024``."""
    return size.replace("x", "*").replace("X", "*")


def _merge_named_parameters(
    parameters: Optional[Dict[str, Any]],
    named: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Merge named kwargs into ``parameters``; the named kwarg wins."""
    merged = dict(parameters or {})
    for key, value in named.items():
        if value is not None:
            merged[key] = value
    return merged or None


def _named_image_parameters(
    n: Optional[int],
    size: Optional[str],
    seed: Optional[int],
    style: Optional[str],
    prompt_extend: Optional[bool],
    watermark: Optional[bool],
) -> Dict[str, Any]:
    """Named kwargs shared by both image protocols (1.x wire spellings)."""
    named: Dict[str, Any] = {
        "n": n,
        "seed": seed,
        "style": style,
        "prompt_extend": prompt_extend,
        "watermark": watermark,
    }
    if size is not None:
        named["size"] = _normalize_size(size)
    return named


def _build_parameters(
    n: Optional[int],
    size: Optional[str],
    parameters: Optional[Dict[str, Any]],
    *,
    seed: Optional[int] = None,
    style: Optional[str] = None,
    prompt_extend: Optional[bool] = None,
    watermark: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    return _merge_named_parameters(
        parameters,
        _named_image_parameters(
            n,
            size,
            seed,
            style,
            prompt_extend,
            watermark,
        ),
    )


def _build_multimodal_parameters(
    negative_prompt: Optional[str],
    n: Optional[int],
    size: Optional[str],
    parameters: Optional[Dict[str, Any]],
    *,
    seed: Optional[int] = None,
    style: Optional[str] = None,
    prompt_extend: Optional[bool] = None,
    watermark: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """The multimodal protocol takes ``negative_prompt`` as a parameter."""
    named = _named_image_parameters(
        n,
        size,
        seed,
        style,
        prompt_extend,
        watermark,
    )
    named["negative_prompt"] = negative_prompt
    return _merge_named_parameters(parameters, named)


def _build_multimodal_body(
    model: str,
    prompt: str,
    negative_prompt: Optional[str],
    n: Optional[int],
    size: Optional[str],
    image_urls: Optional[List[str]],
    extra_input: Optional[Dict[str, Any]],
    parameters: Optional[Dict[str, Any]],
    *,
    seed: Optional[int] = None,
    style: Optional[str] = None,
    prompt_extend: Optional[bool] = None,
    watermark: Optional[bool] = None,
    function: Optional[str] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "input": _build_multimodal_input(
            prompt,
            image_urls,
            extra_input,
            function,
        ),
    }
    merged = _build_multimodal_parameters(
        negative_prompt,
        n,
        size,
        parameters,
        seed=seed,
        style=style,
        prompt_extend=prompt_extend,
        watermark=watermark,
    )
    if merged:
        body["parameters"] = merged
    return body


def _build_sync_image_request(
    model,
    prompt,
    negative_prompt,
    n,
    size,
    image_urls,
    extra_input,
    parameters,
    *,
    seed,
    style,
    prompt_extend,
    watermark,
    function,
):
    if model == "qwen-mt-image-2.0":
        body = {
            "model": model,
            "input": _edit_input(
                model,
                prompt,
                negative_prompt,
                image_urls,
                extra_input,
                function,
            ),
        }
        merged = _build_parameters(
            n,
            size,
            parameters,
            seed=seed,
            style=style,
            prompt_extend=prompt_extend,
            watermark=watermark,
        )
        if merged:
            body["parameters"] = merged
        return EDIT_SERVICE, body
    return MULTIMODAL_SERVICE, _build_multimodal_body(
        model,
        prompt,
        negative_prompt,
        n,
        size,
        image_urls,
        extra_input,
        parameters,
        seed=seed,
        style=style,
        prompt_extend=prompt_extend,
        watermark=watermark,
        function=function,
    )


def _parse_sync_job(
    response: httpx.Response,
    *,
    raise_on_error: bool,
    strict: bool = False,
) -> Job:
    """Normalize the HTTP envelope before marking a one-shot job complete."""
    payload = response_body(response, raise_on_error=raise_on_error)
    output = payload.get("output")
    if isinstance(output, dict) and not payload.get("is_error"):
        output.setdefault("task_status", SUCCEEDED)
    return with_headers(
        Job.from_payload(payload, strict=strict, response=response),
        response,
    )


class ImageJobs:
    """Async task facade: create/fetch/wait over the image services.

    ``create`` submits legacy models to the text2image endpoint and
    multimodal-protocol models to the image-generation task endpoint;
    ``fetch`` / ``wait`` poll ``/tasks/{task_id}`` either way.
    """

    def __init__(self, client) -> None:
        self._client = client
        self._synthesis = Jobs(client, SERVICE, MODULE)
        self._generation = Jobs(client, TASK_SERVICE, MODULE)
        self._edit = Jobs(client, EDIT_SERVICE, MODULE)

    @overload
    def create(
        self,
        *,
        model: str,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> Job:
        ...

    @overload
    def create(
        self,
        *,
        model: str,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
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
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[Job, "APIResponse"]:
        """Submit an image task; returns a PENDING/RUNNING Job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying submit call before any error check.
        """
        image_urls, extra_input, has_upload = _upload_inputs(
            self._client,
            model,
            image_urls,
            extra_input,
            api_key,
            workspace,
        )
        resolve = OSS_RESOLVE_HEADERS if has_upload else None
        if _uses_multimodal_protocol(model):
            return self._generation.create(
                model=model,
                input=_build_multimodal_input(
                    prompt,
                    image_urls,
                    extra_input,
                    function,
                ),
                parameters=_build_multimodal_parameters(
                    negative_prompt,
                    n,
                    size,
                    parameters,
                    seed=seed,
                    style=style,
                    prompt_extend=prompt_extend,
                    watermark=watermark,
                ),
                headers=resolve,
                timeout=timeout,
                api_key=api_key,
                workspace=workspace,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                max_retries=max_retries,
                raw=raw,
            )
        use_edit = _uses_edit_service(model)
        jobs = self._edit if use_edit else self._synthesis
        return jobs.create(
            model=model,
            input=(
                _edit_input(
                    model,
                    prompt,
                    negative_prompt,
                    image_urls,
                    extra_input,
                    function,
                )
                if use_edit
                else _build_input(
                    prompt,
                    negative_prompt,
                    extra_input,
                    function,
                )
            ),
            parameters=_build_parameters(
                n,
                size,
                parameters,
                seed=seed,
                style=style,
                prompt_extend=prompt_extend,
                watermark=watermark,
            ),
            headers=resolve,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    @overload
    def fetch(
        self,
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> Job:
        ...

    @overload
    def fetch(
        self,
        task_id: str,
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

    def fetch(
        self,
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[Job, "APIResponse"]:
        """Fetch one image task snapshot.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying fetch call before any error check.
        """
        return self._synthesis.fetch(
            task_id,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    @overload
    def cancel(
        self,
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> Job:
        ...

    @overload
    def cancel(
        self,
        task_id: str,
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
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[Job, "APIResponse"]:
        """Cancel a PENDING task (``POST /tasks/{task_id}/cancel``).

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying cancel call before any error check.
        """
        return self._synthesis.cancel(
            task_id,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    @overload
    def list(  # pylint: disable=redefined-builtin
        self,
        *,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_id: Optional[str] = None,
        region: Optional[str] = None,
        status: Optional[str] = None,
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
    ) -> JobList:
        ...

    @overload
    def list(  # pylint: disable=redefined-builtin
        self,
        *,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_id: Optional[str] = None,
        region: Optional[str] = None,
        status: Optional[str] = None,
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

    def list(  # pylint: disable=redefined-builtin
        self,
        *,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_id: Optional[str] = None,
        region: Optional[str] = None,
        status: Optional[str] = None,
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
    ) -> Union[JobList, "APIResponse"]:
        """List async tasks (``GET /tasks``).

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying list call before any error check.
        """
        return self._synthesis.list(
            start_time=start_time,
            end_time=end_time,
            model_name=model_name,
            api_key_id=api_key_id,
            region=region,
            status=status,
            page_no=page_no,
            page_size=page_size,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    def wait(
        self,
        job: Union[Job, str],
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
    ) -> Job:
        return self._synthesis.wait(
            job,
            poll_interval=poll_interval,
            max_interval=max_interval,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            _sleep=_sleep,
        )


class Images:
    """Text-to-image: one-shot generate + jobs.create/fetch/wait."""

    def __init__(self, client) -> None:
        self._client = client
        self.jobs = ImageJobs(client)

    def generate_openai(
        self,
        *,
        model: str,
        prompt: str,
        image: Optional[Union[str, List[str]]] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        response_format: Optional[Literal["url", "b64_json"]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        max_retries: int = 0,
        raw: bool = False,
    ) -> Union[OpenAIImageResponse, APIResponse]:
        """Generate or edit via compatible mode; no task polling or local uploads.

        Pass Model Studio extensions such as ``negative_prompt`` or
        ``watermark`` in ``extra_body``. The SDK does not retry by default:
        a failure after submission can leave the generation outcome unknown.
        """
        config = self._client.config
        response = self._client.transport.request(
            "POST",
            "/images/generations",
            json=_openai_image_body(
                model,
                prompt,
                image,
                n,
                size,
                response_format,
                extra_body,
            ),
            base_url=compatible_mode_base_url(
                config.workspace,
                config.region,
                config.configured_base_url,
            ),
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            sdk_module=MODULE,
            options=request_options(extra_headers, max_retries=max_retries),
            follow_redirects=False,
        )
        if raw:
            return APIResponse(response, client=self._client)
        return parse_compatible(self._client, response, OpenAIImageResponse)

    def generate(
        self,
        *,
        model: str,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        submit_timeout: Optional[float] = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_interval: float = DEFAULT_MAX_INTERVAL,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
    ) -> Job:
        """Submit and wait; returns the finished Job (``image_urls``).

        ``timeout`` is the wait budget — the same ``timeout`` as
        ``jobs.wait``. ``submit_timeout`` caps only the submit request.

        Models with a synchronous endpoint (such as Qwen Image and
        qwen-mt-image-2.0) return directly. For these calls only
        ``submit_timeout`` applies; the polling knobs do not. The
        official Vidu model always submits a task and polls.
        """
        options = request_options(
            extra_headers,
            extra_query,
            extra_body,
            max_retries=max_retries,
        )
        if _supports_sync_generation(model):
            image_urls, extra_input, has_upload = _upload_inputs(
                self._client,
                model,
                image_urls,
                extra_input,
                api_key,
                workspace,
            )
            service, body = _build_sync_image_request(
                model,
                prompt,
                negative_prompt,
                n,
                size,
                image_urls,
                extra_input,
                parameters,
                seed=seed,
                style=style,
                prompt_extend=prompt_extend,
                watermark=watermark,
                function=function,
            )
            response = self._client.transport.request(
                "POST",
                f"/services/{service}",
                json=body,
                headers=OSS_RESOLVE_HEADERS if has_upload else None,
                timeout=submit_timeout,
                sdk_module=MODULE,
                api_key=api_key,
                workspace=workspace,
                options=options,
            )
            return _parse_sync_job(
                response,
                raise_on_error=self._client.raise_on_error,
                strict=self._client.config.strict_validation,
            )
        job = self.jobs.create(
            model=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            image_urls=image_urls,
            extra_input=extra_input,
            function=function,
            seed=seed,
            style=style,
            prompt_extend=prompt_extend,
            watermark=watermark,
            parameters=parameters,
            timeout=submit_timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
        )
        return self.jobs.wait(
            job,
            poll_interval=poll_interval,
            max_interval=max_interval,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
        )


class AsyncImageJobs:
    """Async counterpart of :class:`ImageJobs`."""

    def __init__(self, client) -> None:
        self._client = client
        self._synthesis = AsyncJobs(client, SERVICE, MODULE)
        self._generation = AsyncJobs(client, TASK_SERVICE, MODULE)
        self._edit = AsyncJobs(client, EDIT_SERVICE, MODULE)

    @overload
    async def create(
        self,
        *,
        model: str,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> Job:
        ...

    @overload
    async def create(
        self,
        *,
        model: str,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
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
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[Job, "APIResponse"]:
        """Submit an image task; returns a PENDING/RUNNING Job.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying submit call before any error check.
        """
        # The upload path is blocking (file post + getPolicy), so it runs in
        # a worker thread -- over a transport bridged back to this loop,
        # which is what lets it serve the policy fetch.
        image_urls, extra_input, has_upload = await run_blocking(
            self._client,
            _upload_inputs,
            model,
            image_urls,
            extra_input,
            api_key,
            workspace,
        )
        resolve = OSS_RESOLVE_HEADERS if has_upload else None
        if _uses_multimodal_protocol(model):
            return await self._generation.create(
                model=model,
                input=_build_multimodal_input(
                    prompt,
                    image_urls,
                    extra_input,
                    function,
                ),
                parameters=_build_multimodal_parameters(
                    negative_prompt,
                    n,
                    size,
                    parameters,
                    seed=seed,
                    style=style,
                    prompt_extend=prompt_extend,
                    watermark=watermark,
                ),
                headers=resolve,
                timeout=timeout,
                api_key=api_key,
                workspace=workspace,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                max_retries=max_retries,
                raw=raw,
            )
        use_edit = _uses_edit_service(model)
        jobs = self._edit if use_edit else self._synthesis
        return await jobs.create(
            model=model,
            input=(
                _edit_input(
                    model,
                    prompt,
                    negative_prompt,
                    image_urls,
                    extra_input,
                    function,
                )
                if use_edit
                else _build_input(
                    prompt,
                    negative_prompt,
                    extra_input,
                    function,
                )
            ),
            parameters=_build_parameters(
                n,
                size,
                parameters,
                seed=seed,
                style=style,
                prompt_extend=prompt_extend,
                watermark=watermark,
            ),
            headers=resolve,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    @overload
    async def fetch(
        self,
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> Job:
        ...

    @overload
    async def fetch(
        self,
        task_id: str,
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

    async def fetch(
        self,
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[Job, "APIResponse"]:
        """Fetch one image task snapshot.

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying fetch call before any error check.
        """
        return await self._synthesis.fetch(
            task_id,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    @overload
    async def cancel(
        self,
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: Literal[False] = False,
    ) -> Job:
        ...

    @overload
    async def cancel(
        self,
        task_id: str,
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
        task_id: str,
        *,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ) -> Union[Job, "APIResponse"]:
        """Cancel a PENDING task (``POST /tasks/{task_id}/cancel``).

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying cancel call before any error check.
        """
        return await self._synthesis.cancel(
            task_id,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    @overload
    async def list(  # pylint: disable=redefined-builtin
        self,
        *,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_id: Optional[str] = None,
        region: Optional[str] = None,
        status: Optional[str] = None,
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
    ) -> JobList:
        ...

    @overload
    async def list(  # pylint: disable=redefined-builtin
        self,
        *,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_id: Optional[str] = None,
        region: Optional[str] = None,
        status: Optional[str] = None,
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

    async def list(  # pylint: disable=redefined-builtin
        self,
        *,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_id: Optional[str] = None,
        region: Optional[str] = None,
        status: Optional[str] = None,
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
    ) -> Union[JobList, "APIResponse"]:
        """List async tasks (``GET /tasks``).

        ``raw=True`` returns the :class:`~dashscope.transport.APIResponse`
        of the underlying list call before any error check.
        """
        return await self._synthesis.list(
            start_time=start_time,
            end_time=end_time,
            model_name=model_name,
            api_key_id=api_key_id,
            region=region,
            status=status,
            page_no=page_no,
            page_size=page_size,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            raw=raw,
        )

    async def wait(
        self,
        job: Union[Job, str],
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
    ) -> Job:
        return await self._synthesis.wait(
            job,
            poll_interval=poll_interval,
            max_interval=max_interval,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
            _sleep=_sleep,
        )


class AsyncImages:
    """Async counterpart of :class:`Images`."""

    def __init__(self, client) -> None:
        self._client = client
        self.jobs = AsyncImageJobs(client)

    async def generate_openai(
        self,
        *,
        model: str,
        prompt: str,
        image: Optional[Union[str, List[str]]] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        response_format: Optional[Literal["url", "b64_json"]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        max_retries: int = 0,
        raw: bool = False,
    ) -> Union[OpenAIImageResponse, APIResponse]:
        """Generate or edit via compatible mode; no task polling or local uploads.

        Pass Model Studio extensions such as ``negative_prompt`` or
        ``watermark`` in ``extra_body``. The SDK does not retry by default:
        a failure after submission can leave the generation outcome unknown.
        """
        config = self._client.config
        response = await self._client.transport.request(
            "POST",
            "/images/generations",
            json=_openai_image_body(
                model,
                prompt,
                image,
                n,
                size,
                response_format,
                extra_body,
            ),
            base_url=compatible_mode_base_url(
                config.workspace,
                config.region,
                config.configured_base_url,
            ),
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            sdk_module=MODULE,
            options=request_options(extra_headers, max_retries=max_retries),
            follow_redirects=False,
        )
        if raw:
            return APIResponse(response, client=self._client)
        return parse_compatible(self._client, response, OpenAIImageResponse)

    async def generate(
        self,
        *,
        model: str,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        n: Optional[int] = None,
        size: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        extra_input: Optional[Dict[str, Any]] = None,
        function: Optional[str] = None,
        seed: Optional[int] = None,
        style: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        submit_timeout: Optional[float] = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_interval: float = DEFAULT_MAX_INTERVAL,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        extra_query: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: Optional[int] = None,
    ) -> Job:
        """See :meth:`Images.generate`."""
        options = request_options(
            extra_headers,
            extra_query,
            extra_body,
            max_retries=max_retries,
        )
        if _supports_sync_generation(model):
            # The upload path is blocking (file post + getPolicy), so it runs
            # in a worker thread -- over a transport bridged back to this
            # loop, which is what lets it serve the policy fetch.
            image_urls, extra_input, has_upload = await run_blocking(
                self._client,
                _upload_inputs,
                model,
                image_urls,
                extra_input,
                api_key,
                workspace,
            )
            service, body = _build_sync_image_request(
                model,
                prompt,
                negative_prompt,
                n,
                size,
                image_urls,
                extra_input,
                parameters,
                seed=seed,
                style=style,
                prompt_extend=prompt_extend,
                watermark=watermark,
                function=function,
            )
            response = await self._client.transport.request(
                "POST",
                f"/services/{service}",
                json=body,
                headers=OSS_RESOLVE_HEADERS if has_upload else None,
                timeout=submit_timeout,
                sdk_module=MODULE,
                api_key=api_key,
                workspace=workspace,
                options=options,
            )
            return _parse_sync_job(
                response,
                raise_on_error=self._client.raise_on_error,
                strict=self._client.config.strict_validation,
            )
        job = await self.jobs.create(
            model=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            n=n,
            size=size,
            image_urls=image_urls,
            extra_input=extra_input,
            function=function,
            seed=seed,
            style=style,
            prompt_extend=prompt_extend,
            watermark=watermark,
            parameters=parameters,
            timeout=submit_timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
        )
        return await self.jobs.wait(
            job,
            poll_interval=poll_interval,
            max_interval=max_interval,
            timeout=timeout,
            api_key=api_key,
            workspace=workspace,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            max_retries=max_retries,
        )
