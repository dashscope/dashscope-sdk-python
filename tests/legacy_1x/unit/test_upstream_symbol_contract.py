# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Symbol contract for downstream integrations pinned to the 1.x surface.

Pins the import/construct surface used by LlamaIndex, Dify (tongyi
plugin), LangChain (ChatTongyi) and MetaGPT so a legacy_1x rename or
removal fails CI before it breaks a downstream release.
"""
import importlib
import inspect

import pytest

import dashscope
from dashscope.legacy_1x.common.constants import ApiProtocol, HTTPMethod
from dashscope.legacy_1x.protocol.websocket import WebsocketStreamingMode

UPSTREAM_SYMBOLS = [
    # LlamaIndex (llama-index-llms-dashscope)
    ("dashscope", "Generation"),
    ("dashscope", "AioGeneration"),
    # Dify tongyi plugin
    ("dashscope", "MultiModalConversation"),
    ("dashscope", "get_tokenizer"),
    ("dashscope.api_entities.dashscope_response", "GenerationResponse"),
    ("dashscope.common.error", "AuthenticationError"),
    ("dashscope.common.error", "InvalidParameter"),
    ("dashscope.common.error", "RequestFailure"),
    ("dashscope.common.error", "ServiceUnavailableError"),
    ("dashscope.common.error", "UnsupportedHTTPMethod"),
    ("dashscope.common.error", "UnsupportedModel"),
    # MetaGPT (dashscope~=1.19.3) deep internals
    ("dashscope.aigc.generation", "Generation"),
    ("dashscope.api_entities.aiohttp_request", "AioHttpRequest"),
    ("dashscope.api_entities.api_request_data", "ApiRequestData"),
    ("dashscope.api_entities.api_request_factory", "_get_protocol_params"),
    ("dashscope.api_entities.dashscope_response", "GenerationOutput"),
    ("dashscope.api_entities.dashscope_response", "Message"),
    ("dashscope.client.base_api", "BaseAioApi"),
    ("dashscope.common.constants", "SERVICE_API_PATH"),
    ("dashscope.common.constants", "ApiProtocol"),
    ("dashscope.common.error", "InputDataRequired"),
    ("dashscope.common.error", "InputRequired"),
    ("dashscope.common.error", "ModelRequired"),
    ("dashscope.common.error", "UnsupportedApiProtocol"),
]


@pytest.mark.parametrize("module_name,symbol", UPSTREAM_SYMBOLS)
def test_upstream_import_surface(module_name, symbol):
    module = importlib.import_module(module_name)
    assert getattr(module, symbol) is not None


def test_module_level_config_attrs():
    # LangChain ChatTongyi reads dashscope.Generation /
    # dashscope.MultiModalConversation; MetaGPT reads base_http_api_url.
    assert hasattr(dashscope, "api_key")
    assert hasattr(dashscope, "base_http_api_url")
    assert dashscope.Generation is not None
    assert dashscope.MultiModalConversation is not None


def test_generation_response_from_api_response():
    from dashscope.api_entities.dashscope_response import GenerationResponse

    assert callable(GenerationResponse.from_api_response)


def test_metagpt_ageneration_mro():
    from dashscope.aigc.generation import Generation
    from dashscope.client.base_api import BaseAioApi

    class AGeneration(Generation, BaseAioApi):
        pass

    assert callable(AGeneration.call)


def test_get_protocol_params_defaults():
    from dashscope.api_entities.api_request_factory import (
        _get_protocol_params,
    )

    kwargs = {"result_format": "message"}
    params = _get_protocol_params(kwargs)
    assert len(params) == 13
    (
        api_protocol,
        ws_stream_mode,
        is_binary_input,
        http_method,
        stream,
        async_request,
        query,
        headers,
        request_timeout,
        form,
        resources,
        base_address,
        flattened_output,
    ) = params
    assert api_protocol == ApiProtocol.HTTPS
    # stream=False downgrades the default OUT mode to NONE.
    assert ws_stream_mode == WebsocketStreamingMode.NONE
    assert is_binary_input is False
    assert http_method == HTTPMethod.POST
    assert stream is False
    assert async_request is False
    assert query is False
    assert headers is None
    assert request_timeout is None
    assert form is None
    assert resources is None
    assert base_address is None
    assert flattened_output is False
    # Model parameters must survive untouched.
    assert kwargs == {"result_format": "message"}


def test_get_protocol_params_stream_keeps_ws_out():
    from dashscope.api_entities.api_request_factory import (
        _get_protocol_params,
    )

    kwargs = {"stream": True}
    params = _get_protocol_params(kwargs)
    assert params[1] == WebsocketStreamingMode.OUT
    assert params[4] is True
    assert kwargs == {}


def test_get_protocol_params_pop_semantics():
    from dashscope.api_entities.api_request_factory import (
        _get_protocol_params,
    )

    headers = {"X-Test": "1"}
    kwargs = {
        "api_protocol": ApiProtocol.HTTP,
        "ws_stream_mode": WebsocketStreamingMode.NONE,
        "is_binary_input": True,
        "http_method": HTTPMethod.GET,
        "stream": False,
        "async_request": True,
        "query": True,
        "headers": headers,
        "request_timeout": 33,
        "form": {"f": 1},
        "resources": {"r": 1},
        "base_address": "https://example.com/api/v1",
        "flattened_output": True,
        "temperature": 0.5,
    }
    params = _get_protocol_params(kwargs)
    assert params == (
        ApiProtocol.HTTP,
        WebsocketStreamingMode.NONE,
        True,
        HTTPMethod.GET,
        False,
        True,
        True,
        headers,
        33,
        {"f": 1},
        {"r": 1},
        "https://example.com/api/v1",
        True,
    )
    assert kwargs == {"temperature": 0.5}


def test_api_request_data_input_alias():
    from dashscope.api_entities.api_request_data import ApiRequestData

    data = {"messages": [{"role": "user", "content": "hi"}]}
    common = {
        "task_group": "aigc",
        "task": "text-generation",
        "function": "generation",
        "form": None,
        "is_binary_input": False,
        "api_protocol": ApiProtocol.HTTPS,
    }
    legacy = ApiRequestData("qwen-plus", input=data, **common)
    current = ApiRequestData("qwen-plus", input_data=data, **common)
    assert legacy._input == data
    assert current._input == data
    both = ApiRequestData(
        "qwen-plus",
        input_data=data,
        input={"other": 1},
        **common,
    )
    assert both._input == data


def test_metagpt_offline_request_build():
    # Replicates MetaGPT AGeneration._build_api_request without network.
    from dashscope.api_entities.aiohttp_request import AioHttpRequest
    from dashscope.api_entities.api_request_data import ApiRequestData
    from dashscope.api_entities.api_request_factory import (
        _get_protocol_params,
    )
    from dashscope.common.constants import SERVICE_API_PATH

    kwargs = {"headers": {"X-Test": "1"}, "result_format": "message"}
    (
        api_protocol,
        _ws_stream_mode,
        is_binary_input,
        http_method,
        stream,
        async_request,
        query,
        headers,
        request_timeout,
        form,
        resources,
        base_address,
        _,
    ) = _get_protocol_params(kwargs)
    task_id = kwargs.pop("task_id", None)

    base_address = dashscope.base_http_api_url
    if not base_address.endswith("/"):
        base_address += "/"
    http_url = base_address + SERVICE_API_PATH + "/"
    http_url += "aigc/text-generation/generation"

    request = AioHttpRequest(
        url=http_url,
        api_key="sk-test",
        http_method=http_method,
        stream=stream,
        async_request=async_request,
        query=query,
        timeout=request_timeout,
        task_id=task_id,
    )
    request.add_headers(headers=headers)

    input_data = {"messages": [{"role": "user", "content": "hi"}]}
    request_data = ApiRequestData(
        "qwen-plus",
        task_group="aigc",
        task="text-generation",
        function="generation",
        input=input_data,
        form=form,
        is_binary_input=is_binary_input,
        api_protocol=api_protocol,
    )
    request_data.add_resources(resources)
    request_data.add_parameters(**kwargs)
    request.data = request_data

    assert request_data._input == input_data
    assert request_data.parameters == {"result_format": "message"}
    payload = request_data.to_request_object()
    assert payload["model"] == "qwen-plus"
    assert payload["input"] == input_data


def test_generation_call_1x_kwargs():
    src = inspect.getsource(dashscope.Generation.call)
    for kw in (
        "result_format",
        "incremental_output",
        "api_key",
        "workspace",
        "stream",
    ):
        assert kw in src, kw
