# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.

import json
from typing import Optional
from urllib.parse import urlencode

import aiohttp

from dashscope.legacy_1x.common.constants import ApiProtocol
from dashscope.legacy_1x.io.input_output import InputResolver


class ApiRequestData:
    def __init__(
        self,
        model,
        task_group,
        task,
        function,
        input_data=None,
        form=None,
        is_binary_input=False,
        api_protocol=None,
        *,
        input=None,  # pylint: disable=redefined-builtin
    ) -> None:
        # ``input`` is the 1.x keyword (used by MetaGPT); ``input_data``
        # is the legacy_1x spelling and wins when both are given.
        if input_data is None:
            input_data = input
        self.model = model
        self.task = task
        self.task_group = task_group
        self.function = function
        self._input = input_data
        self._input_type = {}
        self._input_generators = {}
        self.parameters = {}
        self._form = form
        self._api_protocol = api_protocol
        self._is_binary_input = is_binary_input
        self.resources = None

        if api_protocol in [ApiProtocol.HTTP, ApiProtocol.HTTPS]:
            self._input_resolver = InputResolver(input_instance=self._input)
        else:
            self._input_resolver = InputResolver(
                input_instance=self._input,
                is_encode_binary=False,
            )

    def add_parameters(self, **params):
        for key, value in params.items():
            self.parameters[key] = value

    def add_resources(self, resources):
        self.resources = resources

    def to_request_object(self) -> dict:
        """Convert data to request dict, called from http request.
        Returns:
            dict: Request payload.
        """
        self.input = next(self._input_resolver)
        o = {
            k: v
            for k, v in self.__dict__.items()
            if not (
                k.startswith("_")
                or k in ("task_group", "task", "function")
                or v is None
            )
        }
        return o  # type: ignore[return-value]

    def get_aiohttp_payload(self):
        """Get http payload.
        If there are form, return form data, otherwise
            return input and parameter body.

        Returns:
            is_form, data: if there are are form, is_form is true.
        """
        data = self.to_request_object()
        if self._form is not None:
            form = aiohttp.FormData()
            for key, value in self._form.items():
                form.add_field(key, value)
            form.add_field("model", data["model"])
            if "input" in data:
                form.add_field(
                    "input",
                    json.dumps(data["input"], ensure_ascii=False),
                )
            form.add_field(
                "parameters",
                json.dumps(data["parameters"], ensure_ascii=False),
            )
            return True, form()
        else:
            return False, data

    def get_http_payload(self):
        """Get http payload.
        If there are form, return form data, otherwise
            return input and parameter body.

        Returns:
            is_form, data: if there are are form, is_form is true.
        """
        data = self.to_request_object()
        if self._form is not None:
            return True, self._form, data
        else:
            return False, None, data

    def get_websocket_start_data(self):
        """Process websocket start data.
        If the input data is str, can carry the data in start action package,
        otherwise only parameters.
        Current, only one binary input is supported.
        Return: is_binary, start_package
        """
        if self._is_binary_input:
            return self._only_parameters()
        else:
            for content in self._input_resolver:
                self.input = content
                break

        data = {
            k: v
            for k, v in self.__dict__.items()
            if not (k.startswith("_") or v is None)
        }
        return data

    def get_websocket_continue_data(self):
        for content in self._input_resolver:
            yield content

    def get_batch_binary_data(self) -> Optional[bytes]:
        """Get binary data. used in streaming mode none and
           out (input is not streaming), we send data in one package.
           In this case only has one field input.

        Returns:
            bytes: The binary content, such as audio,image,video file content.
        """
        for content in self._input_resolver:
            return content
        return None

    def _only_parameters(self) -> dict:
        temp_input = None
        params = dict(self.parameters)
        if "raw_input" in params:
            temp_input = params.pop("raw_input")
        obj = {"model": self.model, "parameters": params, "input": {}}
        if temp_input is not None:
            obj["input"] = temp_input
        if self.task is not None:
            obj["task"] = self.task
        if self.task_group is not None:
            obj["task_group"] = self.task_group
        if self.function is not None:
            obj["function"] = self.function
        if self.resources is not None:
            obj["resources"] = self.resources
        return obj  # type: ignore[return-value]

    def to_query_parameters(self) -> str:
        if not self.parameters:
            return ""
        return "?" + urlencode(self.parameters)
