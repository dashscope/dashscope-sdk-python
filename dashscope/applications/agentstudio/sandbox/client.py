# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unified Sandbox client with four independent business facets."""

from __future__ import annotations

from typing import Optional

import httpx

from .agents import AgentsClient, AsyncAgentsClient
from .sandboxes import AsyncSandboxesClient, SandboxesClient
from .template_files import AsyncTemplateFilesClient, TemplateFilesClient
from .templates import AsyncTemplatesClient, TemplatesClient
from .transport import AsyncTransport, Transport


class SandboxClient:
    """Synchronous Sandbox API; model credentials are configured separately.

    ``close()`` closes local subscriptions and owned HTTP connections. Release
    remote instances explicitly; close native previews before the client.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 30.0,
        poll_interval: float = 0.35,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._transport = Transport(
            base_url,
            api_key,
            timeout,
            poll_interval,
            http_client,
        )
        self.agents = AgentsClient(self._transport)
        self.sandboxes = SandboxesClient(self._transport)
        self.templates = TemplatesClient(self._transport)
        self.template_files = TemplateFilesClient(self._transport)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> SandboxClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class AsyncSandboxClient:
    """Asynchronous equivalent of :class:`SandboxClient`."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 30.0,
        poll_interval: float = 0.35,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._transport = AsyncTransport(
            base_url,
            api_key,
            timeout,
            poll_interval,
            http_client,
        )
        self.agents = AsyncAgentsClient(self._transport)
        self.sandboxes = AsyncSandboxesClient(self._transport)
        self.templates = AsyncTemplatesClient(self._transport)
        self.template_files = AsyncTemplateFilesClient(self._transport)

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncSandboxClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
