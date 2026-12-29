# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Local-media uploads for temporary model input URLs (not model files)."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import Optional, Union

from dashscope.resources._blocking import run_blocking
from dashscope.resources._oss_upload import upload_local_file

__all__ = ["AsyncUploads", "Uploads"]

_LocalPath = Union[str, PathLike[str]]


def _upload(
    client,
    file: _LocalPath,
    model: str,
    *,
    api_key: Optional[str] = None,
    workspace: Optional[str] = None,
) -> str:
    if not model.strip():
        raise ValueError("model must not be empty")
    path = Path(file).expanduser()
    if not path.is_file():
        raise ValueError("file must be an existing local file")
    url, _ = upload_local_file(
        client,
        model,
        str(path),
        api_key=api_key,
        workspace=workspace,
    )
    return url


class Uploads:
    """Upload local media for model inference through ``Client.uploads``."""

    def __init__(self, client) -> None:
        self._client = client

    def upload(
        self,
        *,
        file: _LocalPath,
        model: str,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
    ) -> str:
        """Return a temporary ``oss://`` input URL for the selected model.

        This is not a public download URL. Only the policy request uses the
        DashScope API key; the storage upload and policy fields are internal.
        """
        return _upload(
            self._client,
            file,
            model,
            api_key=api_key,
            workspace=workspace,
        )


class AsyncUploads:
    """Upload local media through ``AsyncClient.uploads``."""

    def __init__(self, client) -> None:
        self._client = client

    async def upload(
        self,
        *,
        file: _LocalPath,
        model: str,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
    ) -> str:
        """Async counterpart of :meth:`Uploads.upload`."""
        return await run_blocking(
            self._client,
            _upload,
            file,
            model,
            api_key=api_key,
            workspace=workspace,
        )
