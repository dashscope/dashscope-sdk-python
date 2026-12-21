# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Image-native Web UI preview through a local, loopback-only Node proxy."""

import asyncio
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

from . import _bootstrap
from .exceptions import SandboxAPIError
from ._validation import resource_id


@dataclass(frozen=True)
class WebUiOptions:
    """Reuse a Sandbox/template or provision a fresh native Web UI.

    Model settings apply only to a new Sandbox and never inherit the platform
    API key. ``auto_pair_openclaw`` defaults to True and approves this preview
    browser's first validated operator pairing request.
    """

    sandbox_id: str = None
    ready_template_id: str = None
    image_url: str = None
    model_base_url: str = None
    model_id: str = None
    model_api_key: str = field(default=None, repr=False)
    openclaw_model_api: str = None
    auto_pair_openclaw: bool = True


# Keep public option validation in protocol order.
# pylint: disable-next=too-many-branches
def _validate(image, options):
    from .models import OfficialImage

    if not isinstance(image, OfficialImage) or image not in (
        OfficialImage.DEEPSEEK_HARNESS,
        OfficialImage.OPENCLAW,
    ):
        raise ValueError("image does not support a native Web UI preview")
    if not isinstance(options, WebUiOptions):
        raise TypeError("options must be WebUiOptions")
    values = {}
    for name in (
        "sandbox_id",
        "ready_template_id",
        "image_url",
        "model_base_url",
        "model_id",
        "model_api_key",
        "openclaw_model_api",
    ):
        value = getattr(options, name)
        if value is not None and not isinstance(value, str):
            raise ValueError(name + " must be a string")
        values[name] = (value.strip() or None) if value is not None else None
    validated = replace(options, **values)
    if type(validated.auto_pair_openclaw) is not bool:
        raise ValueError("auto_pair_openclaw must be a boolean")
    if validated.image_url and (
        validated.sandbox_id or validated.ready_template_id
    ):
        raise ValueError("image_url can only be used when creating a template")
    if validated.sandbox_id:
        resource_id(validated.sandbox_id)
    if validated.ready_template_id:
        resource_id(validated.ready_template_id)
    model_settings = (
        validated.model_base_url,
        validated.model_id,
        validated.model_api_key,
        validated.openclaw_model_api,
    )
    if validated.sandbox_id and any(model_settings):
        raise ValueError(
            "model settings can only be used when creating a Sandbox",
        )
    if validated.openclaw_model_api and (
        image != OfficialImage.OPENCLAW
        or validated.openclaw_model_api
        not in ("openai-completions", "anthropic-messages")
    ):
        raise ValueError(
            "openclaw_model_api requires OpenClaw and a supported model API",
        )
    if validated.model_id and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}",
        validated.model_id,
    ):
        raise ValueError(
            "model_id must be a model identifier of at most 128 characters",
        )
    if not validated.model_base_url and any(model_settings[1:]):
        raise ValueError("model_base_url is required when configuring a model")
    if validated.model_base_url:
        try:
            url = urlsplit(validated.model_base_url)
            # Validate the model URL before using any connection fields.
            if (
                # pylint: disable-next=too-many-boolean-expressions
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or any(ord(char) < 33 for char in validated.model_base_url)
            ):
                raise ValueError()
            _ = url.port
        except ValueError:
            raise ValueError(
                "model_base_url must be an HTTP(S) base URL",
            ) from None
        validated = replace(
            validated,
            model_id=validated.model_id or "qwen3.7-plus",
        )
    return validated


def _check_node():
    try:
        result = subprocess.run(
            ["node", "--use-system-ca", "--version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    raise SandboxAPIError(
        "Install Node.js with --use-system-ca support and add it to PATH",
        code="WEB_UI_NODE_UNAVAILABLE",
    )


def _read_line(stream):
    line = stream.readline(4097)
    if len(line) > 4096 or (line and not line.endswith(b"\n")):
        raise OSError("Invalid local preview response")
    try:
        return line.rstrip(b"\r\n").decode("ascii") if line else None
    except UnicodeError:
        raise OSError("Invalid local preview response") from None


class _Resources:
    def __init__(self, templates, transport):
        self.templates = templates
        self.transport = transport
        self.sandbox = None
        self.owned_template = None
        self.proxy = None
        self.script = None
        self.preview = None
        self.owned_client = None
        self.parent_transport = None
        self._closed = False
        self._lock = threading.Lock()

    def start_proxy(self, route, auto_pair):
        descriptor, self.script = tempfile.mkstemp(
            prefix="sandbox-web-preview-",
            suffix=".mjs",
        )
        with os.fdopen(descriptor, "wb") as target:
            with (Path(__file__).parent / "web-preview" / "preview.mjs").open(
                "rb",
            ) as source:
                shutil.copyfileobj(source, target)
        # The preview retains this process until Resources.close().
        # pylint: disable-next=consider-using-with
        self.proxy = subprocess.Popen(
            ["node", "--use-system-ca", self.script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        settings = {
            "upstream": route.upstream,
            "loginToken": route.login_token,
            "sandboxHeaders": route.headers,
            "openClaw": route.openclaw,
            "autoPairOpenClaw": auto_pair,
        }
        # Connection credentials travel only via stdin;
        # the temp file holds only the proxy source.
        self.proxy.stdin.write(
            json.dumps(settings, separators=(",", ":")).encode() + b"\n",
        )
        self.proxy.stdin.flush()
        if not auto_pair:
            self.proxy.stdin.close()
        result = queue.Queue(maxsize=1)

        def read_ready():
            try:
                result.put(_read_line(self.proxy.stdout))
            except (OSError, ValueError):
                result.put(None)

        threading.Thread(
            target=read_ready,
            name="sandbox-preview-ready",
            daemon=True,
        ).start()
        try:
            address = result.get(timeout=20)
        except queue.Empty:
            raise OSError("Local preview startup did not complete") from None
        if (
            not address
            or not re.fullmatch(
                r"http://127\.0\.0\.1:[0-9]+/__preview/[A-Za-z0-9_-]+",
                address,
            )
            or not 0 < urlsplit(address).port < 65536
        ):
            raise OSError("Local preview did not return a loopback URL")
        if auto_pair:
            threading.Thread(
                target=self._approve,
                args=(route.bootstrap,),
                name="sandbox-preview-pairing",
                daemon=True,
            ).start()
        else:
            self.proxy.stdout.close()
        return address

    def _approve(self, bootstrap):
        proxy = self.proxy
        try:
            request_id = _read_line(proxy.stdout)
            if request_id is None or self._closed:
                return
            result = b"denied\n"
            try:
                # Internal SDK coordination preserves transport/resource ownership.
                # pylint: disable-next=protected-access
                _bootstrap._approve_pairing(bootstrap, request_id)
                result = b"approved\n"
            except (OSError, SandboxAPIError):
                pass
            if not self._closed:
                proxy.stdin.write(result)
                proxy.stdin.flush()
        except (OSError, ValueError):
            pass
        finally:
            proxy.stdout.close()
            proxy.stdin.close()

    # Attempt all owned cleanup stages, retaining the first failure.
    # pylint: disable-next=too-many-branches
    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        error = None
        try:
            if self.proxy is not None:
                if self.proxy.poll() is None:
                    self.proxy.kill()
                self.proxy.wait(timeout=5)
                for stream in (self.proxy.stdin, self.proxy.stdout):
                    if stream is not None:
                        stream.close()
        except (OSError, ValueError, subprocess.TimeoutExpired) as failure:
            error = failure
        # Even if one cleanup fails, keep releasing the
        # remaining resources created in this run.
        try:
            if self.sandbox is not None:
                self.sandbox.release()
        except Exception as failure:
            error = error or failure
        try:
            if self.owned_template is not None:
                self.templates.delete(self.owned_template)
        except Exception as failure:
            error = error or failure
        finally:
            if self.script is not None:
                try:
                    os.unlink(self.script)
                except FileNotFoundError:
                    pass
                except OSError as failure:
                    error = error or failure
            if self.preview is not None:
                self.transport.unregister(self.preview)
                if self.parent_transport is not None:
                    self.parent_transport.unregister(self.preview)
            if self.owned_client is not None:
                self.owned_client.close()
        if error is not None:
            raise error


class SandboxWebUi:
    """One-time browser entry. Keep the preview URL private; close after use."""

    def __init__(self, preview_url, sandbox_id, template_id, resources):
        self.preview_url = preview_url
        self.sandbox_id = sandbox_id
        self.template_id = template_id
        self._resources = resources

    def __repr__(self):
        return (
            f"SandboxWebUi(sandbox_id={self.sandbox_id!r}, "
            f"template_id={self.template_id!r}, preview_url=<redacted>)"
        )

    def close(self):
        """Close the local proxy and release only resources created by this preview."""
        self._resources.close()

    async def aclose(self):
        await asyncio.to_thread(self.close)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.aclose()


def _create_template(resources, transport, image, options):
    from .models import ModelConfig, TemplateCreateRequest
    from .agents import AgentsClient

    compute = AgentsClient(transport).template_config().default_compute
    # Template and instance share one model config so
    # console details match the actual runtime.
    model = (
        ModelConfig(
            base_url=options.model_base_url,
            model_id=options.model_id,
            api_key=options.model_api_key,
        )
        if options.model_base_url
        else None
    )
    request = TemplateCreateRequest(
        name=image.value + "-web-preview-" + uuid.uuid4().hex[:8],
        image=image,
        from_image=options.image_url,
        cpu_count=compute.cpu,
        memory_mb=compute.memory_mib,
        model_config=model,
    )
    template = resources.templates.create(request)
    resources.owned_template = template.id
    build_id = template.build_id
    if build_id is None:
        build_id = resources.templates.get(template.id).build_id
    resources.templates.wait_ready(template.id, build_id, timeout=480)
    return template.id


def open_web_ui(sandboxes, transport, image, options=None):
    """Provision/start a native Web UI and its credential-isolating local proxy."""
    from .templates import TemplatesClient
    from .models import SandboxCreateRequest

    # Internal SDK coordination preserves transport/resource ownership.
    # pylint: disable-next=protected-access
    if transport._closed or transport._closing or transport._client.is_closed:
        raise ValueError("Sandbox client is closed")
    options = _validate(
        image,
        options if options is not None else WebUiOptions(),
    )
    _check_node()
    resources = _Resources(TemplatesClient(transport), transport)
    try:
        template_id = options.ready_template_id
        sandbox_id = options.sandbox_id
        fresh = sandbox_id is None
        if fresh:
            if template_id is None:
                template_id = _create_template(
                    resources,
                    transport,
                    image,
                    options,
                )
            resources.sandbox = sandboxes.create(
                SandboxCreateRequest(
                    template_id=template_id,
                    secure=True,
                    timeout=3600,
                    metadata={"purpose": image.value + "-native-web-preview"},
                ),
            )
            sandbox_id = resources.sandbox.id
        connected = sandboxes.connect(sandbox_id)
        if not fresh and template_id and template_id != connected.template_id:
            raise ValueError("Sandbox does not belong to ready_template_id")
        route = _bootstrap.prepare(
            connected.id,
            connected.connection,
            image,
            fresh,
            options.model_base_url or "",
            options.model_id or "",
            options.model_api_key or "",
            options.openclaw_model_api or "",
        )
        address = resources.start_proxy(
            route,
            route.openclaw and options.auto_pair_openclaw,
        )
        preview = SandboxWebUi(
            address,
            connected.id,
            template_id if fresh else connected.template_id,
            resources,
        )
        resources.preview = preview
        transport.register(preview)
        return preview
    except BaseException as failure:
        try:
            resources.close()
        except Exception:
            pass
        if isinstance(failure, (OSError, subprocess.SubprocessError)):
            raise SandboxAPIError(
                "Could not prepare the native Web UI or start the local proxy",
                code="WEB_UI_UNAVAILABLE",
            ) from None
        raise


# Keep the synchronous/asynchronous entry-point call signature.
# pylint: disable-next=unused-argument
async def async_open_web_ui(sandboxes, transport, image, options=None):
    """Use a dedicated synchronous HTTP client for blocking native setup.

    Cancellation waits for setup and resource cleanup. The asynchronous SDK's
    HTTP client is never used from the worker thread.
    """
    from .client import SandboxClient

    # Internal SDK coordination preserves transport/resource ownership.
    # pylint: disable-next=protected-access
    if transport._closed or transport._closing or transport._client.is_closed:
        raise ValueError("Sandbox client is closed")
    options = _validate(
        image,
        options if options is not None else WebUiOptions(),
    )
    owned = SandboxClient(
        base_url=transport.base_url,
        api_key=transport.api_key,
        timeout=transport.timeout,
        poll_interval=transport.poll_interval,
    )

    def start():
        try:
            preview = open_web_ui(
                owned.sandboxes,
                # Internal SDK coordination preserves transport/resource ownership.
                # pylint: disable-next=protected-access
                owned._transport,
                image,
                options,
            )
            # Internal SDK coordination preserves transport/resource ownership.
            # pylint: disable-next=protected-access
            preview._resources.owned_client = owned
            # Internal SDK coordination preserves transport/resource ownership.
            # pylint: disable-next=protected-access
            preview._resources.parent_transport = transport
            transport.register(preview)
            return preview
        except BaseException:
            owned.close()
            raise

    task = asyncio.create_task(asyncio.to_thread(start))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            preview = await task
            await preview.aclose()
        finally:
            raise
