# -*- coding: utf-8 -*-
"""Shared client boundaries and non-invasive AgentStudio integration."""

import httpx
import pytest

from dashscope.applications.agentstudio.sandbox import (
    AsyncSandboxClient,
    LaunchRequest,
    ModelConfig,
    OfficialImage,
    SandboxAPIError,
    SandboxClient,
    SandboxConnection,
    SandboxCreateRequest,
    TemplateInfo,
    TemplateUpdateRequest,
)


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "/compatible-mode/v1",
        "/api/v1/agentstudio",
        "/api/v1/agentstudio/sandbox",
        "/api/v1/agentstudio/agent-runtime",
    ],
)
def test_four_facets_share_fixed_bearer_and_proxy_base(suffix):
    calls = []

    def handle(request):
        calls.append(request)
        if request.url.path.endswith("/instances"):
            return httpx.Response(200, json={"data": {"items": []}})
        if request.url.path.endswith("/files/file_a"):
            return httpx.Response(200, json={"id": "file_a"})
        return httpx.Response(200, json=[])

    pool = httpx.Client(
        transport=httpx.MockTransport(handle),
        headers={"X-DashScope-Workspace": "not-forwarded"},
    )
    with SandboxClient(
        base_url="https://unit.test/proxy" + suffix,
        api_key="fixed-key",
        http_client=pool,
    ) as client:
        client.templates.list()
        client.sandboxes.list()
        client.agents.list_instances()
        client.template_files.get("file_a")
    assert all(r.headers["Authorization"] == "Bearer fixed-key" for r in calls)
    assert all(r.url.path.startswith("/proxy/api/v1/agentstudio/") for r in calls)
    assert all("X-DashScope-Workspace" not in r.headers for r in calls)
    assert not pool.is_closed
    pool.close()


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pass@unit.test",
        "https://unit.test?token=x",
        "https://unit.test/#frag",
        "file:///tmp/file",
        "https://unit.test:0",
    ],
)
def test_invalid_base_urls_rejected(url):
    with pytest.raises(ValueError):
        SandboxClient(base_url=url, api_key="key")


@pytest.mark.parametrize("key", [None, "", " ", "x\nheader", "x,y", "密钥", "x" * 8193])
def test_invalid_key_error_does_not_reveal_credentials(key):
    with pytest.raises(ValueError, match="Invalid API key") as error:
        SandboxClient(base_url="https://unit.test", api_key=key)
    assert str(error.value) == "Invalid API key"


def test_model_credentials_never_fall_back_to_platform_config():
    request = LaunchRequest(image=OfficialImage.DEEPSEEK_HARNESS)
    assert "model_config" not in request.to_dict()
    configured = LaunchRequest(
        image=OfficialImage.OPENCLAW,
        model_config=ModelConfig(base_url="https://model.test/v1"),
    )
    assert configured.to_dict()["model_config"] == {
        "base_url": "https://model.test/v1",
        "model_id": "qwen3.7-plus",
    }
    assert LaunchRequest(
        image=OfficialImage.OPENCLAW, template_id="tpl_a"
    ).to_dict() == {"harness_type": "openclaw", "template_id": "tpl_a"}


def test_model_secrets_hidden_in_repr_and_validation_messages():
    secret = "synthetic-private-model-key"
    model = ModelConfig(base_url="https://model.test/v1", api_key=secret)
    assert secret not in repr(model) and secret not in str(model)
    with pytest.raises(ValueError) as error:
        ModelConfig(api_key=secret)
    assert secret not in str(error.value)
    connection = SandboxConnection(envdAccessToken=secret, trafficAccessToken=secret)
    assert secret not in repr(connection) and secret not in str(connection)


def test_updates_keep_explicit_empty_collections_but_not_unset_fields():
    assert TemplateUpdateRequest(env_config={}).to_dict() == {"envConfig": {}}
    assert SandboxCreateRequest(template_id="tpl_a").to_dict() == {
        "templateID": "tpl_a"
    }
    info = TemplateInfo.from_dict(
        {
            "templateID": "tpl_a",
            "names": ["first"],
            "builds": [{"buildID": "b1", "status": "READY"}],
        }
    )
    assert info.name == "first" and info.build_id == "b1"


def test_unknown_write_outcome_is_not_retried():
    attempts = []

    def handle(request):
        attempts.append(request)
        raise httpx.ReadTimeout("do not echo credentials", request=request)

    pool = httpx.Client(transport=httpx.MockTransport(handle))
    with SandboxClient(
        base_url="https://unit.test", api_key="fixed-key", http_client=pool
    ) as client:
        with pytest.raises(SandboxAPIError) as error:
            client.agents.launch_async(LaunchRequest(image=OfficialImage.OPENCLAW))
    assert error.value.outcome_unknown
    assert len(attempts) == 1
    pool.close()


def test_main_agentstudio_sandbox_mount_is_lazy_and_shares_pool():
    from dashscope import Client

    pool = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[]))
    )
    with Client(
        base_url="https://unit.test", api_key="key", http_client=pool
    ) as client:
        studio = client.agentstudio
        sandbox = studio.sandbox
        assert sandbox is studio.sandbox
        assert sandbox._transport._client is pool
        sandbox.templates.list()
    assert not pool.is_closed
    pool.close()


@pytest.mark.asyncio
async def test_async_mount_shares_pool_and_leaves_existing_api_usable():
    from dashscope import AsyncClient

    pool = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[]))
    )
    async with AsyncClient(
        base_url="https://unit.test", api_key="key", http_client=pool
    ) as client:
        sandbox = client.agentstudio.sandbox
        assert isinstance(sandbox, AsyncSandboxClient)
        assert sandbox._transport._client is pool
        await sandbox.templates.list()
    assert not pool.is_closed
    await pool.aclose()


def test_legacy_deep_import_is_the_same_new_module():
    from dashscope.agentstudio.sandbox import SandboxClient as LegacyImport

    assert LegacyImport is SandboxClient


def test_template_response_accepts_unconfigured_console_fields_and_old_mounts():
    info = TemplateInfo.from_dict(
        {
            "templateID": "tpl_old",
            "envConfig": None,
            "mntConfig": None,
            "builds": None,
            "version": 1,
        }
    )
    assert info.env_config == {} and info.mounts == [] and info.builds == []
    info = TemplateInfo.from_dict(
        {"templateID": "tpl_old", "mntConfig": [{"mountPath": "/opt/data/a.txt"}]}
    )
    assert info.mounts[0].mount_path == "/opt/data/a.txt"


def test_sandbox_response_accepts_unconfigured_metadata():
    from dashscope.applications.agentstudio.sandbox import SandboxInfo

    assert (
        SandboxInfo.from_dict({"sandboxID": "sbx_a", "metadata": None}).metadata == {}
    )


def test_bad_nested_template_response_is_a_protocol_error():
    with pytest.raises(SandboxAPIError) as error:
        TemplateInfo.from_dict({"templateID": "tpl_a", "builds": [1]})
    assert error.value.code == "INVALID_RESPONSE"


def test_parent_owned_pool_closes_even_if_preview_cleanup_fails():
    from dashscope.applications.agentstudio.client import Client

    class BrokenPreview:
        def close(self):
            raise RuntimeError("cleanup failed")

    client = Client(base_url="https://unit.test", api_key="key")
    client._sandbox = BrokenPreview()
    with pytest.raises(RuntimeError, match="cleanup failed"):
        client.close()
    assert client.transport._client.is_closed


@pytest.mark.asyncio
async def test_async_parent_pool_closes_when_preview_cleanup_fails():
    from dashscope.applications.agentstudio.client import AsyncClient

    class BrokenPreview:
        async def aclose(self):
            raise RuntimeError("cleanup failed")

    client = AsyncClient(base_url="https://unit.test", api_key="key")
    client._sandbox = BrokenPreview()
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await client.aclose()
    assert client.transport._client.is_closed


@pytest.fixture
def mounted_preview_platform(monkeypatch):
    from types import SimpleNamespace
    from dashscope.applications.agentstudio.sandbox import web_ui as _web_ui

    calls = []

    def reply(request):
        calls.append((request.method, request.url.path))
        path = request.url.path
        if path.endswith("/template-config"):
            value = {
                "data": {
                    "images": [],
                    "resource_configs": [],
                    "default_compute": {"cpu": 1, "memory_mib": 2048},
                }
            }
        elif "/images/" in path:
            value = {
                "imageName": "deepseek-harness",
                "imageUrl": "registry.test/dsh:v1",
            }
        elif path.endswith("/v3/templates"):
            value = {"templateID": "tpl_preview", "buildID": "build_one"}
        elif path.endswith("/status"):
            value = {"status": "READY"}
        elif path.endswith("/sandboxes") or path.endswith("/connect"):
            value = {"sandboxID": "sbx_preview", "templateID": "tpl_preview"}
        elif request.method == "DELETE":
            return httpx.Response(204)
        else:
            raise AssertionError("Unexpected native preview API")
        return httpx.Response(200, json=value)

    sync_type, async_type = httpx.Client, httpx.AsyncClient

    def sync_pool(**kwargs):
        return sync_type(transport=httpx.MockTransport(reply), **kwargs)

    def async_pool(**kwargs):
        return async_type(transport=httpx.MockTransport(reply), **kwargs)

    monkeypatch.setattr(httpx, "Client", sync_pool)
    monkeypatch.setattr(httpx, "AsyncClient", async_pool)
    monkeypatch.setattr(_web_ui, "_check_node", lambda: None)
    monkeypatch.setattr(
        _web_ui._bootstrap, "prepare", lambda *args: SimpleNamespace(openclaw=False)
    )
    monkeypatch.setattr(
        _web_ui._Resources,
        "start_proxy",
        lambda *args: "http://127.0.0.1:12345/__preview/entry",
    )
    return calls


def test_root_owned_pool_remains_open_until_mounted_preview_is_released(
    mounted_preview_platform,
):
    from dashscope import Client

    client = Client(base_url="https://unit.test/api/v1", api_key="key")
    pool = client.transport.http_client
    assert client.transport._owns_client
    try:
        with client:
            preview = client.agentstudio.sandbox.sandboxes.open_web_ui(
                OfficialImage.DEEPSEEK_HARNESS
            )
        assert preview._resources._closed
        assert pool.is_closed
        assert [
            path for method, path in mounted_preview_platform if method == "DELETE"
        ] == [
            "/api/v1/agentstudio/sandbox/sandboxes/sbx_preview",
            "/api/v1/agentstudio/sandbox/templates/tpl_preview",
        ]
    finally:
        client.close()


@pytest.mark.asyncio
async def test_async_root_keeps_pool_open_during_real_mounted_preview_cleanup(
    mounted_preview_platform,
    monkeypatch,
):
    from dashscope import AsyncClient

    client = AsyncClient(base_url="https://unit.test/api/v1", api_key="key")
    pool = client.transport.http_client
    assert client.transport._owns_client
    preview = None
    try:
        async with client:
            preview = await client.agentstudio.sandbox.sandboxes.open_web_ui(
                OfficialImage.DEEPSEEK_HARNESS
            )
            close_preview = preview.aclose

            async def cleanup_before_root_pool():
                assert not pool.is_closed, "Root pool closed before mounted resources"
                await close_preview()

            monkeypatch.setattr(preview, "aclose", cleanup_before_root_pool)
        assert preview._resources._closed
        assert pool.is_closed
        assert [
            path for method, path in mounted_preview_platform if method == "DELETE"
        ] == [
            "/api/v1/agentstudio/sandbox/sandboxes/sbx_preview",
            "/api/v1/agentstudio/sandbox/templates/tpl_preview",
        ]
    finally:
        if preview is not None:
            await close_preview()
        await client.aclose()


def test_root_owned_pool_closes_if_mounted_resource_cleanup_raises():
    from dashscope import Client

    class BrokenPreview:
        def close(self):
            raise RuntimeError("preview cleanup failed")

    client = Client(base_url="https://unit.test/api/v1", api_key="key")
    pool = client.transport.http_client
    client.agentstudio._sandbox = BrokenPreview()
    with pytest.raises(RuntimeError, match="preview cleanup failed"):
        client.close()
    assert pool.is_closed


@pytest.mark.asyncio
async def test_async_root_owned_pool_closes_if_mounted_resource_cleanup_raises():
    from dashscope import AsyncClient

    class BrokenPreview:
        async def aclose(self):
            raise RuntimeError("preview cleanup failed")

    client = AsyncClient(base_url="https://unit.test/api/v1", api_key="key")
    pool = client.transport.http_client
    client.agentstudio._sandbox = BrokenPreview()
    with pytest.raises(RuntimeError, match="preview cleanup failed"):
        await client.aclose()
    assert pool.is_closed


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "base_path",
    [
        "",
        "/api/v1",
        "/compatible-mode/v1",
        "/api/v1/agentstudio",
        "/proxy",
        "/proxy/api/v1",
        "/proxy/compatible-mode/v1",
        "/proxy/api/v1/agentstudio",
    ],
)
def test_root_sandbox_mount_derives_exact_api_paths(asynchronous, base_path):
    import asyncio
    from dashscope import AsyncClient, Client

    calls = []

    def handle(request):
        calls.append(request.url.path)
        return httpx.Response(
            200,
            json=(
                {"data": {"items": []}}
                if request.url.path.endswith("/instances")
                else []
            ),
        )

    prefix = "/proxy" if base_path.startswith("/proxy") else ""
    expected = [
        prefix + "/api/v1/agentstudio/sandbox/v2/templates",
        prefix + "/api/v1/agentstudio/agent-runtime/instances",
    ]
    if not asynchronous:
        pool = httpx.Client(transport=httpx.MockTransport(handle))
        try:
            with Client(
                base_url="https://unit.test" + base_path,
                api_key="key",
                http_client=pool,
            ) as client:
                sandbox = client.agentstudio.sandbox
                sandbox.templates.list()
                sandbox.agents.list_instances()
            assert calls == expected
            assert not pool.is_closed
        finally:
            pool.close()
        return

    async def run():
        pool = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            async with AsyncClient(
                base_url="https://unit.test" + base_path,
                api_key="key",
                http_client=pool,
            ) as client:
                sandbox = client.agentstudio.sandbox
                await sandbox.templates.list()
                await sandbox.agents.list_instances()
            assert calls == expected
            assert not pool.is_closed
        finally:
            await pool.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_real_socket_response_body_read_timeout(asynchronous):
    """A stalled response body must time out without issuing another request."""
    import asyncio
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from dashscope.applications.agentstudio.sandbox import AsyncSandboxClient

    requests = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            release.wait(2)
            try:
                self.wfile.write(b"[]")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = threading.Thread(
        target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
    )
    worker.start()
    base_url = "http://127.0.0.1:" + str(server.server_port)
    try:
        if asynchronous:

            async def run():
                async with httpx.AsyncClient(trust_env=False) as pool:
                    async with AsyncSandboxClient(
                        base_url=base_url,
                        api_key="test-key",
                        timeout=0.1,
                        http_client=pool,
                    ) as client:
                        with pytest.raises(SandboxAPIError) as error:
                            await client.templates.list()
                        return error

            error = asyncio.run(run())
        else:
            with httpx.Client(trust_env=False) as pool:
                with SandboxClient(
                    base_url=base_url, api_key="test-key", timeout=0.1, http_client=pool
                ) as client:
                    with pytest.raises(SandboxAPIError) as error:
                        client.templates.list()
        assert error.value.code == "REQUEST_TIMEOUT"
        assert not error.value.outcome_unknown
        assert len(requests) == 1
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
