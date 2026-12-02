import base64
import io
import json
import shlex
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest


def frame(value, flags=0):
    data = json.dumps(value).encode()
    return bytes([flags]) + struct.pack(">I", len(data)) + data


def process_output(text="DSH_WEB_TOKEN=login_token\n", exit_code=0):
    return (
        frame({"event": {"start": {"pid": 42}}})
        + frame(
            {"event": {"data": {"stdout": base64.b64encode(text.encode()).decode()}}}
        )
        + frame({"event": {"end": {"exited": True, "exitCode": exit_code}}})
        + frame({}, 2)
    )


def connection():
    return SimpleNamespace(
        domain="sandbox.example",
        envd_url="https://envd.example/",
        envd_access_token="envd-secret",
        traffic_access_token="traffic-secret",
    )


def test_envd_command_uses_framed_process_and_private_headers(monkeypatch):
    from dashscope.applications.agentstudio.sandbox import _bootstrap

    requests = []
    original = httpx.Client

    def reply(request):
        requests.append(request)
        return httpx.Response(200, content=process_output())

    monkeypatch.setattr(
        _bootstrap.httpx,
        "Client",
        lambda **kwargs: original(transport=httpx.MockTransport(reply)),
    )
    bootstrap = _bootstrap._Bootstrap("sandbox-1", connection())
    assert (
        bootstrap.command(
            ["/bin/sh", "-ec", 'printf "%s" "$1"', "label", "a; echo 'secret'"]
        )
        == "DSH_WEB_TOKEN=login_token\n"
    )
    request = requests[0]
    assert request.url.path == "/process.Process/Start"
    assert request.headers["x-access-token"] == "envd-secret"
    assert request.headers["authorization"] == "Basic dXNlcjo="
    assert request.headers["e2b-sandbox-id"] == "sandbox-1"
    assert request.headers["e2b-sandbox-port"] == "49983"
    assert request.headers["e2b-traffic-access-token"] == "traffic-secret"
    assert request.content[0] == 0
    assert struct.unpack(">I", request.content[1:5])[0] == len(request.content) - 5
    body = json.loads(request.content[5:])
    assert body["stdin"] is False
    assert body["process"]["cwd"] == "/home/user"
    assert shlex.split(body["process"]["args"][1])[1:] == [
        "/bin/sh",
        "-ec",
        'printf "%s" "$1"',
        "label",
        "a; echo 'secret'",
    ]


@pytest.mark.parametrize(
    "response",
    [
        b"\x00\x00",
        frame({"event": {"end": {"exited": True, "exitCode": 0}}}),
        process_output(exit_code=1),
        process_output() + frame({}),
        frame({"event": {"start": {"pid": 42}}})
        + frame({"event": {"data": {"stdout": "not base64"}}}),
        b'\x00\x00\x00\x00\x08{"x":1}x',
    ],
)
def test_envd_rejects_malformed_or_unconfirmed_process(response):
    from dashscope.applications.agentstudio.sandbox._bootstrap import _stdout

    with pytest.raises(OSError):
        _stdout(response)


def test_envd_bounded_response_and_errors_hide_endpoint(monkeypatch):
    from dashscope.applications.agentstudio.sandbox import _bootstrap

    original = httpx.Client
    monkeypatch.setattr(
        _bootstrap.httpx,
        "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, content=b"x" * (2 * 1024 * 1024 + 1)
                )
            )
        ),
    )
    with pytest.raises(OSError, match="size limit"):
        _bootstrap._Bootstrap("sandbox-1", connection()).command(["true"])
    monkeypatch.setattr(
        _bootstrap.httpx,
        "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(403, content=b"envd-secret")
            )
        ),
    )
    with pytest.raises(OSError) as error:
        _bootstrap._Bootstrap("sandbox-1", connection()).command(["true"])
    assert "envd-secret" not in str(error.value)
    assert "envd.example" not in str(error.value)


class RecordingBootstrap:
    def __init__(self, token):
        self.commands, self.files, self.token = [], {}, token

    def command(self, argv):
        self.commands.append(argv)
        return self.token

    def put_file(self, path, data):
        self.files[path] = data

    def put_json(self, path, data):
        self.files[path] = json.dumps(data).encode()


def test_dsh_model_credentials_are_private_and_missing_key_stays_absent():
    from dashscope.applications.agentstudio.sandbox._bootstrap import _Bootstrap

    recorder = RecordingBootstrap("DSH_WEB_TOKEN=web_token\n")
    assert (
        _Bootstrap.start_dsh(
            recorder,
            "8080-s.example",
            True,
            "https://model.example/v1",
            "qwen3.7-plus",
            "",
        )
        == "web_token"
    )
    assert set(recorder.files) == {"/home/user/.dsh/native-web-preview.json"}
    patch = json.loads(recorder.files["/home/user/.dsh/native-web-preview.json"])
    provider = patch[0]["config"]["providers"]["bailian-qwen"]
    assert provider["baseURL"] == "https://model.example/v1"
    assert provider["apiKeyEnv"] == "DASHSCOPE_API_KEY"
    recorder = RecordingBootstrap("DSH_WEB_TOKEN=web_token\n")
    _Bootstrap.start_dsh(
        recorder,
        "8080-s.example",
        True,
        "https://model.example/v1",
        "custom",
        "model-secret",
    )
    assert json.loads(recorder.files["/home/user/.dsh/.credentials.yaml"]) == {
        "version": 1,
        "refs": {"DASHSCOPE_API_KEY": "model-secret"},
    }
    assert "model-secret" not in json.dumps(recorder.commands)


@pytest.fixture
def local_dsh_model_files(tmp_path, monkeypatch):
    from dashscope.applications.agentstudio.sandbox import _bootstrap

    credentials = tmp_path / ".credentials.yaml"
    patch = tmp_path / "native-web-preview.json"
    monkeypatch.setattr(_bootstrap, "_DSH_CREDENTIALS", str(credentials))
    monkeypatch.setattr(_bootstrap, "_DSH_PATCH", str(patch))

    class LocalFiles(RecordingBootstrap):
        def command(self, argv):
            self.commands.append(argv)
            return subprocess.run(
                argv, check=True, capture_output=True, text=True
            ).stdout

        def put_json(self, path, data):
            super().put_json(path, data)
            Path(path).write_bytes(self.files[path])

    return _bootstrap, credentials, patch, LocalFiles("")


@pytest.mark.parametrize("already_exists", [False, True])
def test_dsh_model_setup_writes_private_regular_credentials(
    local_dsh_model_files, already_exists
):
    module, credentials, patch, bootstrap = local_dsh_model_files
    if already_exists:
        credentials.write_text("existing credentials")
        credentials.chmod(0o644)
    module._configure_dsh_model(
        bootstrap, "https://model.example/v1", "qwen3.7-plus", "model-secret"
    )
    assert json.loads(credentials.read_text()) == {
        "version": 1,
        "refs": {"DASHSCOPE_API_KEY": "model-secret"},
    }
    assert credentials.stat().st_mode & 0o777 == 0o600
    assert patch.stat().st_mode & 0o777 == 0o600
    assert "model-secret" not in json.dumps(bootstrap.commands)


@pytest.mark.parametrize("file_kind", ["symlink", "dangling-symlink", "directory"])
def test_dsh_model_setup_rejects_non_regular_credentials(
    local_dsh_model_files, file_kind
):
    module, credentials, patch, bootstrap = local_dsh_model_files
    if file_kind in ("symlink", "dangling-symlink"):
        target = credentials.with_name("original.credentials")
        if file_kind == "symlink":
            target.write_text("original credentials")
        credentials.symlink_to(target)
    else:
        credentials.mkdir()
        credentials.chmod(0o755)
    with pytest.raises(subprocess.CalledProcessError):
        module._configure_dsh_model(
            bootstrap, "https://model.example/v1", "qwen3.7-plus", "model-secret"
        )
    assert bootstrap.files == {}
    if file_kind in ("symlink", "dangling-symlink"):
        assert credentials.is_symlink()
        if file_kind == "symlink":
            assert target.read_text() == "original credentials"
        else:
            assert not target.exists()
    else:
        assert credentials.is_dir()
        assert credentials.stat().st_mode & 0o777 == 0o755


def test_dsh_model_setup_preserves_an_existing_patch(local_dsh_model_files):
    module, credentials, patch, bootstrap = local_dsh_model_files
    credentials.write_text("existing credentials")
    patch.write_text("existing patch")
    with pytest.raises(subprocess.CalledProcessError):
        module._configure_dsh_model(
            bootstrap, "https://model.example/v1", "qwen3.7-plus", "model-secret"
        )
    assert credentials.read_text() == "existing credentials"
    assert patch.read_text() == "existing patch"
    assert bootstrap.files == {}


def test_dsh_model_setup_without_key_preserves_credentials(local_dsh_model_files):
    module, credentials, patch, bootstrap = local_dsh_model_files
    credentials.write_text("existing credentials")
    credentials.chmod(0o640)
    module._configure_dsh_model(
        bootstrap, "https://model.example/v1", "qwen3.7-plus", ""
    )
    assert credentials.read_text() == "existing credentials"
    assert credentials.stat().st_mode & 0o777 == 0o640
    assert patch.stat().st_mode & 0o777 == 0o600


def test_openclaw_config_keeps_device_auth_and_file_secret():
    from dashscope.applications.agentstudio.sandbox._bootstrap import _start_openclaw

    recorder = RecordingBootstrap("OPENCLAW_WEB_TOKEN=gateway_token\n")
    assert (
        _start_openclaw(
            recorder,
            "https://18789-s.example",
            True,
            "https://model.example/v1",
            "custom",
            "model-secret",
            "anthropic-messages",
        )
        == "gateway_token"
    )
    patch = json.loads(
        next(data for name, data in recorder.files.items() if "/patch-" in name)
    )
    assert (
        recorder.files["/home/user/.openclaw/sdk-web-preview/model.key"]
        == b"model-secret"
    )
    assert patch["models"]["providers"]["bailian-qwen"]["apiKey"] == {
        "source": "file",
        "provider": "sdkwebmodel",
        "id": "value",
    }
    assert patch["models"]["providers"]["bailian-qwen"]["api"] == "anthropic-messages"
    assert patch["gateway"]["controlUi"] == {
        "enabled": True,
        "basePath": "",
        "allowInsecureAuth": False,
        "dangerouslyDisableDeviceAuth": False,
        "dangerouslyAllowHostHeaderOriginFallback": False,
        "allowedOrigins": ["https://18789-s.example"],
    }
    assert "model-secret" not in json.dumps(patch)
    assert "model-secret" not in json.dumps(recorder.commands)


def test_borrowed_bootstrap_does_not_write_model_settings():
    from dashscope.applications.agentstudio.sandbox._bootstrap import (
        _Bootstrap,
        _start_openclaw,
    )

    recorder = RecordingBootstrap("DSH_WEB_TOKEN=web_token\n")
    _Bootstrap.start_dsh(recorder, "host", False, "", "", "")
    assert recorder.files == {}
    recorder = RecordingBootstrap("OPENCLAW_WEB_TOKEN=web_token\n")
    _start_openclaw(recorder, "https://host", False, "", "", "", "")
    patch = json.loads(next(iter(recorder.files.values())))
    assert "models" not in patch and "secrets" not in patch


def test_pairing_id_validated_before_remote_command():
    from dashscope.applications.agentstudio.sandbox._bootstrap import _approve_pairing

    recorder = RecordingBootstrap("")
    with pytest.raises(OSError):
        _approve_pairing(recorder, "not-a-uuid; echo token")
    assert recorder.commands == []
    _approve_pairing(recorder, "12345678-1234-1234-1234-123456789abc")
    assert recorder.commands[-1][-1] == "12345678-1234-1234-1234-123456789abc"


def test_options_do_not_reveal_key_or_allow_model_without_endpoint():
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.web_ui import (
        WebUiOptions,
        _validate,
    )

    options = WebUiOptions(model_api_key="model-secret")
    assert "model-secret" not in repr(options)
    with pytest.raises(ValueError, match="model_base_url"):
        _validate(OfficialImage.DEEPSEEK_HARNESS, options)
    with pytest.raises(ValueError):
        _validate(
            OfficialImage.DEEPSEEK_HARNESS,
            WebUiOptions(sandbox_id="s", model_base_url="https://model.example"),
        )
    validated = _validate(
        OfficialImage.OPENCLAW, WebUiOptions(model_base_url="https://model.example/v1")
    )
    assert validated.model_id == "qwen3.7-plus"
    assert validated.model_api_key is None


class FakePlatform:
    base_url = "https://platform.example"
    api_key = "platform-secret"
    timeout = 30.0
    poll_interval = 0.01

    def __init__(self, fail_connect=False, release_fails=False):
        self._closed = False
        self._closing = False
        self._client = SimpleNamespace(is_closed=False)
        self.calls, self.subscriptions = [], set()
        self.fail_connect, self.release_fails = fail_connect, release_fails

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs.get("json")))
        if path.endswith("/template-config"):
            return {
                "images": [],
                "resource_configs": [],
                "default_compute": {"cpu": 2, "memory_mib": 4096},
            }
        if "/images/" in path:
            return {
                "imageName": path.rsplit("/", 1)[-1],
                "imageUrl": "registry.example/native:v8",
            }
        if path.endswith("/v3/templates"):
            return {
                "templateID": "template-new",
                "templateName": "preview",
                "buildID": "build-1",
            }
        if path.endswith("/status"):
            return {
                "templateID": "template-new",
                "buildID": "build-1",
                "status": "READY",
            }
        if path.endswith("/connect") and self.fail_connect:
            raise OSError("network unavailable")
        if path.endswith("/sandboxes") or path.endswith("/connect"):
            return {
                "sandboxID": "sandbox-1",
                "templateID": "template-new",
                "domain": "sandbox.example",
                "envdUrl": "https://envd.example/",
                "envdAccessToken": "envd-secret",
            }
        if method == "DELETE" and "/sandboxes/" in path and self.release_fails:
            raise RuntimeError("release unavailable")
        if method == "DELETE":
            return None
        raise AssertionError((method, path))

    def register(self, subscription):
        self.subscriptions.add(subscription)

    def unregister(self, subscription):
        self.subscriptions.discard(subscription)


def prepare_local_preview(monkeypatch):
    from dashscope.applications.agentstudio.sandbox import web_ui as _web_ui

    monkeypatch.setattr(_web_ui, "_check_node", lambda: None)
    monkeypatch.setattr(
        _web_ui._bootstrap, "prepare", lambda *args: SimpleNamespace(openclaw=False)
    )
    monkeypatch.setattr(
        _web_ui._Resources,
        "start_proxy",
        lambda *args: "http://127.0.0.1:12345/__preview/entry",
    )
    return _web_ui


@pytest.mark.parametrize(
    "image_name,options,expected",
    [
        ("openclaw", None, True),
        ("openclaw", {}, True),
        ("openclaw", {"auto_pair_openclaw": False}, False),
        ("openclaw", {"auto_pair_openclaw": True}, True),
        ("deepseek-harness", None, False),
    ],
    ids=["default", "default-options", "disabled", "enabled", "dsh"],
)
def test_web_ui_pairing_defaults_and_explicit_override(
    monkeypatch, image_name, options, expected
):
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient

    web_ui = prepare_local_preview(monkeypatch)
    monkeypatch.setattr(
        web_ui._bootstrap,
        "prepare",
        lambda *args: SimpleNamespace(openclaw=image_name == "openclaw"),
    )
    approvals = []

    def start_proxy(self, route, auto_pair):
        approvals.append(auto_pair)
        return "http://127.0.0.1:12345/__preview/entry"

    monkeypatch.setattr(web_ui._Resources, "start_proxy", start_proxy)
    platform = FakePlatform()
    preview = web_ui.open_web_ui(
        SandboxesClient(platform),
        platform,
        OfficialImage(image_name),
        None if options is None else web_ui.WebUiOptions(**options),
    )
    try:
        assert approvals == [expected]
    finally:
        preview.close()


def test_fresh_preview_resolves_directory_and_releases_only_owned_resources(
    monkeypatch,
):
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient

    web_ui = prepare_local_preview(monkeypatch)
    platform = FakePlatform()
    preview = web_ui.open_web_ui(
        SandboxesClient(platform), platform, OfficialImage.DEEPSEEK_HARNESS
    )
    assert preview.sandbox_id == "sandbox-1"
    assert preview.template_id == "template-new"
    assert preview in platform.subscriptions
    create = next(
        body for method, path, body in platform.calls if path.endswith("/v3/templates")
    )
    assert create["fromImage"] == "registry.example/native:v8"
    assert create["cpuCount"] == 2 and create["memoryMB"] == 4096
    sandbox = next(
        body
        for method, path, body in platform.calls
        if method == "POST" and path.endswith("/sandboxes")
    )
    assert sandbox == {
        "templateID": "template-new",
        "timeout": 3600,
        "metadata": {"purpose": "deepseek-harness-native-web-preview"},
        "secure": True,
    }
    preview.close()
    preview.close()
    deletes = [path for method, path, body in platform.calls if method == "DELETE"]
    assert deletes == [
        "/api/v1/agentstudio/sandbox/sandboxes/sandbox-1",
        "/api/v1/agentstudio/sandbox/templates/template-new",
    ]
    assert platform.subscriptions == set()
    assert "/__preview/" not in repr(preview)


@pytest.mark.parametrize("image_name", ["deepseek-harness", "openclaw"])
@pytest.mark.parametrize(
    "model_options,expected_model",
    [
        (
            {
                "model_base_url": "https://model.example/v1",
                "model_id": "qwen3.7-plus",
                "model_api_key": "model-secret",
            },
            {
                "baseUrl": "https://model.example/v1",
                "modelName": "qwen3.7-plus",
                "apiKey": "model-secret",
            },
        ),
        (
            {"model_base_url": "https://model.example/v1"},
            {"baseUrl": "https://model.example/v1", "modelName": "qwen3.7-plus"},
        ),
        (
            {
                "model_base_url": "https://model.example/v1",
                "model_id": "qwen3.7-plus",
                "model_api_key": "  ",
            },
            {"baseUrl": "https://model.example/v1", "modelName": "qwen3.7-plus"},
        ),
        ({}, None),
    ],
    ids=["explicit-model", "url-only-default", "empty-key", "image-defaults"],
)
def test_fresh_preview_uses_same_model_for_template_and_instance(
    monkeypatch, image_name, model_options, expected_model
):
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient

    web_ui = prepare_local_preview(monkeypatch)
    prepared = []

    def prepare(*args):
        prepared.append(args)
        return SimpleNamespace(openclaw=image_name == "openclaw")

    monkeypatch.setattr(web_ui._bootstrap, "prepare", prepare)
    platform = FakePlatform()
    with web_ui.open_web_ui(
        SandboxesClient(platform),
        platform,
        OfficialImage(image_name),
        web_ui.WebUiOptions(**model_options),
    ):
        create = next(
            body
            for method, path, body in platform.calls
            if path.endswith("/v3/templates")
        )
        if expected_model is None:
            assert "modelConfig" not in create
            assert prepared[0][4:7] == ("", "", "")
        else:
            assert create["modelConfig"] == expected_model
            assert prepared[0][4:7] == (
                expected_model["baseUrl"],
                expected_model["modelName"],
                expected_model.get("apiKey", ""),
            )


@pytest.mark.parametrize(
    "options,deletes",
    [
        ({"sandbox_id": "sandbox-1"}, []),
        (
            {"ready_template_id": "template-new"},
            ["/api/v1/agentstudio/sandbox/sandboxes/sandbox-1"],
        ),
        (
            {
                "ready_template_id": "template-new",
                "model_base_url": "https://model.example/v1",
                "model_id": "qwen3.7-plus",
            },
            ["/api/v1/agentstudio/sandbox/sandboxes/sandbox-1"],
        ),
    ],
)
def test_reuse_preserves_borrowed_resources(monkeypatch, options, deletes):
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient

    web_ui = prepare_local_preview(monkeypatch)
    platform = FakePlatform()
    with web_ui.open_web_ui(
        SandboxesClient(platform),
        platform,
        OfficialImage.DEEPSEEK_HARNESS,
        web_ui.WebUiOptions(**options),
    ):
        pass
    assert [
        path for method, path, body in platform.calls if method == "DELETE"
    ] == deletes
    assert not any(
        "/template-config" in path or "/images/" in path or "/v3/templates" in path
        for method, path, body in platform.calls
    )
    assert not any(
        method in ("POST", "PUT", "PATCH") and "/templates/" in path
        for method, path, body in platform.calls
    )


def test_connect_failure_still_releases_new_sandbox_and_template(monkeypatch):
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient
    from dashscope.applications.agentstudio.sandbox.exceptions import SandboxAPIError

    web_ui = prepare_local_preview(monkeypatch)
    platform = FakePlatform(fail_connect=True, release_fails=True)
    with pytest.raises(SandboxAPIError, match="native Web UI"):
        web_ui.open_web_ui(
            SandboxesClient(platform), platform, OfficialImage.DEEPSEEK_HARNESS
        )
    assert [path for method, path, body in platform.calls if method == "DELETE"] == [
        "/api/v1/agentstudio/sandbox/sandboxes/sandbox-1",
        "/api/v1/agentstudio/sandbox/templates/template-new",
    ]


def test_ready_template_mismatch_preserves_existing_sandbox(monkeypatch):
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient

    web_ui = prepare_local_preview(monkeypatch)
    platform = FakePlatform()
    with pytest.raises(ValueError, match="ready_template_id"):
        web_ui.open_web_ui(
            SandboxesClient(platform),
            platform,
            OfficialImage.DEEPSEEK_HARNESS,
            web_ui.WebUiOptions(sandbox_id="sandbox-1", ready_template_id="wrong"),
        )
    assert not any(method == "DELETE" for method, path, body in platform.calls)


def test_local_proxy_real_node_uses_private_stdin_and_one_time_cookie():
    import shutil
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from dashscope.applications.agentstudio.sandbox._bootstrap import _Route
    from dashscope.applications.agentstudio.sandbox.web_ui import (
        _Resources,
        _check_node,
    )

    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    try:
        _check_node()
    except Exception:
        pytest.skip("Node.js --use-system-ca support is unavailable")
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(
                (
                    self.path,
                    self.headers.get("cookie"),
                    self.headers.get("x-access-token"),
                )
            )
            if self.path == "/?token=native-secret":
                self.send_response(303)
                self.send_header("Set-Cookie", "dsh=native-cookie; HttpOnly")
                self.send_header("Location", "/")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<html>native preview</html>")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    resources = _Resources(SimpleNamespace(), FakePlatform())
    try:
        address = resources.start_proxy(
            _Route(
                "http://127.0.0.1:" + str(server.server_port) + "/",
                "native-secret",
                {"x-access-token": "envd-secret"},
                False,
                None,
            ),
            False,
        )
        script = resources.script
        proxy = resources.proxy
        assert "native-secret" not in open(script).read()
        assert "native-secret" not in repr(proxy.args)
        origin = address.split("/__preview/")[0]
        with httpx.Client(trust_env=False) as browser:
            assert browser.get(origin).status_code == 403
            entry = browser.get(address)
            assert entry.status_code == 303
            assert "native-secret" not in entry.headers.get("set-cookie", "")
            assert browser.get(origin).text == "<html>native preview</html>"
            assert browser.get(address).status_code != 303
        assert seen[0] == ("/?token=native-secret", None, "envd-secret")
        assert seen[1][1:] == ("dsh=native-cookie", "envd-secret")
    finally:
        resources.close()
        server.shutdown()
        server.server_close()
    assert proxy.poll() is not None
    assert not __import__("os").path.exists(script)


def test_client_context_closes_preview_before_pool_and_releases_owned_resources(
    monkeypatch,
):
    from dashscope.applications.agentstudio.sandbox.client import SandboxClient
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage

    prepare_local_preview(monkeypatch)
    platform = FakePlatform()

    def reply(request):
        body = json.loads(request.content) if request.content else None
        result = platform.request(request.method, request.url.path, json=body)
        if request.url.path.endswith("/template-config"):
            result = {"data": result}
        return httpx.Response(200, json=result)

    with httpx.Client(transport=httpx.MockTransport(reply)) as pool:
        with SandboxClient(
            base_url="https://platform.example",
            api_key="platform-secret",
            http_client=pool,
        ) as client:
            preview = client.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
        assert not pool.is_closed
        assert preview._resources._closed
    assert [path for method, path, body in platform.calls if method == "DELETE"] == [
        "/api/v1/agentstudio/sandbox/sandboxes/sandbox-1",
        "/api/v1/agentstudio/sandbox/templates/template-new",
    ]


def test_proxy_start_failure_kills_child_and_removes_script(monkeypatch):
    from dashscope.applications.agentstudio.sandbox import web_ui as _web_ui
    from dashscope.applications.agentstudio.sandbox._bootstrap import _Route
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage
    from dashscope.applications.agentstudio.sandbox.sandboxes import SandboxesClient
    from dashscope.applications.agentstudio.sandbox.exceptions import SandboxAPIError

    monkeypatch.setattr(_web_ui, "_check_node", lambda: None)
    route = _Route("https://upstream.example/", "login-secret", {}, False, None)
    monkeypatch.setattr(_web_ui._bootstrap, "prepare", lambda *args: route)
    children = []

    class Child:
        def __init__(self, args, **kwargs):
            self.args, self.stdin, self.stdout, self.killed = (
                args,
                io.BytesIO(),
                io.BytesIO(b"https://outside.example/\n"),
                False,
            )
            children.append(self)

        def poll(self):
            return -9 if self.killed else None

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(_web_ui.subprocess, "Popen", Child)
    platform = FakePlatform()
    with pytest.raises(SandboxAPIError, match="native Web UI"):
        _web_ui.open_web_ui(
            SandboxesClient(platform), platform, OfficialImage.DEEPSEEK_HARNESS
        )
    assert children[0].killed
    assert not __import__("os").path.exists(children[0].args[2])
    assert len([1 for method, path, body in platform.calls if method == "DELETE"]) == 2


@pytest.mark.parametrize("cancel", [False, True])
def test_async_preview_owns_sync_client_and_cleans_after_cancellation(
    monkeypatch, cancel
):
    import asyncio
    import threading
    from dashscope.applications.agentstudio.sandbox import client as _client
    from dashscope.applications.agentstudio.sandbox.models import OfficialImage

    web_ui = prepare_local_preview(monkeypatch)
    platform = FakePlatform()

    def reply(request):
        result = platform.request(
            request.method,
            request.url.path,
            json=json.loads(request.content) if request.content else None,
        )
        return httpx.Response(
            200,
            json=(
                {"data": result}
                if request.url.path.endswith("/template-config")
                else result
            ),
        )

    original = _client.SandboxClient
    owned = []
    with httpx.Client(transport=httpx.MockTransport(reply)) as pool:

        def create(**kwargs):
            client = original(**kwargs, http_client=pool)
            owned.append(client)
            return client

        monkeypatch.setattr(_client, "SandboxClient", create)
        started, proceed = threading.Event(), threading.Event()

        def ready(*args):
            started.set()
            assert proceed.wait(5)
            return "http://127.0.0.1:12345/__preview/entry"

        monkeypatch.setattr(web_ui._Resources, "start_proxy", ready)

        async def exercise():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: pytest.fail(
                        "Async HTTP pool crossed into native setup"
                    )
                )
            ) as async_pool:
                async with _client.AsyncSandboxClient(
                    base_url="https://platform.example",
                    api_key="platform-secret",
                    http_client=async_pool,
                ) as client:
                    pending = asyncio.create_task(
                        client.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
                    )
                    assert await asyncio.to_thread(started.wait, 5)
                    if cancel:
                        pending.cancel()
                    proceed.set()
                    if cancel:
                        with pytest.raises(asyncio.CancelledError):
                            await pending
                    else:
                        preview = await pending
                        assert preview._resources.owned_client is owned[0]
                        assert not owned[0]._transport._closed
                        async with preview:
                            pass
                    assert owned[0]._transport._closed
                    assert not client._transport._subscriptions
                    assert not async_pool.is_closed

        asyncio.run(exercise())
    assert len([1 for method, path, body in platform.calls if method == "DELETE"]) == 2


def test_web_ui_requires_explicit_supported_image_enum():
    from dashscope.applications.agentstudio.sandbox.web_ui import (
        WebUiOptions,
        _validate,
    )

    with pytest.raises(ValueError, match="image"):
        _validate("deepseek-harness", WebUiOptions())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("lifecycle", ["closed", "closing"])
def test_web_ui_does_not_start_setup_after_client_shutdown(
    monkeypatch, asynchronous, lifecycle
):
    import asyncio
    from dashscope.applications.agentstudio.sandbox import (
        AsyncSandboxClient,
        OfficialImage,
        SandboxClient,
        client as _client,
        web_ui as _web_ui,
    )

    requests = []

    def handle(request):
        requests.append(request)
        raise AssertionError("Shutdown client must not provision resources")

    def reject_node_check():
        raise AssertionError("Shutdown client must not check Node")

    def reject_owned_client(**kwargs):
        raise AssertionError("Shutdown client must not create a worker HTTP pool")

    monkeypatch.setattr(_web_ui, "_check_node", reject_node_check)
    if not asynchronous:
        pool = httpx.Client(transport=httpx.MockTransport(handle))
        client = SandboxClient(
            base_url="https://unit.test", api_key="key", http_client=pool
        )
        try:
            if lifecycle == "closed":
                client.close()
            else:
                client._transport._take_subscriptions()
            with pytest.raises(ValueError, match="Sandbox client is closed"):
                client.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
            assert not requests
        finally:
            client._transport._closing = False
            client.close()
            pool.close()
        return

    async def run():
        pool = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        client = AsyncSandboxClient(
            base_url="https://unit.test", api_key="key", http_client=pool
        )
        monkeypatch.setattr(_client, "SandboxClient", reject_owned_client)
        try:
            if lifecycle == "closed":
                await client.aclose()
            else:
                client._transport._take_subscriptions()
            with pytest.raises(ValueError, match="Sandbox client is closed"):
                await client.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
            assert not requests
        finally:
            client._transport._closing = False
            await client.aclose()
            await pool.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("entry", ["closed_root", "closed_borrowed_pool"])
def test_web_ui_rejects_a_closed_underlying_pool_before_native_setup(
    monkeypatch,
    asynchronous,
    entry,
):
    import asyncio
    from dashscope import AsyncClient, Client
    from dashscope.applications.agentstudio.sandbox import (
        AsyncSandboxClient,
        OfficialImage,
        SandboxClient,
        client as _client,
        web_ui as _web_ui,
    )

    requests = []

    def handle(request):
        requests.append(request)
        raise AssertionError("Closed HTTP pool must not provision remote resources")

    def reject_setup():
        raise AssertionError("Closed HTTP pool must not check Node")

    def reject_worker(**kwargs):
        raise AssertionError("Closed HTTP pool must not create a worker HTTP client")

    monkeypatch.setattr(_web_ui, "_check_node", reject_setup)
    if not asynchronous:
        pool = httpx.Client(transport=httpx.MockTransport(handle))
        if entry == "closed_root":
            monkeypatch.setattr(httpx, "Client", lambda **kwargs: pool)
            client = Client(base_url="https://unit.test/api/v1", api_key="key")
            assert client.transport._owns_client
            client.close()
            sandbox = client.agentstudio.sandbox
        else:
            client = SandboxClient(
                base_url="https://unit.test", api_key="key", http_client=pool
            )
            pool.close()
            sandbox = client
        try:
            with pytest.raises(ValueError, match="Sandbox client is closed"):
                sandbox.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
            assert not requests
        finally:
            client.close()
            pool.close()
        return

    async def run():
        pool = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        if entry == "closed_root":
            monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: pool)
            client = AsyncClient(base_url="https://unit.test/api/v1", api_key="key")
            assert client.transport._owns_client
            await client.aclose()
            sandbox = client.agentstudio.sandbox
        else:
            client = AsyncSandboxClient(
                base_url="https://unit.test", api_key="key", http_client=pool
            )
            await pool.aclose()
            sandbox = client
        monkeypatch.setattr(_client, "SandboxClient", reject_worker)
        try:
            with pytest.raises(ValueError, match="Sandbox client is closed"):
                await sandbox.sandboxes.open_web_ui(OfficialImage.DEEPSEEK_HARNESS)
            assert not requests
        finally:
            await client.aclose()
            await pool.aclose()

    asyncio.run(run())


@pytest.fixture
def openclaw_preview():
    """Run the bundled proxy against a local Gateway with no cloud credentials."""
    import hashlib
    import shutil
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from dashscope.applications.agentstudio.sandbox._bootstrap import _Route
    from dashscope.applications.agentstudio.sandbox.web_ui import (
        _Resources,
        _check_node,
    )

    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    try:
        _check_node()
    except Exception:
        pytest.skip("Node.js --use-system-ca support is unavailable")

    running = []

    def start(auto_pair=False, reason="not-paired", approval_succeeds=True):
        state = SimpleNamespace(requests=[], approvals=[], connections=0)

        class PairingBootstrap:
            def command(self, argv):
                state.approvals.append(argv)
                if not approval_succeeds:
                    raise OSError("Pairing denied by the Gateway")
                return ""

        class Gateway(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def record(self):
                state.requests.append(
                    (
                        self.path,
                        {key.lower(): value for key, value in self.headers.items()},
                    )
                )

            def do_HEAD(self):
                self.do_GET()

            def do_POST(self):
                self.do_GET()

            def do_GET(self):
                self.record()
                if self.headers.get("upgrade", "").lower() == "websocket":
                    self.websocket()
                    return
                avatar = self.path == "/avatar/main?meta=1"
                status = 200
                if avatar and self.headers.get("authorization") not in (
                    "Bearer device-secret",
                    "Bearer gateway-secret",
                ):
                    status = 401
                self.send_response(status)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Disposition", "attachment")
                self.send_header("Set-Cookie", "gateway=private-cookie")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(b"<main>OpenClaw</main>")

            def websocket(self):
                accept = hashlib.sha1(
                    (
                        self.headers["sec-websocket-key"]
                        + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
                    ).encode()
                ).digest()
                self.send_response(101)
                self.send_header("Connection", "Upgrade")
                self.send_header("Upgrade", "websocket")
                self.send_header(
                    "Sec-WebSocket-Accept", base64.b64encode(accept).decode()
                )
                self.end_headers()
                self.connection.settimeout(5)
                state.connections += 1
                current = state.connections
                self.send_text({"type": "event", "event": "connect.challenge"})
                try:
                    opcode, _ = self.read_packet()
                    if opcode != 1:
                        return
                    if current > 1:
                        reply = {
                            "type": "res",
                            "id": "browser-connect",
                            "ok": True,
                            "payload": {"type": "hello-ok"},
                        }
                    else:
                        reply = {
                            "type": "res",
                            "id": "browser-connect",
                            "ok": False,
                            "error": {
                                "code": "NOT_PAIRED",
                                "details": {
                                    "code": "PAIRING_REQUIRED",
                                    "reason": reason,
                                    "requestedRole": "operator",
                                    "requestId": "12345678-1234-1234-1234-123456789abc",
                                },
                            },
                        }
                    # Gateway messages may span multiple TCP reads.
                    self.send_text(reply, fragmented=True)
                    opcode, payload = self.read_packet()
                    if opcode == 8:
                        self.connection.sendall(bytes([0x88, len(payload)]) + payload)
                except (OSError, EOFError):
                    pass

            def send_text(self, value, fragmented=False):
                data = json.dumps(value).encode()
                header = (
                    bytes([0x81, len(data)])
                    if len(data) < 126
                    else b"\x81\x7e" + struct.pack(">H", len(data))
                )
                packet = header + data
                if fragmented:
                    self.connection.sendall(packet[:3])
                    self.connection.sendall(packet[3:])
                else:
                    self.connection.sendall(packet)

            def read_packet(self):
                header = self.rfile.read(2)
                if len(header) != 2:
                    raise EOFError()
                length = header[1] & 127
                if length == 126:
                    length = struct.unpack(">H", self.rfile.read(2))[0]
                mask = self.rfile.read(4) if header[1] & 128 else None
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise EOFError()
                if mask:
                    payload = bytes(
                        value ^ mask[index % 4] for index, value in enumerate(payload)
                    )
                return header[0] & 15, payload

        server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        )
        thread.start()
        resources = _Resources(SimpleNamespace(), FakePlatform())
        running.append((resources, server, thread))
        state.upstream = "http://127.0.0.1:" + str(server.server_port)
        address = resources.start_proxy(
            _Route(
                state.upstream + "/",
                "gateway-secret",
                {
                    "x-access-token": "fc-envd-secret",
                    "e2b-traffic-access-token": "fc-traffic-secret",
                    "e2b-sandbox-id": "sandbox-test",
                    "e2b-sandbox-port": "18789",
                },
                True,
                PairingBootstrap(),
            ),
            auto_pair,
        )
        state.origin = address.split("/__preview/")[0]
        state.entry = address
        return state

    try:
        yield start
    finally:
        for resources, server, thread in reversed(running):
            try:
                resources.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


@contextmanager
def _open_preview_browser(state):
    with httpx.Client(trust_env=False, timeout=3) as browser:
        opened = browser.get(state.entry)
        assert opened.status_code == 303
        assert opened.headers["location"] == "/#token=gateway-secret"
        assert "gateway-secret" not in opened.headers["set-cookie"]
        yield browser


def _connect_preview_socket(state, browser, origin=None, headers=None):
    import websocket

    return websocket.create_connection(
        state.origin.replace("http://", "ws://") + "/",
        timeout=3,
        origin=origin or state.origin,
        cookie="; ".join(key + "=" + value for key, value in browser.cookies.items()),
        header=headers,
        http_no_proxy=["127.0.0.1"],
    )


@pytest.mark.parametrize(
    "enabled,reason,approval_succeeds",
    [
        (True, "not-paired", True),
        (True, "not-paired", False),
        (False, "not-paired", False),
        (True, "scope-upgrade", False),
    ],
)
def test_openclaw_pairs_only_the_authorized_browser_request(
    openclaw_preview, enabled, reason, approval_succeeds
):
    import websocket

    state = openclaw_preview(enabled, reason, approval_succeeds)
    with _open_preview_browser(state) as browser:
        socket = _connect_preview_socket(state, browser)
        try:
            assert json.loads(socket.recv())["event"] == "connect.challenge"
            socket.send('{"type":"req","id":"browser-connect","method":"connect"}')
            if enabled and reason == "not-paired":
                if not approval_succeeds:
                    refusal = json.loads(socket.recv())
                    assert refusal["error"]["details"]["reason"] == "not-paired"
                opcode, payload = socket.recv_data(control_frame=True)
                assert opcode == websocket.ABNF.OPCODE_CLOSE
                assert struct.unpack(">H", payload[:2])[0] == (
                    1012 if approval_succeeds else 1008
                )
                assert len(state.approvals) == 1
                assert state.approvals[0][-1] == "12345678-1234-1234-1234-123456789abc"
            else:
                refusal = json.loads(socket.recv())
                assert refusal["error"]["details"]["reason"] == reason
                assert state.approvals == []
        finally:
            socket.close()
        if approval_succeeds:
            reconnected = _connect_preview_socket(state, browser)
            try:
                assert json.loads(reconnected.recv())["event"] == "connect.challenge"
                reconnected.send(
                    '{"type":"req","id":"browser-connect","method":"connect"}'
                )
                assert json.loads(reconnected.recv())["payload"]["type"] == "hello-ok"
                assert len(state.approvals) == 1
            finally:
                reconnected.close()


@pytest.mark.parametrize(
    "method,path,authorization,status,forwarded",
    [
        (
            "GET",
            "/avatar/main?meta=1",
            "Bearer device-secret",
            200,
            "Bearer device-secret",
        ),
        (
            "HEAD",
            "/avatar/main?meta=1",
            "Bearer device-secret",
            200,
            "Bearer device-secret",
        ),
        (
            "GET",
            "/avatar/main?meta=1",
            "Bearer gateway-secret",
            200,
            "Bearer gateway-secret",
        ),
        ("GET", "/avatar/main?meta=1", "Bearer invalid", 401, "Bearer invalid"),
        ("GET", "/avatar/main?meta=1", "Basic device-secret", 401, None),
        ("POST", "/avatar/main?meta=1", "Bearer device-secret", 401, None),
        ("GET", "/avatar/main/extra", "Bearer device-secret", 200, None),
        ("GET", "/", "Bearer device-secret", 200, None),
        ("GET", "/", "Bearer gateway-secret", 200, "Bearer gateway-secret"),
    ],
)
def test_openclaw_forwards_device_bearer_only_for_avatar_reads(
    openclaw_preview, method, path, authorization, status, forwarded
):
    state = openclaw_preview()
    with _open_preview_browser(state) as browser:
        response = browser.request(
            method, state.origin + path, headers={"Authorization": authorization}
        )
        assert response.status_code == status
        assert state.requests[-1][1].get("authorization") == forwarded
        assert "set-cookie" not in response.headers
        assert "content-disposition" not in response.headers
        assert response.headers["cache-control"] == "no-store"
        before = len(state.requests)
        with httpx.Client(trust_env=False, timeout=3) as unauthenticated:
            assert (
                unauthenticated.get(
                    state.origin + path, headers={"Authorization": authorization}
                ).status_code
                == 403
            )
        assert len(state.requests) == before


def test_openclaw_isolates_browser_origin_and_private_headers(openclaw_preview):
    import websocket

    state = openclaw_preview()
    spoofed = {
        "Origin": state.origin,
        "Referer": state.origin + "/?token=browser-secret",
        "Forwarded": "for=untrusted",
        "X-Forwarded-For": "untrusted",
        "X-Forwarded-Host": "untrusted.example",
        "X-Access-Token": "browser-envd-secret",
        "E2B-Traffic-Access-Token": "browser-traffic-secret",
        "E2B-Sandbox-Id": "browser-sandbox",
        "E2B-Sandbox-Port": "1",
        "Proxy-Authorization": "Bearer browser-proxy-secret",
        "Authorization": "Bearer device-secret",
    }
    with _open_preview_browser(state) as browser:
        assert browser.get(state.origin, headers=spoofed).status_code == 200
        path, forwarded = state.requests[-1]
        assert path == "/"
        assert forwarded["origin"] == state.upstream
        assert forwarded["x-access-token"] == "fc-envd-secret"
        assert forwarded["e2b-traffic-access-token"] == "fc-traffic-secret"
        assert forwarded["e2b-sandbox-id"] == "sandbox-test"
        assert forwarded["e2b-sandbox-port"] == "18789"
        for name in (
            "cookie",
            "authorization",
            "proxy-authorization",
            "referer",
            "forwarded",
        ):
            assert name not in forwarded
        assert not any(name.startswith("x-forwarded-") for name in forwarded)
        before = len(state.requests)
        for headers in (
            {"Origin": "http://unrelated.example"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Host": "unrelated.example"},
        ):
            assert browser.get(state.origin, headers=headers).status_code == 403
        assert len(state.requests) == before
        with pytest.raises(websocket.WebSocketBadStatusException) as denied:
            _connect_preview_socket(state, browser, origin="http://unrelated.example")
        assert denied.value.status_code == 403
        assert len(state.requests) == before
        socket = _connect_preview_socket(
            state,
            browser,
            headers={key: value for key, value in spoofed.items() if key != "Origin"},
        )
        try:
            assert json.loads(socket.recv())["event"] == "connect.challenge"
            forwarded = state.requests[-1][1]
            assert forwarded["origin"] == state.upstream
            assert forwarded["x-access-token"] == "fc-envd-secret"
            assert forwarded["e2b-traffic-access-token"] == "fc-traffic-secret"
            assert "cookie" not in forwarded
            assert "authorization" not in forwarded
            assert "referer" not in forwarded
            assert "proxy-authorization" not in forwarded
            assert "forwarded" not in forwarded
            assert not any(name.startswith("x-forwarded-") for name in forwarded)
        finally:
            socket.close()
