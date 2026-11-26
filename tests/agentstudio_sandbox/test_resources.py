"""Ordinary sandbox boundaries, template resolution, and file transfer behavior."""

import asyncio
import importlib
import json

import httpx
import pytest

PREFIX = "/api/v1/agentstudio/sandbox"
FILES = "/api/v1/agentstudio/files"


def modules():
    base = "dashscope.applications.agentstudio.sandbox."
    return tuple(
        importlib.import_module(base + name)
        for name in (
            "models",
            "transport",
            "templates",
            "sandboxes",
            "template_files",
            "exceptions",
        )
    )


def sync_transport(handler):
    _, transport, *_ = modules()
    return transport.Transport(
        "https://platform.test",
        "platform-key",
        poll_interval=0.001,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_official_template_resolves_directory_before_create():
    models, _, templates, *_ = modules()
    requests = []

    def handler(request):
        requests.append(request)
        if request.method == "GET":
            assert request.url.path == PREFIX + "/images/browser"
            assert request.url.params["imageUrl"] == "registry/browser:1.2"
            return httpx.Response(
                200, json={"imageName": "browser", "imageUrl": "registry/browser:1.2"}
            )
        assert request.url.path == PREFIX + "/v3/templates"
        assert json.loads(request.content) == {
            "name": "browser-template",
            "cpuCount": 2,
            "memoryMB": 4096,
            "fromImage": "registry/browser:1.2",
            "imageName": "browser",
        }
        return httpx.Response(
            200,
            json={
                "templateID": "t1",
                "templateName": "browser-template",
                "buildID": "b1",
            },
        )

    result = templates.TemplatesClient(sync_transport(handler)).create(
        models.TemplateCreateRequest(
            name="browser-template",
            image=models.OfficialImage.BROWSER,
            from_image="registry/browser:1.2",
            cpu_count=2,
            memory_mb=4096,
        )
    )
    assert result.id == "t1"
    assert len(requests) == 2


def test_ambiguous_directory_failure_never_creates_template():
    models, _, templates, *_, errors = modules()
    methods = []

    def handler(request):
        methods.append(request.method)
        return httpx.Response(
            409,
            json={
                "code": "IMAGE_VERSION_AMBIGUOUS",
                "message": "Select exact image URL",
            },
        )

    with pytest.raises(errors.SandboxAPIError):
        templates.TemplatesClient(sync_transport(handler)).create(
            models.TemplateCreateRequest(
                name="browser-template",
                image=models.OfficialImage.BROWSER,
                cpu_count=2,
                memory_mb=4096,
            )
        )
    assert methods == ["GET"]


def test_mismatched_directory_response_never_creates_template():
    models, _, templates, *_, errors = modules()
    methods = []

    def handler(request):
        methods.append(request.method)
        return httpx.Response(
            200, json={"imageName": "all-in-one", "imageUrl": "registry/other:1"}
        )

    with pytest.raises(errors.SandboxAPIError) as failure:
        templates.TemplatesClient(sync_transport(handler)).create(
            models.TemplateCreateRequest(
                name="browser-template",
                image=models.OfficialImage.BROWSER,
                cpu_count=2,
                memory_mb=4096,
            )
        )
    assert failure.value.code == "INVALID_RESPONSE"
    assert methods == ["GET"]


def test_template_crud_update_preserves_explicit_empty_fields():
    models, _, templates, *_ = modules()
    observed = []

    def handler(request):
        observed.append((request.method, request.url.path, dict(request.url.params)))
        if request.method == "PUT":
            assert json.loads(request.content) == {
                "description": "",
                "envConfig": {},
                "mntConfig": [],
            }
        if request.url.path.endswith("/v2/templates"):
            return httpx.Response(
                200, json=[{"templateID": "t1", "templateName": "one"}]
            )
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"templateID": "t1", "templateName": "one"})

    client = templates.TemplatesClient(sync_transport(handler))
    assert client.list(limit=7, page_no=2)[0].id == "t1"
    assert client.get("t1").id == "t1"
    assert (
        client.update(
            "t1", models.TemplateUpdateRequest(description="", env_config={}, mounts=[])
        ).id
        == "t1"
    )
    client.delete("t1")
    assert observed == [
        ("GET", PREFIX + "/v2/templates", {"limit": "7", "pageNo": "2"}),
        ("GET", PREFIX + "/templates/t1", {}),
        ("PUT", PREFIX + "/templates/t1", {}),
        ("DELETE", PREFIX + "/templates/t1", {}),
    ]


@pytest.mark.parametrize("status", ["ERROR", "failed", "CANCELLED", "canceled"])
def test_build_wait_stops_on_failure_preserving_reason(status):
    _, _, templates, *_, errors = modules()

    def handler(request):
        assert request.url.path == PREFIX + "/templates/t1/builds/b1/status"
        return httpx.Response(
            200,
            json={
                "templateID": "t1",
                "buildID": "b1",
                "status": status,
                "reason": {"message": "image failed"},
                "logs": ["line"],
            },
        )

    with pytest.raises(errors.SandboxAPIError) as failure:
        templates.TemplatesClient(sync_transport(handler)).wait_ready(
            "t1", "b1", timeout=0.1
        )
    assert failure.value.code == "TEMPLATE_BUILD_FAILED"
    assert failure.value.body["reason"] == {"message": "image failed"}


def test_build_wait_ready_and_total_deadline():
    _, _, templates, *_, errors = modules()
    statuses = iter(["BUILDING", "ready"])

    def handler(request):
        return httpx.Response(
            200, json={"templateID": "t1", "buildID": "b1", "status": next(statuses)}
        )

    assert (
        templates.TemplatesClient(sync_transport(handler))
        .wait_ready("t1", "b1", timeout=1)
        .status
        == "ready"
    )
    pending = sync_transport(
        lambda request: httpx.Response(
            200, json={"templateID": "t1", "buildID": "b1", "status": "BUILDING"}
        )
    )
    with pytest.raises(errors.SandboxWaitTimeoutError) as failure:
        templates.TemplatesClient(pending).wait_ready("t1", "b1", timeout=0.005)
    assert failure.value.resource_id == "t1"
    assert failure.value.status == "BUILDING"


def test_sandbox_handles_follow_public_id_and_refresh_connection():
    models, _, _, sandboxes, *_ = modules()
    observed = []

    def handler(request):
        body = json.loads(request.content) if request.content else None
        observed.append(
            (request.method, request.url.path, body, dict(request.url.params))
        )
        if request.url.path.endswith("/v2/sandboxes"):
            return httpx.Response(
                200, json=[{"id": "database-id", "sandboxID": "s1", "templateID": "t1"}]
            )
        if request.method == "DELETE" or request.url.path.endswith("/pause"):
            return httpx.Response(204)
        return httpx.Response(
            200,
            json={
                "id": "database-id",
                "sandboxID": "s1",
                "templateID": "t1",
                "envdUrl": "https://envd.test",
                "envdAccessToken": "private-token",
            },
        )

    client = sandboxes.SandboxesClient(sync_transport(handler))
    handle = client.create(models.SandboxCreateRequest(template_id="t1", timeout=300))
    assert handle.id == "s1"
    assert handle.sandbox_id == "s1"
    assert handle.template_id == "t1"
    assert handle.get().id == "s1"
    assert handle.connection.envd_url == "https://envd.test"
    assert handle.connect() is handle
    handle.pause()
    assert handle.resume(models.ConnectionOptions(timeout=600)) is handle
    assert client.connect("s1").id == "s1"
    assert client.resume("s1").id == "s1"
    assert (
        client.list(template_id="t1", sandbox_id="s1", state="running", limit=7)[0].id
        == "s1"
    )
    handle.release()
    assert (
        "POST",
        PREFIX + "/sandboxes",
        {"templateID": "t1", "timeout": 300},
        {},
    ) in observed
    assert ("POST", PREFIX + "/sandboxes/s1/connect", {}, {}) in observed
    assert ("POST", PREFIX + "/sandboxes/s1/resume", {"timeout": 600}, {}) in observed
    assert ("POST", PREFIX + "/sandboxes/s1/resume", {}, {}) in observed
    assert (
        "GET",
        PREFIX + "/v2/sandboxes",
        None,
        {"templateID": "t1", "sandboxID": "s1", "state": "running", "limit": "7"},
    ) in observed
    assert observed[-1][:2] == ("DELETE", PREFIX + "/sandboxes/s1")


@pytest.mark.parametrize("value", [0, -1, True, 1.25])
def test_lifetime_requires_positive_whole_seconds(value):
    models, *_ = modules()
    with pytest.raises(ValueError):
        models.ConnectionOptions(timeout=value)
    with pytest.raises(ValueError):
        models.SandboxCreateRequest(template_id="t1", timeout=value)


def test_template_file_upload_streaming_signed_and_complete(tmp_path):
    models, _, _, _, files, _ = modules()
    source = tmp_path / "100% ready.txt"
    source.write_bytes(b"hello file")
    observed = []

    def handler(request):
        observed.append(request)
        if request.method == "POST" and request.headers.get(
            "content-type", ""
        ).startswith("multipart/"):
            assert b'name="source"\r\n\r\nsandbox_template' in request.content
            assert b'filename="100% ready.txt"' in request.content
            assert b"hello file" in request.content
            return httpx.Response(
                200, json={"id": "f1", "filename": source.name, "status": "checking"}
            )
        if request.url.path.endswith("/complete"):
            assert not request.content
            return httpx.Response(200, json={"id": "f1", "status": "checking"})
        if request.method == "POST":
            assert json.loads(request.content) == {
                "filename": source.name,
                "size_bytes": 10,
                "source": "sandbox_template",
            }
            return httpx.Response(
                200,
                json={
                    "id": "f1",
                    "status": "uploading",
                    "upload_url": "https://storage.test/upload?signature=private",
                },
            )
        return httpx.Response(200, json={"id": "f1", "status": "available"})

    client = files.TemplateFilesClient(sync_transport(handler))
    assert client.upload(source).status == "checking"
    ticket = client.prepare_upload(
        models.UploadRequest(filename=source.name, size_bytes=10)
    )
    assert client.complete(ticket.id).status == "checking"
    assert client.get("f1").status == "available"
    assert client.wait_available("f1", timeout=1).status == "available"
    client.delete("f1")
    assert observed[-1].method == "DELETE"
    assert observed[-1].url.path == FILES + "/f1"


def test_signed_upload_does_not_send_platform_credentials_or_follow_redirects(tmp_path):
    models, transport, _, _, files, errors = modules()
    source = tmp_path / "file.txt"
    source.write_bytes(b"content")
    observed = []

    def handler(request):
        observed.append(request)
        assert request.headers.get("authorization") is None
        assert request.headers.get("cookie") is None
        assert request.content == b"content"
        return httpx.Response(307, headers={"Location": "https://other.test/leak"})

    pool = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer platform-key"},
        cookies={"session": "private"},
        follow_redirects=True,
    )
    client = files.TemplateFilesClient(
        transport.Transport("https://platform.test", "platform-key", http_client=pool)
    )
    with pytest.raises(errors.SandboxAPIError):
        client.upload_content(
            models.UploadTicket(
                id="f1",
                status="uploading",
                upload_url="https://storage.test/upload?signature=private",
            ),
            source,
        )
    assert len(observed) == 1


def test_download_replaces_atomically_and_preserves_target_on_stream_error(tmp_path):
    _, _, _, _, files, _ = modules()
    target = tmp_path / "result.bin"
    target.write_bytes(b"old")

    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadError("interrupted")

    client = files.TemplateFilesClient(
        sync_transport(lambda request: httpx.Response(200, stream=BrokenStream()))
    )
    with pytest.raises(Exception):
        client.download("f1", target)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]
    client = files.TemplateFilesClient(
        sync_transport(lambda request: httpx.Response(200, content=b"new\x00bytes"))
    )
    assert client.download("f1", target) == target
    assert target.read_bytes() == b"new\x00bytes"


@pytest.mark.parametrize("status", ["rejected", "type_rejected", "failed", "deleted"])
def test_file_wait_stops_on_terminal_status(status):
    _, _, _, _, files, errors = modules()
    client = files.TemplateFilesClient(
        sync_transport(
            lambda request: httpx.Response(200, json={"id": "f1", "status": status})
        )
    )
    with pytest.raises(errors.SandboxAPIError) as failure:
        client.wait_available("f1", timeout=0.1)
    assert failure.value.code == "FILE_" + status.upper()


def test_async_resource_routes_polling_and_streamed_upload_download(tmp_path):
    models, transport, templates, sandboxes, files, _ = modules()
    source = tmp_path / "source.txt"
    source.write_bytes(b"async payload")
    target = tmp_path / "target.txt"
    observed = []

    async def handler(request):
        observed.append((request.method, request.url.path, await request.aread()))
        if request.url.path.endswith("/images/browser"):
            return httpx.Response(
                200, json={"imageName": "browser", "imageUrl": "registry/browser:2"}
            )
        if request.url.path.endswith("/v3/templates"):
            return httpx.Response(
                200, json={"templateID": "t1", "templateName": "one", "buildID": "b1"}
            )
        if request.url.path.endswith("/v2/templates"):
            return httpx.Response(
                200, json=[{"templateID": "t1", "templateName": "one"}]
            )
        if "/builds/" in request.url.path:
            return httpx.Response(
                200, json={"templateID": "t1", "buildID": "b1", "status": "READY"}
            )
        if "/templates/" in request.url.path:
            return httpx.Response(200, json={"templateID": "t1", "templateName": "one"})
        if request.url.path.endswith("/v2/sandboxes"):
            return httpx.Response(200, json=[{"sandboxID": "s1", "templateID": "t1"}])
        if "/sandboxes" in request.url.path:
            return httpx.Response(200, json={"sandboxID": "s1", "templateID": "t1"})
        if request.url.path.endswith("/content"):
            return httpx.Response(200, content=b"download")
        if request.method == "POST" and request.headers.get(
            "content-type", ""
        ).startswith("multipart/"):
            assert b"async payload" in await request.aread()
        return httpx.Response(
            200,
            json={
                "id": "f1",
                "status": "available",
                "upload_url": "https://storage.test/file",
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as pool:
            http = transport.AsyncTransport(
                "https://platform.test", "platform-key", http_client=pool
            )
            template_client = templates.AsyncTemplatesClient(http)
            assert (
                await template_client.create(
                    models.TemplateCreateRequest(
                        name="one",
                        image=models.OfficialImage.BROWSER,
                        cpu_count=2,
                        memory_mb=4096,
                    )
                )
            ).id == "t1"
            assert (await template_client.list())[0].id == "t1"
            assert (await template_client.get("t1")).id == "t1"
            await template_client.update(
                "t1", models.TemplateUpdateRequest(description="")
            )
            assert (await template_client.build_status("t1", "b1")).ready
            assert (await template_client.wait_ready("t1", "b1", timeout=1)).ready
            await template_client.delete("t1")
            sandbox_client = sandboxes.AsyncSandboxesClient(http)
            handle = await sandbox_client.create(
                models.SandboxCreateRequest(template_id="t1")
            )
            assert handle.sandbox_id == "s1"
            assert (await handle.get()).id == "s1"
            assert await handle.connect() is handle
            await handle.pause()
            assert await handle.resume() is handle
            assert (await sandbox_client.list())[0].id == "s1"
            await handle.release()
            file_client = files.AsyncTemplateFilesClient(http)
            assert (await file_client.upload(source)).id == "f1"
            assert (await file_client.get("f1")).id == "f1"
            assert (
                await file_client.wait_available("f1", timeout=1)
            ).status == "available"
            ticket = await file_client.prepare_upload(
                models.UploadRequest(filename="source.txt")
            )
            await file_client.upload_content(ticket, source)
            await file_client.complete("f1")
            assert await file_client.download("f1", target) == target
            await file_client.delete("f1")
        assert target.read_bytes() == b"download"
        connects = [
            body for method, path, body in observed if path.endswith("/connect")
        ]
        assert connects == [b"{}"]

    asyncio.run(run())


@pytest.mark.parametrize("facet_name", ["TemplatesClient", "SandboxesClient"])
def test_list_rejects_malformed_platform_object(facet_name):
    _, _, templates, sandboxes, _, errors = modules()
    client_type = getattr(
        templates if facet_name == "TemplatesClient" else sandboxes, facet_name
    )
    client = client_type(
        sync_transport(lambda request: httpx.Response(200, json={"items": []}))
    )
    with pytest.raises(errors.SandboxAPIError) as failure:
        client.list()
    assert failure.value.code == "INVALID_RESPONSE"


@pytest.mark.parametrize("bad_id", ["", "..", "s/other", "s?query", "s\x00"])
def test_invalid_resource_id_is_rejected_before_request(bad_id):
    _, _, templates, sandboxes, files, _ = modules()

    def handler(request):
        raise AssertionError("invalid resource ID reached the network")

    transport = sync_transport(handler)
    for client in (
        templates.TemplatesClient(transport),
        sandboxes.SandboxesClient(transport),
        files.TemplateFilesClient(transport),
    ):
        with pytest.raises(ValueError):
            client.get(bad_id)


def test_file_wait_timeout_preserves_last_status_and_missing_file_is_io_error(tmp_path):
    _, _, _, _, files, errors = modules()
    client = files.TemplateFilesClient(
        sync_transport(
            lambda request: httpx.Response(200, json={"id": "f1", "status": "checking"})
        )
    )
    with pytest.raises(errors.SandboxWaitTimeoutError) as failure:
        client.wait_available("f1", timeout=0.005)
    assert failure.value.resource_id == "f1"
    assert failure.value.status == "checking"
    with pytest.raises(errors.SandboxAPIError) as failure:
        client.upload(tmp_path / "missing.txt")
    assert failure.value.code == "FILE_IO_ERROR"


def test_download_http_failure_preserves_target_and_removes_partial_file(tmp_path):
    _, _, _, _, files, errors = modules()
    target = tmp_path / "target.txt"
    target.write_bytes(b"old contents")
    client = files.TemplateFilesClient(
        sync_transport(
            lambda request: httpx.Response(
                403, json={"code": "AccessDenied", "message": "Denied"}
            )
        )
    )
    with pytest.raises(errors.SandboxAPIError):
        client.download("f1", target)
    assert target.read_bytes() == b"old contents"
    assert list(tmp_path.iterdir()) == [target]


def test_async_download_cancellation_closes_response_and_preserves_target(tmp_path):
    _, transport, _, _, files, _ = modules()
    target = tmp_path / "target.txt"
    target.write_bytes(b"old")
    closed = []

    class CancelledStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial"
            raise asyncio.CancelledError()

        async def aclose(self):
            closed.append(True)

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, stream=CancelledStream())
            )
        ) as pool:
            client = files.AsyncTemplateFilesClient(
                transport.AsyncTransport(
                    "https://platform.test", "platform-key", http_client=pool
                )
            )
            with pytest.raises(asyncio.CancelledError):
                await client.download("f1", target)
        assert closed == [True]
        assert target.read_bytes() == b"old"
        assert list(tmp_path.iterdir()) == [target]

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["build", "file"])
def test_polling_rejects_ready_response_after_total_deadline(kind):
    import time

    _, _, templates, _, files, errors = modules()

    def handler(request):
        time.sleep(0.02)
        if kind == "build":
            return httpx.Response(
                200, json={"templateID": "t1", "buildID": "b1", "status": "READY"}
            )
        return httpx.Response(200, json={"id": "f1", "status": "available"})

    http = sync_transport(handler)
    with pytest.raises(errors.SandboxWaitTimeoutError):
        if kind == "build":
            templates.TemplatesClient(http).wait_ready("t1", "b1", timeout=0.005)
        else:
            files.TemplateFilesClient(http).wait_available("f1", timeout=0.005)


@pytest.mark.parametrize("kind", ["build", "file"])
def test_async_polling_rejects_ready_response_after_total_deadline(kind):
    _, transport, templates, _, files, errors = modules()

    async def handler(request):
        await asyncio.sleep(0.02)
        if kind == "build":
            return httpx.Response(
                200, json={"templateID": "t1", "buildID": "b1", "status": "READY"}
            )
        return httpx.Response(200, json={"id": "f1", "status": "available"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as pool:
            http = transport.AsyncTransport(
                "https://platform.test", "platform-key", http_client=pool
            )
            with pytest.raises(errors.SandboxWaitTimeoutError):
                if kind == "build":
                    await templates.AsyncTemplatesClient(http).wait_ready(
                        "t1", "b1", timeout=0.005
                    )
                else:
                    await files.AsyncTemplateFilesClient(http).wait_available(
                        "f1", timeout=0.005
                    )

    asyncio.run(run())


def _call_template_resource(handler, asynchronous, method, *args):
    _, transport, templates, *_ = modules()
    if not asynchronous:
        return getattr(templates.TemplatesClient(sync_transport(handler)), method)(*args)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as pool:
            client = templates.AsyncTemplatesClient(
                transport.AsyncTransport(
                    "https://platform.test", "platform-key", http_client=pool
                )
            )
            return await getattr(client, method)(*args)

    return asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("custom_name", [None, "my-template-image"])
@pytest.mark.parametrize(
    "image_name,harness_type",
    [
        ("code-interpreter-v1", None),
        ("browser", None),
        ("all-in-one", None),
        ("deepseek-harness", "dsh"),
        ("openclaw", "openclaw"),
    ],
)
def test_five_enum_template_bodies_preserve_catalog_and_reusable_request(
    asynchronous, custom_name, image_name, harness_type
):
    models, *_ = modules()
    observed = []
    exact_url = "registry.test/" + image_name + ":version-1"

    def handler(request):
        observed.append((request.method, request.url.path))
        if request.method == "GET":
            assert request.url.path == PREFIX + "/images/" + image_name
            assert request.url.params["imageUrl"] == exact_url
            return httpx.Response(
                200, json={"imageName": image_name, "imageUrl": exact_url}
            )
        body = json.loads(request.content)
        expected = {
            "name": "typed-template",
            "cpuCount": 2,
            "memoryMB": 4096,
            "fromImage": exact_url,
            "imageName": custom_name or image_name,
        }
        if harness_type:
            expected.update(harnessType=harness_type, imageType="MANAGED")
        assert body == expected
        return httpx.Response(200, json={"templateID": "t1"})

    request = models.TemplateCreateRequest(
        name="typed-template",
        image=models.OfficialImage(image_name),
        from_image=exact_url,
        image_name=custom_name,
        cpu_count=2,
        memory_mb=4096,
    )
    original = request.to_dict()
    for _ in range(2):
        assert _call_template_resource(handler, asynchronous, "create", request).id == "t1"
        assert request.to_dict() == original
    assert observed == [
        ("GET", PREFIX + "/images/" + image_name),
        ("POST", PREFIX + "/v3/templates"),
    ] * 2


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "image_name,harness_type",
    [
        ("deepseek-harness", "openclaw"),
        ("openclaw", "dsh"),
        ("deepseek-harness", "codex"),
        ("code-interpreter-v1", "dsh"),
        ("browser", "openclaw"),
        ("all-in-one", "hermes"),
    ],
)
def test_template_enum_conflicts_fail_before_any_http(
    asynchronous, image_name, harness_type
):
    models, *_ = modules()
    observed = []

    def handler(request):
        observed.append(request.method)
        return httpx.Response(500)

    with pytest.raises(ValueError, match="harness_type.*image"):
        request = models.TemplateCreateRequest(
            name="conflict",
            image=models.OfficialImage(image_name),
            harness_type=harness_type,
            cpu_count=2,
            memory_mb=4096,
        )
        _call_template_resource(handler, asynchronous, "create", request)
    assert observed == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("harness_type", ["dsh", "openclaw", "codex", "hermes"])
def test_raw_template_explicit_harness_uses_one_post(asynchronous, harness_type):
    models, *_ = modules()
    observed = []

    def handler(request):
        observed.append(request.method)
        assert request.url.path == PREFIX + "/v3/templates"
        assert json.loads(request.content) == {
            "name": "raw-template",
            "cpuCount": 2,
            "memoryMB": 4096,
            "fromImage": "registry.test/raw:version-1",
            "harnessType": harness_type,
        }
        return httpx.Response(200, json={"templateID": "t1"})

    request = models.TemplateCreateRequest(
        name="raw-template",
        from_image="registry.test/raw:version-1",
        harnessType=harness_type,
        cpu_count=2,
        memory_mb=4096,
    )
    assert _call_template_resource(handler, asynchronous, "create", request).id == "t1"
    assert observed == ["POST"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("harness_type", ["dsh", "openclaw", "codex", "hermes"])
def test_template_update_harness_is_explicit_single_put(asynchronous, harness_type):
    models, *_ = modules()
    observed = []

    def handler(request):
        observed.append(request.method)
        assert request.url.path == PREFIX + "/templates/t1"
        assert json.loads(request.content) == {
            "harnessType": harness_type,
            "fromImage": "registry.test/raw:version-1",
            "description": "",
        }
        return httpx.Response(200, json={"templateID": "t1", "imageType": "MANAGED"})

    request = models.TemplateUpdateRequest(
        harness_type=harness_type,
        from_image="registry.test/raw:version-1",
        description="",
    )
    result = _call_template_resource(handler, asynchronous, "update", "t1", request)
    assert result.image_type == "MANAGED"
    assert observed == ["PUT"]


@pytest.mark.parametrize("request_type", ["TemplateCreateRequest", "TemplateUpdateRequest"])
@pytest.mark.parametrize("harness_type", ["deepseek-harness", "unknown"])
def test_template_harness_rejects_non_template_literal(request_type, harness_type):
    from pydantic import ValidationError

    models, *_ = modules()
    fields = {"harness_type": harness_type}
    if request_type == "TemplateCreateRequest":
        fields.update(name="one", cpu_count=2, memory_mb=4096)
    with pytest.raises(ValidationError) as failure:
        getattr(models, request_type)(**fields)
    assert failure.value.errors()[0]["type"] == "literal_error"


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, None),
        ({"imageType": None}, None),
        ({"imageType": "MANAGED"}, "MANAGED"),
        ({"imageType": "BASE"}, "BASE"),
    ],
)
def test_template_image_type_metadata_accepts_new_and_legacy_responses(fields, expected):
    models, *_ = modules()
    result = models.TemplateInfo.from_dict(dict(templateID="t1", **fields))
    assert result.image_type == expected
    assert "harness_type" not in models.TemplateInfo.model_fields


@pytest.mark.parametrize("asynchronous", [False, True])
def test_harness_enum_keeps_explicit_lifecycle_for_platform_validation(asynchronous):
    models, *_ = modules()
    observed = []

    def handler(request):
        observed.append(request.method)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"imageName": "deepseek-harness", "imageUrl": "registry.test/dsh:1"},
            )
        body = json.loads(request.content)
        assert body["harnessType"] == "dsh"
        assert body["imageType"] == "MANAGED"
        assert body["autoPauseTime"] == 300
        assert body["maxRunningTimeout"] == 900
        return httpx.Response(200, json={"templateID": "t1"})

    request = models.TemplateCreateRequest(
        name="explicit-lifecycle",
        image=models.OfficialImage.DEEPSEEK_HARNESS,
        cpu_count=2,
        memory_mb=4096,
        auto_pause_time=300,
        max_running_timeout=900,
    )
    _call_template_resource(handler, asynchronous, "create", request)
    assert observed == ["GET", "POST"]


@pytest.mark.parametrize("image_name", ["deepseek-harness", "openclaw"])
def test_agent_launch_keeps_snake_protocol_and_full_runtime_budget(image_name):
    models, *_ = modules()
    request = models.LaunchRequest(
        image=models.OfficialImage(image_name), runtime_budget_seconds=172800
    )
    assert request.to_dict() == {
        "harness_type": image_name,
        "image_name": image_name,
        "runtime_budget_seconds": 172800,
    }


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("model_field", ["model_config", "modelConfig"])
@pytest.mark.parametrize("image_name", ["deepseek-harness", "openclaw"])
def test_template_model_uses_console_fields_without_changing_agent_protocol(
    asynchronous, model_field, image_name
):
    models, *_ = modules()
    bodies = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "imageName": image_name,
                    "imageUrl": "registry.test/" + image_name + ":1",
                },
            )
        assert request.headers["Authorization"] == "Bearer platform-key"
        assert request.url.path == PREFIX + "/v3/templates"
        bodies.append(json.loads(request.content))
        return httpx.Response(202, json={"templateID": "model-template"})

    model = models.ModelConfig(
        base_url="https://models.example/custom/api",
        model_id="qwen3.7-plus",
        api_key="private-template-model-key",
    )
    request = models.TemplateCreateRequest(
        name="configured-template",
        image=models.OfficialImage(image_name),
        cpu_count=2,
        memory_mb=4096,
        **{model_field: model},
    )
    original = request.to_dict()
    result = _call_template_resource(handler, asynchronous, "create", request)
    assert result.id == "model-template"
    assert bodies[0]["modelConfig"] == {
        "modelName": "qwen3.7-plus",
        "baseUrl": "https://models.example/custom/api",
        "apiKey": "private-template-model-key",
    }
    assert "model_config" not in bodies[0]
    assert "private-template-model-key" not in repr(request)
    assert request.to_dict() == original
    assert model.to_dict() == {
        "base_url": "https://models.example/custom/api",
        "model_id": "qwen3.7-plus",
        "api_key": "private-template-model-key",
    }


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("model_key", [None, "", "   "])
def test_raw_template_model_defaults_id_and_keeps_key_unconfigured(
    asynchronous, model_key
):
    models, *_ = modules()
    bodies = []

    def handler(request):
        assert request.method == "POST"
        bodies.append(json.loads(request.content))
        return httpx.Response(202, json={"templateID": "model-template"})

    request = models.TemplateCreateRequest(
        name="keyless-template",
        from_image="registry.test/deepseek-harness:1",
        harness_type="dsh",
        cpu_count=2,
        memory_mb=4096,
        model_config=models.ModelConfig(
            base_url="https://models.example/custom/api", api_key=model_key
        ),
    )
    result = _call_template_resource(handler, asynchronous, "create", request)
    assert result.id == "model-template"
    assert bodies[0]["modelConfig"] == {
        "modelName": "qwen3.7-plus",
        "baseUrl": "https://models.example/custom/api",
    }


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("model", ["omitted", "none", "empty"])
def test_template_without_model_preserves_image_defaults(asynchronous, model):
    models, *_ = modules()
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(202, json={"templateID": "default-template"})

    fields = {}
    if model != "omitted":
        fields["model_config"] = models.ModelConfig() if model == "empty" else None
    request = models.TemplateCreateRequest(
        name="image-defaults",
        from_image="registry.test/deepseek-harness:1",
        harness_type="dsh",
        cpu_count=2,
        memory_mb=4096,
        **fields,
    )
    result = _call_template_resource(handler, asynchronous, "create", request)
    assert result.id == "default-template"
    assert bodies == [
        {
            "name": "image-defaults",
            "fromImage": "registry.test/deepseek-harness:1",
            "harnessType": "dsh",
            "cpuCount": 2,
            "memoryMB": 4096,
        }
    ]


@pytest.mark.parametrize("request_type", ["TemplateCreateRequest", "TemplateUpdateRequest"])
@pytest.mark.parametrize("field", ["auto_pause_time", "max_running_timeout"])
def test_template_duration_validation_names_the_supplied_field(request_type, field):
    models, *_ = modules()
    values = {field: 0}
    if request_type == "TemplateCreateRequest":
        values.update(name="template", cpu_count=2, memory_mb=4096)
    with pytest.raises(ValueError) as failure:
        getattr(models, request_type)(**values)
    assert field in failure.value.errors()[0]["msg"]
    assert "lifetime" not in failure.value.errors()[0]["msg"]
