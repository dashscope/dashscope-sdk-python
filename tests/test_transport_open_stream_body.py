# -*- coding: utf-8 -*-
"""open_stream carries the same body channels as request()."""

import httpx
import pytest

from dashscope.errors import DashScopeError
from dashscope.transport import AsyncTransport, SyncTransport


def _echo_pool():
    def handler(request):
        return httpx.Response(200, json={"body": request.content.decode()})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_open_stream_raw_content():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.open_stream("POST", "/x", content=b"raw-bytes")
        try:
            assert resp.json()["body"] == "raw-bytes"
        finally:
            resp.close()


def test_open_stream_generator_content():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.open_stream(
            "POST",
            "/x",
            content=(chunk for chunk in (b"a", b"b")),
        )
        try:
            assert resp.json()["body"] == "ab"
        finally:
            resp.close()


def test_open_stream_multipart_files():
    with _echo_pool() as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = transport.open_stream(
            "POST",
            "/x",
            files=[("file", ("a.txt", b"file-data"))],
        )
        try:
            assert "file-data" in resp.json()["body"]
        finally:
            resp.close()


async def test_async_open_stream_raw_content():
    def handler(request):
        return httpx.Response(200, json={"body": request.content.decode()})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = AsyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
        )
        resp = await transport.open_stream("POST", "/x", content=b"raw")
        try:
            assert resp.json()["body"] == "raw"
        finally:
            await resp.aclose()


class _CountingStream(httpx.SyncByteStream):
    """32MB error body that records how many bytes were actually read."""

    def __init__(self):
        self.read_bytes = 0

    def __iter__(self):
        chunk = b"x" * (1024 * 1024)
        for _ in range(32):
            self.read_bytes += len(chunk)
            yield chunk


class _AsyncCountingStream(httpx.AsyncByteStream):
    """Async twin of :class:`_CountingStream`."""

    def __init__(self):
        self.read_bytes = 0

    async def __aiter__(self):
        chunk = b"x" * (1024 * 1024)
        for _ in range(32):
            self.read_bytes += len(chunk)
            yield chunk


def test_open_stream_error_body_cap_stops_reading():
    stream = _CountingStream()

    def handler(request):
        return httpx.Response(500, stream=stream)

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        with pytest.raises(DashScopeError) as error:
            transport.open_stream(
                "POST",
                "/x",
                json={},
                max_error_body_bytes=1024,
            )
    assert error.value.code == "INVALID_RESPONSE"
    # 超限即停：只读了第一块就中止，绝不缓冲整个 32MB 错误体。
    assert stream.read_bytes < 32 * 1024 * 1024


def test_open_stream_error_body_under_cap_keeps_status_error():
    def handler(request):
        return httpx.Response(
            500,
            json={"error": {"code": "boom", "message": "m"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        with pytest.raises(DashScopeError) as error:
            transport.open_stream(
                "POST",
                "/x",
                json={},
                max_error_body_bytes=8 * 1024 * 1024,
            )
    assert error.value.status_code == 500
    assert error.value.code == "boom"


class _ErrorBodyStream(httpx.SyncByteStream):
    """Small JSON error body delivered as a live stream, not prebuffered."""

    def __iter__(self):
        yield b'{"code": "InvalidParameter", '
        yield b'"message": "bad input", "request_id": "rid-123"}'


class _AsyncErrorBodyStream(httpx.AsyncByteStream):
    """Async twin of :class:`_ErrorBodyStream`."""

    async def __aiter__(self):
        yield b'{"code": "InvalidParameter", '
        yield b'"message": "bad input", "request_id": "rid-123"}'


def test_open_stream_streamed_error_body_under_cap_maps_status_error():
    # 真实网络的错误体是流式到达的（无预缓冲 _content），
    # 封顶读取后不得二次读流而抛 httpx.StreamConsumed。
    def handler(request):
        return httpx.Response(
            400,
            stream=_ErrorBodyStream(),
            headers={"x-request-id": "rid-123"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        with pytest.raises(DashScopeError) as error:
            transport.open_stream(
                "POST",
                "/x",
                json={},
                max_error_body_bytes=8 * 1024 * 1024,
            )
    assert error.value.status_code == 400
    assert error.value.code == "InvalidParameter"
    assert error.value.request_id == "rid-123"


async def test_async_open_stream_streamed_error_body_under_cap_maps_status_error():
    def handler(request):
        return httpx.Response(
            400,
            stream=_AsyncErrorBodyStream(),
            headers={"x-request-id": "rid-123"},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = AsyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        with pytest.raises(DashScopeError) as error:
            await transport.open_stream(
                "POST",
                "/x",
                json={},
                max_error_body_bytes=8 * 1024 * 1024,
            )
    assert error.value.status_code == 400
    assert error.value.code == "InvalidParameter"
    assert error.value.request_id == "rid-123"


async def test_async_open_stream_error_body_cap_stops_reading():
    stream = _AsyncCountingStream()

    def handler(request):
        return httpx.Response(500, stream=stream)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as pool:
        transport = AsyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        with pytest.raises(DashScopeError) as error:
            await transport.open_stream(
                "POST",
                "/x",
                json={},
                max_error_body_bytes=1024,
            )
    assert error.value.code == "INVALID_RESPONSE"
    assert stream.read_bytes < 32 * 1024 * 1024


def test_open_stream_send_overrides_defeat_pool_defaults():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if "evil" in str(request.url):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(
            302,
            headers={"Location": "https://evil.test/redirected"},
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        auth=httpx.BasicAuth("u", "p"),
    ) as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        resp = transport.open_stream(
            "POST",
            "/x",
            json={},
            follow_redirects=False,
            auth=None,
        )
        try:
            assert resp.status_code == 302
            assert resp.request.headers["authorization"] == "Bearer k"
        finally:
            resp.close()
    assert calls == ["https://gw.test/x"]


async def test_async_open_stream_send_overrides_defeat_pool_defaults():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if "evil" in str(request.url):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(
            302,
            headers={"Location": "https://evil.test/redirected"},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        auth=httpx.BasicAuth("u", "p"),
    ) as pool:
        transport = AsyncTransport(
            base_url="https://gw.test",
            api_key="k",
            http_client=pool,
            max_retries=0,
        )
        resp = await transport.open_stream(
            "POST",
            "/x",
            json={},
            follow_redirects=False,
            auth=None,
        )
        try:
            assert resp.status_code == 302
            assert resp.request.headers["authorization"] == "Bearer k"
        finally:
            await resp.aclose()
    assert calls == ["https://gw.test/x"]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("buffered", [False, True], ids=["stream", "bytes"])
async def test_retries_only_replayable_content(use_async, buffered):
    seen = []

    def handle(req):
        seen.append(req.content)
        return httpx.Response(
            503 if len(seen) == 1 else 200,
            headers={"Retry-After": "0"},
        )

    async def chunks():
        yield b"payload"

    backend = httpx.MockTransport(handle)
    if use_async:
        async with httpx.AsyncClient(transport=backend) as pool:
            transport = AsyncTransport(
                base_url="https://gw.test",
                http_client=pool,
                max_retries=1,
            )
            call = transport.open_stream(
                "POST",
                "/upload",
                content=b"payload" if buffered else chunks(),
            )
            if buffered:
                response = await call
                await response.aclose()
            else:
                with pytest.raises(DashScopeError) as error:
                    await call
                assert error.value.status_code == 503
    else:
        with httpx.Client(transport=backend) as pool:
            transport = SyncTransport(
                base_url="https://gw.test",
                http_client=pool,
                max_retries=1,
            )
            if buffered:
                transport.open_stream(
                    "POST",
                    "/upload",
                    content=b"payload",
                ).close()
            else:
                with pytest.raises(DashScopeError) as error:
                    transport.open_stream(
                        "POST",
                        "/upload",
                        content=iter([b"payload"]),
                    )
                assert error.value.status_code == 503
    assert seen == [b"payload"] * (2 if buffered else 1)


@pytest.mark.parametrize("seekable", [False, True])
def test_multipart_retries_only_rewindable_files(seekable):
    import io

    class Pipe(io.BytesIO):
        def seekable(self):
            return False

        def seek(self, *args):
            raise io.UnsupportedOperation("not seekable")

    bodies = []

    def handle(req):
        bodies.append(req.content)
        return httpx.Response(
            503 if len(bodies) == 1 else 200,
            headers={"Retry-After": "0"},
        )

    source = io.BytesIO if seekable else Pipe
    with source(b"uploaded-data") as stream, httpx.Client(
        transport=httpx.MockTransport(handle),
    ) as pool:
        transport = SyncTransport(
            base_url="https://gw.test",
            http_client=pool,
            max_retries=1,
        )
        files = {"file": ("file.txt", stream)}
        if seekable:
            transport.open_stream("POST", "/upload", files=files).close()
        else:
            with pytest.raises(DashScopeError) as exc:
                transport.open_stream("POST", "/upload", files=files)
            assert exc.value.status_code == 503
    assert len(bodies) == (2 if seekable else 1)
    assert all(b"uploaded-data" in body for body in bodies)
