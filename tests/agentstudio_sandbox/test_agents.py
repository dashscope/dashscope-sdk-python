"""Managed Agent protocol tests; all HTTP is local MockTransport traffic."""

import asyncio
import io
import json
import threading
import time

import httpx
import pytest

from dashscope.applications.agentstudio.sandbox.agents import (
    AgentHandle,
    AgentsClient,
    AsyncAgentHandle,
    AsyncAgentsClient,
)
from dashscope.applications.agentstudio.sandbox.exceptions import (
    SandboxAPIError,
    SandboxWaitTimeoutError,
)
from dashscope.applications.agentstudio.sandbox.models import (
    AgentInstanceInfo,
    LaunchRequest,
    ModelConfig,
    OfficialImage,
    UploadedFile,
)
from dashscope.applications.agentstudio.sandbox.transport import (
    AGENT,
    AsyncTransport,
    Transport,
)


def response(data, status=200):
    return httpx.Response(status, json={"data": data})


def instance(**extra):
    return dict(
        instance_id="ai_one",
        state="READY",
        harness_type="deepseek-harness",
        image_name="deepseek-harness",
        default_session_id="as_default",
        **extra
    )


def uploaded(identifier="af_one", instance_id="ai_one", size=3):
    return UploadedFile.from_dict(
        dict(
            file_id=identifier,
            instance_id=instance_id,
            name="hello.txt",
            path="/home/user/hello.txt",
            size_bytes=size,
        )
    )


def sync_client(handler, poll_interval=0.001):
    pool = httpx.Client(transport=httpx.MockTransport(handler))
    transport = Transport(
        "https://unit.test",
        "platform-key",
        http_client=pool,
        poll_interval=poll_interval,
    )
    return AgentsClient(transport), transport, pool


def test_launch_accept_wait_typed_handles_and_no_model_credentials_fallback():
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path.startswith(AGENT):
            assert request.headers["Authorization"] == "Bearer platform-key"
        if request.method == "POST":
            body = json.loads(request.content)
            assert body["harness_type"] == "deepseek-harness"
            assert "model_config" not in body
            return response({"instance_id": "ai_one", "operation_id": "ao_launch"}, 202)
        if "/operations/" in request.url.path:
            return response(
                dict(operation_id="ao_launch", instance_id="ai_one", status="SUCCEEDED")
            )
        return response(instance())

    agents, transport, pool = sync_client(handler)
    try:
        operation = agents.launch_async(
            LaunchRequest(image=OfficialImage.DEEPSEEK_HARNESS)
        )
        assert operation.instance_id == "ai_one"
        assert operation.operation_id == "ao_launch"
        agent = operation.wait(timeout=2)
        assert agent.id == "ai_one"
        assert agent.default_session.id == "as_default"
        assert isinstance(agent.get_info(), AgentInstanceInfo)
        assert len([r for r in seen if r.method == "POST"]) == 1
        transport.close()
        assert pool.get("https://unit.test/borrowed-still-open").status_code == 200
    finally:
        transport.close()
        pool.close()


def test_template_reuse_does_not_send_image_and_explicit_model_key_only():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return response({"instance_id": "ai_one", "operation_id": "ao_launch"}, 202)

    agents, transport, pool = sync_client(handler)
    try:
        agents.launch_async(
            LaunchRequest(
                image=OfficialImage.DEEPSEEK_HARNESS,
                template_id="tpl_one",
                model_config=ModelConfig(base_url="https://model.test/v1"),
            )
        )
        assert seen[0]["template_id"] == "tpl_one"
        assert "image_name" not in seen[0]
        assert "api_key" not in seen[0]["model_config"]
        assert seen[0]["model_config"]["model_id"] == "qwen3.7-plus"
    finally:
        transport.close()
        pool.close()


def test_lists_preserve_typed_items_cursor_and_safe_query_encoding():
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path.endswith("/instances"):
            return response({"items": [instance()], "next_cursor": "next+ /?="})
        if request.url.path.endswith("/sessions"):
            return response(
                {"items": [{"session_id": "as_one", "instance_id": "ai_one"}]}
            )
        return response(
            {
                "items": [
                    {
                        "turn_id": "at_one",
                        "session_id": "as_one",
                        "instance_id": "ai_one",
                        "status": "RUNNING",
                    }
                ]
            }
        )

    agents, transport, pool = sync_client(handler)
    try:
        page = agents.list_instances(3, "cursor+ /?=")
        assert isinstance(page.items[0], AgentInstanceInfo)
        assert page.next_cursor == "next+ /?="
        assert seen[-1].url.params["cursor"] == "cursor+ /?="
        assert agents.list_sessions("ai_one").items[0].id == "as_one"
        assert agents.session("as_one").list_turns().items[0].id == "at_one"
        for limit in (0, 101, True, 1.5):
            with pytest.raises(ValueError):
                agents.list_instances(limit)
    finally:
        transport.close()
        pool.close()


def test_prompt_files_are_unique_instance_bound_and_text_deadline_bounded():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return response({"turn_id": "at_one", "status": "PENDING"}, 201)

    agents, transport, pool = sync_client(handler)
    agent = AgentHandle(
        transport, "ai_one", "as_one", AgentInstanceInfo.from_dict(instance())
    )
    try:
        session = agent.default_session
        turn = session.submit_with_files("continue", [uploaded()], deadline_seconds=300)
        assert turn.id == "at_one"
        assert seen == [
            {
                "input": [{"type": "text", "text": "continue"}],
                "attachment_ids": ["af_one"],
                "deadline_seconds": 300,
            }
        ]
        invalid_files = (
            [uploaded(), uploaded()],
            [uploaded(instance_id="ai_other")],
            [uploaded(str(i)) for i in range(17)],
        )
        for files in invalid_files:
            with pytest.raises(ValueError):
                session.submit_with_files("hello", files)
        for duration in (0, 3601, 1.5, True):
            with pytest.raises(ValueError):
                session.submit("hello", deadline_seconds=duration)
        with pytest.raises(ValueError):
            session.submit("好" * 350000)
        assert len(seen) == 1
    finally:
        transport.close()
        pool.close()


class RecordingInput(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        assert size > 0, "upload must not buffer a stream with read()"
        return super().read(size)


def test_upload_streaming_cap_filename_size_ownership_and_source_closure(tmp_path):
    seen = []

    def handler(request):
        seen.append(request)
        assert request.headers["Content-Type"] == "application/octet-stream"
        return response(
            dict(
                file_id="af_one",
                instance_id="ai_one",
                name=request.url.params["name"],
                path="/private/hello.txt",
                size_bytes=len(request.content),
            )
        )

    agents, transport, pool = sync_client(handler)
    agent = AgentHandle(
        transport,
        "ai_one",
        "as_one",
        AgentInstanceInfo.from_dict(instance(max_upload_bytes=10)),
    )
    try:
        source = RecordingInput(b"hello")
        file = agent.upload("hello.txt", source)
        assert file.id == "af_one" and file.instance_id == agent.id
        assert source.closed and all(size > 0 for size in source.read_sizes)
        path = tmp_path / "local.txt"
        path.write_bytes(b"abc")
        assert agent.upload(path).size_bytes == 3
        assert seen[-1].headers["Content-Length"] == "3"
        for name, data, size in [
            ("too-big", b"x" * 11, 11),
            ("../bad", b"a", 1),
            ("too-big-unknown", b"x" * 11, -1),
            ("bad-size", b"abc", 2),
            ("short-size", b"ab", 3),
        ]:
            source = RecordingInput(data)
            with pytest.raises((ValueError, SandboxAPIError)):
                agent.upload(name, source, size)
            assert source.closed
        source = RecordingInput(b"abc")
        with pytest.raises(ValueError):
            agent.upload("empty", source, 0)
        assert source.closed
    finally:
        transport.close()
        pool.close()


def test_failed_unknown_operation_and_turn_cancellation_request_semantics():
    status = ["RUNNING", "CANCELLED"]

    def handler(request):
        if "/operations/" in request.url.path:
            return response(
                {
                    "operation_id": "ao_one",
                    "instance_id": "ai_one",
                    "status": "UNKNOWN",
                    "error": {"code": "NATIVE_DISCONNECTED", "message": "unconfirmed"},
                }
            )
        if request.method == "POST":
            return response({"turn_id": "at_one", "status": "CANCELLING"})
        return response({"turn_id": "at_one", "status": status.pop(0), "output": []})

    agents, transport, pool = sync_client(handler)
    try:
        with pytest.raises(SandboxAPIError) as error:
            agents.operation("ao_one").wait(1)
        assert error.value.code == "NATIVE_DISCONNECTED"
        assert error.value.outcome_unknown
        assert error.value.resource_id == "ao_one"
        turn = agents.turn("at_one")
        assert turn.cancel().status == "CANCELLING"
        assert turn.wait(1).status == "CANCELLED"
    finally:
        transport.close()
        pool.close()


def test_polling_budgets_each_request_and_timeout_preserves_resource_id():
    budgets = []

    def handler(request):
        budgets.append(request.extensions["timeout"]["read"])
        time.sleep(0.004)
        return response({"operation_id": "ao_slow", "status": "PENDING"})

    agents, transport, pool = sync_client(handler)
    try:
        with pytest.raises(SandboxWaitTimeoutError) as error:
            agents.operation("ao_slow").wait(0.025)
        assert error.value.resource_id == "ao_slow"
        assert error.value.status == "PENDING"
        assert len(budgets) >= 2 and budgets[-1] < budgets[0] <= 0.025
    finally:
        transport.close()
        pool.close()


def test_async_launch_submit_upload_poll_and_release_parity():
    async def run():
        seen = []

        async def handler(request):
            seen.append(request)
            path = request.url.path
            if request.method == "POST" and path.endswith("/instances"):
                assert "model_config" not in json.loads(request.content)
                return response({"instance_id": "ai_one", "operation_id": "ao_launch"})
            if "/operations/" in path:
                return response(
                    {
                        "operation_id": "ao_launch",
                        "instance_id": "ai_one",
                        "status": "SUCCEEDED",
                    }
                )
            if path.endswith("/sessions/as_default/turns"):
                if request.method == "POST":
                    return response({"turn_id": "at_one"})
                return response(
                    {
                        "items": [
                            {
                                "turn_id": "at_one",
                                "session_id": "as_default",
                                "instance_id": "ai_one",
                                "status": "RUNNING",
                            }
                        ]
                    }
                )
            if path.endswith("/files"):
                return response(
                    dict(
                        file_id="af_one",
                        instance_id="ai_one",
                        name="upload.txt",
                        path="/private/upload.txt",
                        size_bytes=len(request.content),
                    )
                )
            if "/turns/" in path:
                return response(
                    {
                        "turn_id": "at_one",
                        "status": "SUCCEEDED",
                        "output": [{"type": "text", "text": "hello"}],
                    }
                )
            if request.method == "DELETE":
                return response({"operation_id": "ao_launch"})
            return response(instance(max_upload_bytes=10))

        pool = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = AsyncTransport(
            "https://unit.test", "platform-key", http_client=pool
        )
        agents = AsyncAgentsClient(transport)
        try:
            launch = await agents.launch_async(
                LaunchRequest(image=OfficialImage.DEEPSEEK_HARNESS)
            )
            agent = await launch.wait(2)
            source = RecordingInput(b"abc")
            assert (await agent.upload("upload.txt", source)).size_bytes == 3
            assert source.closed
            turn = await agent.default_session.submit_with_files("hello", [uploaded()])
            assert (await turn.wait()).text == "hello"
            assert (await agent.default_session.list_turns()).items[0].id == turn.id
            assert (await agent.release()).id == "ao_launch"
            assert (
                sum(
                    r.method == "POST" and r.url.path.endswith("/instances")
                    for r in seen
                )
                == 1
            )
            await transport.aclose()
            assert (await pool.get("https://unit.test/still-open")).status_code == 200
        finally:
            await transport.aclose()
            await pool.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("source_kind", ["path", "known-stream", "unknown-stream"])
def test_empty_upload_sources_are_valid_and_streams_close(
    tmp_path, asynchronous, source_kind
):
    seen = []

    def handler(request):
        seen.append(request)
        assert request.content == b""
        if source_kind == "unknown-stream":
            assert "Content-Length" not in request.headers
        else:
            assert request.headers["Content-Length"] == "0"
        return response(
            dict(
                file_id="af_empty",
                instance_id="ai_one",
                name="empty.txt",
                path="/private/empty.txt",
                size_bytes=0,
            )
        )

    path = tmp_path / "empty.txt"
    path.write_bytes(b"")
    source = RecordingInput(b"")

    def upload_arguments():
        if source_kind == "path":
            return (path,)
        return ("empty.txt", source, 0 if source_kind == "known-stream" else -1)

    if asynchronous:

        async def run():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as pool:
                transport = AsyncTransport(
                    "https://unit.test", "platform-key", http_client=pool
                )
                agent = AsyncAgentHandle(
                    transport,
                    "ai_one",
                    "as_one",
                    AgentInstanceInfo.from_dict(instance(max_upload_bytes=10)),
                )
                try:
                    return await agent.upload(*upload_arguments())
                finally:
                    await transport.aclose()

        file = asyncio.run(run())
    else:
        _, transport, pool = sync_client(handler)
        agent = AgentHandle(
            transport,
            "ai_one",
            "as_one",
            AgentInstanceInfo.from_dict(instance(max_upload_bytes=10)),
        )
        try:
            file = agent.upload(*upload_arguments())
        finally:
            transport.close()
            pool.close()
    assert file.size_bytes == 0 and file.instance_id == "ai_one"
    assert len(seen) == 1
    if source_kind != "path":
        assert source.closed


@pytest.mark.parametrize("contents", [b"", b"x"], ids=["empty", "nonempty"])
def test_async_zero_length_upload_reads_off_event_loop(contents):
    reads = []

    class ThreadRecordingInput(RecordingInput):
        def read(self, size=-1):
            reads.append(threading.get_ident())
            return super().read(size)

    source = ThreadRecordingInput(contents)

    async def handler(request):
        assert await request.aread() == b""
        assert request.headers["Content-Length"] == "0"
        return response(
            dict(
                file_id="af_empty",
                instance_id="ai_one",
                name="empty.txt",
                path="/private/empty.txt",
                size_bytes=0,
            )
        )

    async def run():
        loop_thread = threading.get_ident()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as pool:
            transport = AsyncTransport(
                "https://unit.test", "platform-key", http_client=pool
            )
            agent = AsyncAgentHandle(
                transport,
                "ai_one",
                "as_one",
                AgentInstanceInfo.from_dict(instance(max_upload_bytes=10)),
            )
            try:
                if contents:
                    with pytest.raises(ValueError):
                        await agent.upload("empty.txt", source, 0)
                else:
                    assert (await agent.upload("empty.txt", source, 0)).size_bytes == 0
            finally:
                await transport.aclose()
        assert reads and all(identifier != loop_thread for identifier in reads)

    asyncio.run(run())
    assert source.closed


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_nonempty_stream_declared_empty_is_rejected_and_closed(asynchronous):
    seen = []

    def handler(request):
        seen.append(request)
        return response({})

    source = RecordingInput(b"x")
    if asynchronous:

        async def run():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as pool:
                transport = AsyncTransport(
                    "https://unit.test", "platform-key", http_client=pool
                )
                agent = AsyncAgentHandle(
                    transport,
                    "ai_one",
                    "as_one",
                    AgentInstanceInfo.from_dict(instance(max_upload_bytes=10)),
                )
                try:
                    with pytest.raises(ValueError):
                        await agent.upload("empty.txt", source, 0)
                finally:
                    await transport.aclose()

        asyncio.run(run())
    else:
        _, transport, pool = sync_client(handler)
        agent = AgentHandle(
            transport,
            "ai_one",
            "as_one",
            AgentInstanceInfo.from_dict(instance(max_upload_bytes=10)),
        )
        try:
            with pytest.raises(ValueError):
                agent.upload("empty.txt", source, 0)
        finally:
            transport.close()
            pool.close()
    assert not seen
    assert source.read_sizes
    assert source.closed
