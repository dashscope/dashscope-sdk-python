# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for the shared offset-pagination abstraction (T4)."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import httpx
import pytest

from dashscope import AsyncClient, Client
from dashscope.resources._jobs import JobList
from dashscope.resources.files import FileList
from dashscope.resources.models import ModelList
from dashscope.types.pagination import BasePage

BASE_URL = "https://api.test.local/api/v1"


def _make_client(handler, **kwargs):
    mock = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=mock, base_url=BASE_URL)
    kwargs.setdefault("base_url", BASE_URL)
    return Client(api_key="sk-test", http_client=http_client, **kwargs)


def _make_async_client(handler, **kwargs):
    mock = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=mock, base_url=BASE_URL)
    kwargs.setdefault("base_url", BASE_URL)
    return AsyncClient(api_key="sk-test", http_client=http_client, **kwargs)


def _slice_page(
    catalog: List[Dict[str, Any]],
    key: str,
    params: Dict[str, str],
    *,
    envelope: str,
) -> Dict[str, Any]:
    """Build one page body for ``catalog`` from the request's query params."""
    page_no = int(params.get("page_no", 1))
    page_size = int(params.get("page_size", 10))
    start = (page_no - 1) * page_size
    window = catalog[start : start + page_size]
    page = {
        key: window,
        "page_no": page_no,
        "page_size": page_size,
        "total": len(catalog),
    }
    if envelope == "output":
        return {"request_id": "req-page", "output": page}
    return {"request_id": "req-page", "data": page}


# --- models.list (sync) ---------------------------------------------------


def _models_handler(catalog, seen):
    def handler(request):
        params = dict(request.url.params)
        seen.append(int(params.get("page_no", 1)))
        return httpx.Response(
            200,
            json=_slice_page(catalog, "models", params, envelope="output"),
        )

    return handler


def test_models_iter_yields_current_page_only():
    catalog = [{"model": f"m{i}", "provider": "dashscope"} for i in range(5)]
    seen: List[int] = []
    client = _make_client(_models_handler(catalog, seen))

    page = client.models.list(page_no=1, page_size=2)
    assert [m.model for m in page] == ["m0", "m1"]
    # Iterating the page does not itself fetch more pages.
    assert seen == [1]


def test_models_iter_pages_crosses_all_pages():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[int] = []
    client = _make_client(_models_handler(catalog, seen))

    page = client.models.list(page_no=1, page_size=2)
    collected = [m.model for p in page.iter_pages() for m in p]

    assert collected == ["m0", "m1", "m2", "m3", "m4"]
    assert seen == [1, 2, 3]


def test_models_next_page_advances_then_ends():
    catalog = [{"model": f"m{i}"} for i in range(3)]
    client = _make_client(_models_handler(catalog, []))

    first = client.models.list(page_no=1, page_size=2)
    assert first.has_next_page() is True
    second = first.next_page()
    assert second is not None
    assert second.page_no == 2
    assert [m.model for m in second] == ["m2"]
    assert second.has_next_page() is False
    assert second.next_page() is None


def test_models_boundary_exact_multiple_of_page_size():
    catalog = [{"model": f"m{i}"} for i in range(4)]
    seen: List[int] = []
    client = _make_client(_models_handler(catalog, seen))

    page = client.models.list(page_no=1, page_size=2)
    pages = list(page.iter_pages())
    assert [p.page_no for p in pages] == [1, 2]
    assert seen == [1, 2]


def test_models_boundary_partial_last_page():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    client = _make_client(_models_handler(catalog, []))

    page = client.models.list(page_no=1, page_size=2)
    pages = list(page.iter_pages())
    assert [len(p.models) for p in pages] == [2, 2, 1]


def test_models_boundary_empty_catalog():
    seen: List[int] = []
    client = _make_client(_models_handler([], seen))

    page = client.models.list(page_no=1, page_size=10)
    assert page.total_count == 0
    assert page.has_next_page() is False
    assert list(page.iter_pages()) == [page]
    assert seen == [1]


def test_models_provider_filter_is_server_side():
    # ``provider`` folds into the server-side ``providers`` filter: the gateway
    # returns only matching models and a total_count of the *filtered* set, so
    # pagination walks the filtered catalog instead of slicing each page
    # client-side (which left total_count pre-filter and hid other-page matches).
    catalog = [
        {"model": "a", "provider": "dashscope"},
        {"model": "b", "provider": "other"},
        {"model": "c", "provider": "dashscope"},
        {"model": "d", "provider": "other"},
    ]
    seen_providers: List[Any] = []

    def handler(request):
        providers = request.url.params.get_list("providers")
        seen_providers.append(providers)
        filtered = (
            [m for m in catalog if m["provider"] in providers]
            if providers
            else catalog
        )
        params = dict(request.url.params)
        return httpx.Response(
            200,
            json=_slice_page(filtered, "models", params, envelope="output"),
        )

    client = _make_client(handler)
    page = client.models.list(page_no=1, page_size=1, provider="dashscope")
    assert page.total_count == 2  # filtered total, not the catalog's 4
    assert [m.model for m in page] == ["a"]

    all_filtered = [m.model for p in page.iter_pages() for m in p]
    assert all_filtered == ["a", "c"]
    # The filter survives traversal: every fetched page carries providers.
    assert seen_providers == [["dashscope"], ["dashscope"]]


def test_model_dump_excludes_callback():
    catalog = [{"model": "m0"}]
    client = _make_client(_models_handler(catalog, []))
    page = client.models.list(page_no=1, page_size=10)

    dumped = page.model_dump()
    assert "_fetch_next" not in dumped
    assert not any(k.startswith("_") for k in dumped)
    assert dumped["models"] == [
        {
            "request_id": None,
            "status_code": None,
            "code": None,
            "message": None,
            "is_error": False,
            "headers": {},
            "model": "m0",
            "source": None,
            "provider": None,
            "open_source": None,
            "name": None,
            "description": None,
            "capabilities": [],
            "inference_provider": None,
            "features": [],
            "prices": [],
            "published_time": None,
            "inference_metadata": None,
            "model_info": None,
            "equivalent_snapshot": None,
            # SDK-injected query context (A2): default region, no workspace,
            # unfiltered service_site.
            "served_region": "cn-beijing",
            "workspace": None,
            "service_site": None,
        },
    ]


def test_base_page_without_callback_cannot_advance():
    # has_next_page() is pure arithmetic and stays true, but next_page() needs
    # an injected callback, so a standalone page cannot fetch.
    page = ModelList(page_no=1, page_size=2, total_count=5)
    assert page.has_next_page() is True
    assert page.next_page() is None


def test_list_models_share_base_page():
    for cls in (ModelList, FileList, JobList):
        assert issubclass(cls, BasePage)
    # The default items view is empty until a subclass maps its own list.
    assert BasePage().items == []


def test_base_page_accepts_the_wire_total_alias():
    # The alias lives on BasePage so every list model inherits it, and a page
    # parsed straight from a body traverses instead of reading a zero total.
    for cls in (ModelList, FileList, JobList):
        assert cls.model_validate({"total": 7}).total_count == 7


def _models_handler_no_echo(catalog, seen):
    """A gateway that reports ``total`` but echoes neither offset field."""

    def handler(request):
        params = dict(request.url.params)
        page_no = int(params.get("page_no", 1))
        page_size = int(params.get("page_size", 10))
        seen.append((page_no, page_size))
        # Turn a cursor regression into a failure instead of a hang.
        assert len(seen) <= 20, f"traversal did not terminate: {seen}"
        start = (page_no - 1) * page_size
        return httpx.Response(
            200,
            json={
                "request_id": "req-page",
                "output": {
                    "models": catalog[start : start + page_size],
                    "total": len(catalog),
                },
            },
        )

    return handler


def test_traversal_advances_when_the_gateway_omits_the_offset_echo():
    # With no echo every page parses at the ``page_no`` / ``page_size``
    # defaults, so advancing from the parsed fields would re-request page 2
    # forever. The resource binds the offsets it actually sent, and those
    # drive the cursor.
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[Any] = []
    client = _make_client(_models_handler_no_echo(catalog, seen))

    page = client.models.list(page_no=1, page_size=2)
    collected = [m.model for p in page.iter_pages() for m in p]

    assert collected == ["m0", "m1", "m2", "m3", "m4"]
    assert seen == [(1, 2), (2, 2), (3, 2)]


def test_bound_offsets_override_the_parsed_echo():
    page = ModelList.model_validate(
        {"page_no": 1, "page_size": 10, "total": 200},
    )
    calls: List[Any] = []
    page.bind_pagination(
        lambda no, size: calls.append((no, size)),
        requested_page_no=4,
        requested_page_size=25,
    )

    page.next_page()

    assert calls == [(5, 25)]


def test_bound_offsets_decide_when_the_list_is_exhausted():
    # 4 * 25 == 100 == total, so the bound offsets read as the last page
    # even though the parsed defaults (1 * 10) would not.
    page = ModelList.model_validate(
        {"page_no": 1, "page_size": 10, "total": 100},
    )
    calls: List[Any] = []
    page.bind_pagination(
        lambda no, size: calls.append((no, size)),
        requested_page_no=4,
        requested_page_size=25,
    )

    assert page.has_next_page() is False
    assert page.next_page() is None
    assert calls == []


# --- models.list (async) --------------------------------------------------


@pytest.mark.asyncio
async def test_models_async_iter_pages():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[int] = []
    client = _make_async_client(_models_handler(catalog, seen))

    page = await client.models.list(page_no=1, page_size=2)
    collected = [m.model async for p in page.iter_pages_async() for m in p]

    assert collected == ["m0", "m1", "m2", "m3", "m4"]
    assert seen == [1, 2, 3]


@pytest.mark.asyncio
async def test_models_async_traversal_advances_without_the_offset_echo():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[Any] = []
    client = _make_async_client(_models_handler_no_echo(catalog, seen))

    page = await client.models.list(page_no=1, page_size=2)
    collected = [m.model async for p in page.iter_pages_async() for m in p]

    assert collected == ["m0", "m1", "m2", "m3", "m4"]
    assert seen == [(1, 2), (2, 2), (3, 2)]


@pytest.mark.asyncio
async def test_models_async_next_page_ends():
    catalog = [{"model": f"m{i}"} for i in range(3)]
    client = _make_async_client(_models_handler(catalog, []))

    first = await client.models.list(page_no=1, page_size=2)
    second = await first.next_page_async()
    assert second is not None and second.page_no == 2
    assert await second.next_page_async() is None


@pytest.mark.asyncio
async def test_models_async_iter_current_page():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    client = _make_async_client(_models_handler(catalog, []))

    page = await client.models.list(page_no=1, page_size=2)
    assert [m.model async for m in page] == ["m0", "m1"]


@pytest.mark.asyncio
async def test_models_async_page_rejects_sync_next_page():
    # One BasePage serves both clients, so nothing static stops a caller
    # from pairing an async-fetched page with the sync traversal. The
    # resource binds a closure, not the coroutine function itself, so the
    # refusal has to come from the un-awaited result rather than from
    # inspecting the callback.
    catalog = [{"model": f"m{i}"} for i in range(5)]
    client = _make_async_client(_models_handler(catalog, []))

    page = await client.models.list(page_no=1, page_size=2)
    with pytest.raises(TypeError, match="next_page_async"):
        page.next_page()


@pytest.mark.asyncio
async def test_models_async_page_rejects_sync_iter_pages():
    # Same refusal, reached through the generator: consuming it must raise
    # the actionable TypeError rather than an AttributeError on a coroutine.
    catalog = [{"model": f"m{i}"} for i in range(5)]
    client = _make_async_client(_models_handler(catalog, []))

    page = await client.models.list(page_no=1, page_size=2)
    with pytest.raises(TypeError, match="iter_pages_async"):
        list(page.iter_pages())


def test_sync_page_next_page_leaves_no_unawaited_coroutine():
    # The guard closes the coroutine it rejects, so a mis-traversal does not
    # also leak "coroutine ... was never awaited" into the test run.
    page = ModelList(models=[], page_no=1, page_size=1, total_count=5)

    async def fetch(page_no, page_size):
        return ModelList(
            models=[],
            page_no=page_no,
            page_size=1,
            total_count=5,
        )

    page.bind_pagination(fetch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="next_page_async"):
            page.next_page()
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_sync_page_next_page_still_advances():
    # The async guard must not trip on a plain callable.
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[int] = []
    client = _make_client(_models_handler(catalog, seen))

    page = client.models.list(page_no=1, page_size=2)
    second = page.next_page()
    assert second is not None and second.page_no == 2
    assert seen == [1, 2]


# --- files.list (sync) ----------------------------------------------------


def test_files_iter_pages():
    catalog = [{"file_id": f"f{i}", "name": f"f{i}.jsonl"} for i in range(3)]

    def handler(request):
        params = dict(request.url.params)
        return httpx.Response(
            200,
            json=_slice_page(catalog, "files", params, envelope="data"),
        )

    client = _make_client(handler)
    page = client.files.list(page_no=1, page_size=2)
    assert isinstance(page, FileList)
    assert [f.file_id for p in page.iter_pages() for f in p] == [
        "f0",
        "f1",
        "f2",
    ]


# --- jobs.list (sync) -----------------------------------------------------


def test_jobs_list_total_alias_and_traversal():
    catalog = [
        {"task_id": f"t{i}", "task_status": "SUCCEEDED"} for i in range(5)
    ]
    seen: List[int] = []

    def handler(request):
        params = dict(request.url.params)
        seen.append(int(params.get("page_no", 1)))
        page_no = int(params.get("page_no", 1))
        page_size = int(params.get("page_size", 10))
        start = (page_no - 1) * page_size
        return httpx.Response(
            200,
            json={
                "request_id": "req-jobs",
                "tasks": catalog[start : start + page_size],
                "page_no": page_no,
                "page_size": page_size,
                "total": len(catalog),
            },
        )

    client = _make_client(handler)
    page = client.images.jobs.list(page_no=1, page_size=2)

    assert isinstance(page, JobList)
    # Wire ``total`` is surfaced as ``total_count`` and via the ``total`` prop.
    assert page.total_count == 5
    assert page.total == 5
    assert page.has_next_page() is True

    collected = [t.task_id for p in page.iter_pages() for t in p]
    assert collected == ["t0", "t1", "t2", "t3", "t4"]
    assert seen == [1, 2, 3]


def test_jobs_list_model_dump_uses_total_count():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "request_id": "req-jobs",
                "tasks": [],
                "page_no": 1,
                "page_size": 10,
                "total": 0,
            },
        )

    client = _make_client(handler)
    page = client.images.jobs.list()
    dumped = page.model_dump()
    assert "total_count" in dumped
    assert "_fetch_next" not in dumped


# --- extra_query must not pin the traversal offsets ------------------------


def _capped_models_handler(catalog, seen):
    """Record ``(page_no, page_size, flag)``; fail instead of hanging."""

    def handler(request):
        params = dict(request.url.params)
        seen.append(
            (
                int(params.get("page_no", 1)),
                int(params.get("page_size", 10)),
                params.get("flag"),
            ),
        )
        assert len(seen) <= 10, f"traversal did not terminate: {seen}"
        return httpx.Response(
            200,
            json=_slice_page(catalog, "models", params, envelope="output"),
        )

    return handler


def test_models_iter_pages_extra_query_page_no_does_not_pin_pages():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[Any] = []
    client = _make_client(_capped_models_handler(catalog, seen))
    query = {"page_no": 1, "flag": "x"}

    page = client.models.list(page_no=1, page_size=2, extra_query=query)
    collected = [m.model for p in page.iter_pages() for m in p]

    assert collected == ["m0", "m1", "m2", "m3", "m4"]
    assert [(no, flag) for no, _, flag in seen] == [
        (1, "x"),
        (2, "x"),
        (3, "x"),
    ]
    assert query == {"page_no": 1, "flag": "x"}


@pytest.mark.asyncio
async def test_models_async_iter_pages_extra_query_page_no_does_not_pin():
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[Any] = []
    client = _make_async_client(_capped_models_handler(catalog, seen))

    page = await client.models.list(
        page_no=1,
        page_size=2,
        extra_query={"page_no": 1, "flag": "x"},
    )
    collected = [m.model async for p in page.iter_pages_async() for m in p]

    assert collected == ["m0", "m1", "m2", "m3", "m4"]
    assert [(no, flag) for no, _, flag in seen] == [
        (1, "x"),
        (2, "x"),
        (3, "x"),
    ]
    await client.aclose()


def test_models_iter_pages_extra_query_page_size_does_not_resize():
    # The first page honors the caller's window override; later pages use
    # the size the traversal advances with, so offsets stay aligned.
    catalog = [{"model": f"m{i}"} for i in range(5)]
    seen: List[Any] = []
    client = _make_client(_capped_models_handler(catalog, seen))

    page = client.models.list(
        page_no=1,
        page_size=2,
        extra_query={"page_size": 1},
    )
    list(page.iter_pages())

    assert [(no, size) for no, size, _ in seen] == [(1, 1), (2, 2), (3, 2)]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_files_iter_pages_extra_query_page_no_does_not_pin(use_async):
    catalog = [{"file_id": f"f{i}", "name": f"f{i}.jsonl"} for i in range(3)]
    seen: List[int] = []

    def handler(request):
        params = dict(request.url.params)
        seen.append(int(params.get("page_no", 1)))
        assert len(seen) <= 10, f"traversal did not terminate: {seen}"
        return httpx.Response(
            200,
            json=_slice_page(catalog, "files", params, envelope="data"),
        )

    if use_async:
        async with _make_async_client(handler) as client:
            page = await client.files.list(
                page_no=1,
                page_size=2,
                extra_query={"page_no": 1},
            )
            ids = [f.file_id async for p in page.iter_pages_async() for f in p]
    else:
        with _make_client(handler) as client:
            page = client.files.list(
                page_no=1,
                page_size=2,
                extra_query={"page_no": 1},
            )
            ids = [f.file_id for p in page.iter_pages() for f in p]

    assert ids == ["f0", "f1", "f2"]
    assert seen == [1, 2]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_jobs_iter_pages_extra_query_page_no_does_not_pin(use_async):
    catalog = [
        {"task_id": f"t{i}", "task_status": "SUCCEEDED"} for i in range(5)
    ]
    seen: List[int] = []

    def handler(request):
        params = dict(request.url.params)
        seen.append(int(params.get("page_no", 1)))
        assert len(seen) <= 10, f"traversal did not terminate: {seen}"
        page_no = int(params.get("page_no", 1))
        page_size = int(params.get("page_size", 10))
        start = (page_no - 1) * page_size
        return httpx.Response(
            200,
            json={
                "request_id": "req-jobs",
                "tasks": catalog[start : start + page_size],
                "page_no": page_no,
                "page_size": page_size,
                "total": len(catalog),
            },
        )

    if use_async:
        async with _make_async_client(handler) as client:
            page = await client.images.jobs.list(
                page_no=1,
                page_size=2,
                extra_query={"page_no": 1},
            )
            ids = [t.task_id async for p in page.iter_pages_async() for t in p]
    else:
        with _make_client(handler) as client:
            page = client.images.jobs.list(
                page_no=1,
                page_size=2,
                extra_query={"page_no": 1},
            )
            ids = [t.task_id for p in page.iter_pages() for t in p]

    assert ids == ["t0", "t1", "t2", "t3", "t4"]
    assert seen == [1, 2, 3]
