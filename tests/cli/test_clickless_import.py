# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.

"""The CLI must import and render without the real ``click`` package.

typer>=0.26 vendors click as ``typer._click`` and no longer depends on
the real package, and ``click`` is not a declared dashscope dependency
(it used to arrive transitively via uvicorn). A fresh install therefore
may have no click at all; a module-level ``import click`` then crashes
every CLI invocation before any command runs.

Each case runs in a fresh interpreter: typer is imported first (older
typer needs click itself), then new ``import click`` statements are made
to fail -- mirroring a click-less environment where typer still works.
A subprocess keeps the block from leaking into the rest of the suite.
"""

import json
import subprocess
import sys
import textwrap

_BLOCK_CLICK = """\
import sys
import typer  # noqa: F401  (older typer imports click; load it first)


class _BlockClick:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "click" or fullname.startswith("click."):
            raise ModuleNotFoundError(f"No module named {fullname!r}")
        return None


for _name in [n for n in sys.modules if n == "click" or n.startswith("click.")]:
    del sys.modules[_name]
sys.meta_path.insert(0, _BlockClick())
"""


def _run_clickless(body: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_CLICK + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_errors_imports_without_click():
    result = _run_clickless(
        """
        import typer
        from dashscope.cli import errors

        assert errors._CLICK_PASSTHROUGH
        assert typer.Exit in errors._CLICK_PASSTHROUGH
        """,
    )
    assert result.returncode == 0, result.stderr


def test_cli_output_imports_without_click():
    result = _run_clickless(
        """
        from dashscope.cli import output
        """,
    )
    assert result.returncode == 0, result.stderr


def test_json_output_works_without_click():
    result = _run_clickless(
        """
        from dashscope.cli import output

        renderer = output.Renderer(fmt=output.JSON)
        renderer.print_json({"model": "qwen-plus", "ok": True})
        """,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"model": "qwen-plus", "ok": True}
