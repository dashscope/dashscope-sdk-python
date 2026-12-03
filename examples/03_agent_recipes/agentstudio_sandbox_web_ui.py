# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Open a native Harness Web UI and close it on exit.

Requires DASHSCOPE_AGENTSTUDIO_URL and DASHSCOPE_API_KEY. Select deepseek-harness
or openclaw with DASHSCOPE_SANDBOX_IMAGE. DASHSCOPE_SANDBOX_ID reuses an instance;
DASHSCOPE_SANDBOX_TEMPLATE_ID creates an instance from an existing template.
For a new instance, model settings use DASHSCOPE_MODEL_BASE_URL,
DASHSCOPE_MODEL_API_KEY and optional DASHSCOPE_MODEL, independently of the SDK.
Closing releases newly created resources and preserves borrowed resources.
"""

import os
import webbrowser

import dashscope
from dashscope.agentstudio.sandbox import OfficialImage, WebUiOptions


def main() -> None:
    image = OfficialImage(
        os.environ.get("DASHSCOPE_SANDBOX_IMAGE", "deepseek-harness"),
    )
    sandbox_id = os.environ.get("DASHSCOPE_SANDBOX_ID")
    if sandbox_id:
        # Reuse the instance's existing model settings without overriding them.
        options = WebUiOptions(sandbox_id=sandbox_id)
    else:
        options = WebUiOptions(
            ready_template_id=os.environ.get("DASHSCOPE_SANDBOX_TEMPLATE_ID"),
            model_base_url=os.environ.get("DASHSCOPE_MODEL_BASE_URL"),
            model_id=os.environ.get("DASHSCOPE_MODEL"),
            model_api_key=os.environ.get("DASHSCOPE_MODEL_API_KEY"),
        )
    with dashscope.Client(
        base_url=os.environ["DASHSCOPE_AGENTSTUDIO_URL"],
    ) as client:
        preview = client.agentstudio.sandbox.sandboxes.open_web_ui(
            image,
            options,
        )
        try:
            print("Web UI Sandbox:", preview.sandbox_id)
            print(preview.preview_url)
            webbrowser.open(preview.preview_url)
            input("按回车关闭预览。")
        finally:
            preview.close()


if __name__ == "__main__":
    main()
