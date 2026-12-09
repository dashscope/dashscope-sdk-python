# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Create a template and Sandbox, connect, then release both resources.

Requires DASHSCOPE_AGENTSTUDIO_URL and DASHSCOPE_API_KEY.
"""

import os

import dashscope
from dashscope.agentstudio.sandbox import (
    ConnectionOptions,
    OfficialImage,
    SandboxCreateRequest,
    TemplateCreateRequest,
)


def main() -> None:
    with dashscope.Client(
        base_url=os.environ["DASHSCOPE_AGENTSTUDIO_URL"],
    ) as client:
        sandbox = client.agentstudio.sandbox
        template = sandbox.templates.create(
            TemplateCreateRequest(
                name="python-sandbox-example",
                image=OfficialImage.CODE_INTERPRETER,
                cpu_count=1,
                memory_mb=2048,
            ),
        )
        try:
            build_id = (
                template.build_id
                or sandbox.templates.get(
                    template.id,
                ).build_id
            )
            sandbox.templates.wait_ready(template.id, build_id)
            instance = sandbox.sandboxes.create(
                SandboxCreateRequest(template_id=template.id, timeout=600),
            )
            try:
                instance.connect(ConnectionOptions(timeout=600))
                print(instance.id, instance.get().state)
            finally:
                instance.release()
        finally:
            sandbox.templates.delete(template.id)


if __name__ == "__main__":
    main()
