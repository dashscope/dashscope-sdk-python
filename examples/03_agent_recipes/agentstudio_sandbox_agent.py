# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Run a Harness Agent turn and release the instance, keeping its template.

Requires DASHSCOPE_AGENTSTUDIO_URL, DASHSCOPE_API_KEY and
DASHSCOPE_MODEL_BASE_URL. DASHSCOPE_MODEL_API_KEY supplies the separate model
credential; DASHSCOPE_MODEL selects the model. The platform key is not reused.
"""

import os

import dashscope
from dashscope.agentstudio.sandbox import (
    LaunchRequest,
    ModelConfig,
    OfficialImage,
)


def main() -> None:
    with dashscope.Client(
        base_url=os.environ["DASHSCOPE_AGENTSTUDIO_URL"],
    ) as client:
        agents = client.agentstudio.sandbox.agents
        accepted = agents.launch_async(
            LaunchRequest(
                image=OfficialImage.DEEPSEEK_HARNESS,
                model_config=ModelConfig(
                    base_url=os.environ["DASHSCOPE_MODEL_BASE_URL"],
                    model_id=os.environ.get("DASHSCOPE_MODEL"),
                    api_key=os.environ.get("DASHSCOPE_MODEL_API_KEY"),
                ),
            ),
        )
        try:
            agent = accepted.wait()
            result = agent.default_session.submit(
                "只计算7乘8并返回结果。",
            ).wait()
            if result.status != "SUCCEEDED":
                raise RuntimeError("Turn ended with " + result.status)
            print(result.text)
        finally:
            agents.release(accepted.instance_id).wait()


if __name__ == "__main__":
    main()
