# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Generate or edit an image through the OpenAI-compatible endpoint."""

import argparse

from dashscope import Client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--image",
        help="public HTTP(S) URL or data:image/...;base64 payload for editing",
    )
    args = parser.parse_args(argv)

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    # With an explicit base_url the SDK uses it as the service root;
    # only the default gateway appends /compatible-mode/v1.
    with Client() as client:
        response = client.images.generate_openai(
            model="qwen-image-3.0-pro",
            prompt=args.prompt,
            image=args.image,
            response_format="url",
        )
        for item in response.data:
            print(item.url)


if __name__ == "__main__":
    main()
