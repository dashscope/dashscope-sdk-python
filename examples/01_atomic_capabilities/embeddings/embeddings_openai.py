# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Embed texts through the OpenAI-compatible /embeddings endpoint."""

import argparse

from dashscope import Client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument("--dimensions", type=int, default=1024)
    args = parser.parse_args(argv)

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    # With an explicit base_url the SDK uses it as the service root;
    # only the default gateway appends /compatible-mode/v1.
    with Client() as client:
        response = client.embeddings.create_openai(
            model="text-embedding-v4",
            input=args.text,
            dimensions=args.dimensions,
            encoding_format="float",
        )
        for item in response.data:
            print(f"index={item.index}, embedding dim={len(item.embedding)}")


if __name__ == "__main__":
    main()
