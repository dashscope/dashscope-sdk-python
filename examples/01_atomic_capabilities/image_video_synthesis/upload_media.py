# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Upload a local file and print its temporary oss:// input URL."""

import argparse
from pathlib import Path

from dashscope import Client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument(
        "--model",
        default="wan2.7-i2v",
        help="the model that will consume the uploaded asset",
    )
    args = parser.parse_args(argv)

    if not args.file.is_file():
        parser.error(f"file not found: {args.file}")

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    # The returned oss:// URL is a temporary input reference for the
    # selected model, not a public download URL.
    with Client() as client:
        url = client.uploads.upload(file=args.file, model=args.model)
        print(url)


if __name__ == "__main__":
    main()
