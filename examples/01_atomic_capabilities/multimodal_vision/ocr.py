# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Recognize a document image via native Qwen OCR."""

import argparse
from urllib.parse import urlsplit

from dashscope import Client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-url", required=True)
    parser.add_argument(
        "--task",
        choices=("advanced_recognition", "document_parsing", "table_parsing"),
        default="advanced_recognition",
    )
    parser.add_argument("--no-rotate", action="store_true")
    args = parser.parse_args(argv)
    try:
        url = urlsplit(args.image_url)
    except ValueError:
        parser.error("provide a public HTTP(S) image URL")
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
    ):
        parser.error("provide a public HTTP(S) image URL")

    part = {"image": args.image_url}
    if args.no_rotate:
        part["enable_rotate"] = False
    with Client(protocol="native") as client:
        result = client.multimodal.chat.create(
            model="qwen3.5-ocr",
            messages=[{"role": "user", "content": [part]}],
            parameters={"ocr_options": {"task": args.task}},
            max_retries=0,
        )
        print(result.output_text)


if __name__ == "__main__":
    main()
