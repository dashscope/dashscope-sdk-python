# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Translate text using Qwen-MT over OpenAI-compatible Chat."""

import argparse

from dashscope import Client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--source-lang", default="auto")
    parser.add_argument("--target-lang", required=True)
    parser.add_argument(
        "--term",
        nargs=2,
        metavar=("SOURCE", "TARGET"),
        action="append",
    )
    args = parser.parse_args(argv)
    options = {
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
    }
    if args.term:
        options["terms"] = [
            {"source": source, "target": target}
            for source, target in args.term
        ]

    with Client(protocol="openai") as client:
        result = client.chat.completions.create(
            model="qwen-mt-plus",
            messages=[{"role": "user", "content": args.text}],
            extra_body={"translation_options": options},
            max_retries=0,
        )
        print(result.output_text)


if __name__ == "__main__":
    main()
