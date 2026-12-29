# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Stream one Qwen-Deep-Research turn; review any clarification before continuing."""

import argparse

from dashscope import Client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--clarification",
        help="Previous assistant clarification",
    )
    parser.add_argument("--answer", help="Your reply to that clarification")
    args = parser.parse_args(argv)
    if bool(args.clarification) != bool(args.answer):
        parser.error("provide --clarification and --answer together")
    messages = [{"role": "user", "content": args.question}]
    if args.clarification:
        messages.extend(
            [
                {"role": "assistant", "content": args.clarification},
                {"role": "user", "content": args.answer},
            ],
        )

    last_phase = None
    # Configure a Beijing workspace and the API key for that region.
    with Client(protocol="native", region="cn-beijing") as client:
        stream = client.chat.completions.create(
            model="qwen-deep-research",
            messages=messages,
            stream=True,
            incremental_output=True,
            max_retries=0,
        )
        try:
            # Pylint cannot infer the stream=True overload.
            # pylint: disable-next=not-an-iterable
            for chunk in stream:
                delta = chunk.delta
                if delta is None:
                    continue
                phase = (delta.model_extra or {}).get("phase")
                if phase and phase != last_phase:
                    print(f"\n[{phase}]", flush=True)
                    last_phase = phase
                if delta.content:
                    print(delta.content, end="", flush=True)
        finally:
            stream.close()
    print()


if __name__ == "__main__":
    main()
