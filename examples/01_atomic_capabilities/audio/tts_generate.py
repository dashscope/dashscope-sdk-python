# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Generate prompt-driven audio with qwen-audio-3.1-tts-next (non-streaming)."""

import argparse
from urllib.parse import urlsplit

from dashscope import Client


def _public_url(value):
    try:
        url = urlsplit(value)
    except ValueError:
        raise argparse.ArgumentTypeError("invalid media URL") from None
    if (
        url.scheme not in ("https", "http")
        or not url.hostname
        or url.username is not None
    ):
        raise argparse.ArgumentTypeError("provide a public HTTP(S) media URL")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-prompt", required=True)
    parser.add_argument(
        "--reference-url",
        type=_public_url,
        action="append",
        default=[],
        help="reference clip; at most three, addressed as @voice1..@voice3",
    )
    parser.add_argument("--format", default="wav")
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--channels", type=int, default=1)
    args = parser.parse_args(argv)

    if len(args.reference_url) > 3:
        parser.error("at most three reference clips")
    references = (
        [{"audio_url": url} for url in args.reference_url]
        if args.reference_url
        else None
    )

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    with Client() as client:
        result = client.audio.tts.http.generate(
            args.text_prompt,
            references=references,
            format=args.format,
            sample_rate=args.sample_rate,
            channels=args.channels,
            max_retries=0,
        )
        print(f"audio url: {result.audio_url}")
        print(f"duration: {result.audio_duration}")


if __name__ == "__main__":
    main()