# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Digital-human flow: face check, then wan2.2-s2v or videoretalk."""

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
    parser.add_argument(
        "--mode",
        choices=("detect", "s2v", "retalk"),
        default="detect",
    )
    parser.add_argument("--image-url", type=_public_url, required=True)
    parser.add_argument("--audio-url", type=_public_url)
    parser.add_argument("--video-url", type=_public_url)
    args = parser.parse_args(argv)

    if args.mode == "s2v" and not args.audio_url:
        parser.error("s2v requires --audio-url")
    if args.mode == "retalk" and not (args.audio_url and args.video_url):
        parser.error("retalk requires --video-url and --audio-url")

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    with Client() as client:
        if args.mode == "detect":
            result = client.videos.detect_face(args.image_url)
            print(f"check_pass: {result.check_pass}")
            return
        if args.mode == "s2v":
            options = {
                "model": "wan2.2-s2v",
                "extra_input": {"audio_url": args.audio_url},
            }
        else:
            options = {
                "model": "videoretalk",
                "extra_input": {
                    "video_url": args.video_url,
                    "audio_url": args.audio_url,
                },
            }
        job = client.videos.jobs.create(
            image_url=args.image_url,
            max_retries=0,
            **options,
        )
        print(f"Task ID: {job.task_id}", flush=True)
        job = client.videos.jobs.wait(job, poll_interval=15, max_interval=15)
        print(job.video_url if job.succeeded else job.output)


if __name__ == "__main__":
    main()
