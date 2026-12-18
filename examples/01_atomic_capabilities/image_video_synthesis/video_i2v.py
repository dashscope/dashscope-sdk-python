# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Submit one wan2.7 image-to-video task via the image_url shorthand."""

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
    parser.add_argument("--image-url", type=_public_url, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--last-frame", type=_public_url)
    args = parser.parse_args(argv)

    media = (
        [{"type": "last_frame", "url": args.last_frame}]
        if args.last_frame
        else None
    )
    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    with Client() as client:
        job = client.videos.jobs.create(
            model="wan2.7-i2v",
            prompt=args.prompt,
            image_url=args.image_url,
            media=media,
            resolution="720P",
            max_retries=0,
        )
        print(f"Task ID: {job.task_id}", flush=True)
        job = client.videos.jobs.wait(job, poll_interval=15, max_interval=15)
        print(job.video_url if job.succeeded else job.output)


if __name__ == "__main__":
    main()
