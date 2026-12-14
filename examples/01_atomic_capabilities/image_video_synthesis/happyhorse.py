# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Submit one HappyHorse text, image-to-video, reference or edit task."""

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
        choices=("text", "i2v", "reference", "edit"),
        default="text",
    )
    parser.add_argument("--prompt")
    parser.add_argument(
        "--reference-image",
        type=_public_url,
        action="append",
        default=[],
    )
    parser.add_argument("--video-url", type=_public_url)
    parser.add_argument("--image-url", type=_public_url)
    args = parser.parse_args(argv)

    options = {"resolution": "720P", "max_retries": 0}
    references = [
        {"type": "reference_image", "url": url} for url in args.reference_image
    ]
    if args.mode == "i2v":
        if not args.image_url or args.video_url or references:
            parser.error(
                "i2v requires --image-url and takes no video or reference images",
            )
        options.update(
            model="happyhorse-1.1-i2v",
            prompt=args.prompt or "Animate the subject in the first frame.",
            image_url=args.image_url,
            ratio="16:9",
            duration=5,
        )
    elif args.mode == "edit":
        if not args.video_url or not args.prompt or len(references) > 5:
            parser.error(
                "edit requires --video-url and --prompt; at most five reference images",
            )
        options.update(
            model="happyhorse-1.0-video-edit",
            prompt=args.prompt,
            media=[{"type": "video", "url": args.video_url}, *references],
            parameters={"audio_setting": "origin"},
        )
    elif args.mode == "reference":
        if args.video_url or not 1 <= len(references) <= 9:
            parser.error(
                "reference requires one to nine reference images and no video",
            )
        options.update(
            model="happyhorse-1.1-r2v",
            prompt=args.prompt or "Animate the subject in [Image 1].",
            media=references,
            ratio="16:9",
            duration=5,
        )
    else:
        if args.video_url or references:
            parser.error(
                "text mode takes no media; use --mode reference or edit",
            )
        options.update(
            model="happyhorse-1.1-t2v",
            prompt=args.prompt
            or "A paper train travels through a miniature city at night.",
            ratio="16:9",
            duration=5,
        )

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    with Client() as client:
        job = client.videos.jobs.create(**options)
        print(f"Task ID: {job.task_id}", flush=True)
        job = client.videos.jobs.wait(job, poll_interval=15, max_interval=15)
        print(job.video_url if job.succeeded else job.output)


if __name__ == "__main__":
    main()
