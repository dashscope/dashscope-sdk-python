# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Submit one Vidu reference-image task (official id, messages contract)."""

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
    args = parser.parse_args(argv)

    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    with Client() as client:
        job = client.images.jobs.create(
            model="vidu/vidu-image_reference2image",
            prompt=args.prompt,
            image_urls=[args.image_url],
            max_retries=0,
        )
        print(f"Task ID: {job.task_id}", flush=True)
        job = client.images.jobs.wait(job, poll_interval=5, max_interval=5)
        if job.succeeded:
            for url in job.image_urls:
                print(url)
        else:
            print(job.output)


if __name__ == "__main__":
    main()
