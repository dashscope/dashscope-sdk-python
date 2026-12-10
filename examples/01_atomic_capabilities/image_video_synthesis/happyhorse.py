# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Submit one HappyHorse text-to-video task and wait for the result."""

from dashscope import Client


def main():
    # Set DASHSCOPE_API_KEY and the workspace/region for your model.
    with Client() as client:
        job = client.videos.jobs.create(
            model="happyhorse-1.1-t2v",
            prompt="A paper train travels through a miniature city at night.",
            resolution="720P",
            ratio="16:9",
            duration=5,
        )
        print(f"Task ID: {job.task_id}", flush=True)
        job = client.videos.jobs.wait(job, poll_interval=15, max_interval=15)
        print(job.video_url if job.succeeded else job.output)


if __name__ == "__main__":
    main()
