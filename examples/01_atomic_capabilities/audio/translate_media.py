# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Translate a recorded audio or video file via compatible-mode Chat SSE."""

import argparse
from urllib.parse import urlsplit

from dashscope import Client


def _public_url(value):
    try:
        url = urlsplit(value)
    except ValueError:
        raise argparse.ArgumentTypeError("invalid media URL") from None
    if url.scheme not in ("https", "http") or not url.hostname or url.username is not None:
        raise argparse.ArgumentTypeError("provide a public HTTP(S) media URL")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio-url", type=_public_url)
    source.add_argument("--video-url", type=_public_url)
    parser.add_argument("--audio-format", default="wav")
    parser.add_argument("--source-lang", help="Source language (omit for auto-detection)")
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--voice", help="Request WAV audio as well as text")
    args = parser.parse_args(argv)

    if args.audio_url:
        part = {"type": "input_audio", "input_audio": {"data": args.audio_url, "format": args.audio_format}}
    else:
        part = {"type": "video_url", "video_url": {"url": args.video_url}}
    translation_options = {"target_lang": args.target_lang}
    if args.source_lang:
        translation_options["source_lang"] = args.source_lang
    extra_body = {"translation_options": translation_options, "modalities": ["text"]}
    if args.voice:
        extra_body["modalities"].append("audio")
        extra_body["audio"] = {"voice": args.voice, "format": "wav"}

    # Set DASHSCOPE_API_KEY and the workspace/region for the model.
    audio_chunks = 0
    with Client(protocol="openai") as client:
        stream = client.chat.completions.create(
            model="qwen3-livetranslate-flash",
            messages=[{"role": "user", "content": [part]}],
            stream=True,
            extra_body=extra_body,
            max_retries=0,
        )
        try:
            for chunk in stream:
                delta = chunk.delta
                if delta is None:
                    continue  # The usage-only chunk has no choices.
                if delta.content:
                    print(delta.content, end="", flush=True)
                audio = getattr(delta, "audio", None)
                if isinstance(audio, dict) and audio.get("data"):
                    audio_chunks += 1
        finally:
            stream.close()
    print()
    if args.voice:
        print(f"Received {audio_chunks} base64 audio chunks.")


if __name__ == "__main__":
    main()
