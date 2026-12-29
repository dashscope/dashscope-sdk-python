---
description: "Choose between HTTP and WebSocket for TTS, recognition, batch transcription, and realtime conversations."
---
# Audio (TTS, ASR, realtime)

Pick a transport by what the application needs to send and receive, not just by whether it needs streaming.

| I want to… | Start with | Example |
| --- | --- | --- |
| Convert text to audio over HTTP | `client.audio.tts.http.synthesize()` or `.stream()` | [HTTP TTS](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/tts_http.py) |
| Synthesize over WebSocket | `client.audio.tts.websocket.synthesize()` or `.stream()` | [WebSocket TTS](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/tts_websocket.py) |
| Transcribe a recording as a job | `client.audio.asr.jobs.create()` and `.wait()` | [Batch transcription](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/asr_file.py) |
| Transcribe audio incrementally over WebSocket | `client.audio.asr.recognize()` or `.recognize_file()` | [WebSocket ASR](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/asr_websocket.py) |
| Talk to a realtime model | `client.audio.realtime.connect()` for Omni/Qwen-Audio; `client.audio.live.connect()` for Qwen Live | [Realtime Omni](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/realtime_omni.py), [Qwen Live guide](qwen-live-python-sdk.md) |
| Transcribe or analyze meetings | `client.tingwu` | [TingWu](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/tingwu.py) |

`audio.tts.websocket` is an alias for `audio.tts`; the original methods still work.

Use `client.audio.tts.http.generate(text_prompt=...)` for `qwen-audio-3.1-tts-next`. It takes an audio prompt, not the TTS `voice` argument. Optional `references` contain audio URLs or audio data URIs. Read `audio_url` and `audio_duration` from the result; both clients support this non-streaming method.

List transcription tasks with `client.audio.asr.jobs.list(model_name="paraformer-v2")`. Listing uses the shared native task endpoint; without a model filter, the page can include other task types. To cancel a pending transcription that supports cancellation, use `.jobs.cancel(task_id)`; it does not wait, and the service decides whether cancellation is allowed. The same methods are available on `AsyncClient`.

??? example "asr_tasks.py (list and cancel transcription tasks)"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/asr_tasks.py"
    ```

## Translate recorded audio or video

`qwen3-livetranslate-flash` uses `Client(protocol="openai").chat.completions.create(stream=True)`, not WebSocket, WebRTC, or `/tasks`. Send a single user message with `input_audio` (including its `format`) or `video_url`. Put `translation_options` and `modalities` in `extra_body`. For WAV audio, also pass `audio={"voice": "Cherry", "format": "wav"}` and read each `chunk.delta.audio["data"]` base64 fragment. Usage-only frames have no `delta`. This example counts audio fragments without writing files.

??? example "Full example (requires a public media URL)"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/translate_media.py"
    ```

## Before connecting

- Match the model's format, sample rate, and channel count. Verify with a small recording before adding a microphone or continuous playback.
- WebSocket voice sessions are sync-only. For async speech over HTTP, see [async client](async.md).
- Qwen Live has a different event protocol from Omni/Qwen-Audio: follow its guide rather than changing only the model name. Close sessions when finished and handle disconnects in the application.

See the [audio examples catalog](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/README.md) for commands and input files, and the [Audio API](../reference/audio.md) for exact signatures.

## Choose a recorded-audio recognition endpoint

- **Background jobs:** use `audio.asr.jobs.create()` for Paraformer, Fun-ASR and Qwen FileTrans. The SDK sends one input URL for `qwen3-asr-flash-filetrans` and an array for `qwen-audio-3.1-asr-flash-filetrans`. With the 3.1 model, pass a `context=` message list for recognition hints and `parameters={"diarization_enabled": True}` for speaker labels. Pass one URL for the older Qwen3 model. Query the same task for the per-file result URL.
- **Direct results:** use native `multimodal.chat.create()` (no task ID). For `qwen3-asr-flash`, use `messages=[{"role": "user", "content": [{"audio": audio_url}]}]` and set recognition options in `parameters["asr_options"]`. Fun-ASR Flash uses a different input shape, so pass `extra_input={"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": audio_url}}]}]}` with the model's `format` and `sample_rate` in `parameters`. Both methods work on `AsyncClient` with `await`.
