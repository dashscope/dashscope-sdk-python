---
description: "按任务选择 HTTP 或 WebSocket，完成语音合成、识别、批量转写与实时对话。"
---
# 语音（TTS / ASR / 实时）

按应用需要发送和接收的数据选择传输方式，不要只看是否需要流式。

| 要做的事 | SDK 入口 | 示例 |
| --- | --- | --- |
| 用 HTTP 将文本转成音频 | `client.audio.tts.http.synthesize()` 或 `.stream()` | [HTTP 合成](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/tts_http.py) |
| 用 WebSocket 合成语音 | `client.audio.tts.websocket.synthesize()` 或 `.stream()` | [WebSocket 合成](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/tts_websocket.py) |
| 将录音提交为转写任务 | `client.audio.asr.jobs.create()` 与 `.wait()` | [批量转写](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/asr_file.py) |
| 用 WebSocket 边发送音频边识别 | `client.audio.asr.recognize()` 或 `.recognize_file()` | [WebSocket 识别](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/asr_websocket.py) |
| 和实时模型对话 | Omni/Qwen-Audio 用 `client.audio.realtime.connect()`；Qwen Live 用 `client.audio.live.connect()` | [Omni 示例](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/realtime_omni.py)、[Qwen Live 指南](qwen-live-python-sdk.md) |
| 转写或分析会议 | `client.tingwu` | [听悟](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/tingwu.py) |

`audio.tts.websocket` 是 `audio.tts` 的别名，原方法仍可使用。

音频生成（`qwen-audio-3.1-tts-next`）使用 `client.audio.tts.http.generate(text_prompt=...)`，不传 TTS 的 `voice`。可传 `references=[{"audio_url": "..."}]` 或音频 data URI；结果的 `audio_url` 和 `audio_duration` 分别是临时下载地址和时长。同步与异步客户端均支持。

用 `client.audio.asr.jobs.list(model_name="paraformer-v2")` 按模型查询转写任务。列表走原生任务接口，不指定模型时也可能包含其他任务。用 `.jobs.cancel(task_id)` 取消支持取消且仍在排队的任务；调用不会等待，能否取消以服务端为准。`AsyncClient` 提供相同方法。

??? example "asr_tasks.py（转写任务列表与取消）"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/asr_tasks.py"
    ```

## 非实时音视频翻译

`qwen3-livetranslate-flash` 复用 `Client(protocol="openai").chat.completions.create(stream=True)`；不是 WebSocket、WebRTC 或 `/tasks`。传一条用户消息，内容为 `input_audio`（含 `format`）或 `video_url`。在 `extra_body` 中设置 `translation_options` 与 `modalities`。需要音频时，再传 `audio={"voice": "Cherry", "format": "wav"}`，逐个读取 `chunk.delta.audio["data"]` 中的 Base64 片段；用量帧没有 `delta`。本示例仅统计音频分片，不会落盘。

??? example "完整示例（需要公网素材 URL）"
    ```python
    --8<-- "examples/01_atomic_capabilities/audio/translate_media.py"
    ```

## 连接前先检查

- 音频格式、采样率、声道数须符合模型要求。先用一小段录音验证，再接入麦克风或连续播放。
- WebSocket 语音会话仅支持同步。需要 HTTP 异步语音能力时，见[异步客户端](async.md)。
- Qwen Live 与 Omni/Qwen-Audio 的事件协议不同，不能只替换模型名。使用结束后关闭会话，断线后由应用处理。

命令和输入文件见[语音示例目录](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/01_atomic_capabilities/audio/README.md)，详细签名见[语音 API](../reference/audio.md)。

## 选择录音文件识别接口

- **后台任务：** Paraformer、Fun-ASR 和 Qwen FileTrans 使用 `audio.asr.jobs.create()`。`qwen3-asr-flash-filetrans` 只接收一个 URL，SDK 将其序列化为 `file_url`；`qwen-audio-3.1-asr-flash-filetrans` 使用 `file_urls` 数组，可用 `context=` 传递上下文消息，用 `parameters={"diarization_enabled": True}` 区分说话人。根据同一个任务 ID 查询各文件的转写结果 URL。
- **直接返回：** 使用原生 `multimodal.chat.create()`，不生成任务 ID。`qwen3-asr-flash` 用 `messages=[{"role": "user", "content": [{"audio": audio_url}]}]`，在 `parameters["asr_options"]` 设置识别选项。Fun-ASR Flash 的输入格式不同，用 `extra_input={"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": audio_url}}]}]}`，并在 `parameters` 传入模型要求的 `format` 和 `sample_rate`。`AsyncClient` 使用相同入口并加 `await`。
