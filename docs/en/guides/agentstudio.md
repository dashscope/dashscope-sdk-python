---
description: "Create a managed agent, run a session, consume events, manage Sandboxes and Harness Agents, and choose the right AgentStudio example."
---
# AgentStudio

Use AgentStudio when the service should own the agent and its sessions. If your application owns the history and executes tools itself, start with [chat and tool calls](chat.md) instead.

## Run one managed turn

1. Set `DASHSCOPE_API_KEY` and `DASHSCOPE_WORKSPACE`. Get the management client via `client.agentstudio`. For a custom AgentStudio endpoint, set `DASHSCOPE_AGENTSTUDIO_URL`; do not point the ordinary inference `base_url` at it.
2. Create an agent with `studio.agents.create(...)`. Open a session with `studio.sessions.create(agent=agent.id, ...)`, optionally specifying an environment.
3. Send a user event with `studio.sessions.events.send(session.id, [user_message("Hello")])`. Open `studio.sessions.events.stream(session.id)` with `with` and consume `stream.text_stream` or inspect raw events. A `running` status is not the end of the turn, and `idle` with `requires_action` can mean approval is waiting.
4. Archive demo sessions and other resources you created when finished; use a test workspace for learning.

The mounted client borrows the parent’s HTTP pool. The dedicated AgentStudio endpoint takes precedence over the inference base URL. Read requests use the configured retry budget; management writes (such as creating a session or starting a deployment run) are not automatically replayed by the SDK. After a timeout, check the resource before submitting again. `text_stream` yields assistant text only; iterate the events themselves for user messages and tool output. With `AsyncClient`, open the stream with `async with await studio.sessions.events.stream(session.id) as stream:`.

## Sandbox, Harness Agents and Web UI

`client.agentstudio.sandbox` mounts the Sandbox API on first use, sharing the AgentStudio endpoint and HTTP pool (the examples point `dashscope.Client(base_url=...)` at `DASHSCOPE_AGENTSTUDIO_URL`). It exposes `templates`, `sandboxes`, `agents` and `template_files`; `SandboxClient` / `AsyncSandboxClient` can also be created directly.

- Sandbox lifecycle: `templates.create(TemplateCreateRequest(...))` → `templates.wait_ready(...)` → `sandboxes.create(SandboxCreateRequest(template_id=...))` → `instance.connect(...)`. Release the instance and delete the template when done.
- Harness Agents: `accepted = agents.launch_async(LaunchRequest(image=..., model_config=ModelConfig(...)))` takes separate model credentials (`base_url`, `api_key`); the platform key is not reused.
  In `try`, wait for `agent = accepted.wait()` before running `agent.default_session.submit(...).wait()`. In `finally`, call `agents.release(accepted.instance_id).wait()` to confirm release.
- To attach to a running DeepSeek Harness or OpenClaw sandbox, replace `sbx-...` with its ID from the console.
  Call `agent = agents.launch(LaunchRequest(sandbox_id="sbx-..."))` and chat through `agent.default_session`. The platform infers the Harness from the sandbox template.
  **Releasing the Agent also releases the original sandbox.** To keep the sandbox running, avoid calling `agent.release()` or `agents.release(agent.id)`.
- Native Web UI: `sandboxes.open_web_ui(image, WebUiOptions(...))` returns a `preview_url`. `preview.close()` releases only the resources it created; reused instances and templates are preserved.

| Next step | Example |
| --- | --- |
| Run the full environment → agent → session → stream flow | [AgentStudio quickstart](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio.py) |
| Schedule and observe a managed run | [Deployments](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_deployments.py) |
| Publish, pin, bind and archive a Workflow | [Dynamic Workflow recipe](recipes.md#dynamic-workflows) |
| Manage Sandbox templates and instances | [Sandbox lifecycle](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox.py) |
| Run a Harness Agent turn with separate model credentials | [Sandbox Agent](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_agent.py) |
| Open a native Harness Web UI preview | [Sandbox Web UI](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_sandbox_web_ui.py) |

See the [AgentStudio API](../reference/agentstudio.md) for event helpers, approval responses and async resource classes.
