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

## Deployments

Each deployment run creates a session with the configured resources and sandbox
settings. Updates apply to future sessions. With `AsyncClient`, await each call.

Use `studio.deployments` with an existing agent ID (`agent_id`). This example
mounts the `main` branch of a private HTTPS repository and a read-only built-in
memory store. It keeps sandbox snapshots for two days.

```python
import os

from dashscope.agentstudio import user_message

deployment = studio.deployments.create(
    name="project-report",
    agent={"id": agent_id},
    initial_events=[user_message("Prepare a project report.")],
    resources=[
        {
            "type": "git_repository",
            "url": os.environ["DASHSCOPE_GIT_URL"],
            "authorization_token": os.environ["DASHSCOPE_GIT_TOKEN"],
            "checkout": {"type": "branch", "name": "main"},
            "mount_path": "/workspace/repo",
        },
        {
            "type": "memory_store",
            "provider": "default",
            "memory_store_id": os.environ["DASHSCOPE_MEMORY_STORE_ID"],
            "access": "read_only",
        },
    ],
    sandbox={"enable_snapshot": True, "snapshot_persistent_seconds": 172800},
)
saved = studio.deployments.retrieve(deployment.id)
print(saved.resources[0].has_authorization_token, saved.sandbox.enable_snapshot)
```

- **Git** — Omit `authorization_token` for a public repository. For the same
  repository URL, omit the token on update to keep it or supply a new one to
  replace it. Retrieve and list return only `has_authorization_token` for the credential.
  An optional `mount_path` must be under `/workspace/`.
- **Files** — Use type `file` with `file_id` and a `mount_path` under `/uploads/`.
- **Memory** — Use one provider per deployment. Both providers require
  `memory_store_id` and omit `mount_path`. The built-in provider is `default`.
  Bailian (`agentstudio_memory`) requires `entity_id` (4–64 characters).
  It also accepts `project_ids` (up to five distinct IDs), `profile_schema`
  and `description`. Both support `instructions` and `access` (`read_only`
  or `read_write`).
- **Snapshots** — A Git mount always enables snapshots. When enabled, retention
  defaults to three days. Set `snapshot_persistent_seconds` in seconds for 1–30 whole
  days. Omit the retention when disabling snapshots.

Omit `resources` on update to keep all mounts. Supplying a list replaces all
mounts, and `resources=[]` removes them. The following update replaces
both mounts with a Bailian memory store and disables snapshots.

```python
studio.deployments.update(
    deployment.id,
    resources=[
        {
            "type": "memory_store",
            "provider": "agentstudio_memory",
            "memory_store_id": os.environ["DASHSCOPE_BAILIAN_MEMORY_STORE_ID"],
            "entity_id": "user-123",
        },
    ],
    sandbox={"enable_snapshot": False},
)
```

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
