---
description: "Create a managed agent, run a session, consume events, and choose the right AgentStudio example."
---
# AgentStudio

Use AgentStudio when the service should own the agent and its sessions. If your application owns the history and executes tools itself, start with [chat and tool calls](chat.md) instead.

## Run one managed turn

1. Set `DASHSCOPE_API_KEY` and `DASHSCOPE_WORKSPACE`. Get the management client via `client.agentstudio`. For a custom AgentStudio endpoint, set `DASHSCOPE_AGENTSTUDIO_URL`; do not point the ordinary inference `base_url` at it.
2. Create an agent with `studio.agents.create(...)`. Open a session with `studio.sessions.create(agent=agent.id, ...)`, optionally specifying an environment.
3. Send a user event with `studio.sessions.events.send(session.id, [user_message("Hello")])`. Open `studio.sessions.events.stream(session.id)` with `with` and consume `stream.text_stream` or inspect raw events. A `running` status is not the end of the turn, and `idle` with `requires_action` can mean approval is waiting.
4. Archive demo sessions and other resources you created when finished; use a test workspace for learning.

| Next step | Example |
| --- | --- |
| Run the full environment → agent → session → stream flow | [AgentStudio quickstart](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio.py) |
| Schedule and observe a managed run | [Deployments](https://github.com/dashscope/dashscope-sdk-python/blob/main/examples/03_agent_recipes/agentstudio_deployments.py) |
| Publish, pin, bind and archive a Workflow | [Dynamic Workflow recipe](recipes.md#dynamic-workflows) |

See the [AgentStudio API](../reference/agentstudio.md) for event helpers, approval responses and async resource classes.
