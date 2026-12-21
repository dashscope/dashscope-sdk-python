# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""AgentStudio wire-protocol and configuration constants."""

import enum
import sys

import httpx

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, enum.Enum):  # type: ignore[no-redef]
        """Minimal StrEnum shim for Python < 3.11."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_HOST = "https://{workspace}.{region}.maas.aliyuncs.com"
AGENTSTUDIO_BASE_URL_TEMPLATE = _HOST + "/api/v1/agentstudio"
AGENTSTUDIO_DEFAULT_REGION = "cn-beijing"
AGENTSTUDIO_DEFAULT_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
AGENTSTUDIO_MAX_RETRIES = 2


# ---------------------------------------------------------------------------
# Wire-protocol enums
# ---------------------------------------------------------------------------


class WorkflowPermissionType(StrEnum):
    """Permission switches for Dynamic Workflow capabilities."""

    # Allow the configured capability.
    ENABLED = "enabled"
    # Disable the configured capability.
    DISABLED = "disabled"


class AdvisorType(StrEnum):
    """Advisor configuration type (``multiagent.advisor.type``)."""

    # Enable synchronous text consultation via the built-in advisor tool.
    ENABLED = "enabled"


# Reserved thread/agent identifier used by the built-in Advisor sub-thread.
ADVISOR_AGENT_NAME = "bailian.advisor"


class DynamicWorkflowType(StrEnum):
    """Resource type returned by the Dynamic Workflow management API."""

    # A reusable JavaScript Workflow definition.
    DYNAMIC_WORKFLOW = "dynamic_workflow"


class DynamicWorkflowStatus(StrEnum):
    """Publication status, independent of the archived flag."""

    # The version is published and immutable.
    PUBLISHED = "published"


class SSEEventType(StrEnum):
    """Server-sent event types (the value of ``event.type`` in SSE payloads).

    Client-sendable: MESSAGE, INTERRUPT, TOOL_APPROVAL_RESPONSE,
    FUNCTION_CALL_OUTPUT, TOOL_CALL_OUTPUT, DEFINE_OUTCOME.
    Server-emitted: all types (23 total).
    """

    # Client-sendable
    MESSAGE = "message"
    INTERRUPT = "interrupt"
    TOOL_APPROVAL_RESPONSE = "tool_approval_response"
    FUNCTION_CALL_OUTPUT = "function_call_output"
    TOOL_CALL_OUTPUT = "tool_call_output"
    DEFINE_OUTCOME = "define_outcome"

    # Server-emitted
    FUNCTION_CALL = "function_call"
    TOOL_CALL = "tool_call"
    REASONING = "reasoning"
    MCP_CALL = "mcp_call"
    MCP_CALL_OUTPUT = "mcp_call_output"
    TOOL_APPROVAL_REQUEST = "tool_approval_request"
    THREAD_MESSAGE_SENT = "thread_message_sent"
    THREAD_MESSAGE_RECEIVED = "thread_message_received"
    THREAD_CONTEXT_COMPACTED = "thread_context_compacted"
    SESSION_STATUS = "session_status"
    ERROR = "error"
    SESSION_UPDATED = "session_updated"
    THREAD_CREATED = "thread_created"
    THREAD_STATUS = "thread_status"
    MODEL_REQUEST_START = "model_request_start"
    MODEL_REQUEST_END = "model_request_end"
    OUTCOME_EVALUATION = "outcome_evaluation"


class MessageRole(StrEnum):
    """Roles used in message/event payloads."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class BlockType(StrEnum):
    """Content block types (``block.type`` values)."""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    DATA = "data"
    FILE = "file"
    REFUSAL = "refusal"
    ERROR = "error"


class SessionStatus(StrEnum):
    """Session run-status values (``session_status``).

    Top-level ``Session.status`` ∈ {idle, running, terminated, rescheduled};
    the ``session_status`` event ``data.session_status`` value set is the
    same plus ``deleted`` (a delete returns a tombstone, not a Session with
    ``status=deleted``). ``idle`` also covers waiting for tool approval,
    signalled by ``stop_reason.type=requires_action``.
    """

    IDLE = "idle"
    RUNNING = "running"
    RESCHEDULED = "rescheduled"
    TERMINATED = "terminated"
    DELETED = "deleted"


class StopReasonType(StrEnum):
    """``stop_reason.type`` carried by ``session_status`` idle events.

    Only ``idle`` carries ``stop_reason``; a running Session's
    ``stop_reason`` is ``null``.
    """

    END_TURN = "end_turn"
    REQUIRES_ACTION = "requires_action"
    RETRIES_EXHAUSTED = "retries_exhausted"


class PermissionPolicyType(StrEnum):
    """Tool approval policy (``permission_policy.type``).

    ``always_allow`` (default) executes the tool without asking;
    ``always_ask`` produces a ``tool_approval_request`` per call.
    Subagent/subthread ``always_ask`` degrades to ``always_allow``.
    """

    ALWAYS_ALLOW = "always_allow"
    ALWAYS_ASK = "always_ask"


class WebhookStatus(StrEnum):
    """Webhook endpoint activation status."""

    # The endpoint can receive webhook deliveries.
    ACTIVE = "ACTIVE"
    # The endpoint does not receive webhook deliveries.
    DISABLED = "DISABLED"


class WebhookDisabledReason(StrEnum):
    """Reason why a webhook endpoint was disabled."""

    # The endpoint was disabled manually.
    MANUAL = "MANUAL"
    # The endpoint reached the consecutive delivery failure threshold.
    CONSECUTIVE_DELIVERY_FAILURES = "CONSECUTIVE_DELIVERY_FAILURES"
    # The endpoint returned an HTTP redirect response.
    REDIRECT_RESPONSE = "REDIRECT_RESPONSE"
    # The endpoint failed server-side request forgery validation.
    SSRF_VALIDATION_FAILED = "SSRF_VALIDATION_FAILED"
    # The endpoint failed Transport Layer Security validation.
    TLS_VALIDATION_FAILED = "TLS_VALIDATION_FAILED"


class WebhookDeliveryStatus(StrEnum):
    """Webhook delivery status."""

    # The delivery is waiting to start.
    PENDING = "PENDING"
    # The delivery is currently being sent.
    DELIVERING = "DELIVERING"
    # The delivery is waiting for its next retry.
    WAITING_RETRY = "WAITING_RETRY"
    # The delivery completed successfully.
    SUCCEEDED = "SUCCEEDED"
    # The delivery exhausted all attempts.
    FAILED = "FAILED"
    # The delivery was canceled because its endpoint was disabled or deleted.
    CANCELED = "CANCELED"


class DeliveryMode(StrEnum):
    """How a message sent while a turn is running is delivered."""

    # Default: queue the message and dispatch it once the current turn closes.
    NEXT_TURN = "next_turn"
    # Inject the message into the current logical turn at a safe point.
    STEER = "steer"


class WebhookEventType(StrEnum):
    """Event types accepted by webhook endpoint subscriptions."""

    # A session was created.
    SESSION_CREATED = "session.created"
    # A session was updated.
    SESSION_UPDATED = "session.updated"
    # A session was archived.
    SESSION_ARCHIVED = "session.archived"
    # A session was deleted.
    SESSION_DELETED = "session.deleted"
    # A session run started.
    SESSION_STATUS_RUN_STARTED = "session.status_run_started"
    # A session entered the idle state.
    SESSION_STATUS_IDLED = "session.status_idled"
    # A session entered the terminated state.
    SESSION_STATUS_TERMINATED = "session.status_terminated"
    # A session thread was created.
    SESSION_THREAD_CREATED = "session.thread_created"
    # A session thread run started.
    SESSION_THREAD_RUN_STARTED = "session.thread_run_started"
    # A session thread entered the idle state.
    SESSION_THREAD_IDLED = "session.thread_idled"
    # A session thread entered the terminated state.
    SESSION_THREAD_TERMINATED = "session.thread_terminated"
    # An agent was created.
    AGENT_CREATED = "agent.created"
    # An agent was updated.
    AGENT_UPDATED = "agent.updated"
    # An agent was archived.
    AGENT_ARCHIVED = "agent.archived"
    # A deployment was created.
    DEPLOYMENT_CREATED = "deployment.created"
    # A deployment was updated.
    DEPLOYMENT_UPDATED = "deployment.updated"
    # A deployment was archived.
    DEPLOYMENT_ARCHIVED = "deployment.archived"
    # A deployment was paused.
    DEPLOYMENT_PAUSED = "deployment.paused"
    # A deployment was resumed.
    DEPLOYMENT_UNPAUSED = "deployment.unpaused"
    # A deployment run started.
    DEPLOYMENT_RUN_STARTED = "deployment_run.started"
    # A deployment run failed.
    DEPLOYMENT_RUN_FAILED = "deployment_run.failed"
    # A deployment run succeeded.
    DEPLOYMENT_RUN_SUCCEEDED = "deployment_run.succeeded"
    # An environment was created.
    ENVIRONMENT_CREATED = "environment.created"
    # An environment was updated.
    ENVIRONMENT_UPDATED = "environment.updated"
    # An environment was archived.
    ENVIRONMENT_ARCHIVED = "environment.archived"
    # An environment was deleted.
    ENVIRONMENT_DELETED = "environment.deleted"
    # A vault was created.
    VAULT_CREATED = "vault.created"
    # A vault was archived.
    VAULT_ARCHIVED = "vault.archived"
    # A vault was deleted.
    VAULT_DELETED = "vault.deleted"
    # A vault credential was created.
    VAULT_CREDENTIAL_CREATED = "vault_credential.created"
    # A vault credential was archived.
    VAULT_CREDENTIAL_ARCHIVED = "vault_credential.archived"
    # A vault credential was deleted.
    VAULT_CREDENTIAL_DELETED = "vault_credential.deleted"
