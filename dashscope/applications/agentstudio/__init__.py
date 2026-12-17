# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""AgentStudio sub-SDK for the dashscope Python client.

The ``agentstudio`` package wraps the AgentStudio managed-agent HTTP
API.  All resource classes are accessed through a client instance::

    from dashscope.applications.agentstudio import Client
    from dashscope.applications.agentstudio.types import (
        user_message, user_tool_result,
    )

Example
-------
>>> from dashscope.applications.agentstudio import Client
>>> from dashscope.applications.agentstudio.types import user_message
>>> client = Client(api_key="sk-xxx")
>>> agent = client.agents.create(name="demo", model="qwen-plus")
>>> session = client.sessions.create(agent=agent.id)
>>> client.sessions.events.send(session.id, [user_message("Hello!")])
>>> with client.sessions.events.stream(session.id) as stream:
...     for event in stream:
...         print(event.type, event.to_dict())
...         if event.type == "session_status":
...             break
"""

# yapf: disable

from .client import Client, AsyncClient
from .transport import APIResponse, RequestOptions
from . import types
from .exceptions import (
    AgentStudioError,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    ConflictError,
    InternalServerError,
    InvalidRequestError,
    NotFoundError,
    OverloadedError,
    PermissionDeniedError,
    RateLimitError,
    StreamClosedError,
    StreamError,
)
from .pagination import (
    AsyncCursorPage,
    CursorPage,
)
from .types import (
    DynamicWorkflow,
    WorkflowResourceReference,
    WorkflowInlineAgentsConfig,
    WorkflowConfig,
    ReuseWorkflowsConfig,
    AdvisorConfig,
    AdvisorCapability,
    SessionCapabilities,
    Memory,
    MemoryStore,
    MemoryVersion,
    Message,
    PermissionPolicy,
    SecurityAlert,
    SecurityAlertList,
    SecurityOverview,
    ServerEvent,
    SessionResource,
    InboxItem,
    InboxList,
    InboxPatchResult,
    StopReason,
    user_define_outcome,
    user_interrupt,
    user_message,
    user_tool_approval_response,
    user_custom_tool_result,
    user_tool_result,
)
from .types.params import (
    DynamicWorkflowCreateParams,
    DynamicWorkflowUpdateParams,
    DynamicWorkflowListParams,
    DynamicWorkflowVersionListParams,
    AgentCreateParams,
    AgentUpdateParams,
    SessionCreateParams,
    SessionUpdateParams,
    EnvironmentCreateParams,
    EnvironmentUpdateParams,
    DeploymentCreateParams,
    DeploymentUpdateParams,
    SessionEventSendParams,
    InboxPatchParams,
    WebhookEndpointCreateParams,
    WebhookEndpointUpdateParams,
    WebhookEventListParams,
)
from .constants import (
    ADVISOR_AGENT_NAME,
    AdvisorType,
    DynamicWorkflowType,
    DynamicWorkflowStatus,
    WorkflowPermissionType,
    PermissionPolicyType,
    SSEEventType,
    SessionStatus,
    DeliveryMode,
    StopReasonType,
    WebhookDeliveryStatus,
    WebhookDisabledReason,
    WebhookEventType,
    WebhookStatus,
)

__all__ = [
    "DynamicWorkflow",
    "WorkflowResourceReference",
    "WorkflowInlineAgentsConfig",
    "WorkflowConfig",
    "ReuseWorkflowsConfig",
    "AdvisorConfig",
    "AdvisorCapability",
    "SessionCapabilities",
    "AdvisorType",
    "ADVISOR_AGENT_NAME",
    "DynamicWorkflowCreateParams",
    "DynamicWorkflowUpdateParams",
    "DynamicWorkflowListParams",
    "DynamicWorkflowVersionListParams",
    "DynamicWorkflowType",
    "DynamicWorkflowStatus",
    "WorkflowPermissionType",
    # client
    "Client",
    "AsyncClient",
    # base types
    "RequestOptions",
    "APIResponse",
    # exceptions
    "AgentStudioError",
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "AuthenticationError",
    "ConflictError",
    "InternalServerError",
    "InvalidRequestError",
    "NotFoundError",
    "OverloadedError",
    "PermissionDeniedError",
    "RateLimitError",
    "StreamError",
    "StreamClosedError",
    # pagination
    "CursorPage",
    "AsyncCursorPage",
    # unified message type
    "Memory",
    "MemoryStore",
    "MemoryVersion",
    "Message",
    "PermissionPolicy",
    "SecurityAlert",
    "SecurityAlertList",
    "SecurityOverview",
    "ServerEvent",
    "SessionResource",
    "InboxItem",
    "InboxList",
    "InboxPatchResult",
    "StopReason",
    # client event helpers (re-exported for convenience)
    "user_message",
    "user_interrupt",
    "user_tool_approval_response",
    "user_custom_tool_result",
    "user_tool_result",
    "user_define_outcome",
    # typing module
    "types",
    # params (commonly used request-body types)
    "AgentCreateParams",
    "AgentUpdateParams",
    "SessionCreateParams",
    "SessionUpdateParams",
    "EnvironmentCreateParams",
    "EnvironmentUpdateParams",
    "DeploymentCreateParams",
    "DeploymentUpdateParams",
    "SessionEventSendParams",
    "InboxPatchParams",
    "WebhookEndpointCreateParams",
    "WebhookEndpointUpdateParams",
    "WebhookEventListParams",
    "WebhookStatus",
    "WebhookDisabledReason",
    "WebhookDeliveryStatus",
    "WebhookEventType",
    "SSEEventType",
    "SessionStatus",
    "DeliveryMode",
    "StopReasonType",
    "PermissionPolicyType",
]
