# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Typed Sandbox inputs and responses, preserving the platform wire names."""

from __future__ import annotations

from enum import Enum
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Literal,
    Mapping,
    Optional,
    TypeVar,
)

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from .exceptions import SandboxAPIError
from ._validation import http_url, required, resource_id, seconds


class Record(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        extra="allow",
        hide_input_in_errors=True,
    )

    @classmethod
    def from_dict(cls, data):
        try:
            return cls.model_validate(data)
        except ValidationError:
            raise SandboxAPIError(
                "Invalid Sandbox response",
                code="INVALID_RESPONSE",
            ) from None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)

    def __repr__(self) -> str:
        # Default repr shows only resource identity and status;
        # callers must read connection credentials explicitly.
        values = []
        for key in ("id", "status", "state"):
            value = getattr(self, key, None)
            if isinstance(value, str):
                values.append(f"{key}={value!r}")
        return f"{type(self).__name__}({', '.join(values)})"

    __str__ = __repr__


class Input(Record):
    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        hide_input_in_errors=True,
        frozen=True,
    )


class OfficialImage(str, Enum):
    CODE_INTERPRETER = "code-interpreter-v1"
    BROWSER = "browser"
    ALL_IN_ONE = "all-in-one"
    DEEPSEEK_HARNESS = "deepseek-harness"
    OPENCLAW = "openclaw"

    @property
    def image_name(self) -> str:
        return self.value

    @property
    def supports_agent(self) -> bool:
        return self in (self.DEEPSEEK_HARNESS, self.OPENCLAW)


class ModelConfig(Input):
    base_url: Optional[str] = None
    model_id: Optional[str] = None
    api_key: Optional[str] = Field(default=None, repr=False)

    @field_validator("base_url", "model_id", "api_key", mode="before")
    @classmethod
    def trim_optional(cls, value):
        if isinstance(value, str):
            return value.strip() or None
        return value

    @model_validator(mode="after")
    def validate_model(self):
        if not self.base_url and (self.model_id or self.api_key):
            raise ValueError("base_url is required when configuring a model")
        if self.base_url:
            object.__setattr__(
                self,
                "base_url",
                http_url(self.base_url, "base_url"),
            )
            object.__setattr__(
                self,
                "model_id",
                self.model_id or "qwen3.7-plus",
            )
        return self


class Compute(Record):
    cpu: int = Field(gt=0, strict=True)
    memory_mib: int = Field(gt=0, strict=True)


class LaunchRequest(Input):
    image: Optional[OfficialImage] = Field(default=None, exclude=True)
    harness_type: Optional[str] = None
    image_name: Optional[str] = None
    image_url: Optional[str] = None
    template_id: Optional[str] = None
    template_name: Optional[str] = Field(default=None, max_length=128)
    compute: Optional[Compute] = None
    model: Optional[ModelConfig] = Field(default=None, alias="model_config")
    runtime_budget_seconds: Optional[int] = None
    sandbox_id: Optional[str] = None

    @field_validator("runtime_budget_seconds", mode="before")
    @classmethod
    def validate_budget(cls, value):
        return (
            None
            if value is None
            else seconds(value, "runtime_budget_seconds", 300, 604800)
        )

    @field_validator("sandbox_id", mode="before")
    @classmethod
    def validate_sandbox(cls, value):
        if value is not None:
            resource_id(value)
        return value

    @model_validator(mode="after")
    def validate_selection(self):
        image = self.image
        if image is not None and not image.supports_agent:
            raise ValueError("This official image has no Harness Agent")
        if self.sandbox_id:
            # The platform derives the Harness type from the sandbox's template.
            if any(
                value is not None
                for value in (
                    self.template_id,
                    self.image_name,
                    self.image_url,
                    self.template_name,
                    self.compute,
                )
            ):
                raise ValueError(
                    "sandbox_id conflicts with template or image settings",
                )
            object.__setattr__(self, "harness_type", None)
            return self
        harness = self.harness_type or (image.value if image else None)
        if harness not in ("deepseek-harness", "openclaw"):
            raise ValueError("Select DeepSeek Harness or OpenClaw")
        if image and harness != image.value:
            raise ValueError("image and harness_type must match")
        object.__setattr__(self, "harness_type", harness)
        if self.template_id:
            resource_id(self.template_id)
            if any(
                value is not None
                for value in (
                    self.image_name,
                    self.image_url,
                    self.template_name,
                    self.compute,
                )
            ):
                raise ValueError(
                    "template_id conflicts with new-template settings",
                )
        elif image is not None and self.image_name is None:
            object.__setattr__(self, "image_name", image.value)
        return self


class FileMount(Input):
    origin_file_id: str = Field(alias="originFileId")
    mount_path: str = Field(alias="mountPath")
    origin_file_name: Optional[str] = Field(
        default=None,
        alias="originFileName",
    )

    @model_validator(mode="after")
    def validate_mount(self):
        resource_id(self.origin_file_id)
        path = required(self.mount_path, "mount_path")
        if (
            not path.startswith("/home/user/workspace/uploads/")
            or path.endswith("/")
            or any(part in (".", "..") for part in path.split("/"))
            or any(ord(c) < 32 or ord(c) == 127 for c in path)
        ):
            raise ValueError(
                "mount_path must be a file under workspace/uploads",
            )
        return self


class TemplateCreateRequest(Input):
    name: str
    image: Optional[OfficialImage] = Field(default=None, exclude=True)
    from_image: Optional[str] = Field(default=None, alias="fromImage")
    image_name: Optional[str] = Field(default=None, alias="imageName")
    harness_type: Optional[
        Literal["dsh", "openclaw", "codex", "hermes"]
    ] = Field(
        default=None,
        alias="harnessType",
    )
    cpu_count: int = Field(alias="cpuCount", gt=0, strict=True)
    memory_mb: int = Field(alias="memoryMB", gt=0, strict=True)
    description: Optional[str] = None
    model: Optional[ModelConfig] = Field(
        default=None,
        alias="modelConfig",
        validation_alias=AliasChoices("model_config", "modelConfig"),
    )
    env_config: Optional[Dict[str, str]] = Field(
        default=None,
        alias="envConfig",
    )
    network_config: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="networkConfig",
    )
    hook_config: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="hookConfig",
    )
    mounts: Optional[List[FileMount]] = Field(default=None, alias="mntConfig")
    auto_pause_time: Optional[int] = Field(default=None, alias="autoPauseTime")
    max_running_timeout: Optional[int] = Field(
        default=None,
        alias="maxRunningTimeout",
    )

    @field_validator("model")
    @classmethod
    def omit_empty_model(cls, model):
        return model if model is not None and model.base_url else None

    @field_serializer("model", when_used="json")
    def serialize_template_model(self, model):
        if model is None:
            return None
        # Templates keep the console fields; the hosted Agent's
        # model_config protocol stays unchanged.
        values = {
            "modelName": model.model_id,
            "baseUrl": model.base_url,
            "apiKey": model.api_key,
        }
        return {
            name: value for name, value in values.items() if value is not None
        }

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        return required(value, "name")

    @model_validator(mode="after")
    def validate_harness_selection(self):
        if self.image is not None and self.harness_type is not None:
            if not self.image.supports_agent:
                raise ValueError("harness_type requires a Harness image")
            expected = (
                "dsh"
                if self.image is OfficialImage.DEEPSEEK_HARNESS
                else "openclaw"
            )
            if self.harness_type != expected:
                raise ValueError("harness_type must match the selected image")
        return self

    @field_validator("auto_pause_time", "max_running_timeout", mode="before")
    @classmethod
    def validate_lifetime(cls, value, info):
        return (
            None
            if value is None
            else seconds(value, info.field_name, 300, 604800)
        )


class TemplateUpdateRequest(Input):
    name: Optional[str] = None
    from_image: Optional[str] = Field(default=None, alias="fromImage")
    image_name: Optional[str] = Field(default=None, alias="imageName")
    harness_type: Optional[
        Literal["dsh", "openclaw", "codex", "hermes"]
    ] = Field(
        default=None,
        alias="harnessType",
    )
    cpu_count: Optional[int] = Field(
        default=None,
        alias="cpuCount",
        gt=0,
        strict=True,
    )
    memory_mb: Optional[int] = Field(
        default=None,
        alias="memoryMB",
        gt=0,
        strict=True,
    )
    description: Optional[str] = None
    env_config: Optional[Dict[str, str]] = Field(
        default=None,
        alias="envConfig",
    )
    network_config: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="networkConfig",
    )
    hook_config: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="hookConfig",
    )
    mounts: Optional[List[FileMount]] = Field(default=None, alias="mntConfig")
    auto_pause_time: Optional[int] = Field(default=None, alias="autoPauseTime")
    max_running_timeout: Optional[int] = Field(
        default=None,
        alias="maxRunningTimeout",
    )

    @field_validator("auto_pause_time", "max_running_timeout", mode="before")
    @classmethod
    def validate_lifetime(cls, value, info):
        return (
            None
            if value is None
            else seconds(value, info.field_name, 300, 604800)
        )

    @model_validator(mode="after")
    def paired_compute(self):
        if (self.cpu_count is None) != (self.memory_mb is None):
            raise ValueError(
                "cpu_count and memory_mb must be updated together",
            )
        if self.name is not None:
            required(self.name, "name")
        return self


class SandboxCreateRequest(Input):
    template_id: str = Field(alias="templateID")
    timeout: Optional[int] = None
    env_vars: Optional[Dict[str, str]] = Field(default=None, alias="envVars")
    metadata: Optional[Dict[str, str]] = None
    allow_internet_access: Optional[bool] = Field(
        default=None,
        alias="allowInternetAccess",
    )
    secure: Optional[bool] = None
    auto_pause: Optional[bool] = Field(default=None, alias="autoPause")
    auto_pause_memory: Optional[bool] = Field(
        default=None,
        alias="autoPauseMemory",
    )
    auto_resume: Optional[bool] = Field(default=None, alias="autoResume")
    network: Optional[Dict[str, Any]] = None
    volume_mounts: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        alias="volumeMounts",
    )
    mcp: Optional[Dict[str, Any]] = None

    @field_validator("template_id")
    @classmethod
    def validate_id(cls, value):
        resource_id(value)
        return value

    @field_validator("timeout", mode="before")
    @classmethod
    def validate_lifetime(cls, value):
        return None if value is None else seconds(value, "timeout")


class ConnectionOptions(Input):
    timeout: Optional[int] = None

    @field_validator("timeout", mode="before")
    @classmethod
    def validate_lifetime(cls, value):
        return None if value is None else seconds(value, "timeout")


class BuildStatus(Record):
    template_id: Optional[str] = Field(default=None, alias="templateID")
    build_id: Optional[str] = Field(default=None, alias="buildID")
    status: str
    logs: Any = None
    log_entries: Any = Field(default=None, alias="logEntries")
    reason: Any = None

    @property
    def ready(self) -> bool:
        return self.status.upper() == "READY"


class TemplateMount(Record):
    """A stored mount; reading existing templates does not revalidate new mounts."""

    origin_file_id: Optional[str] = Field(default=None, alias="originFileId")
    mount_path: Optional[str] = Field(default=None, alias="mountPath")
    origin_file_name: Optional[str] = Field(
        default=None,
        alias="originFileName",
    )


class TemplateInfo(Record):
    id: str = Field(
        validation_alias=AliasChoices("templateID", "templateCode", "id"),
        serialization_alias="templateID",
    )
    name: Optional[str] = Field(default=None, alias="templateName")
    cpu_count: Optional[int] = Field(default=None, alias="cpuCount")
    memory_mb: Optional[int] = Field(default=None, alias="memoryMB")
    build_id: Optional[str] = Field(default=None, alias="buildID")
    build_status: Optional[str] = Field(default=None, alias="buildStatus")
    version: Optional[int] = None
    description: Optional[str] = None
    from_image: Optional[str] = Field(default=None, alias="fromImage")
    image_name: Optional[str] = Field(default=None, alias="imageName")
    image_type: Optional[str] = Field(default=None, alias="imageType")
    env_config: Dict[str, str] = Field(default_factory=dict, alias="envConfig")
    mounts: List[TemplateMount] = Field(
        default_factory=list,
        alias="mntConfig",
    )
    builds: List[Dict[str, Any]] = Field(default_factory=list)

    @field_validator("env_config", "mounts", "builds", mode="before")
    @classmethod
    def optional_collections(cls, value, info):
        # Legacy console templates may return null; treat it
        # like unset fields with empty collections.
        if value is None:
            return {} if info.field_name == "env_config" else []
        return value

    @model_validator(mode="before")
    @classmethod
    def build_defaults(cls, data):
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        if not data.get("templateName") and data.get("names"):
            data["templateName"] = data["names"][0]
        builds = data.get("builds")
        if (
            isinstance(builds, list)
            and builds
            and isinstance(builds[0], Mapping)
        ):
            first = builds[0]
            data.setdefault("buildID", first.get("buildID"))
            data.setdefault("buildStatus", first.get("status"))
        return data


class SandboxConnection(Record):
    domain: Optional[str] = None
    envd_url: Optional[str] = Field(default=None, alias="envdUrl", repr=False)
    envd_version: Optional[str] = Field(default=None, alias="envdVersion")
    envd_access_token: Optional[str] = Field(
        default=None,
        alias="envdAccessToken",
        repr=False,
    )
    traffic_access_token: Optional[str] = Field(
        default=None,
        alias="trafficAccessToken",
        repr=False,
    )


class SandboxInfo(Record):
    id: str = Field(
        validation_alias=AliasChoices("sandboxID", "sandbox_id", "id"),
        serialization_alias="sandboxID",
    )
    template_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("templateID", "template_id"),
        serialization_alias="templateID",
    )
    state: Optional[str] = None
    cpu_count: Optional[int] = Field(default=None, alias="cpuCount")
    memory_mb: Optional[int] = Field(default=None, alias="memoryMB")
    metadata: Dict[str, str] = Field(default_factory=dict)
    started_at: Optional[str] = Field(default=None, alias="startedAt")
    end_at: Optional[str] = Field(default=None, alias="endAt")
    connection: SandboxConnection = Field(
        default_factory=SandboxConnection,
        repr=False,
    )

    @field_validator("metadata", mode="before")
    @classmethod
    def optional_metadata(cls, value):
        return {} if value is None else value

    @model_validator(mode="before")
    @classmethod
    def connection_fields(cls, data):
        if isinstance(data, Mapping):
            data = dict(data)
            data.setdefault(
                "connection",
                {
                    key: data[key]
                    for key in (
                        "domain",
                        "envdUrl",
                        "envdVersion",
                        "envdAccessToken",
                        "trafficAccessToken",
                    )
                    if key in data
                },
            )
        return data


class AgentInstanceInfo(Record):
    instance_id: str
    state: str
    harness_type: Optional[str] = None
    image_name: Optional[str] = None
    image_url: Optional[str] = None
    template_id: Optional[str] = None
    build_id: Optional[str] = None
    default_session_id: Optional[str] = None
    sandbox_id: Optional[str] = None
    model: Optional[Dict[str, Any]] = Field(
        default=None,
        alias="model_config",
        repr=False,
    )
    compute: Optional[Compute] = None
    capabilities: Dict[str, Any] = Field(default_factory=dict)
    max_upload_bytes: Optional[int] = None
    created_at: Optional[str] = None
    expires_at: Optional[str] = None
    template_source: Optional[str] = None
    credential_source: Optional[str] = None

    @property
    def id(self) -> str:
        return self.instance_id


class AgentSessionInfo(Record):
    session_id: str
    instance_id: Optional[str] = None
    state: Optional[str] = None
    created_at: Optional[str] = None

    @property
    def id(self) -> str:
        return self.session_id


class AgentTurnInfo(Record):
    turn_id: str
    session_id: Optional[str] = None
    instance_id: Optional[str] = None
    status: str
    created_at: Optional[str] = None
    error: Optional[Dict[str, Any]] = None

    @property
    def id(self) -> str:
        return self.turn_id


class AgentOperationInfo(Record):
    operation_id: Optional[str] = None
    instance_id: Optional[str] = None
    status: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None

    @property
    def id(self) -> Optional[str]:
        return self.operation_id


class TurnResult(Record):
    turn_id: str
    status: str
    session_id: Optional[str] = None
    output: List[Dict[str, Any]] = Field(default_factory=list)
    stop_reason: Optional[str] = None
    output_status: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None

    @property
    def id(self) -> str:
        return self.turn_id

    @property
    def text(self) -> str:
        return "".join(
            block.get("text", "")
            for block in self.output
            if block.get("type") == "text"
        )


T = TypeVar("T")


class AgentPage(Record, Generic[T]):
    items: List[T]
    next_cursor: Optional[str] = None


class UploadedFile(Record):
    id: str = Field(alias="file_id")
    instance_id: str
    name: str
    path: str
    size_bytes: int
    created_at: Optional[str] = None


class AgentImage(Record):
    name: str
    image_url: str
    harness_type: str


class AgentTemplateConfig(Record):
    images: List[AgentImage]
    resource_configs: List[Compute]
    default_compute: Optional[Compute] = None


class TemplateFile(Record):
    id: str
    type: Optional[str] = None
    filename: Optional[str] = None
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = None
    downloadable: Optional[bool] = None
    status: Optional[str] = None
    created_at: Any = None
    request_id: Optional[str] = None


class UploadTicket(Record):
    id: str
    status: Optional[str] = None
    upload_url: str = Field(repr=False)
    upload_expires_at: Any = None
    request_id: Optional[str] = None


class UploadRequest(Input):
    filename: str
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = Field(default=None, gt=0, strict=True)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value):
        from ._validation import filename

        return filename(value)
