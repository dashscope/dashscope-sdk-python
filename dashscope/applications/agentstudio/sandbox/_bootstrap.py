# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
"""Private, bounded envd bootstrap for image-native Web UIs."""

import base64
import binascii
import json
import re
import shlex
import struct
import uuid
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

import httpx

from .exceptions import SandboxAPIError

_MAX_RESPONSE = 2 * 1024 * 1024
_DSH_PATCH = "/home/user/.dsh/native-web-preview.json"
_DSH_CREDENTIALS = "/home/user/.dsh/.credentials.yaml"
_OPENCLAW_DIR = "/home/user/.openclaw/sdk-web-preview"
_OPENCLAW_KEY = _OPENCLAW_DIR + "/model.key"

_DSH_START = (
    r"""umask 077
wrapper=$(mktemp -d)
trap 'rm -rf -- "$wrapper"' EXIT
cat > "$wrapper/dsh" <<'SH'
#!/bin/bash
if [ "$1" != web ]; then
    exec /home/user/.dsh/bin/dsh "$@"
fi
shift
if [ "$DSH_PREVIEW_FRESH" = true ]; then
    unset DASHSCOPE_API_KEY DEEPSEEK_API_KEY
fi
if [ "${DEEPSEEK_API_KEY:-}" = "$DSH_PREVIEW_PLACEHOLDER" ]; then
    unset DEEPSEEK_API_KEY
fi
unset DSH_PREVIEW_PLACEHOLDER
if [ -f "$DSH_PREVIEW_PATCH" ]; then
    exec /home/user/.dsh/bin/dsh --profile web --patch """
    r""""$DSH_PREVIEW_PATCH" "$@"
fi
exec /home/user/.dsh/bin/dsh web "$@"
SH
chmod 700 "$wrapper/dsh"
export PATH="$wrapper:$PATH" DSH_PREVIEW_PATCH="$1" DSH_PREVIEW_FRESH="$3"
# For the image script's startup check only; the placeholder
# is removed before the DSH process starts.
export DSH_PREVIEW_PLACEHOLDER=unused-preview-placeholder
DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-$DSH_PREVIEW_PLACEHOLDER}"    """
    r""" /opt/deepseek-harness/start.sh --trusted-host "$2"
"""
)

_OPENCLAW_START = (
    r"""umask 077
dir="$1"
patch="$2"
port="$3"
binary=/home/user/.openclaw/bin/openclaw
node=/home/user/.openclaw/tools/node/bin/node
pid_file="$dir/gateway.pid"
token_file="$dir/gateway.token"
export OPENCLAW_CONFIG_PATH="$dir/openclaw.json"

exec 9>"$dir/start.lock"
trap 'rm -f -- "$patch"' EXIT
flock -w 15 9
health() { curl --noproxy '*' -fsS --max-time 1 """
    r""""http://127.0.0.1:$port/healthz" >/dev/null 2>&1; }
if [ -n "$(ss -H -ltn "sport = :$port")" ]; then
    pid=$(cat "$pid_file" 2>/dev/null || true)
    if [[ "$pid" =~ ^[1-9][0-9]*$ ]] && [ -s "$token_file" ] &&
       grep -zFxq "OPENCLAW_CONFIG_PATH=$OPENCLAW_CONFIG_PATH" """
    r""""/proc/$pid/environ" 2>/dev/null &&
       health; then
        printf 'OPENCLAW_WEB_TOKEN=%s\n' "$(cat "$token_file")"
    else
        printf 'OPENCLAW_WEB_PORT_IN_USE\n'
    fi
    exit 0
fi

if [ ! -s "$token_file" ]; then
    "$node" -e """
    r"""'process.stdout.write(require("node:crypto").randomBytes(32).toStrin"""
    r"""g("hex"))' > "$token_file"
fi
export OPENCLAW_GATEWAY_TOKEN="$(cat "$token_file")"
if [ ! -e "$OPENCLAW_CONFIG_PATH" ] && [ -f """
    r"""/home/user/.openclaw/openclaw.json ]; then
    cp /home/user/.openclaw/openclaw.json "$OPENCLAW_CONFIG_PATH"
fi
"$binary" config patch --file "$patch" > "$dir/setup.log" 2>&1
nohup "$binary" gateway run --bind lan --auth token --port "$port"  """
    r"""   > "$dir/gateway.log" 2>&1 </dev/null 9>&- &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; rm -f -- "$patch"' EXIT
deadline=$((SECONDS + 40))
while (( SECONDS < deadline )); do
    kill -0 "$pid" 2>/dev/null || exit 1
    if health; then
        printf '%s\n' "$pid" > "$pid_file"
        trap 'rm -f -- "$patch"' EXIT
        printf 'OPENCLAW_WEB_TOKEN=%s\n' "$OPENCLAW_GATEWAY_TOKEN"
        exit 0
    fi
    sleep 0.5
done
exit 1
"""
)

_OPENCLAW_PREPARE = r"""umask 077
install -d -m 700 "$1"
set -C
: > "$2"
if [ "$3" = true ]; then : > "$4"; fi
"""

_OPENCLAW_APPROVE = r"""export OPENCLAW_CONFIG_PATH="$1/openclaw.json"
OPENCLAW_GATEWAY_TOKEN=$(cat "$1/gateway.token")
export OPENCLAW_GATEWAY_TOKEN
unset OPENCLAW_GATEWAY_URL
exec /home/user/.openclaw/bin/openclaw devices approve "$2" --json
"""


def _endpoint(value):
    try:
        parsed = urlsplit(value)
        local = parsed.scheme == "http" and parsed.hostname == "127.0.0.1"
        # Validate the endpoint as one short-circuiting boundary.
        if (
            # pylint: disable-next=too-many-boolean-expressions
            not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or not (parsed.scheme == "https" or local)
            or any(ord(char) < 33 for char in value)
        ):
            raise ValueError()
        _ = parsed.port
        return value if value.endswith("/") else value + "/"
    except (TypeError, ValueError):
        raise OSError("Invalid Sandbox endpoint") from None


@dataclass(frozen=True)
class _Route:
    upstream: str
    login_token: str = field(repr=False)
    headers: dict = field(repr=False)
    openclaw: bool
    bootstrap: object = field(repr=False)


class _Bootstrap:
    def __init__(self, sandbox_id, connection):
        self.sandbox_id = sandbox_id
        self.connection = connection
        self.envd = _endpoint(connection.envd_url)

    def _send(self, path, data, headers=None, params=None):
        headers = dict(headers or {})
        headers.update(
            {
                "Authorization": "Basic dXNlcjo=",
                "X-Access-Token": self.connection.envd_access_token,
                "E2B-Sandbox-Id": self.sandbox_id,
                "E2B-Sandbox-Port": "49983",
                "Accept-Encoding": "identity",
            },
        )
        if self.connection.traffic_access_token:
            headers[
                "E2B-Traffic-Access-Token"
            ] = self.connection.traffic_access_token
        try:
            with httpx.Client(timeout=90.0, follow_redirects=False) as client:
                with client.stream(
                    "POST",
                    urljoin(self.envd, path),
                    content=data,
                    headers=headers,
                    params=params,
                ) as response:
                    if not 200 <= response.status_code < 300:
                        raise OSError(
                            "Sandbox data-plane HTTP "
                            + str(response.status_code),
                        )
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        if len(body) + len(chunk) > _MAX_RESPONSE:
                            raise OSError(
                                "Sandbox response exceeds its size limit",
                            )
                        body.extend(chunk)
                    return bytes(body)
        except httpx.HTTPError:
            # Keep the envd address and temporary credentials out of exception text.
            raise OSError("Sandbox data-plane request failed") from None

    def command(self, argv):
        # Arguments enter the quoted argv only; never splice
        # user-supplied shell fragments.
        process = {
            "cmd": "/bin/sh",
            "cwd": "/home/user",
            "args": [
                "-ec",
                "exec " + " ".join(shlex.quote(arg) for arg in argv),
            ],
        }
        message = json.dumps(
            {"stdin": False, "process": process},
            separators=(",", ":"),
        ).encode()
        payload = b"\0" + struct.pack(">I", len(message)) + message
        return _stdout(
            self._send(
                "process.Process/Start",
                payload,
                {
                    "Content-Type": "application/connect+json",
                    "Connect-Protocol-Version": "1",
                    "connect-content-encoding": "identity",
                },
            ),
        )

    def put_file(self, path, data):
        self._send(
            "files",
            data,
            {"Content-Type": "application/octet-stream"},
            {"path": path, "username": "user"},
        )

    def put_json(self, path, value):
        self.put_file(path, json.dumps(value, separators=(",", ":")).encode())

    def start_dsh(self, host, fresh, model_url, model_id, model_key):
        if fresh and model_url:
            _configure_dsh_model(self, model_url, model_id, model_key)
        output = self.command(
            [
                "/bin/bash",
                "-ec",
                _DSH_START,
                "start-dsh-web",
                _DSH_PATCH,
                host,
                str(fresh).lower(),
            ],
        )
        return _read_token(output, "DSH_WEB_TOKEN=")


# Keep Connect-RPC lifecycle validation in stream order.
# pylint: disable-next=too-many-branches
def _stdout(response):
    offset, started, ended, finished = 0, False, False, False
    stdout = []
    while offset < len(response):
        if len(response) - offset < 5 or finished:
            raise OSError("Invalid Sandbox process stream")
        flags, size = (
            response[offset],
            struct.unpack(">I", response[offset + 1 : offset + 5])[0],
        )
        offset += 5
        if flags not in (0, 2) or size > len(response) - offset:
            raise OSError("Invalid Sandbox process frame")
        try:
            value = json.loads(response[offset : offset + size])
            if not isinstance(value, dict):
                raise ValueError()
        except (UnicodeError, ValueError):
            raise OSError("Invalid Sandbox process response") from None
        offset += size
        if flags == 2:
            if not ended or value.get("error") is not None:
                raise OSError("Sandbox process stream failed")
            finished = True
            continue
        if ended:
            raise OSError("Sandbox process returned data after exit")
        event = value.get("event", {})
        if not isinstance(event, dict):
            raise OSError("Invalid Sandbox process event")
        if "start" in event:
            start = event["start"]
            pid = start.get("pid") if isinstance(start, dict) else None
            if started or type(pid) is not int or pid <= 0:
                raise OSError("Invalid Sandbox process start")
            started = True
        data = event.get("data", {})
        output = data.get("stdout") if isinstance(data, dict) else None
        if isinstance(output, str) and started:
            try:
                stdout.append(
                    base64.b64decode(output, validate=True).decode("utf-8"),
                )
            except (ValueError, UnicodeError, binascii.Error):
                raise OSError("Invalid Sandbox process output") from None
        if "end" in event:
            end = event["end"]
            # Validate one complete process-end frame before accepting it.
            if (
                # pylint: disable-next=too-many-boolean-expressions
                not isinstance(end, dict)
                or not started
                or end.get("exited") is not True
                or type(end.get("exitCode", 0)) is not int
                or end.get("exitCode", 0) != 0
                or end.get("error")
            ):
                raise OSError("Sandbox process failed")
            ended = True
    if not ended:
        raise OSError("Sandbox process did not confirm its exit")
    return "".join(stdout)


def _read_token(stdout, prefix):
    for line in stdout.splitlines():
        if line.startswith(prefix):
            token = line[len(prefix) :].strip()
            if re.fullmatch(r"[A-Za-z0-9_-]+", token):
                return token
    raise OSError("Missing native Web UI token")


def _configure_dsh_model(bootstrap, url, model, key):
    # Without a model key, keep the image's own credential file.
    if key:
        # The console may have initialized a regular credential file;
        # still reject symlinks and keep any existing preview patch.
        bootstrap.command(
            [
                "/bin/sh",
                "-ec",
                'umask 077; set -C; : > "$2"; '
                'if [ -e "$1" ]; then [ -f "$1" ]; [ ! -L "$1" ]; '
                'else : > "$1"; fi; chmod 600 "$1"',
                "model-config",
                _DSH_CREDENTIALS,
                _DSH_PATCH,
            ],
        )
        bootstrap.put_json(
            _DSH_CREDENTIALS,
            {"version": 1, "refs": {"DASHSCOPE_API_KEY": key}},
        )
    else:
        bootstrap.command(
            [
                "/bin/sh",
                "-ec",
                'umask 077; set -C; : > "$1"',
                "model-config",
                _DSH_PATCH,
            ],
        )
    bootstrap.put_json(
        _DSH_PATCH,
        [
            {
                "id": "llm-pi-ai",
                "config": {
                    "providers": {
                        "bailian-qwen": {
                            "displayName": "Bailian",
                            "apiKeyEnv": "DASHSCOPE_API_KEY",
                            "api": "openai-completions",
                            "baseURL": url,
                            "models": [{"id": model, "maxTokens": 8192}],
                        },
                    },
                },
            },
            {
                "id": "agent-default-model",
                "config": {"provider": "bailian-qwen", "model": model},
            },
        ],
    )


def _openclaw_config(
    origin,
    configure_model,
    model_url,
    model_id,
    model_api,
    has_key,
):
    config = {
        "gateway": {
            "mode": "local",
            "bind": "lan",
            "port": 18789,
            "tls": {"enabled": False},
            "tailscale": {"mode": "off"},
            "auth": {
                "mode": "token",
                "allowTailscale": False,
                "token": {
                    "source": "env",
                    "provider": "default",
                    "id": "OPENCLAW_GATEWAY_TOKEN",
                },
            },
            "controlUi": {
                "enabled": True,
                "basePath": "",
                "allowInsecureAuth": False,
                "dangerouslyDisableDeviceAuth": False,
                "dangerouslyAllowHostHeaderOriginFallback": False,
                "allowedOrigins": [origin],
            },
        },
    }
    if configure_model:
        provider = {
            "baseUrl": model_url,
            "api": model_api or "openai-completions",
            "models": [{"id": model_id, "name": model_id}],
        }
        config["models"] = {"providers": {"bailian-qwen": provider}}
        if has_key:
            config["secrets"] = {
                "providers": {
                    "sdkwebmodel": {
                        "source": "file",
                        "mode": "singleValue",
                        "path": _OPENCLAW_KEY,
                    },
                },
            }
            provider["apiKey"] = {
                "source": "file",
                "provider": "sdkwebmodel",
                "id": "value",
            }
        config["agents"] = {
            "defaults": {"model": {"primary": "bailian-qwen/" + model_id}},
        }
    return config


def _start_openclaw(
    bootstrap,
    origin,
    fresh,
    model_url,
    model_id,
    model_key,
    model_api,
):
    patch = _OPENCLAW_DIR + "/patch-" + str(uuid.uuid4()) + ".json"
    configure_model = fresh and bool(model_url)
    write_key = configure_model and bool(model_key)
    bootstrap.command(
        [
            "/bin/sh",
            "-ec",
            _OPENCLAW_PREPARE,
            "prepare-openclaw-web",
            _OPENCLAW_DIR,
            patch,
            str(write_key).lower(),
            _OPENCLAW_KEY,
        ],
    )
    if write_key:
        bootstrap.put_file(_OPENCLAW_KEY, model_key.encode())
    bootstrap.put_json(
        patch,
        _openclaw_config(
            origin,
            configure_model,
            model_url,
            model_id,
            model_api,
            write_key,
        ),
    )
    output = bootstrap.command(
        [
            "/bin/bash",
            "-ec",
            _OPENCLAW_START,
            "start-openclaw-web",
            _OPENCLAW_DIR,
            patch,
            "18789",
        ],
    )
    if "OPENCLAW_WEB_PORT_IN_USE" in output.splitlines():
        raise SandboxAPIError(
            "OpenClaw port 18789 is in use by a Gateway this preview did not start",
            code="WEB_UI_PORT_IN_USE",
        )
    return _read_token(output, "OPENCLAW_WEB_TOKEN=")


def _approve_pairing(bootstrap, request_id):
    if not re.fullmatch(
        r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
        request_id,
    ):
        raise OSError("Invalid OpenClaw pairing request ID")
    bootstrap.command(
        [
            "/bin/sh",
            "-ec",
            _OPENCLAW_APPROVE,
            "approve-openclaw-device",
            _OPENCLAW_DIR,
            request_id,
        ],
    )


def prepare(
    sandbox_id,
    connection,
    image,
    fresh,
    model_url="",
    model_id="",
    model_key="",
    model_api="",
):
    from .models import OfficialImage

    if (
        connection is None
        or not connection.domain
        or not connection.envd_access_token
    ):
        raise OSError("Incomplete Sandbox connection information")
    openclaw = image == OfficialImage.OPENCLAW
    port = 18789 if openclaw else 8080
    host = str(port) + "-" + sandbox_id + "." + connection.domain
    upstream = _endpoint("https://" + host)
    if (
        urlsplit(upstream).netloc != host
        or urlsplit(upstream).hostname != host
    ):
        raise OSError("Invalid Sandbox Web endpoint")
    bootstrap = _Bootstrap(sandbox_id, connection)
    token = (
        _start_openclaw(
            bootstrap,
            "https://" + host,
            fresh,
            model_url,
            model_id,
            model_key,
            model_api,
        )
        if openclaw
        else bootstrap.start_dsh(host, fresh, model_url, model_id, model_key)
    )
    headers = {}
    if connection.traffic_access_token:
        headers["e2b-traffic-access-token"] = connection.traffic_access_token
    if openclaw:
        headers.update(
            {
                "x-access-token": connection.envd_access_token,
                "e2b-sandbox-id": sandbox_id,
                "e2b-sandbox-port": str(port),
            },
        )
    return _Route(upstream, token, headers, openclaw, bootstrap)
