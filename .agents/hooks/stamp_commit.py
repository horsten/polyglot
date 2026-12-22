#!/usr/bin/env python3
"""Antigravity PreToolUse hook that stamps `git commit` commands with session trailers.

Reads the camelCase protojson `PreToolUse` payload from stdin, detects real `git commit`
invocations in `toolCall.args.CommandLine`, and returns `{"decision": "allow", "overwrite":
{"CommandLine": ...}}` appending:

  - `Agent-Session: <8-char-id>` (plus optional conversation title / parent prefix when available)
  - `Co-authored-by: Antigravity (<model>) <noreply@google.com>`

Non-matching commands return `{}` untouched.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import urllib.error
import urllib.request
from typing import Any

# Match `git [global opts] commit` only at command-start position (beginning of line or after
# shell separators `;`, `&&`, `||`, `|`, `&`, or newline), avoiding quoted strings like commit
# messages or `echo "git commit"`.
_GIT_COMMIT_RE = re.compile(
    r"(?P<prefix>(?:^|[;&|\n])\s*)"
    r"(?P<git>git(?:\s+(?:-[Cc]\s+(?:'[^']*'|\"[^\"]*\"|\S+)|--git-dir(?:=|\s+)\S+|--work-tree(?:=|\s+)\S+))*\s+commit\b)"
    r"(?P<rest>[^\n]*)"
)

_BRAIN_UUID_RE = re.compile(r"/brain/([0-9a-fA-F-]{36})/")
_HELP_FLAG_RE = re.compile(r"(?:^|\s)(?:-h|--help)(?:\s|$)")


def _sanitize_single_line(text: str, *, max_len: int = 80, strip_chars: str = "\r\n") -> str:
    cleaned = re.sub(r"\s+", " ", text.translate({ord(c): " " for c in strip_chars})).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _extract_conversation_id(payload: dict[str, Any]) -> str:
    conv_id = payload.get("conversationId")
    if isinstance(conv_id, str) and conv_id.strip():
        return conv_id.strip()

    for key in ("transcriptPath", "artifactDirectoryPath"):
        path_val = payload.get(key)
        if isinstance(path_val, str):
            match = _BRAIN_UUID_RE.search(path_val)
            if match:
                return match.group(1)

    env_id = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    return env_id


def _lookup_conversation_context(conv_id: str) -> tuple[str | None, str | None]:
    """Best-effort lookup of `(title, parent_id)` via local ConversationService (<=300ms)."""
    ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not (conv_id and ls_addr and csrf):
        return None, None

    url = f"http://{ls_addr}/product.v1.ConversationService/GetConversation"
    body = json.dumps({"conversationId": conv_id}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=0.3) as resp:
            data: Any = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError):
        return None, None

    if not isinstance(data, dict):
        return None, None
    conv = data.get("conversation", data)
    if not isinstance(conv, dict):
        return None, None

    annotations = conv.get("annotations")
    state = conv.get("state")
    metadata = conv.get("metadata")

    raw_title = ""
    if isinstance(annotations, dict) and isinstance(annotations.get("title"), str):
        raw_title = annotations["title"].strip()
    if not raw_title and isinstance(state, dict) and isinstance(state.get("summary"), str):
        raw_title = state["summary"].strip()

    title = _sanitize_single_line(raw_title, max_len=60, strip_chars="\r\n()") if raw_title else None

    parent_id: str | None = None
    if isinstance(metadata, dict):
        raw_parent = metadata.get("parentConversationId")
        if isinstance(raw_parent, str) and raw_parent.strip():
            parent_id = raw_parent.strip()

    return title, parent_id


def _build_trailers(payload: dict[str, Any]) -> tuple[str, str]:
    conv_id = _extract_conversation_id(payload)
    short_id = conv_id[:8] if conv_id else "unknown"

    title, parent_id = _lookup_conversation_context(conv_id)
    details: list[str] = []
    if title:
        details.append(title)
    if parent_id and parent_id != conv_id:
        details.append(f"parent:{parent_id[:8]}")

    session_val = f"{short_id} ({'; '.join(details)})" if details else short_id

    raw_model = payload.get("modelName")
    model = (
        _sanitize_single_line(raw_model, max_len=60, strip_chars="\r\n<>")
        if isinstance(raw_model, str) and raw_model.strip()
        else "antigravity"
    )

    trailer_session = f"Agent-Session: {session_val}"
    trailer_coauthor = f"Co-authored-by: Antigravity ({model}) <noreply@google.com>"
    return trailer_session, trailer_coauthor


def _is_outside_quotes(text: str) -> bool:
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
    return not in_single and not in_double


def rewrite_command(cmd: str, payload: dict[str, Any]) -> str | None:
    """Return rewritten `CommandLine` with `--trailer` flags, or `None` if unchanged."""
    if not cmd or "Agent-Session:" in cmd:
        return None

    for match in _GIT_COMMIT_RE.finditer(cmd):
        if not _is_outside_quotes(cmd[: match.start("git")]):
            continue
        if _HELP_FLAG_RE.search(match.group("rest")):
            continue

        trailer_session, trailer_coauthor = _build_trailers(payload)
        injected = (
            f"{match.group('git')} "
            f"--trailer {shlex.quote(trailer_session)} "
            f"--trailer {shlex.quote(trailer_coauthor)}"
        )
        return cmd[: match.start("git")] + injected + cmd[match.end("git") :]

    return None


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload: Any = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        sys.stdout.write("{}\n")
        return 0

    if not isinstance(payload, dict):
        sys.stdout.write("{}\n")
        return 0

    tool_call = payload.get("toolCall")
    args = tool_call.get("args") if isinstance(tool_call, dict) else None
    cmd = args.get("CommandLine") if isinstance(args, dict) else None
    if not isinstance(cmd, str):
        sys.stdout.write("{}\n")
        return 0

    updated_cmd = rewrite_command(cmd, payload)
    if updated_cmd is None:
        sys.stdout.write("{}\n")
        return 0

    result = {
        "decision": "allow",
        "overwrite": {
            "CommandLine": updated_cmd,
        },
    }
    sys.stdout.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
