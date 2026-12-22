"""Unit tests for the Antigravity PreToolUse commit-stamping hook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOKS_JSON = REPO_ROOT / ".agents" / "hooks.json"
HOOK_SCRIPT = REPO_ROOT / ".agents" / "hooks" / "stamp_commit.py"


def _run_hook(payload: dict[str, Any]) -> dict[str, Any]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "ANTIGRAVITY_LS_ADDRESS",
            "ANTIGRAVITY_CSRF_TOKEN",
            "ANTIGRAVITY_CONVERSATION_ID",
        )
    }
    proc = subprocess.run(
        [sys.executable, "hooks/stamp_commit.py"],
        cwd=REPO_ROOT / ".agents",
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    return json.loads(proc.stdout)


def test_hooks_json_matches_antigravity_schema() -> None:
    cfg = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))
    assert "stamp-agent-commit" in cfg
    pre = cfg["stamp-agent-commit"]["PreToolUse"]
    assert len(pre) == 1
    assert pre[0]["matcher"] == "run_command"
    handler = pre[0]["hooks"][0]
    assert handler["type"] == "command"
    assert handler["command"] == "python3 hooks/stamp_commit.py"
    assert HOOK_SCRIPT.is_file()


def test_stamps_git_commit_with_conversation_id_and_model() -> None:
    payload = {
        "conversationId": "9de72506-78f8-4195-a46a-28c60dfaf744",
        "modelName": "Gemini Neon (High)",
        "hookEventName": "PreToolUse",
        "toolCall": {
            "id": "toolu_01",
            "name": "run_command",
            "args": {"CommandLine": 'git commit -m "fix(optim): clean up"'},
        },
    }
    out = _run_hook(payload)
    assert set(out.keys()) == {"decision", "overwrite"}
    assert out["decision"] == "allow"
    rewritten = out["overwrite"]["CommandLine"]
    assert rewritten == (
        "git commit "
        "--trailer 'Agent-Session: 9de72506' "
        "--trailer 'Co-authored-by: Antigravity (Gemini Neon (High)) <noreply@google.com>' "
        '-m "fix(optim): clean up"'
    )


def test_handles_git_global_flags_chained_commands_and_transcript_fallback() -> None:
    payload = {
        "transcriptPath": "/home/th/.gemini/antigravity/brain/4c653f09-b9ed-45d0-8635-267e3cba8b80/.system_generated/logs/transcript.jsonl",
        "modelName": "auto",
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "git add foo.py && git -C /tmp/repo commit --amend --no-edit"},
        },
    }
    out = _run_hook(payload)
    rewritten = out["overwrite"]["CommandLine"]
    assert rewritten.startswith(
        "git add foo.py && git -C /tmp/repo commit "
        "--trailer 'Agent-Session: 4c653f09' "
        "--trailer 'Co-authored-by: Antigravity (auto) <noreply@google.com>' "
        "--amend --no-edit"
    )


def test_ignores_non_commit_help_quoted_mentions_and_already_stamped() -> None:
    for cmd in (
        "git status -s",
        "git commit --help",
        'echo "git commit -m test"',
        'echo "foo; git commit -m bar"',
        'git log --grep="git commit"',
        'git commit --trailer "Agent-Session: 12345678" -m "already stamped"',
    ):
        payload = {
            "conversationId": "9de72506-78f8-4195-a46a-28c60dfaf744",
            "modelName": "auto",
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": cmd},
            },
        }
        assert _run_hook(payload) == {}, f"Expected no-op for {cmd!r}"


def test_end_to_end_git_commit_produces_expected_trailers(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    (tmp_path / "hello.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.txt"], cwd=tmp_path, check=True)

    payload = {
        "conversationId": "9de72506-78f8-4195-a46a-28c60dfaf744",
        "modelName": "Gemini Neon (High)",
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": 'git commit -m "feat: add greeting"'},
        },
    }
    out = _run_hook(payload)
    rewritten = out["overwrite"]["CommandLine"]

    subprocess.run(["sh", "-c", rewritten], cwd=tmp_path, check=True)
    msg = subprocess.run(
        ["git", "log", "-1", "--format=%B"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    assert "feat: add greeting" in msg
    assert "Agent-Session: 9de72506" in msg
    assert "Co-authored-by: Antigravity (Gemini Neon (High)) <noreply@google.com>" in msg

