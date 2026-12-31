"""Zero-dependency stdlib HTTP + SSE web server & dark-mode standalone HTML UI for `polyglot-llm chat --web`.

Endpoints:
  - `GET /`                    : Standalone dark-mode single-page HTML/CSS/JS chat + live training UI.
  - `GET /health`              : JSON model metadata, context length, baseline & hot-snapshot status.
  - `GET /chat/snapshots`      : List saved `_interactive/*.pt` hot snapshots (`newest first`, zero unpickling).
  - `GET /chat/train_log`      : JSON online training curriculum ledger (`train`, `undo`, `save_checkpoint`, `load_snapshot`).
  - `GET /chat/train_log.jsonl`: Raw `application/x-ndjson` download of `online_train_log.jsonl`.
  - `POST /chat/completions`   : Server-Sent Events (`text/event-stream`) single or matched-seed dual A/B stream.
  - `POST /chat/train`         : Horizon-Free Interactive Online Training (`ChatOnlineTrainer`) over current chat.
  - `POST /chat/undo`          : 1-click `< 50 ms` restoration of pre-train / pre-load weights (`torch.equal`).
  - `POST /chat/save_checkpoint`: Atomic `.pt` checkpoint export under `<orig_run>_interactive/`.
  - `POST /chat/load_snapshot` : Live in-place hot-snapshot loader preserving frozen `Original Baseline`.
  - `POST /chat/reset_baseline`: Live in-place restoration back to frozen `Original Baseline`.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import threading
from typing import Any
import urllib.parse

from polyglot.llm.chat import LLMChatEngine
from polyglot.llm.chat_train import ChatOnlineTrainer

__all__ = [
    "CHAT_WEB_HTML",
    "ChatHTTPServer",
    "create_chat_http_server",
    "serve_chat_web",
]

CHAT_WEB_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Polyglot LLM Chat</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #111827;
    --panel-2: #182234;
    --panel-3: #0f1624;
    --border: #243047;
    --text: #e5e7eb;
    --muted: #94a3b8;
    --accent: #6366f1;
    --accent-hover: #818cf8;
    --train: #10b981;
    --train-hover: #34d399;
    --train-bg: rgba(16, 185, 129, 0.12);
    --train-border: rgba(16, 185, 129, 0.42);
    --user-bg: #1e293b;
    --asst-bg: #111827;
    --calc-bg: #0f2922;
    --calc-border: #10b981;
    --calc-text: #6ee7b7;
    --code-bg: #070a10;
    --danger: #ef4444;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 14.5px; line-height: 1.55;
  }
  .layout {
    display: grid;
    grid-template-columns: 315px 1fr;
    height: 100vh;
    overflow: hidden;
  }
  @media (max-width: 880px) {
    .layout { grid-template-columns: 1fr; }
    .sidebar { display: none; }
  }
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 16px 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    overflow-y: auto;
  }
  .brand {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 10px; border-bottom: 1px solid var(--border);
  }
  .brand-logo {
    width: 32px; height: 32px; border-radius: 9px;
    background: linear-gradient(135deg, #6366f1, #10b981);
    display: grid; place-items: center;
    font-weight: 800; color: #fff; font-size: 15px;
  }
  .brand-title { font-weight: 700; font-size: 15px; letter-spacing: 0.2px; }
  .brand-sub { font-size: 11.5px; color: var(--muted); }
  .meta-card, .section-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 11px;
    font-size: 12px;
    color: var(--muted);
    display: grid;
    gap: 7px;
  }
  .section-card.train-card {
    border-color: rgba(16, 185, 129, 0.32);
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.06), var(--panel-2));
  }
  .card-title {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; font-weight: 700; color: var(--text);
    letter-spacing: 0.15px;
  }
  .card-title .pill {
    font-size: 10.5px; font-weight: 600;
    padding: 1px 7px; border-radius: 999px;
    background: var(--train-bg); color: var(--calc-text);
    border: 1px solid var(--train-border);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .meta-card strong { color: var(--text); font-weight: 600; }
  .control-group { display: flex; flex-direction: column; gap: 4px; }
  .control-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
  .control-label {
    display: flex; justify-content: space-between;
    font-size: 11.5px; color: var(--muted); font-weight: 500;
  }
  .control-label span.val { color: var(--text); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  input[type="number"], select, textarea {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 12.5px;
    font-family: inherit;
  }
  textarea { resize: vertical; min-height: 60px; }
  input:focus, select:focus, textarea:focus { outline: 1px solid var(--accent); border-color: var(--accent); }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .btn-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12.5px;
    font-weight: 600;
    background: var(--panel-2);
    color: var(--text);
    transition: background 0.14s, border-color 0.14s, opacity 0.14s;
  }
  button.compact { padding: 5px 8px; font-size: 11.8px; }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button.primary {
    background: var(--accent); border-color: var(--accent); color: #fff;
  }
  button.primary:hover:not(:disabled) { background: var(--accent-hover); }
  button.train-btn {
    background: var(--train-bg);
    border-color: var(--train-border);
    color: #a7f3d0;
  }
  button.train-btn:hover:not(:disabled) {
    background: rgba(16, 185, 129, 0.24);
    border-color: var(--train-hover);
    color: #ecfdf5;
  }
  button.danger { border-color: #7f1d1d; color: #fca5a5; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.dual-toggle-btn {
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 11.8px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  button.dual-toggle-btn.active {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.22), rgba(16, 185, 129, 0.20));
    border-color: rgba(16, 185, 129, 0.58);
    color: #ecfdf5;
    box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.18);
  }
  a.btn-link {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    text-decoration: none;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 11.8px;
    font-weight: 600;
    background: var(--panel-2);
    color: var(--text);
  }
  a.btn-link:hover { border-color: var(--accent); }
  .ledger-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding-top: 2px;
  }
  .pill.log-pill {
    font-size: 10.8px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(99, 102, 241, 0.38);
    color: #c7d2fe;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .train-telemetry {
    background: var(--panel-3);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 9px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.3px;
    line-height: 1.45;
    color: var(--muted);
    word-break: break-word;
  }
  .train-telemetry .loss-good { color: #6ee7b7; font-weight: 700; }
  .train-telemetry .loss-warn { color: #fcd34d; font-weight: 700; }
  .train-telemetry .err-txt { color: #f87171; }
  .main {
    display: flex; flex-direction: column; height: 100vh; overflow: hidden; position: relative;
  }
  .main.drag-over::after {
    content: "Drop Polyglot conversation .json file to load";
    position: absolute; inset: 12px;
    border: 2px dashed var(--train);
    border-radius: 14px;
    background: rgba(11, 15, 23, 0.86);
    display: grid; place-items: center;
    font-size: 16px; font-weight: 700; color: #a7f3d0;
    z-index: 30; pointer-events: none;
  }
  .topbar {
    min-height: 54px;
    border-bottom: 1px solid var(--border);
    padding: 6px 20px;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    background: rgba(17, 24, 39, 0.78);
    backdrop-filter: blur(8px);
  }
  .badges { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .badge {
    font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .badge.speed { color: #6ee7b7; border-color: rgba(16, 185, 129, 0.35); background: rgba(16, 185, 129, 0.09); }
  .badge.warn { color: #fcd34d; border-color: rgba(245, 158, 11, 0.45); background: rgba(245, 158, 11, 0.12); }
  .status-banner {
    display: none;
    margin: 10px auto 0;
    max-width: 820px; width: calc(100% - 40px);
    padding: 8px 12px; border-radius: 9px;
    font-size: 12.5px;
    border: 1px solid rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.11);
    color: #fde68a;
  }
  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 20px 20px 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .empty-state {
    margin: auto;
    max-width: 620px;
    text-align: center;
    color: var(--muted);
  }
  .empty-state h2 { color: var(--text); font-size: 20px; margin-bottom: 6px; }
  .chips {
    display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 16px;
  }
  .chip {
    font-size: 12.5px; padding: 7px 12px; border-radius: 999px;
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
  }
  .msg {
    max-width: 820px; width: 100%; margin: 0 auto;
    border-radius: 12px; padding: 12px 16px;
    border: 1px solid var(--border);
  }
  .msg.user { background: var(--user-bg); }
  .msg.assistant { background: var(--asst-bg); }
  .msg.dual-msg {
    max-width: 1180px;
    background: rgba(17, 24, 39, 0.55);
    border-color: rgba(99, 102, 241, 0.32);
    padding: 11px 14px 13px;
  }
  .dual-top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 9px;
    font-weight: 600;
  }
  .dual-meta-pills {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .dual-pill {
    font-size: 10.8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 1.5px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-3);
    color: var(--muted);
    font-weight: 500;
  }
  .dual-pill.diverged {
    color: #fcd34d;
    border-color: rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.10);
  }
  .dual-pill.identical {
    color: #93c5fd;
    border-color: rgba(59, 130, 246, 0.38);
    background: rgba(59, 130, 246, 0.10);
  }
  .dual-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 12px;
    align-items: stretch;
  }
  @media (max-width: 980px) {
    .dual-grid { grid-template-columns: 1fr; }
  }
  .dual-col {
    border-radius: 10px;
    padding: 11px 13px;
    background: var(--asst-bg);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .dual-col.baseline-col {
    border-color: rgba(56, 189, 248, 0.28);
    background: linear-gradient(180deg, rgba(14, 116, 144, 0.07), var(--asst-bg));
  }
  .dual-col.trained-col {
    border-color: rgba(99, 102, 241, 0.34);
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.07), var(--asst-bg));
  }
  .dual-col.is-active {
    border-color: rgba(16, 185, 129, 0.65);
    box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.22);
  }
  .dual-col-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    padding-bottom: 5px;
    border-bottom: 1px solid rgba(36, 48, 71, 0.75);
    font-size: 11.4px;
  }
  .dual-col-title {
    font-weight: 700;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .dual-col.baseline-col .dual-col-title { color: #bae6fd; }
  .dual-col.trained-col .dual-col-title { color: #a7f3d0; }
  .active-history-pill {
    font-size: 10.5px;
    font-weight: 700;
    padding: 1.5px 7px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #6ee7b7;
  }
  .select-lane-btn {
    border-color: rgba(56, 189, 248, 0.42) !important;
    color: #bae6fd !important;
  }
  .select-lane-btn:hover:not(:disabled) {
    background: rgba(14, 116, 144, 0.22) !important;
    border-color: #38bdf8 !important;
  }
  .log-entry-list {
    max-height: 210px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 6px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-3);
    font-size: 11.6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .log-entry-item {
    padding: 5px 8px;
    border-radius: 6px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .msg-header {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-size: 11.5px; color: var(--muted); margin-bottom: 6px; font-weight: 600;
  }
  .msg-actions {
    display: flex; align-items: center; gap: 6px;
  }
  .msg-action-btn {
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 500;
    border-radius: 5px;
    background: rgba(15, 23, 42, 0.55);
    color: var(--muted);
    border: 1px solid var(--border);
  }
  .msg-action-btn:hover:not(:disabled) {
    color: var(--text);
    border-color: var(--accent);
  }
  .msg-action-btn.delete-msg-btn:hover:not(:disabled) {
    color: #fca5a5;
    border-color: #ef4444;
  }
  .msg-action-btn.toggle-mask-btn.is-supervised {
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.48);
    background: rgba(16, 185, 129, 0.11);
  }
  .msg-action-btn.toggle-mask-btn.is-masked {
    color: #94a3b8;
    border-style: dashed;
    border-color: rgba(148, 163, 184, 0.38);
    background: rgba(15, 23, 42, 0.4);
  }
  .msg-action-btn.mask-others-btn {
    color: #cbd5e1;
  }
  .msg-action-btn.mask-others-btn.is-active-solo {
    color: #fde68a;
    border-color: rgba(245, 158, 11, 0.5);
    background: rgba(245, 158, 11, 0.12);
  }
  .msg-action-btn.train-turn-btn {
    color: #a7f3d0;
    border-color: rgba(16, 185, 129, 0.55);
    background: rgba(16, 185, 129, 0.15);
    font-weight: 600;
  }
  .msg-action-btn.train-turn-btn:hover:not(:disabled) {
    color: #ecfdf5;
    border-color: #10b981;
    background: rgba(16, 185, 129, 0.28);
  }
  .msg.assistant.is-masked-turn {
    border-style: dashed;
    border-color: rgba(100, 116, 139, 0.36);
  }
  .msg.assistant.is-masked-turn > .msg-body,
  .msg.assistant.is-masked-turn .dual-grid {
    opacity: 0.74;
  }
  .msg-action-btn.fanout-turn-btn {
    color: #c4b5fd;
    border-color: rgba(139, 92, 246, 0.5);
    background: rgba(139, 92, 246, 0.13);
    font-weight: 600;
  }
  .msg-action-btn.fanout-turn-btn:hover:not(:disabled) {
    color: #ede9fe;
    border-color: #8b5cf6;
    background: rgba(139, 92, 246, 0.26);
  }
  .msg-action-btn.fanout-refresh-btn {
    color: #93c5fd;
    border-color: rgba(59, 130, 246, 0.45);
    background: rgba(59, 130, 246, 0.12);
    font-weight: 600;
  }
  .msg-action-btn.fanout-refresh-btn:hover:not(:disabled) {
    color: #dbeafe;
    border-color: #3b82f6;
    background: rgba(59, 130, 246, 0.24);
  }
  .fanout-tray {
    margin-top: 11px;
    padding-top: 10px;
    border-top: 1px solid rgba(99, 102, 241, 0.32);
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .fanout-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 11.5px;
  }
  .fanout-title-wrap {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
    color: #ddd6fe;
    font-weight: 700;
  }
  .fanout-subhint {
    font-size: 11px;
    color: var(--muted);
    font-weight: 400;
  }
  .fanout-count-select {
    width: auto !important;
    padding: 2px 6px !important;
    font-size: 11px !important;
    border-radius: 5px !important;
    background: var(--panel-3) !important;
  }
  .fanout-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 9px;
    align-items: stretch;
  }
  @media (max-width: 900px) {
    .fanout-grid { grid-template-columns: 1fr; }
  }
  .fanout-card {
    border-radius: 9px;
    padding: 9px 11px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
    transition: border-color 0.12s, box-shadow 0.12s;
  }
  .fanout-card.is-selected {
    border-color: rgba(16, 185, 129, 0.72);
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.11), rgba(15, 23, 42, 0.72));
    box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.25);
  }
  .fanout-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    padding-bottom: 4px;
    border-bottom: 1px solid rgba(36, 48, 71, 0.7);
    font-size: 11px;
  }
  .fanout-select-cand-btn.is-checked {
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.6);
    background: rgba(16, 185, 129, 0.18);
    font-weight: 700;
  }
  .inline-edit-wrap {
    display: flex; flex-direction: column; gap: 8px; margin-top: 4px;
  }
  .inline-edit-textarea {
    width: 100%;
    min-height: 86px;
    font-size: 13.5px;
    line-height: 1.5;
    padding: 8px 10px;
    border-radius: 8px;
    background: var(--code-bg);
    color: var(--text);
    border: 1px solid var(--accent);
  }
  .inline-edit-hint {
    font-size: 11px; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
  }
  .msg-body { word-wrap: break-word; }
  .msg-body p { margin: 0 0 8px; }
  .msg-body p:last-child { margin-bottom: 0; }
  .msg-body code.inline {
    background: var(--code-bg); padding: 1.5px 5px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.8px;
    border: 1px solid var(--border);
  }
  .code-wrap {
    margin: 8px 0; border-radius: 9px; overflow: hidden;
    border: 1px solid var(--border); background: var(--code-bg);
  }
  .code-head {
    display: flex; justify-content: space-between; align-items: center;
    padding: 4px 10px; background: #101624; font-size: 11.5px; color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .code-head button { padding: 2px 7px; font-size: 11px; border-radius: 5px; }
  pre {
    margin: 0; padding: 10px 12px; overflow-x: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.8px;
  }
  details.calc-pill {
    display: inline-block;
    margin: 4px 4px 4px 0;
    background: var(--calc-bg);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: var(--calc-text);
    border-radius: 8px;
    padding: 2px 9px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.3px;
    vertical-align: middle;
  }
  details.calc-pill summary { cursor: pointer; list-style: none; outline: none; }
  details.calc-pill summary::-webkit-details-marker { display: none; }
  .calc-detail {
    margin-top: 4px; padding-top: 4px;
    border-top: 1px solid rgba(16, 185, 129, 0.25);
    font-size: 11.5px; color: #a7f3d0;
  }
  .composer-wrap {
    border-top: 1px solid var(--border);
    padding: 12px 20px 15px;
    background: var(--panel);
  }
  .composer {
    max-width: 820px; margin: 0 auto;
    display: flex; gap: 8px; align-items: flex-end;
  }
  .composer textarea {
    flex: 1; min-height: 44px; max-height: 160px;
    padding: 10px 12px; border-radius: 10px; font-size: 14px;
  }
  .modal-backdrop {
    display: none;
    position: fixed; inset: 0;
    background: rgba(5, 8, 15, 0.78);
    backdrop-filter: blur(4px);
    z-index: 50;
    align-items: center; justify-content: center;
    padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-card {
    width: 100%; max-width: 720px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    display: flex; flex-direction: column; gap: 10px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
  }
  .modal-head {
    display: flex; justify-content: space-between; align-items: center;
    font-weight: 700; font-size: 15px;
  }
  .modal-sub { font-size: 12px; color: var(--muted); }
  #jsonModalTextarea {
    min-height: 300px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.4px;
    line-height: 1.48;
    background: var(--code-bg);
  }
  .modal-err {
    display: none;
    font-size: 12px; color: #fca5a5;
    background: rgba(127, 29, 29, 0.3);
    border: 1px solid #7f1d1d;
    border-radius: 8px;
    padding: 7px 10px;
  }
  .modal-foot {
    display: flex; justify-content: flex-end; gap: 8px; align-items: center;
  }
</style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-logo">P</div>
      <div>
        <div class="brand-title">Polyglot Chat</div>
        <div class="brand-sub">Looped Causal Transformer</div>
      </div>
    </div>

    <div class="meta-card" id="modelMetaCard">
      <div><strong>Checkpoint:</strong> <span id="metaCkpt">loading...</span></div>
      <div id="metaBaselineRow" style="display:none"><strong>Baseline:</strong> <span id="metaBaselineCkpt">—</span></div>
      <div><strong>Architecture:</strong> <span id="metaArch">—</span></div>
      <div><strong>Step / Device:</strong> <span id="metaDevice">—</span></div>
    </div>

    <div class="btn-row">
      <button id="newChatBtn" class="compact" style="flex:1">New Chat</button>
      <button id="retryBtn" class="compact" style="flex:1">Retry</button>
    </div>

    <div class="section-card" id="sessionJsonCard">
      <div class="card-title">
        <span>Conversation JSON</span>
        <span id="jsonStatusLabel" style="font-size:11px;color:#6ee7b7"></span>
      </div>
      <div class="btn-grid-2">
        <button type="button" id="copyJsonBtn" class="compact">📋 Copy JSON</button>
        <button type="button" id="editJsonBtn" class="compact">📝 Paste / Edit JSON</button>
        <button type="button" id="saveJsonBtn" class="compact">💾 Save .json</button>
        <button type="button" id="loadJsonBtn" class="compact">📂 Load .json</button>
      </div>
      <input type="file" id="loadJsonInput" accept=".json,application/json" style="display:none" />
    </div>

    <div class="section-card train-card" id="liveTrainCard">
      <div class="card-title">
        <span>Horizon-Free Live Train</span>
        <span class="pill" id="trainStepBadge">+0 steps</span>
      </div>

      <div class="control-grid-2">
        <div class="control-group">
          <div class="control-label"><span>Steps (`1..16`)</span></div>
          <input type="number" id="trainStepsInput" min="1" max="16" step="1" value="1" />
        </div>
        <div class="control-group">
          <div class="control-label"><span>LR Scale</span><span class="val" id="trainLrScaleVal">1.00×</span></div>
          <input type="number" id="trainLrScaleInput" min="0.05" max="5.0" step="0.05" value="1.0" />
        </div>
      </div>

      <input type="range" id="trainLrSlider" min="0.10" max="2.00" step="0.05" value="1.00" />

      <div class="control-grid-2">
        <div class="control-group">
          <div class="control-label"><span>Target</span></div>
          <select id="trainTargetSelect">
            <option value="assistant" selected>Assistant turns (🎯 unmasked)</option>
            <option value="last_assistant">Last assistant turn only</option>
            <option value="all">All turns (user + assistant)</option>
          </select>
        </div>
        <div class="control-group">
          <div class="control-label"><span>Weights</span></div>
          <select id="trainWeightSyncSelect">
            <option value="live" selected>Live (immediate)</option>
            <option value="ema">EMA Belay</option>
          </select>
        </div>
      </div>

      <div class="btn-row">
        <button type="button" id="sidebarTrainBtn" class="train-btn compact" style="flex:1.25">⚡ Train!</button>
        <button type="button" id="undoTrainBtn" class="compact" style="flex:1" disabled>↩ Undo</button>
        <button type="button" id="saveCkptBtn" class="compact" style="flex:1.1">💾 Save .pt</button>
      </div>

      <div class="control-group" id="hotSnapshotGroup">
        <div class="control-label">
          <span>Hot Snapshots (<code>_interactive/*.pt</code>)</span>
          <span class="val" id="hotSnapshotCountVal">0 saved</span>
        </div>
        <div class="btn-row" style="flex-wrap:nowrap">
          <select id="hotSnapshotSelect" style="flex:1;min-width:0">
            <option value="">No saved snapshots yet</option>
          </select>
          <button type="button" id="loadHotSnapshotBtn" class="train-btn compact" title="Hot-load selected .pt snapshot in-place while keeping Original Baseline frozen" disabled>🔥 Load Hot</button>
          <button type="button" id="refreshSnapshotsBtn" class="compact" title="Refresh _interactive/*.pt snapshots list">↻</button>
        </div>
      </div>

      <button type="button" id="sidebarDualCompareBtn" class="dual-toggle-btn compact" style="width:100%">
        🔀 Dual-Stream Compare (Orig vs Trained): OFF
      </button>

      <div class="ledger-row">
        <span class="pill log-pill" id="trainLogBadge">Logged: 0 steps</span>
        <div class="btn-row" style="gap:4px">
          <button type="button" id="openTrainLogBtn" class="compact" title="Inspect online_train_log.jsonl">📜 Log (.jsonl)</button>
          <a href="/chat/train_log.jsonl" download="online_train_log.jsonl" id="downloadTrainLogLink" class="btn-link" title="Download raw online_train_log.jsonl">⬇</a>
        </div>
      </div>

      <div class="train-telemetry" id="trainTelemetryEl">
        Edit any reply inline &amp; click <strong>⚡ Train!</strong> for 1-step manual recursion.
      </div>
    </div>

    <div class="control-group">
      <div class="control-label"><span>Temperature</span><span class="val" id="tempVal">0.60</span></div>
      <input type="range" id="tempInput" min="0" max="1.5" step="0.05" value="0.6" />
    </div>

    <div class="control-group">
      <div class="control-label"><span>Top-K (`0` = full vocab)</span></div>
      <input type="number" id="topKInput" min="0" max="1000" step="1" value="50" />
    </div>

    <div class="control-group">
      <div class="control-label"><span>Max New Tokens</span></div>
      <input type="number" id="maxTokensInput" min="1" max="1024" step="16" value="512" />
    </div>

    <div class="control-group">
      <div class="control-label"><span>System Prompt (optional)</span></div>
      <textarea id="systemInput" placeholder="e.g. Answer concisely and use Python calculator for arithmetic."></textarea>
    </div>
  </aside>

  <main class="main" id="mainPane">
    <header class="topbar">
      <div class="badges">
        <span class="badge" id="topArchBadge">Polyglot-LLM</span>
        <span class="badge" id="ctxBadge">ctx: 0 / 1024</span>
        <button type="button" id="topDualCompareBtn" class="dual-toggle-btn" title="Stream Original (Frozen Baseline) vs Trained (Live) side-by-side under matched PRNG seed">
          🔀 Dual-Stream Compare (Orig vs Trained): OFF
        </button>
      </div>
      <div class="badges">
        <button type="button" id="topCopyJsonBtn" class="compact" title="Copy conversation JSON">📋 Copy JSON</button>
        <button type="button" id="topEditJsonBtn" class="compact" title="Paste or edit conversation JSON">📝 Paste / Edit JSON</button>
        <span class="badge speed" id="speedBadge">ready</span>
      </div>
    </header>

    <div class="status-banner" id="statusBanner"></div>

    <section class="messages" id="messagesEl">
      <div class="empty-state" id="emptyState">
        <h2>Polyglot Causal LLM</h2>
        <div>KV-cached streaming inference, inline AST-verified Python calculator, &amp; 1-click Horizon-Free Live Training.</div>
        <div class="chips">
          <button class="chip" data-prompt="Who are you and how were you trained?">Who are you?</button>
          <button class="chip" data-prompt="A bakery sells 18 boxes of 14 pastries at $3 each, minus a $45 delivery fee. How much money do they make?">Math + Calculator</button>
          <button class="chip" data-prompt="How many 'r' are in the word 'strawberry'?">Count 'r' in strawberry</button>
          <button class="chip" data-prompt="Hej Polyglot! Kan du forklare kort på dansk, hvad du kan hjælpe med?">Dansk hilsen</button>
        </div>
      </div>
    </section>

    <footer class="composer-wrap">
      <div class="composer">
        <textarea id="promptInput" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
        <button type="button" id="stopBtn" class="danger" style="display:none">Stop</button>
        <button type="button" id="composerTrainBtn" class="train-btn" title="Train model online on current conversation">⚡ Train!</button>
        <button type="button" id="sendBtn" class="primary">Send</button>
      </div>
    </footer>
  </main>
</div>

<div class="modal-backdrop" id="jsonModal">
  <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="jsonModalTitle">
    <div class="modal-head">
      <span id="jsonModalTitle">📝 Paste / Edit Conversation JSON</span>
      <button type="button" id="closeJsonModalBtn" class="compact">✕ Close</button>
    </div>
    <div class="modal-sub">
      Accepts <code>{"format": "polyglot_chat_v1", "system": "...", "messages": [...]}</code>,
      bare <code>{"messages": [...]}</code>, or a bare message array <code>[...]</code>.
    </div>
    <textarea id="jsonModalTextarea" spellcheck="false"></textarea>
    <div class="modal-err" id="jsonModalError"></div>
    <div class="modal-foot">
      <button type="button" id="modalCopyBtn" class="compact">📋 Copy</button>
      <button type="button" id="cancelJsonModalBtn" class="compact">Cancel</button>
      <button type="button" id="applyJsonBtn" class="primary compact">Apply Conversation</button>
    </div>
  </div>
</div>

<div class="modal-backdrop" id="trainLogModal">
  <div class="modal-card" style="max-width: 840px;" role="dialog" aria-modal="true" aria-labelledby="trainLogModalTitle">
    <div class="modal-head">
      <span id="trainLogModalTitle">📜 Online Training Curriculum Ledger (<code>online_train_log.jsonl</code>)</span>
      <button type="button" id="closeTrainLogModalBtn" class="compact">✕ Close</button>
    </div>
    <div class="modal-sub" id="trainLogPathInfo">Loading append-only training ledger...</div>
    <div class="log-entry-list" id="trainLogSummaryList"></div>
    <textarea id="trainLogModalTextarea" spellcheck="false" readonly style="min-height: 190px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.8px; background: var(--code-bg);"></textarea>
    <div class="modal-foot">
      <button type="button" id="refreshTrainLogBtn" class="compact">↻ Refresh</button>
      <button type="button" id="copyTrainLogBtn" class="compact">📋 Copy .jsonl</button>
      <a href="/chat/train_log.jsonl" download="online_train_log.jsonl" class="btn-link">⬇ Download online_train_log.jsonl</a>
    </div>
  </div>
</div>

<script>
function makeConversationId() {
  return "conv_" + Math.random().toString(36).slice(2, 10);
}

const state = {
  conversationId: makeConversationId(),
  history: [],
  statsByIdx: {},
  editingIdx: null,
  maxSeqLen: 1024,
  baseStep: 0,
  baselineStep: 0,
  trainStepCount: 0,
  stepsAheadOfBaseline: 0,
  hasDistinctBaseline: false,
  baselineCheckpoint: null,
  activeCheckpoint: null,
  snapshots: [],
  trainLogEntries: 0,
  trainLogPath: null,
  canUndo: false,
  compareBaseline: false,
  userToggledCompare: false,
  deviceLabel: "cpu (fp32)",
  lastTrainTargetIndices: null,
  lastTrainTurnCandidates: null,
  lastTrainAllTokens: false,
  fanoutDefaultCount: 4,
  streaming: false,
  training: false,
  aborter: null,
};

const mainPane = document.getElementById("mainPane");
const messagesEl = document.getElementById("messagesEl");
const emptyState = document.getElementById("emptyState");
const statusBanner = document.getElementById("statusBanner");
const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");
const composerTrainBtn = document.getElementById("composerTrainBtn");
const sidebarTrainBtn = document.getElementById("sidebarTrainBtn");
const undoTrainBtn = document.getElementById("undoTrainBtn");
const saveCkptBtn = document.getElementById("saveCkptBtn");
const hotSnapshotSelect = document.getElementById("hotSnapshotSelect");
const loadHotSnapshotBtn = document.getElementById("loadHotSnapshotBtn");
const refreshSnapshotsBtn = document.getElementById("refreshSnapshotsBtn");
const hotSnapshotCountVal = document.getElementById("hotSnapshotCountVal");
const metaBaselineRow = document.getElementById("metaBaselineRow");
const metaBaselineCkpt = document.getElementById("metaBaselineCkpt");
const topDualCompareBtn = document.getElementById("topDualCompareBtn");
const sidebarDualCompareBtn = document.getElementById("sidebarDualCompareBtn");
const trainLogBadge = document.getElementById("trainLogBadge");
const openTrainLogBtn = document.getElementById("openTrainLogBtn");
const trainLogModal = document.getElementById("trainLogModal");
const closeTrainLogModalBtn = document.getElementById("closeTrainLogModalBtn");
const trainLogPathInfo = document.getElementById("trainLogPathInfo");
const trainLogSummaryList = document.getElementById("trainLogSummaryList");
const trainLogModalTextarea = document.getElementById("trainLogModalTextarea");
const refreshTrainLogBtn = document.getElementById("refreshTrainLogBtn");
const copyTrainLogBtn = document.getElementById("copyTrainLogBtn");
const trainStepsInput = document.getElementById("trainStepsInput");
const trainLrScaleInput = document.getElementById("trainLrScaleInput");
const trainLrSlider = document.getElementById("trainLrSlider");
const trainLrScaleVal = document.getElementById("trainLrScaleVal");
const trainTargetSelect = document.getElementById("trainTargetSelect");
const trainWeightSyncSelect = document.getElementById("trainWeightSyncSelect");
const trainStepBadge = document.getElementById("trainStepBadge");
const trainTelemetryEl = document.getElementById("trainTelemetryEl");
const newChatBtn = document.getElementById("newChatBtn");
const retryBtn = document.getElementById("retryBtn");
const copyJsonBtn = document.getElementById("copyJsonBtn");
const topCopyJsonBtn = document.getElementById("topCopyJsonBtn");
const editJsonBtn = document.getElementById("editJsonBtn");
const topEditJsonBtn = document.getElementById("topEditJsonBtn");
const saveJsonBtn = document.getElementById("saveJsonBtn");
const loadJsonBtn = document.getElementById("loadJsonBtn");
const loadJsonInput = document.getElementById("loadJsonInput");
const jsonStatusLabel = document.getElementById("jsonStatusLabel");
const jsonModal = document.getElementById("jsonModal");
const jsonModalTextarea = document.getElementById("jsonModalTextarea");
const jsonModalError = document.getElementById("jsonModalError");
const applyJsonBtn = document.getElementById("applyJsonBtn");
const modalCopyBtn = document.getElementById("modalCopyBtn");
const closeJsonModalBtn = document.getElementById("closeJsonModalBtn");
const cancelJsonModalBtn = document.getElementById("cancelJsonModalBtn");
const tempInput = document.getElementById("tempInput");
const tempVal = document.getElementById("tempVal");
const topKInput = document.getElementById("topKInput");
const maxTokensInput = document.getElementById("maxTokensInput");
const systemInput = document.getElementById("systemInput");
const speedBadge = document.getElementById("speedBadge");
const ctxBadge = document.getElementById("ctxBadge");

function escHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showBanner(msg = "") {
  if (!msg) {
    statusBanner.style.display = "none";
    statusBanner.textContent = "";
    return;
  }
  statusBanner.textContent = msg;
  statusBanner.style.display = "block";
}

function flashJsonStatus(txt) {
  jsonStatusLabel.textContent = txt;
  setTimeout(() => {
    if (jsonStatusLabel.textContent === txt) jsonStatusLabel.textContent = "";
  }, 2000);
}

function setBusyControls() {
  const busy = state.streaming || state.training;
  sendBtn.disabled = busy;
  composerTrainBtn.disabled = busy;
  sidebarTrainBtn.disabled = busy;
  undoTrainBtn.disabled = busy || !state.canUndo;
  saveCkptBtn.disabled = busy;
  loadHotSnapshotBtn.disabled = busy || !hotSnapshotSelect.value;
  refreshSnapshotsBtn.disabled = busy;
  hotSnapshotSelect.disabled = busy || !state.snapshots.length;
  retryBtn.disabled = busy;
  messagesEl.querySelectorAll(".msg-action-btn").forEach((b) => { b.disabled = busy; });
}

function formatBaselineColTitle(baseStep) {
  const s = Number(baseStep || 0);
  return s > 0 ? `Original Baseline (step ${s})` : "Original Baseline (Untrained)";
}

function formatTrainedColTitle(effStep, stepsAhead) {
  const e = Number(effStep || 0);
  const n = Math.max(0, Number(stepsAhead || 0));
  const stepsLabel = `+${n} step${n === 1 ? "" : "s"}`;
  return e > 0 ? `Trained Live (step ${e} · ${stepsLabel})` : `Trained Live (${stepsLabel})`;
}

function syncTrainerMetaFromPayload(data) {
  if (!data || typeof data !== "object") return;
  if (data.checkpoint_step !== undefined) state.baseStep = Number(data.checkpoint_step);
  else if (data.step !== undefined && data.train_step_count === undefined) state.baseStep = Number(data.step);
  if (data.train_step_count !== undefined) state.trainStepCount = Number(data.train_step_count);
  if (data.baseline_step !== undefined) state.baselineStep = Number(data.baseline_step);
  if (data.steps_ahead_of_baseline !== undefined) {
    state.stepsAheadOfBaseline = Number(data.steps_ahead_of_baseline);
  } else {
    state.stepsAheadOfBaseline = Math.max(
      state.trainStepCount,
      (state.baseStep + state.trainStepCount) - state.baselineStep
    );
  }
  if (data.has_distinct_baseline !== undefined) {
    state.hasDistinctBaseline = Boolean(data.has_distinct_baseline);
  }
  if (data.baseline_checkpoint !== undefined) state.baselineCheckpoint = data.baseline_checkpoint;
  if (data.active_checkpoint !== undefined && data.active_checkpoint) {
    state.activeCheckpoint = data.active_checkpoint;
  }
  if (data.can_undo !== undefined) state.canUndo = Boolean(data.can_undo);
  if (data.train_log_entries !== undefined) state.trainLogEntries = Number(data.train_log_entries);
  if (data.train_log_path !== undefined) state.trainLogPath = data.train_log_path;
}

function updateMetaStepDisplay() {
  const effStep = state.baseStep + state.trainStepCount;
  const ahead = Math.max(state.trainStepCount, Number(state.stepsAheadOfBaseline || 0));
  let plusTag = "";
  if (ahead > 0) {
    plusTag = state.trainStepCount > 0 ? ` (+${ahead} live)` : ` (+${ahead} vs step ${state.baselineStep})`;
  }
  if (state.activeCheckpoint) {
    document.getElementById("metaCkpt").textContent = state.activeCheckpoint;
  }
  if (state.hasDistinctBaseline && state.baselineCheckpoint) {
    metaBaselineRow.style.display = "block";
    metaBaselineCkpt.textContent = `${state.baselineCheckpoint} (step ${state.baselineStep})`;
  } else {
    metaBaselineRow.style.display = "none";
  }
  document.getElementById("metaDevice").textContent = `step ${effStep}${plusTag} · ${state.deviceLabel}`;
  trainStepBadge.textContent = `+${ahead} step${ahead === 1 ? "" : "s"}`;
  const logN = Number(state.trainLogEntries || 0);
  trainLogBadge.textContent = `Logged: ${logN} step${logN === 1 ? "" : "s"}`;
}

function setCompareBaseline(enabled, { fromUser = false } = {}) {
  state.compareBaseline = Boolean(enabled);
  if (fromUser) state.userToggledCompare = true;
  const label = `🔀 Dual-Stream Compare (Orig vs Trained): ${state.compareBaseline ? "ON" : "OFF"}`;
  topDualCompareBtn.textContent = label;
  sidebarDualCompareBtn.textContent = label;
  if (state.compareBaseline) {
    topDualCompareBtn.classList.add("active");
    sidebarDualCompareBtn.classList.add("active");
  } else {
    topDualCompareBtn.classList.remove("active");
    sidebarDualCompareBtn.classList.remove("active");
  }
}

topDualCompareBtn.addEventListener("click", () => {
  setCompareBaseline(!state.compareBaseline, { fromUser: true });
});
sidebarDualCompareBtn.addEventListener("click", () => {
  setCompareBaseline(!state.compareBaseline, { fromUser: true });
});

function cloneMessageContent(content) {
  if (Array.isArray(content)) {
    return content.map((p) => ({ type: String(p.type || "text"), text: String(p.text ?? "") }));
  }
  return String(content ?? "");
}

function cleanHistoryMessages(list = state.history) {
  return list.map((m) => ({
    role: m.role,
    content: cloneMessageContent(m.content),
  }));
}

function computeDivergenceInfo(baseContent, liveContent) {
  const bStr = contentToEditableText(baseContent);
  const lStr = contentToEditableText(liveContent);
  if (bStr === lStr) {
    return { identical: true, diffIdx: -1 };
  }
  const minLen = Math.min(bStr.length, lStr.length);
  let diffIdx = minLen;
  for (let i = 0; i < minLen; i++) {
    if (bStr.charCodeAt(i) !== lStr.charCodeAt(i)) {
      diffIdx = i;
      break;
    }
  }
  return { identical: false, diffIdx };
}

function estimateContextTokens() {
  let chars = systemInput.value.trim().length;
  for (const m of state.history) {
    if (Array.isArray(m.content)) {
      for (const p of m.content) chars += String(p.text || "").length + 8;
    } else {
      chars += String(m.content || "").length + 6;
    }
  }
  const approx = chars === 0 ? 0 : Math.max(1, Math.round(chars / 3.8));
  ctxBadge.textContent = `ctx: ~${approx} / ${state.maxSeqLen}`;
}

function renderMarkdownText(raw) {
  const parts = String(raw).split(/(```[\s\S]*?```)/g);
  let html = "";
  for (const part of parts) {
    if (part.startsWith("```") && part.endsWith("```") && part.length >= 6) {
      const inner = part.slice(3, -3);
      const nlIdx = inner.indexOf("\n");
      const lang = nlIdx >= 0 ? inner.slice(0, nlIdx).trim() : "";
      const code = nlIdx >= 0 ? inner.slice(nlIdx + 1) : inner;
      const encCode = encodeURIComponent(code);
      html += `<div class="code-wrap"><div class="code-head"><span>${escHtml(lang || "code")}</span>` +
              `<button type="button" onclick="navigator.clipboard.writeText(decodeURIComponent('${encCode}'))">Copy</button></div>` +
              `<pre><code>${escHtml(code)}</code></pre></div>`;
    } else if (part) {
      let safe = escHtml(part);
      safe = safe.replace(/`([^`\n]+)`/g, '<code class="inline">$1</code>');
      safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      safe = safe.replace(/\n/g, "<br/>");
      html += `<span>${safe}</span>`;
    }
  }
  return html;
}

function renderSegments(segments) {
  let out = "";
  for (const seg of segments) {
    if (seg.kind === "text") {
      out += renderMarkdownText(seg.text);
    } else if (seg.kind === "calc") {
      const expr = escHtml(seg.expr || "");
      const res = seg.output !== undefined && seg.output !== null ? escHtml(seg.output) : "...";
      out += `<details class="calc-pill"><summary>🐍 ${expr} → <strong>${res}</strong></summary>` +
             `<div class="calc-detail">Python AST Calculator: <code>${expr}</code> = <code>${res}</code></div></details>`;
    }
  }
  return out || '<span style="color:#64748b">...</span>';
}

const TOOL_TAG_RE = /<\|python_start\|>([\s\S]*?)<\|python_end\|>(?:<\|output_start\|>([\s\S]*?)<\|output_end\|>)?/g;

function parseTextWithToolTags(rawText) {
  const str = String(rawText ?? "");
  if (!str.includes("<|python_start|>")) return str;
  const parts = [];
  let lastIdx = 0;
  TOOL_TAG_RE.lastIndex = 0;
  let match;
  while ((match = TOOL_TAG_RE.exec(str)) !== null) {
    if (match.index > lastIdx) {
      parts.push({ type: "text", text: str.slice(lastIdx, match.index) });
    }
    parts.push({ type: "python", text: match[1] ?? "" });
    if (match[2] !== undefined) {
      parts.push({ type: "python_output", text: match[2] });
    }
    lastIdx = TOOL_TAG_RE.lastIndex;
  }
  if (lastIdx < str.length) {
    parts.push({ type: "text", text: str.slice(lastIdx) });
  }
  return parts.length ? parts : str;
}

function contentToEditableText(content) {
  if (!Array.isArray(content)) return String(content ?? "");
  let out = "";
  for (const part of content) {
    const pType = part && part.type ? part.type : "text";
    const pText = String(part && part.text !== undefined ? part.text : "");
    if (pType === "python") {
      out += `<|python_start|>${pText}<|python_end|>`;
    } else if (pType === "python_output") {
      out += `<|output_start|>${pText}<|output_end|>`;
    } else {
      out += pText;
    }
  }
  return out;
}

function editableTextToContent(role, rawText) {
  const str = String(rawText ?? "");
  if (role === "assistant") {
    return parseTextWithToolTags(str);
  }
  return str;
}

function contentToSegments(content) {
  const normalized = typeof content === "string" ? parseTextWithToolTags(content) : content;
  if (!Array.isArray(normalized)) {
    return normalized ? [{ kind: "text", text: String(normalized) }] : [];
  }
  const segs = [];
  for (const p of normalized) {
    if (!p || typeof p !== "object") continue;
    if (p.type === "python") {
      segs.push({ kind: "calc", expr: String(p.text ?? ""), output: null });
    } else if (p.type === "python_output") {
      let attached = false;
      for (let i = segs.length - 1; i >= 0; i--) {
        if (segs[i].kind === "calc" && segs[i].output === null) {
          segs[i].output = String(p.text ?? "");
          attached = true;
          break;
        }
      }
      if (!attached) segs.push({ kind: "calc", expr: "output", output: String(p.text ?? "") });
    } else if (p.text) {
      if (segs.length && segs[segs.length - 1].kind === "text") {
        segs[segs.length - 1].text += String(p.text);
      } else {
        segs.push({ kind: "text", text: String(p.text) });
      }
    }
  }
  return segs;
}

function validateAlternation(messages, { requireAssistant = false, requireTrailingUser = false } = {}) {
  if (!messages.length) {
    return "Conversation is empty.";
  }
  if (messages[0].role !== "user") {
    return `Turn #1 has role '${messages[0].role}', expected 'user'. Edit or delete leading non-user turn.`;
  }
  for (let i = 1; i < messages.length; i++) {
    if (messages[i].role === messages[i - 1].role) {
      return `Turns #${i} and #${i + 1} are both '${messages[i].role}'. Delete or edit one to restore user/assistant alternation.`;
    }
  }
  if (requireTrailingUser && messages[messages.length - 1].role !== "user") {
    return "Conversation must end on a 'user' message to generate an assistant completion.";
  }
  if (requireAssistant && !messages.some((m) => m.role === "assistant")) {
    return "Conversation needs at least one assistant reply to train on.";
  }
  return null;
}

function commitActiveInlineEditIfOpen() {
  if (state.editingIdx === null) return;
  const idx = state.editingIdx;
  const area = messagesEl.querySelector(`.inline-edit-textarea[data-idx="${idx}"]`);
  if (area && state.history[idx]) {
    const msg = state.history[idx];
    const updated = editableTextToContent(msg.role, area.value);
    msg.content = updated;
    if (msg._dual && msg._dual[msg._dual.activeLane]) {
      msg._dual[msg._dual.activeLane].content = cloneMessageContent(updated);
      const divInfo = computeDivergenceInfo(msg._dual.baseline.content, msg._dual.trained.content);
      msg._dual.identical = divInfo.identical;
      msg._dual.firstDiffCharIdx = divInfo.diffIdx;
    }
  }
  state.editingIdx = null;
}

function buildInlineEditorHtml(idx, role) {
  const saveTrainBtn = role === "assistant"
    ? `<button type="button" class="train-btn compact inline-save-train-btn" data-idx="${idx}" title="Save edit and train immediately on Turn #${idx + 1} only (Ctrl+Shift+Enter)">⚡ Save &amp; Train Turn</button>`
    : "";
  return (
    `<div class="inline-edit-wrap">` +
      `<textarea class="inline-edit-textarea" data-idx="${idx}"></textarea>` +
      `<div class="inline-edit-hint">` +
        `<span>Ctrl+Enter Save${role === "assistant" ? " · Ctrl+Shift+Enter Save &amp; ⚡ Train Turn" : ""} · Esc Cancel</span>` +
        `<div class="btn-row">` +
          `<button type="button" class="compact inline-cancel-btn" data-idx="${idx}">Cancel</button>` +
          `<button type="button" class="primary compact inline-save-btn" data-idx="${idx}">Save</button>` +
          saveTrainBtn +
        `</div>` +
      `</div>` +
    `</div>`
  );
}

function bindInlineEditorEvents(containerEl, idx, rawEditable) {
  const ta = containerEl.querySelector("textarea");
  if (!ta) return;
  ta.value = rawEditable;
  ta.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key === "Enter") {
      ev.preventDefault();
      saveInlineEdit(idx, ta.value);
      if (state.history[idx] && state.history[idx].role === "assistant") {
        runOnlineTrain({ onlyTurnIdx: idx });
      }
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      saveInlineEdit(idx, ta.value);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      state.editingIdx = null;
      renderHistory();
    }
  });
  setTimeout(() => ta.focus(), 0);
}

function buildAssistantTurnFocusButtons(idx, disAttr) {
  const assistantIndices = [];
  for (let i = 0; i < state.history.length; i++) {
    if (state.history[i] && state.history[i].role === "assistant") assistantIndices.push(i);
  }
  const msg = state.history[idx];
  const isMasked = Boolean(msg && msg._masked);
  const unmaskedAsst = assistantIndices.filter((i) => !state.history[i]._masked);
  const isSoleUnmasked = assistantIndices.length > 1 && unmaskedAsst.length === 1 && unmaskedAsst[0] === idx;

  const togglePillHtml =
    `<button type="button" class="msg-action-btn toggle-mask-btn ${isMasked ? "is-masked" : "is-supervised"}" data-idx="${idx}" ` +
    `title="${isMasked ? "Masked from loss (kept as causal prefix context). Click to supervise this turn." : "Included in ⚡ Train! loss. Click to mask this turn (keep as causal context only)."}" ${disAttr}>` +
    `${isMasked ? "◌ Masked (ctx)" : "🎯 Loss ON"}</button>`;

  const maskOthersHtml = assistantIndices.length > 1
    ? `<button type="button" class="msg-action-btn mask-others-btn${isSoleUnmasked ? " is-active-solo" : ""}" data-idx="${idx}" ` +
      `title="${isSoleUnmasked ? "Unmask all assistant turns" : `Mask all other assistant turns (focus ⚡ Train! on Turn #${idx + 1} while keeping context)`}" ${disAttr}>` +
      `${isSoleUnmasked ? "◎ Unmask All" : "Mask Others"}</button>`
    : "";

  const fanCount = msg && msg._fanout && Array.isArray(msg._fanout.candidates)
    ? msg._fanout.candidates.length
    : 0;
  const fanBtnLabel = fanCount > 0
    ? (msg._fanout.collapsed ? `🌿 Fan Out (${fanCount})` : `🌿 Fan Out ▴`)
    : `🌿 Fan Out`;
  const fanRefreshHeaderHtml = (idx >= 1 && fanCount > 0)
    ? `<button type="button" class="msg-action-btn fanout-refresh-btn" data-idx="${idx}" ` +
      `title="Regenerate a fresh batch of unique Fan-Out responses from new seeds" ${disAttr}>↻ Refresh</button>`
    : "";
  const fanoutBtnHtml = idx >= 1
    ? `<button type="button" class="msg-action-btn fanout-turn-btn" data-idx="${idx}" ` +
      `title="Generate multiple unique responses with different seeds and reinforce whichever ones nail the concept" ${disAttr}>${fanBtnLabel}</button>` +
      fanRefreshHeaderHtml
    : "";

  const trainTurnHtml =
    `<button type="button" class="msg-action-btn train-turn-btn" data-idx="${idx}" ` +
    `title="Run ⚡ Train! right now supervising ONLY Turn #${idx + 1} (keeps earlier turns as masked causal context)" ${disAttr}>⚡ Train Turn</button>`;

  return { isMasked, togglePillHtml, maskOthersHtml, fanoutBtnHtml, trainTurnHtml };
}

function contentKeyString(content) {
  return contentToEditableText(content).trim().replace(/\s+/g, " ");
}

function buildFanoutTrayHtml(idx, msg, disAttr) {
  const fo = msg && msg._fanout;
  if (!fo || fo.collapsed || !Array.isArray(fo.candidates) || !fo.candidates.length) {
    return "";
  }
  const cands = fo.candidates;
  const selectedCount = cands.filter((c) => Boolean(c.selectedForTrain)).length;
  const activeKey = contentKeyString(msg.content);
  let activeOwnerId = fo.activeCandId ?? null;
  if (activeOwnerId === null || !cands.some((c) => c.id === activeOwnerId && contentKeyString(c.content) === activeKey)) {
    const firstMatch = cands.find((c) => !c.streaming && contentKeyString(c.content) === activeKey && activeKey.length > 0);
    activeOwnerId = firstMatch ? firstMatch.id : null;
  }
  const countVal = Number(fo.batchCount || state.fanoutDefaultCount || 4);
  const tempBadge = fo.effectiveTemp !== undefined && fo.effectiveTemp !== null
    ? `<span class="dual-pill">T=${Number(fo.effectiveTemp).toFixed(2)}${fo.tempAutoBumped ? " (auto-diversified)" : ""}</span>`
    : "";
  const dupBadge = Number(fo.duplicatesFiltered || 0) > 0
    ? `<span class="dual-pill" title="Identical responses automatically discarded & regenerated with fresh seeds">♻ ${fo.duplicatesFiltered} dup regen</span>`
    : "";

  const cardsHtml = cands.map((c) => {
    const isSel = Boolean(c.selectedForTrain);
    const isInChat = !c.streaming && activeOwnerId !== null && c.id === activeOwnerId;
    const seedLabel = c.seed !== null && c.seed !== undefined
      ? `${escHtml(c.label || "Seed")} · 🎲 #${escHtml(c.seed)}`
      : escHtml(c.label || "Current Reply");
    const trainedPillHtml = Number(c.trainedCount || 0) > 0
      ? `<span class="dual-pill" style="color:#6ee7b7;border-color:rgba(16,185,129,0.4)" title="Already reinforced ${c.trainedCount}×">✓ trained${c.trainedCount > 1 ? ` ×${c.trainedCount}` : ""}</span>`
      : "";
    const trainDis = (disAttr || c.streaming) ? "disabled" : "";
    const inChatHtml = isInChat
      ? `<span class="active-history-pill">✓ In Chat</span>`
      : `<button type="button" class="msg-action-btn fanout-use-cand-btn" data-idx="${idx}" data-cand-id="${c.id}" title="Use this candidate as Turn #${idx + 1} in chat history" ${trainDis}>Use in Chat</button>`;

    const isEditingCand = fo.editingCandId === c.id;
    const bodyInner = isEditingCand
      ? `<div class="inline-edit-wrap">` +
          `<textarea class="inline-edit-textarea fanout-cand-textarea" data-idx="${idx}" data-cand-id="${c.id}">${escHtml(contentToEditableText(c.content))}</textarea>` +
          `<div class="inline-edit-hint">` +
            `<span>Edit candidate before reinforcing</span>` +
            `<div class="btn-row">` +
              `<button type="button" class="compact fanout-cancel-edit-btn" data-idx="${idx}" data-cand-id="${c.id}">Cancel</button>` +
              `<button type="button" class="primary compact fanout-save-edit-btn" data-idx="${idx}" data-cand-id="${c.id}">Save</button>` +
            `</div>` +
          `</div>` +
        `</div>`
      : (c.streaming && !contentToEditableText(c.content)
          ? `<span style="color:#64748b">${escHtml(c.pendingHint || `generating seed #${c.seed ?? ""}...`)}</span>`
          : renderSegments(contentToSegments(c.content)));

    return (
      `<div class="fanout-card${isSel ? " is-selected" : ""}" data-cand-id="${c.id}">` +
        `<div class="fanout-card-head">` +
          `<div class="msg-actions">` +
            `<button type="button" class="msg-action-btn fanout-select-cand-btn${isSel ? " is-checked" : ""}" data-idx="${idx}" data-cand-id="${c.id}" ${trainDis}>` +
              `${isSel ? "☑ Selected" : "☐ Reinforce"}</button>` +
            `<span style="color:var(--muted);font-family:ui-monospace,monospace">${seedLabel}</span>` +
            trainedPillHtml +
          `</div>` +
          `<div class="msg-actions">` +
            `<span class="msg-stat">${escHtml(c.stat || "")}</span>` +
            inChatHtml +
            `<button type="button" class="msg-action-btn fanout-edit-cand-btn" data-idx="${idx}" data-cand-id="${c.id}" ${trainDis}>Edit</button>` +
            `<button type="button" class="msg-action-btn train-turn-btn fanout-train-one-btn" data-idx="${idx}" data-cand-id="${c.id}" title="Train immediately on this single candidate" ${trainDis}>⚡</button>` +
          `</div>` +
        `</div>` +
        `<div class="msg-body fanout-card-body">${bodyInner}</div>` +
      `</div>`
    );
  }).join("");

  const countOpts = [2, 4, 6, 8].map((n) =>
    `<option value="${n}"${n === countVal ? " selected" : ""}>×${n} seeds</option>`
  ).join("");
  const trainSelDis = (disAttr || selectedCount === 0) ? "disabled" : "";

  return (
    `<div class="fanout-tray" data-idx="${idx}">` +
      `<div class="fanout-toolbar">` +
        `<div class="fanout-title-wrap">` +
          `<span>🌿 Multi-Seed Fan-Out (${cands.length})</span>` +
          tempBadge +
          dupBadge +
          `<span class="fanout-subhint">Unique responses only · tick winners to accumulate into 1 consensus step</span>` +
        `</div>` +
        `<div class="msg-actions">` +
          `<select class="fanout-count-select" data-idx="${idx}" ${disAttr}>${countOpts}</select>` +
          `<button type="button" class="msg-action-btn fanout-refresh-btn" data-idx="${idx}" title="Replace unselected variations with a fresh batch of unique seeds" ${disAttr}>↻ Refresh</button>` +
          `<button type="button" class="msg-action-btn fanout-more-btn" data-idx="${idx}" title="Append more unique seed variations for Turn #${idx + 1}" ${disAttr}>+ More</button>` +
          `<button type="button" class="msg-action-btn fanout-select-all-btn" data-idx="${idx}" ${disAttr}>${selectedCount === cands.length ? "Clear" : "All"}</button>` +
          `<button type="button" class="train-btn compact fanout-train-selected-btn" data-idx="${idx}" ${trainSelDis}>⚡ Train Selected (${selectedCount})</button>` +
          `<button type="button" class="msg-action-btn fanout-collapse-btn" data-idx="${idx}" ${disAttr}>✕ Hide</button>` +
        `</div>` +
      `</div>` +
      `<div class="fanout-grid">${cardsHtml}</div>` +
    `</div>`
  );
}

function renderHistory() {
  messagesEl.innerHTML = "";
  if (!state.history.length) {
    if (emptyState) {
      emptyState.style.display = "block";
      messagesEl.appendChild(emptyState);
    }
    showBanner("");
    setBusyControls();
    return;
  }
  if (emptyState) emptyState.style.display = "none";

  const busy = state.streaming || state.training;
  state.history.forEach((msg, idx) => {
    const disAttr = busy ? "disabled" : "";

    if (msg.role === "assistant" && msg._dual) {
      const dual = msg._dual;
      const baseActive = dual.activeLane === "baseline";
      const liveActive = !baseActive;
      const stepsN = Number(dual.stepsAheadAtGen ?? dual.trainStepsAtGen ?? state.stepsAheadOfBaseline ?? state.trainStepCount ?? 0);
      const baseStepAtGen = Number(dual.baselineStepAtGen ?? state.baselineStep ?? 0);
      const effStepAtGen = Number(dual.effectiveStepAtGen ?? (state.baseStep + state.trainStepCount) ?? 0);
      const baseColTitle = formatBaselineColTitle(baseStepAtGen);
      const liveColTitle = formatTrainedColTitle(effStepAtGen, stepsN);
      const divInfo = computeDivergenceInfo(dual.baseline.content, dual.trained.content);
      const diffBadgeHtml = divInfo.identical
        ? `<span class="dual-pill identical">≡ Identical output</span>`
        : `<span class="dual-pill diverged">⚡ Diverged @ char #${divInfo.diffIdx + 1}</span>`;
      const seedBadgeHtml = dual.seed !== undefined && dual.seed !== null
        ? `<span class="dual-pill">🎲 seed #${escHtml(dual.seed)}</span>`
        : "";

      const focusBtns = buildAssistantTurnFocusButtons(idx, disAttr);
      const box = document.createElement("div");
      box.className = `msg assistant dual-msg${focusBtns.isMasked ? " is-masked-turn" : ""}`;
      box.setAttribute("data-idx", String(idx));
      box.innerHTML =
        `<div class="dual-top-header">` +
          `<div class="dual-meta-pills">` +
            `<span>Polyglot <span style="opacity:0.55;font-weight:400">#${idx + 1}</span> · Side-by-Side A/B</span>` +
            seedBadgeHtml +
            diffBadgeHtml +
            focusBtns.togglePillHtml +
          `</div>` +
          `<div class="msg-actions">` +
            focusBtns.fanoutBtnHtml +
            focusBtns.maskOthersHtml +
            focusBtns.trainTurnHtml +
            `<button type="button" class="msg-action-btn delete-msg-btn" data-idx="${idx}" ${disAttr}>Delete</button>` +
          `</div>` +
        `</div>` +
        `<div class="dual-grid">` +
          `<div class="dual-col baseline-col${baseActive ? " is-active" : ""}">` +
            `<div class="dual-col-head">` +
              `<span class="dual-col-title">${escHtml(baseColTitle)}</span>` +
              `<div class="msg-actions">` +
                `<span class="msg-stat">${escHtml(dual.baseline.stat || "")}</span>` +
                (baseActive
                  ? `<span class="active-history-pill">✓ Active in History</span>` +
                    `<button type="button" class="msg-action-btn edit-msg-btn" data-idx="${idx}" ${disAttr}>Edit</button>`
                  : `<button type="button" class="msg-action-btn select-lane-btn" data-idx="${idx}" data-lane="baseline" ${disAttr}>Use Baseline Instead</button>`) +
              `</div>` +
            `</div>` +
            `<div class="msg-body baseline-body"></div>` +
          `</div>` +
          `<div class="dual-col trained-col${liveActive ? " is-active" : ""}">` +
            `<div class="dual-col-head">` +
              `<span class="dual-col-title">${escHtml(liveColTitle)}</span>` +
              `<div class="msg-actions">` +
                `<span class="msg-stat">${escHtml(dual.trained.stat || "")}</span>` +
                (liveActive
                  ? `<span class="active-history-pill">✓ Active in History</span>` +
                    `<button type="button" class="msg-action-btn edit-msg-btn" data-idx="${idx}" ${disAttr}>Edit</button>`
                  : `<button type="button" class="msg-action-btn select-lane-btn" data-idx="${idx}" data-lane="trained" ${disAttr}>Use Trained Instead</button>`) +
              `</div>` +
            `</div>` +
            `<div class="msg-body trained-body"></div>` +
          `</div>` +
        `</div>`;

      const baseBodyEl = box.querySelector(".baseline-body");
      const liveBodyEl = box.querySelector(".trained-body");

      if (state.editingIdx === idx && baseActive) {
        baseBodyEl.innerHTML = buildInlineEditorHtml(idx, "assistant");
        bindInlineEditorEvents(baseBodyEl, idx, contentToEditableText(msg.content));
      } else {
        baseBodyEl.innerHTML = renderSegments(contentToSegments(dual.baseline.content));
      }

      if (state.editingIdx === idx && liveActive) {
        liveBodyEl.innerHTML = buildInlineEditorHtml(idx, "assistant");
        bindInlineEditorEvents(liveBodyEl, idx, contentToEditableText(msg.content));
      } else {
        liveBodyEl.innerHTML = renderSegments(contentToSegments(dual.trained.content));
      }

      const fanoutHtml = buildFanoutTrayHtml(idx, msg, disAttr);
      if (fanoutHtml) {
        const trayWrap = document.createElement("div");
        trayWrap.innerHTML = fanoutHtml;
        box.appendChild(trayWrap.firstElementChild);
      }

      messagesEl.appendChild(box);
      return;
    }

    const isAsst = msg.role === "assistant";
    const focusBtns = isAsst ? buildAssistantTurnFocusButtons(idx, disAttr) : null;
    const box = document.createElement("div");
    box.className = `msg ${msg.role}${focusBtns && focusBtns.isMasked ? " is-masked-turn" : ""}`;
    box.setAttribute("data-idx", String(idx));
    const title = msg.role === "user" ? "You" : "Polyglot";
    const statTxt = msg._stat || state.statsByIdx[idx] || "";

    box.innerHTML =
      `<div class="msg-header">` +
        `<span style="display:flex;align-items:center;gap:7px;flex-wrap:wrap">` +
          `<span>${title} <span style="opacity:0.55;font-weight:400">#${idx + 1}</span></span>` +
          (focusBtns ? focusBtns.togglePillHtml : "") +
        `</span>` +
        `<div class="msg-actions">` +
          `<span class="msg-stat">${escHtml(statTxt)}</span>` +
          (focusBtns ? focusBtns.fanoutBtnHtml + focusBtns.maskOthersHtml + focusBtns.trainTurnHtml : "") +
          `<button type="button" class="msg-action-btn edit-msg-btn" data-idx="${idx}" ${disAttr}>Edit</button>` +
          `<button type="button" class="msg-action-btn delete-msg-btn" data-idx="${idx}" ${disAttr}>Delete</button>` +
        `</div>` +
      `</div>` +
      `<div class="msg-body"></div>`;

    const bodyEl = box.querySelector(".msg-body");
    if (state.editingIdx === idx) {
      bodyEl.innerHTML = buildInlineEditorHtml(idx, msg.role);
      bindInlineEditorEvents(bodyEl, idx, contentToEditableText(msg.content));
    } else if (msg.role === "user") {
      bodyEl.innerHTML = renderMarkdownText(String(msg.content ?? ""));
    } else {
      bodyEl.innerHTML = renderSegments(contentToSegments(msg.content));
    }
    if (isAsst) {
      const fanoutHtml = buildFanoutTrayHtml(idx, msg, disAttr);
      if (fanoutHtml) {
        const trayWrap = document.createElement("div");
        trayWrap.innerHTML = fanoutHtml;
        box.appendChild(trayWrap.firstElementChild);
      }
    }
    messagesEl.appendChild(box);
  });

  const altWarn = validateAlternation(state.history);
  showBanner(altWarn || "");
  setBusyControls();
}

function saveInlineEdit(idx, newValue) {
  const msg = state.history[idx];
  if (!msg) return;
  const updated = editableTextToContent(msg.role, newValue);
  msg.content = updated;
  if (msg._dual && msg._dual[msg._dual.activeLane]) {
    msg._dual[msg._dual.activeLane].content = cloneMessageContent(updated);
    const divInfo = computeDivergenceInfo(msg._dual.baseline.content, msg._dual.trained.content);
    msg._dual.identical = divInfo.identical;
    msg._dual.firstDiffCharIdx = divInfo.diffIdx;
  }
  state.editingIdx = null;
  renderHistory();
  estimateContextTokens();
}

function applyCandidateToHistory(idx, candContent, candId = null) {
  const msg = state.history[idx];
  if (!msg) return;
  msg.content = cloneMessageContent(candContent);
  if (msg._fanout && candId !== null && candId !== undefined) {
    msg._fanout.activeCandId = candId;
  }
  if (msg._dual) {
    msg._dual.activeLane = "trained";
    msg._dual.trained.content = cloneMessageContent(candContent);
    const divInfo = computeDivergenceInfo(msg._dual.baseline.content, msg._dual.trained.content);
    msg._dual.identical = divInfo.identical;
    msg._dual.firstDiffCharIdx = divInfo.diffIdx;
  }
  estimateContextTokens();
}

messagesEl.addEventListener("change", (e) => {
  const target = e.target;
  if (!(target instanceof HTMLSelectElement)) return;
  if (target.classList.contains("fanout-count-select")) {
    const idx = Number(target.getAttribute("data-idx"));
    const n = Math.max(2, Math.min(8, Number(target.value) || 4));
    state.fanoutDefaultCount = n;
    if (state.history[idx] && state.history[idx]._fanout) {
      state.history[idx]._fanout.batchCount = n;
    }
  }
});

messagesEl.addEventListener("click", (e) => {
  const target = e.target;
  if (!(target instanceof HTMLElement)) return;
  if (state.streaming || state.training) return;

  if (target.classList.contains("select-lane-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    const lane = target.getAttribute("data-lane") === "baseline" ? "baseline" : "trained";
    const msg = state.history[idx];
    if (msg && msg._dual && msg._dual[lane]) {
      msg._dual.activeLane = lane;
      msg.content = cloneMessageContent(msg._dual[lane].content);
      state.editingIdx = null;
      renderHistory();
      estimateContextTokens();
    }
  } else if (target.classList.contains("edit-msg-btn")) {
    commitActiveInlineEditIfOpen();
    state.editingIdx = Number(target.getAttribute("data-idx"));
    renderHistory();
  } else if (target.classList.contains("delete-msg-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    if (idx >= 0 && idx < state.history.length) {
      state.history.splice(idx, 1);
      state.statsByIdx = {};
      state.editingIdx = null;
      renderHistory();
      estimateContextTokens();
    }
  } else if (target.classList.contains("toggle-mask-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    if (state.history[idx]) {
      state.history[idx]._masked = !state.history[idx]._masked;
      if (trainTargetSelect.value === "last_assistant") {
        trainTargetSelect.value = "assistant";
      }
      renderHistory();
    }
  } else if (target.classList.contains("mask-others-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    const assistantIndices = state.history
      .map((m, i) => (m && m.role === "assistant" ? i : -1))
      .filter((i) => i >= 0);
    const unmaskedAsst = assistantIndices.filter((i) => !state.history[i]._masked);
    const isSoleUnmasked = assistantIndices.length > 1 && unmaskedAsst.length === 1 && unmaskedAsst[0] === idx;
    if (isSoleUnmasked) {
      assistantIndices.forEach((i) => { state.history[i]._masked = false; });
    } else {
      assistantIndices.forEach((i) => { state.history[i]._masked = (i !== idx); });
      if (trainTargetSelect.value === "last_assistant") {
        trainTargetSelect.value = "assistant";
      }
    }
    renderHistory();
  } else if (target.classList.contains("fanout-turn-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    const msg = state.history[idx];
    if (!msg) return;
    if (msg._fanout && Array.isArray(msg._fanout.candidates) && msg._fanout.candidates.length > 0) {
      msg._fanout.collapsed = !msg._fanout.collapsed;
      renderHistory();
    } else {
      runFanoutOnTurn(idx, state.fanoutDefaultCount);
    }
  } else if (target.classList.contains("fanout-refresh-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    const msg = state.history[idx];
    const count = (msg && msg._fanout && msg._fanout.batchCount) || state.fanoutDefaultCount || 4;
    runFanoutOnTurn(idx, count, { refresh: true });
  } else if (target.classList.contains("fanout-more-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    const msg = state.history[idx];
    const count = (msg && msg._fanout && msg._fanout.batchCount) || state.fanoutDefaultCount || 4;
    runFanoutOnTurn(idx, count, { refresh: false });
  } else if (target.classList.contains("fanout-collapse-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    if (state.history[idx] && state.history[idx]._fanout) {
      state.history[idx]._fanout.collapsed = true;
      renderHistory();
    }
  } else if (target.classList.contains("fanout-select-cand-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const candId = Number(target.getAttribute("data-cand-id"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo && Array.isArray(fo.candidates)) {
      const cand = fo.candidates.find((c) => c.id === candId);
      if (cand && !cand.streaming) {
        cand.selectedForTrain = !cand.selectedForTrain;
        renderHistory();
      }
    }
  } else if (target.classList.contains("fanout-select-all-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo && Array.isArray(fo.candidates)) {
      const ready = fo.candidates.filter((c) => !c.streaming);
      const allSel = ready.length > 0 && ready.every((c) => Boolean(c.selectedForTrain));
      ready.forEach((c) => { c.selectedForTrain = !allSel; });
      renderHistory();
    }
  } else if (target.classList.contains("fanout-use-cand-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const candId = Number(target.getAttribute("data-cand-id"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo && Array.isArray(fo.candidates)) {
      const cand = fo.candidates.find((c) => c.id === candId);
      if (cand && !cand.streaming) {
        applyCandidateToHistory(idx, cand.content, cand.id);
        renderHistory();
      }
    }
  } else if (target.classList.contains("fanout-edit-cand-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const candId = Number(target.getAttribute("data-cand-id"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo) {
      fo.editingCandId = candId;
      renderHistory();
    }
  } else if (target.classList.contains("fanout-cancel-edit-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo) {
      fo.editingCandId = null;
      renderHistory();
    }
  } else if (target.classList.contains("fanout-save-edit-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const candId = Number(target.getAttribute("data-cand-id"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo && Array.isArray(fo.candidates)) {
      const ta = messagesEl.querySelector(`.fanout-cand-textarea[data-idx="${idx}"][data-cand-id="${candId}"]`);
      const cand = fo.candidates.find((c) => c.id === candId);
      if (cand && ta) {
        cand.content = editableTextToContent("assistant", ta.value);
        cand.selectedForTrain = true;
      }
      fo.editingCandId = null;
      renderHistory();
    }
  } else if (target.classList.contains("fanout-train-one-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const candId = Number(target.getAttribute("data-cand-id"));
    const fo = state.history[idx] && state.history[idx]._fanout;
    if (fo && Array.isArray(fo.candidates)) {
      const cand = fo.candidates.find((c) => c.id === candId);
      if (cand && !cand.streaming) {
        applyCandidateToHistory(idx, cand.content, cand.id);
        runOnlineTrain({
          onlyTurnIdx: idx,
          turnCandidates: [cloneMessageContent(cand.content)],
          trainedCandIds: [cand.id],
        });
      }
    }
  } else if (target.classList.contains("fanout-train-selected-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const msg = state.history[idx];
    const fo = msg && msg._fanout;
    if (fo && Array.isArray(fo.candidates)) {
      const selected = fo.candidates.filter((c) => Boolean(c.selectedForTrain) && !c.streaming);
      if (selected.length > 0) {
        const activeKey = contentKeyString(msg.content);
        if (!selected.some((c) => contentKeyString(c.content) === activeKey)) {
          applyCandidateToHistory(idx, selected[0].content, selected[0].id);
        }
        runOnlineTrain({
          onlyTurnIdx: idx,
          turnCandidates: selected.map((c) => cloneMessageContent(c.content)),
          trainedCandIds: selected.map((c) => c.id),
        });
      }
    }
  } else if (target.classList.contains("train-turn-btn")) {
    commitActiveInlineEditIfOpen();
    const idx = Number(target.getAttribute("data-idx"));
    if (idx >= 0 && idx < state.history.length) {
      runOnlineTrain({ onlyTurnIdx: idx });
    }
  } else if (target.classList.contains("inline-save-train-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const ta = messagesEl.querySelector(`.inline-edit-textarea[data-idx="${idx}"]`);
    saveInlineEdit(idx, ta ? ta.value : "");
    if (idx >= 0 && idx < state.history.length) {
      runOnlineTrain({ onlyTurnIdx: idx });
    }
  } else if (target.classList.contains("inline-save-btn")) {
    const idx = Number(target.getAttribute("data-idx"));
    const ta = messagesEl.querySelector(`.inline-edit-textarea[data-idx="${idx}"]`);
    saveInlineEdit(idx, ta ? ta.value : "");
  } else if (target.classList.contains("inline-cancel-btn")) {
    state.editingIdx = null;
    renderHistory();
  }
});

// ---------------- Session JSON Export / Import / Copy / Paste / Save / Load ----------------

function exportConversationObject() {
  commitActiveInlineEditIfOpen();
  return {
    format: "polyglot_chat_v1",
    system: systemInput.value.trim(),
    messages: state.history.map((m) => ({
      role: m.role,
      content: Array.isArray(m.content)
        ? m.content.map((p) => ({ type: String(p.type || "text"), text: String(p.text ?? "") }))
        : String(m.content ?? ""),
    })),
  };
}

function parseConversationPayload(rawText) {
  let parsed;
  try {
    parsed = JSON.parse(String(rawText));
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err.message}`);
  }

  let rawMessages;
  let explicitSystem;
  if (Array.isArray(parsed)) {
    rawMessages = parsed;
    explicitSystem = undefined;
  } else if (parsed && typeof parsed === "object" && Array.isArray(parsed.messages)) {
    rawMessages = parsed.messages;
    if (typeof parsed.system === "string") {
      explicitSystem = parsed.system;
    }
  } else {
    throw new Error("Expected {\"format\": \"polyglot_chat_v1\", \"messages\": [...]}, {\"messages\": [...]}, or a bare [...] message array.");
  }

  const normalized = [];
  let extractedSystem = explicitSystem;

  rawMessages.forEach((item, idx) => {
    if (!item || typeof item !== "object") {
      throw new Error(`Message at index ${idx} must be a JSON object.`);
    }
    const role = String(item.role || "").trim().toLowerCase();
    if (role === "system" && idx === 0 && normalized.length === 0) {
      const sysContent = typeof item.content === "string" ? item.content : JSON.stringify(item.content ?? "");
      extractedSystem = extractedSystem ? `${extractedSystem}\n\n${sysContent}` : sysContent;
      return;
    }
    if (role !== "user" && role !== "assistant") {
      throw new Error(`Message at index ${idx} has unsupported role '${item.role}' (expected 'user' or 'assistant').`);
    }
    let content = item.content;
    if (role === "user") {
      if (Array.isArray(content)) {
        content = content.map((p) => (typeof p === "string" ? p : String((p && p.text) ?? ""))).join("");
      } else if (typeof content !== "string") {
        throw new Error(`User message at index ${idx} must have string 'content'.`);
      }
    } else {
      if (typeof content === "string") {
        content = parseTextWithToolTags(content);
      } else if (Array.isArray(content)) {
        content = content.map((p, pIdx) => {
          if (!p || typeof p !== "object") {
            throw new Error(`Assistant tool part ${pIdx} at message ${idx} must be an object.`);
          }
          const pType = String(p.type || "text");
          if (!["text", "python", "python_output"].includes(pType)) {
            throw new Error(`Unsupported assistant part type '${pType}' at message ${idx}.`);
          }
          return { type: pType, text: String(p.text ?? "") };
        });
      } else {
        throw new Error(`Assistant message at index ${idx} must have string or structured array 'content'.`);
      }
    }
    normalized.push({ role, content });
  });

  return { system: extractedSystem, messages: normalized };
}

function applyLoadedConversation(convObj, statusLabel = "Loaded!") {
  if (state.streaming && state.aborter) state.aborter.abort();
  if (convObj.system !== undefined) {
    systemInput.value = convObj.system;
  }
  state.conversationId = makeConversationId();
  state.history = convObj.messages;
  state.statsByIdx = {};
  state.editingIdx = null;
  renderHistory();
  estimateContextTokens();
  flashJsonStatus(statusLabel);
}

async function copyConversationJson() {
  const formatted = JSON.stringify(exportConversationObject(), null, 2);
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(formatted);
      flashJsonStatus("Copied!");
      const origTxt = copyJsonBtn.textContent;
      copyJsonBtn.textContent = "✓ Copied!";
      topCopyJsonBtn.textContent = "✓ Copied!";
      setTimeout(() => {
        copyJsonBtn.textContent = origTxt;
        topCopyJsonBtn.textContent = "📋 Copy JSON";
      }, 1500);
      return;
    }
  } catch (_) {
    // Fallback to pre-selected modal below
  }
  openJsonModal(true);
}

function openJsonModal(selectAll = false) {
  if (state.streaming || state.training) return;
  jsonModalTextarea.value = JSON.stringify(exportConversationObject(), null, 2);
  jsonModalError.style.display = "none";
  jsonModalError.textContent = "";
  jsonModal.classList.add("open");
  setTimeout(() => {
    jsonModalTextarea.focus();
    if (selectAll) jsonModalTextarea.select();
  }, 0);
}

function closeJsonModal() {
  jsonModal.classList.remove("open");
}

function saveConversationJsonFile() {
  const formatted = JSON.stringify(exportConversationObject(), null, 2) + "\n";
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  const filename = `polyglot_chat_${stamp}.json`;
  const blob = new Blob([formatted], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  flashJsonStatus("Saved!");
}

async function handleJsonFileLoad(file) {
  if (!file) return;
  try {
    const raw = await file.text();
    const conv = parseConversationPayload(raw);
    applyLoadedConversation(conv, `Loaded ${file.name}`);
  } catch (err) {
    showBanner(`Failed to load JSON file: ${err.message}`);
  }
}

copyJsonBtn.addEventListener("click", copyConversationJson);
topCopyJsonBtn.addEventListener("click", copyConversationJson);
editJsonBtn.addEventListener("click", () => openJsonModal(false));
topEditJsonBtn.addEventListener("click", () => openJsonModal(false));
closeJsonModalBtn.addEventListener("click", closeJsonModal);
cancelJsonModalBtn.addEventListener("click", closeJsonModal);
jsonModal.addEventListener("click", (e) => {
  if (e.target === jsonModal) closeJsonModal();
});
modalCopyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(jsonModalTextarea.value);
    modalCopyBtn.textContent = "✓ Copied!";
    setTimeout(() => { modalCopyBtn.textContent = "📋 Copy"; }, 1400);
  } catch (_) {
    jsonModalTextarea.select();
  }
});
applyJsonBtn.addEventListener("click", () => {
  try {
    const conv = parseConversationPayload(jsonModalTextarea.value);
    applyLoadedConversation(conv, "Applied!");
    closeJsonModal();
  } catch (err) {
    jsonModalError.textContent = err.message;
    jsonModalError.style.display = "block";
  }
});
saveJsonBtn.addEventListener("click", saveConversationJsonFile);
loadJsonBtn.addEventListener("click", () => {
  loadJsonInput.value = "";
  loadJsonInput.click();
});
loadJsonInput.addEventListener("change", () => {
  if (loadJsonInput.files && loadJsonInput.files[0]) {
    handleJsonFileLoad(loadJsonInput.files[0]);
  }
});

mainPane.addEventListener("dragover", (e) => {
  e.preventDefault();
  mainPane.classList.add("drag-over");
});
mainPane.addEventListener("dragleave", (e) => {
  if (e.target === mainPane) mainPane.classList.remove("drag-over");
});
mainPane.addEventListener("drop", (e) => {
  e.preventDefault();
  mainPane.classList.remove("drag-over");
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) handleJsonFileLoad(file);
});

// ---------------- Horizon-Free Live Online Training (`⚡ Train!`, Undo, Save .pt) ----------------

function syncLrControls(val) {
  const num = Math.max(0.05, Math.min(5.0, Number(val) || 1.0));
  trainLrScaleInput.value = num.toFixed(2);
  trainLrSlider.value = String(Math.max(0.10, Math.min(2.00, num)));
  trainLrScaleVal.textContent = `${num.toFixed(2)}×`;
}
trainLrSlider.addEventListener("input", () => syncLrControls(trainLrSlider.value));
trainLrScaleInput.addEventListener("change", () => syncLrControls(trainLrScaleInput.value));

function resolveActiveTrainSelection(onlyTurnIdx = null) {
  if (onlyTurnIdx !== null && onlyTurnIdx !== undefined) {
    const msg = state.history[onlyTurnIdx];
    if (!msg) return { error: "Selected turn does not exist." };
    const trainAll = msg.role !== "assistant" || trainTargetSelect.value === "all";
    return { targetIndices: [onlyTurnIdx], trainAll, error: null };
  }

  const mode = trainTargetSelect.value;
  if (mode === "last_assistant") {
    for (let i = state.history.length - 1; i >= 0; i--) {
      if (state.history[i] && state.history[i].role === "assistant") {
        return { targetIndices: [i], trainAll: false, error: null };
      }
    }
    return { error: "Conversation needs at least one assistant reply to train on." };
  }

  if (mode === "all") {
    const anyMasked = state.history.some((m) => Boolean(m && m._masked));
    if (!anyMasked) {
      return { targetIndices: null, trainAll: true, error: null };
    }
    const unmasked = state.history
      .map((m, i) => (m && !m._masked ? i : -1))
      .filter((i) => i >= 0);
    if (!unmasked.length) {
      return { error: "All turns are masked — unmask at least one turn (🎯) or click ⚡ Train Turn." };
    }
    return { targetIndices: unmasked, trainAll: true, error: null };
  }

  // Default: "assistant" (supervise all unmasked assistant turns)
  const asstIndices = state.history
    .map((m, i) => (m && m.role === "assistant" ? i : -1))
    .filter((i) => i >= 0);
  if (!asstIndices.length) {
    return { error: "Conversation needs at least one assistant reply to train on." };
  }
  const anyAsstMasked = asstIndices.some((i) => Boolean(state.history[i]._masked));
  if (!anyAsstMasked) {
    return { targetIndices: null, trainAll: false, error: null };
  }
  const unmaskedAsst = asstIndices.filter((i) => !state.history[i]._masked);
  if (!unmaskedAsst.length) {
    return { error: "All assistant turns are masked — unmask at least one turn (🎯) or click ⚡ Train Turn." };
  }
  return { targetIndices: unmaskedAsst, trainAll: false, error: null };
}

async function runFanoutOnTurn(idx, count = 4, { refresh = false } = {}) {
  if (state.streaming || state.training) return;
  if (idx < 1 || idx >= state.history.length) return;
  commitActiveInlineEditIfOpen();

  const prefixMessages = cleanHistoryMessages(state.history.slice(0, idx));
  const altErr = validateAlternation(prefixMessages, { requireTrailingUser: true });
  if (altErr) {
    showBanner(altErr);
    return;
  }

  const msg = state.history[idx];
  const nSeeds = Math.max(1, Math.min(8, Math.round(Number(count) || 4)));
  const avoidTexts = [];

  if (!msg._fanout || !Array.isArray(msg._fanout.candidates)) {
    const initialList = [];
    if (contentKeyString(msg.content)) {
      initialList.push({
        id: 0,
        label: "Current",
        seed: null,
        content: cloneMessageContent(msg.content),
        stat: msg._stat || state.statsByIdx[idx] || "current",
        selectedForTrain: false,
        streaming: false,
      });
    }
    msg._fanout = {
      collapsed: false,
      batchCount: nSeeds,
      effectiveTemp: Number(tempInput.value),
      tempAutoBumped: false,
      duplicatesFiltered: 0,
      activeCandId: initialList.length ? 0 : null,
      editingCandId: null,
      nextId: 1,
      candidates: initialList,
    };
  } else {
    msg._fanout.collapsed = false;
    msg._fanout.batchCount = nSeeds;
    msg._fanout.editingCandId = null;
    if (refresh) {
      // Keep slot #0 (`Current` synced to active `msg.content`) + any user-checked `☑ Selected` items,
      // and soft-avoid the replaced batch's texts so Refresh surfaces genuinely new variations!
      const kept = [];
      const curKey = contentKeyString(msg.content);
      if (curKey) {
        kept.push({
          id: 0,
          label: "Current",
          seed: null,
          content: cloneMessageContent(msg.content),
          stat: msg._stat || state.statsByIdx[idx] || "current",
          selectedForTrain: false,
          streaming: false,
        });
      }
      for (const oldC of msg._fanout.candidates) {
        const oldTxt = contentKeyString(oldC.content);
        if (oldC.id > 0 && oldC.selectedForTrain && oldTxt && oldTxt !== curKey) {
          kept.push(oldC);
        } else if (oldC.id > 0 && oldTxt) {
          avoidTexts.push(oldTxt);
        }
      }
      let keptIdx = 0;
      for (const kc of kept) {
        if (kc.id > 0) {
          keptIdx += 1;
          kc.label = `Var #${keptIdx}`;
        }
      }
      msg._fanout.candidates = kept;
      msg._fanout.activeCandId = curKey ? 0 : null;
      msg._fanout.duplicatesFiltered = 0;
    }
  }

  const fo = msg._fanout;
  const excludeTexts = fo.candidates
    .map((c) => contentKeyString(c.content))
    .filter((t) => t.length > 0);

  const laneStates = [];
  let varCounter = fo.candidates.filter((c) => c.id > 0).length;
  for (let k = 0; k < nSeeds; k++) {
    const cid = fo.nextId++;
    varCounter += 1;
    const candObj = {
      id: cid,
      label: `Var #${varCounter}`,
      seed: null,
      content: "",
      stat: "queued...",
      pendingHint: "",
      selectedForTrain: false,
      streaming: true,
    };
    fo.candidates.push(candObj);
    laneStates.push({
      candObj,
      dropped: false,
      segments: [],
      plainTextAccum: "",
      finalParts: null,
      lastStatLabel: "",
      tps: 0,
    });
  }

  state.streaming = true;
  setBusyControls();
  stopBtn.style.display = "inline-block";
  state.aborter = new AbortController();
  speedBadge.textContent = refresh ? `↻ refreshing ×${nSeeds}...` : `🌿 fan-out ×${nSeeds}...`;
  renderHistory();

  try {
    const resp = await fetch("/chat/fanout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: prefixMessages,
        system: systemInput.value.trim(),
        count: nSeeds,
        temperature: Number(tempInput.value),
        top_k: Number(topKInput.value),
        max_new_tokens: Number(maxTokensInput.value),
        exclude_texts: excludeTexts,
        avoid_texts: avoidTexts,
      }),
      signal: state.aborter.signal,
    });
    if (!resp.ok) {
      let errMsg = `HTTP ${resp.status}`;
      try { const j = await resp.json(); errMsg = j.error || errMsg; } catch (_) {}
      throw new Error(errMsg);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const rawEvent = buffer.slice(0, boundary).trim();
        buffer = buffer.slice(boundary + 2);
        if (!rawEvent.startsWith("data:")) continue;
        const evt = JSON.parse(rawEvent.slice(5).trim());
        if (evt.kind === "fanout_start") {
          fo.effectiveTemp = evt.effective_temperature;
          fo.tempAutoBumped = Boolean(evt.temp_auto_bumped);
          if (Array.isArray(evt.seeds)) {
            evt.seeds.forEach((sd, sIdx) => {
              if (laneStates[sIdx]) laneStates[sIdx].candObj.seed = sd;
            });
          }
          renderHistory();
          continue;
        }
        if (evt.kind === "candidate_retry") {
          const rIdx = Number(evt.candidate_idx ?? -1);
          const lsR = laneStates[rIdx];
          if (lsR) {
            lsR.segments = [];
            lsR.plainTextAccum = "";
            lsR.finalParts = null;
            lsR.lastStatLabel = "";
            lsR.candObj.seed = evt.seed;
            lsR.candObj.content = "";
            lsR.candObj.pendingHint = `↻ duplicate filtered — regenerating seed #${evt.seed}...`;
            lsR.candObj.stat = `↻ retry #${evt.attempt}`;
            fo.duplicatesFiltered = Number(fo.duplicatesFiltered || 0) + 1;
            renderHistory();
          }
          continue;
        }
        if (evt.kind === "candidate_dropped") {
          const dIdx = Number(evt.candidate_idx ?? -1);
          const lsD = laneStates[dIdx];
          if (lsD && !lsD.dropped) {
            lsD.dropped = true;
            lsD.candObj.streaming = false;
            const pos = fo.candidates.indexOf(lsD.candObj);
            if (pos >= 0) fo.candidates.splice(pos, 1);
            fo.duplicatesFiltered = Number(fo.duplicatesFiltered || 0) + 1;
            renderHistory();
          }
          continue;
        }
        if (evt.kind === "fanout_done") {
          if (evt.duplicates_filtered !== undefined) {
            fo.duplicatesFiltered = Number(evt.duplicates_filtered);
          }
          break;
        }
        const cIdx = Number(evt.candidate_idx ?? -1);
        const ls = laneStates[cIdx];
        if (!ls || ls.dropped) continue;
        if (evt.seed !== undefined) {
          ls.candObj.seed = evt.seed;
        }
        applyStreamEventToLane(ls, evt);
        ls.candObj.content = finalizeLaneContent(ls, ls.plainTextAccum);
        if (ls.lastStatLabel) ls.candObj.stat = ls.lastStatLabel;
        if (evt.kind === "done") {
          ls.candObj.streaming = false;
          ls.candObj.pendingHint = "";
          renderHistory();
        } else {
          const cardBody = messagesEl.querySelector(
            `.fanout-tray[data-idx="${idx}"] .fanout-card[data-cand-id="${ls.candObj.id}"] .fanout-card-body`
          );
          if (cardBody) {
            cardBody.innerHTML = renderSegments(ls.segments);
          }
        }
      }
    }
    const genCount = fo.candidates.filter((c) => c.id > 0).length;
    speedBadge.textContent = `fan-out (${genCount} unique)`;
  } catch (err) {
    if (err.name === "AbortError") {
      speedBadge.textContent = "stopped";
    } else {
      showBanner(`Fan-out error: ${err.message}`);
      speedBadge.textContent = "ready";
    }
  } finally {
    laneStates.forEach((ls) => {
      ls.candObj.streaming = false;
      if (!ls.candObj.stat || ls.candObj.stat === "queued...") ls.candObj.stat = "stopped";
    });
    state.streaming = false;
    state.aborter = null;
    stopBtn.style.display = "none";
    renderHistory();
    setBusyControls();
  }
}

async function runOnlineTrain({ onlyTurnIdx = null, turnCandidates = null, trainedCandIds = null } = {}) {
  if (state.streaming || state.training) return;
  commitActiveInlineEditIfOpen();
  renderHistory();

  const sel = resolveActiveTrainSelection(onlyTurnIdx);
  if (sel.error) {
    showBanner(sel.error);
    trainTelemetryEl.innerHTML = `<span class="err-txt">${escHtml(sel.error)}</span>`;
    return;
  }
  const { targetIndices, trainAll } = sel;
  const checkSlice = targetIndices && targetIndices.length
    ? state.history.slice(0, Math.max(...targetIndices) + 1)
    : state.history;
  const altErr = validateAlternation(checkSlice, { requireAssistant: !trainAll });
  if (altErr) {
    showBanner(altErr);
    trainTelemetryEl.innerHTML = `<span class="err-txt">${escHtml(altErr)}</span>`;
    return;
  }

  const steps = Math.max(1, Math.min(16, Math.round(Number(trainStepsInput.value) || 1)));
  trainStepsInput.value = String(steps);
  const lrScale = Math.max(0.05, Math.min(5.0, Number(trainLrScaleInput.value) || 1.0));
  syncLrControls(lrScale);
  const weightSync = trainWeightSyncSelect.value === "ema" ? "ema" : "live";
  const candList = Array.isArray(turnCandidates) && turnCandidates.length ? turnCandidates : null;
  const candNote = candList && candList.length > 1 ? ` · ${candList.length} fan-out cands` : "";
  const scopeNote = targetIndices && targetIndices.length
    ? (targetIndices.length === 1 ? `, turn #${targetIndices[0] + 1}${candNote}` : `, turns ${targetIndices.map((i) => "#" + (i + 1)).join(",")}`)
    : "";

  state.training = true;
  setBusyControls();
  speedBadge.textContent = "⚡ training...";
  trainTelemetryEl.textContent = `Running ${steps} Horizon-Free step${steps > 1 ? "s" : ""} (${lrScale.toFixed(2)}× LR, ${weightSync}${scopeNote})...`;

  try {
    const reqBody = {
      messages: cleanHistoryMessages(),
      system: systemInput.value.trim(),
      steps,
      lr_scale: lrScale,
      train_all_tokens: trainAll,
      weight_sync: weightSync,
      conversation_id: state.conversationId,
    };
    if (targetIndices && targetIndices.length) {
      reqBody.target_message_indices = targetIndices;
    }
    if (candList) {
      reqBody.target_turn_candidates = candList;
    }
    const resp = await fetch("/chat/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }

    state.lastTrainTargetIndices = targetIndices ? [...targetIndices] : null;
    state.lastTrainTurnCandidates = candList ? candList.map((c) => cloneMessageContent(c)) : null;
    state.lastTrainAllTokens = Boolean(trainAll);

    // Clear Fan-Out selection after a successful training step so iterative rounds
    // don't accidentally re-train already-reinforced candidates (and mark them `✓ trained`).
    if (onlyTurnIdx !== null && state.history[onlyTurnIdx] && state.history[onlyTurnIdx]._fanout) {
      const foTrained = state.history[onlyTurnIdx]._fanout;
      const idSet = Array.isArray(trainedCandIds) ? new Set(trainedCandIds) : null;
      if (Array.isArray(foTrained.candidates)) {
        for (const c of foTrained.candidates) {
          if (c.selectedForTrain || (idSet && idSet.has(c.id))) {
            c.trainedCount = Number(c.trainedCount || 0) + 1;
          }
          c.selectedForTrain = false;
        }
      }
    }

    syncTrainerMetaFromPayload(data);
    if (!state.userToggledCompare && !state.compareBaseline) {
      setCompareBaseline(true, { fromUser: false });
    }
    updateMetaStepDisplay();
    renderHistory();

    const l0 = Number(data.loss_before).toFixed(3);
    const l1 = Number(data.loss_after).toFixed(3);
    const dl = Number(data.loss_after) - Number(data.loss_before);
    const dlStr = (dl >= 0 ? "+" : "") + dl.toFixed(3);
    const b0 = Number(data.bpb_before).toFixed(3);
    const b1 = Number(data.bpb_after).toFixed(3);
    const cls = dl <= 0 ? "loss-good" : "loss-warn";
    const lrM = Number(data.lr_muon_eff || 0).toExponential(2);
    const gn = Number(data.grad_norm || 0).toFixed(3);
    const ms = Number(data.elapsed_ms || 0).toFixed(0);
    const turnsArr = Array.isArray(data.supervised_turn_numbers) ? data.supervised_turn_numbers : null;
    const cCount = Number(data.candidate_count || 1);
    const candTag = cCount > 1 ? ` (${cCount} cands)` : " only";
    const turnTag = turnsArr && turnsArr.length
      ? (turnsArr.length === 1 ? ` · <strong>turn #${turnsArr[0]}${candTag}</strong>` : ` · <strong>turns ${turnsArr.map((n) => "#" + n).join(",")}</strong>`)
      : "";

    trainTelemetryEl.innerHTML =
      `<div>step <strong>#${data.train_step_count}</strong>${turnTag} · sup <strong>${data.supervised_tokens}</strong>/${data.total_tokens} tok · ${ms} ms</div>` +
      `<div class="${cls}">Loss: ${l0} → ${l1} (${dlStr})</div>` +
      `<div>BPB: ${b0} → ${b1} · gnorm ${gn} · lr_m ${lrM}</div>`;
    speedBadge.textContent = `trained (${dlStr} nats)`;
    ctxBadge.textContent = `ctx: ${data.total_tokens} / ${state.maxSeqLen}`;
    showBanner("");
  } catch (err) {
    trainTelemetryEl.innerHTML = `<span class="err-txt">Train error: ${escHtml(err.message)}</span>`;
    speedBadge.textContent = "ready";
  } finally {
    state.training = false;
    setBusyControls();
  }
}

async function runUndoTrain() {
  if (state.streaming || state.training || !state.canUndo) return;
  commitActiveInlineEditIfOpen();
  state.training = true;
  setBusyControls();
  try {
    const undoTargets = Array.isArray(state.lastTrainTargetIndices) && state.lastTrainTargetIndices.length
      ? state.lastTrainTargetIndices.filter((i) => i >= 0 && i < state.history.length)
      : null;
    const trainAll = state.lastTrainTargetIndices !== null
      ? Boolean(state.lastTrainAllTokens)
      : (trainTargetSelect.value === "all");
    const checkSlice = undoTargets && undoTargets.length
      ? state.history.slice(0, Math.max(...undoTargets) + 1)
      : state.history;
    const canEval = !validateAlternation(checkSlice, { requireAssistant: !trainAll }) &&
      (!undoTargets || undoTargets.length > 0);
    const undoCands = Array.isArray(state.lastTrainTurnCandidates) && state.lastTrainTurnCandidates.length
      ? state.lastTrainTurnCandidates
      : null;
    const undoBody = canEval
      ? {
          messages: cleanHistoryMessages(),
          system: systemInput.value.trim(),
          train_all_tokens: trainAll,
          conversation_id: state.conversationId,
          ...(undoTargets && undoTargets.length ? { target_message_indices: undoTargets } : {}),
          ...(undoCands ? { target_turn_candidates: undoCands } : {}),
        }
      : { conversation_id: state.conversationId };
    const resp = await fetch("/chat/undo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(undoBody),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);

    syncTrainerMetaFromPayload(data);
    updateMetaStepDisplay();
    const lossNote = data.restored_loss !== undefined
      ? ` · restored Loss ${Number(data.restored_loss).toFixed(3)}`
      : "";
    trainTelemetryEl.innerHTML =
      `<div>↩ Undid last train in <strong>${Number(data.elapsed_ms || 0).toFixed(1)} ms</strong>${lossNote}</div>`;
    speedBadge.textContent = "undone";
  } catch (err) {
    trainTelemetryEl.innerHTML = `<span class="err-txt">Undo error: ${escHtml(err.message)}</span>`;
  } finally {
    state.training = false;
    setBusyControls();
  }
}

async function runSaveCheckpoint() {
  if (state.streaming || state.training) return;
  state.training = true;
  setBusyControls();
  trainTelemetryEl.textContent = "Saving atomic .pt checkpoint...";
  try {
    const resp = await fetch("/chat/save_checkpoint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: state.conversationId }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    syncTrainerMetaFromPayload(data);
    updateMetaStepDisplay();
    await refreshSnapshots({ selectFilename: data.filename || null });
    trainTelemetryEl.innerHTML =
      `<div class="loss-good">💾 Saved checkpoint (step ${data.step}):</div>` +
      `<div>${escHtml(data.path)}</div>`;
    speedBadge.textContent = "saved .pt";
  } catch (err) {
    trainTelemetryEl.innerHTML = `<span class="err-txt">Save error: ${escHtml(err.message)}</span>`;
  } finally {
    state.training = false;
    setBusyControls();
  }
}

async function refreshSnapshots({ selectFilename = null } = {}) {
  try {
    const prevVal = hotSnapshotSelect.value;
    const resp = await fetch("/chat/snapshots");
    const data = await resp.json();
    if (resp.ok === false) throw new Error(data.error || `HTTP ${resp.status}`);
    const list = Array.isArray(data.snapshots) ? data.snapshots : [];
    state.snapshots = list;
    hotSnapshotCountVal.textContent = `${list.length} saved`;
    if (!list.length) {
      hotSnapshotSelect.innerHTML = `<option value="">No saved snapshots yet</option>`;
      hotSnapshotSelect.value = "";
    } else {
      const targetVal = selectFilename || (list.some((s) => s.filename === prevVal) ? prevVal : list[0].filename);
      hotSnapshotSelect.innerHTML = list.map((s) => {
        const fname = String(s.filename || "");
        const mb = Number(s.size_mb ?? 0).toFixed(1);
        const sel = fname === targetVal ? " selected" : "";
        return `<option value="${escHtml(fname)}"${sel}>${escHtml(fname)} (${mb} MB)</option>`;
      }).join("");
      hotSnapshotSelect.value = targetVal;
    }
    setBusyControls();
  } catch (_) {
    setBusyControls();
  }
}

async function runLoadHotSnapshot() {
  if (state.streaming || state.training) return;
  const chosen = String(hotSnapshotSelect.value || "").trim();
  if (!chosen) return;
  commitActiveInlineEditIfOpen();
  state.training = true;
  setBusyControls();
  speedBadge.textContent = "🔥 loading...";
  trainTelemetryEl.textContent = `Hot-loading ${chosen} in-place...`;
  try {
    const resp = await fetch("/chat/load_snapshot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        snapshot: chosen,
        conversation_id: state.conversationId,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    syncTrainerMetaFromPayload(data);
    setCompareBaseline(true, { fromUser: false });
    updateMetaStepDisplay();
    renderHistory();
    const ms = Number(data.elapsed_ms || 0).toFixed(0);
    const ahead = Number(data.steps_ahead_of_baseline ?? state.stepsAheadOfBaseline ?? 0);
    const baseLbl = data.baseline_checkpoint || "W_0";
    trainTelemetryEl.innerHTML =
      `<div class="loss-good">🔥 Hot-loaded <strong>${escHtml(data.active_checkpoint || chosen)}</strong> (step ${data.effective_step} · ${ms} ms)</div>` +
      `<div>Frozen Baseline: <strong>${escHtml(baseLbl)}</strong> (step ${data.baseline_step ?? 0}) · +${ahead} step${ahead === 1 ? "" : "s"}</div>`;
    speedBadge.textContent = "hot-loaded";
    showBanner("");
  } catch (err) {
    trainTelemetryEl.innerHTML = `<span class="err-txt">Load error: ${escHtml(err.message)}</span>`;
    speedBadge.textContent = "ready";
  } finally {
    state.training = false;
    setBusyControls();
  }
}

composerTrainBtn.addEventListener("click", () => runOnlineTrain());
sidebarTrainBtn.addEventListener("click", () => runOnlineTrain());
undoTrainBtn.addEventListener("click", runUndoTrain);
saveCkptBtn.addEventListener("click", runSaveCheckpoint);
loadHotSnapshotBtn.addEventListener("click", runLoadHotSnapshot);
refreshSnapshotsBtn.addEventListener("click", () => refreshSnapshots());
hotSnapshotSelect.addEventListener("change", setBusyControls);

async function refreshTrainLogModal() {
  try {
    const resp = await fetch("/chat/train_log");
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    const entries = Array.isArray(data.entries) ? data.entries : [];
    state.trainLogEntries = Number(data.count ?? entries.length);
    state.trainLogPath = data.train_log_path || null;
    updateMetaStepDisplay();

    const pathLabel = data.train_log_path
      ? `File: ${data.train_log_path}`
      : "In-memory session ledger (no checkpoint file path set)";
    trainLogPathInfo.textContent = `${pathLabel} · ${state.trainLogEntries} total event${state.trainLogEntries === 1 ? "" : "s"}`;

    if (!entries.length) {
      trainLogSummaryList.innerHTML = `<div style="color:var(--muted);padding:6px;">No online training events logged yet. Click ⚡ Train! to record curriculum steps.</div>`;
      trainLogModalTextarea.value = "";
      return;
    }

    trainLogSummaryList.innerHTML = entries.map((e, idx) => {
      const ev = String(e.event || "unknown");
      const ts = String(e.timestamp_utc || "").replace("T", " ").slice(0, 19);
      if (ev === "train") {
        const dl = Number(e.delta_loss ?? 0);
        const dlStr = (dl >= 0 ? "+" : "") + dl.toFixed(3);
        const msgCount = Array.isArray(e.messages) ? e.messages.length : 0;
        const candsInfo = Number(e.candidate_count || 1) > 1 ? ` (${e.candidate_count} fan-out cands)` : "";
        const turnsInfo = Array.isArray(e.supervised_turn_numbers) && e.supervised_turn_numbers.length
          ? ` · turn${e.supervised_turn_numbers.length > 1 ? "s" : ""} ${e.supervised_turn_numbers.map((n) => "#" + n).join(",")}${candsInfo}`
          : candsInfo;
        return `<div class="log-entry-item">` +
          `<span><strong>#${idx + 1} ⚡ train</strong> · cum_step=${e.train_step_count} (${e.steps}× @ ${Number(e.lr_scale || 1).toFixed(2)}×, ${escHtml(e.weight_sync || "live")}) · ${msgCount} msgs${escHtml(turnsInfo)}</span>` +
          `<span style="color:${dl <= 0 ? "#6ee7b7" : "#fcd34d"}">Loss ${Number(e.loss_before).toFixed(3)} → ${Number(e.loss_after).toFixed(3)} (${dlStr}) · ${escHtml(ts)}</span>` +
        `</div>`;
      }
      if (ev === "undo") {
        return `<div class="log-entry-item">` +
          `<span><strong>#${idx + 1} ↩ undo</strong> · reverted_to_step=${e.reverted_to_train_step_count}</span>` +
          `<span>${escHtml(ts)}</span>` +
        `</div>`;
      }
      if (ev === "load_snapshot") {
        return `<div class="log-entry-item">` +
          `<span><strong>#${idx + 1} 🔥 load_snapshot</strong> · ${escHtml(e.active_checkpoint || e.loaded_path || "")}</span>` +
          `<span>step ${e.effective_step ?? e.checkpoint_step ?? 0} (+${e.steps_ahead_of_baseline ?? 0} vs base) · ${escHtml(ts)}</span>` +
        `</div>`;
      }
      if (ev === "reset_baseline") {
        return `<div class="log-entry-item">` +
          `<span><strong>#${idx + 1} ⟲ reset_baseline</strong> · ${escHtml(e.baseline_checkpoint || "")}</span>` +
          `<span>step ${e.effective_step ?? 0} · ${escHtml(ts)}</span>` +
        `</div>`;
      }
      return `<div class="log-entry-item">` +
        `<span><strong>#${idx + 1} 💾 save_checkpoint</strong> · ${escHtml(e.saved_path || "")}</span>` +
        `<span>step ${e.train_step_count} · ${escHtml(ts)}</span>` +
      `</div>`;
    }).join("");

    trainLogModalTextarea.value = entries.map((e) => JSON.stringify(e)).join("\n") + "\n";
  } catch (err) {
    trainLogPathInfo.textContent = `Failed to load train log: ${err.message}`;
  }
}

openTrainLogBtn.addEventListener("click", () => {
  trainLogModal.classList.add("open");
  refreshTrainLogModal();
});
closeTrainLogModalBtn.addEventListener("click", () => trainLogModal.classList.remove("open"));
trainLogModal.addEventListener("click", (e) => {
  if (e.target === trainLogModal) trainLogModal.classList.remove("open");
});
refreshTrainLogBtn.addEventListener("click", refreshTrainLogModal);
copyTrainLogBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(trainLogModalTextarea.value);
    copyTrainLogBtn.textContent = "✓ Copied!";
    setTimeout(() => { copyTrainLogBtn.textContent = "📋 Copy .jsonl"; }, 1400);
  } catch (_) {
    trainLogModalTextarea.select();
  }
});

// ---------------- Streaming Chat Completion ----------------

tempInput.addEventListener("input", () => {
  tempVal.textContent = Number(tempInput.value).toFixed(2);
});
systemInput.addEventListener("input", estimateContextTokens);

async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const m = data.model || {};
    state.maxSeqLen = m.max_seq_len || 1024;
    state.baseStep = Number(m.step ?? 0);
    state.baselineStep = Number(m.baseline_step ?? m.step ?? 0);
    state.trainStepCount = Number(m.train_step_count ?? 0);
    state.stepsAheadOfBaseline = Number(m.steps_ahead_of_baseline ?? m.train_step_count ?? 0);
    state.hasDistinctBaseline = Boolean(m.has_distinct_baseline);
    state.baselineCheckpoint = m.baseline_checkpoint || null;
    state.activeCheckpoint = m.active_checkpoint || m.checkpoint || null;
    state.trainLogEntries = Number(m.train_log_entries ?? 0);
    state.trainLogPath = m.train_log_path || null;
    state.canUndo = Boolean(m.can_undo);
    state.deviceLabel = `${m.device || "cpu"} (${m.precision || "fp32"})`;
    document.getElementById("metaCkpt").textContent = state.activeCheckpoint || m.checkpoint || "loaded";
    document.getElementById("metaArch").textContent = m.arch_summary || "CausalTransformer";
    document.getElementById("topArchBadge").textContent = m.arch_summary || "Polyglot-LLM";
    if (
      (state.hasDistinctBaseline || state.stepsAheadOfBaseline > 0 || state.trainStepCount > 0) &&
      !state.userToggledCompare
    ) {
      setCompareBaseline(true, { fromUser: false });
    }
    updateMetaStepDisplay();
    ctxBadge.textContent = `ctx: 0 / ${state.maxSeqLen}`;
    if (m.default_temperature !== undefined) {
      tempInput.value = m.default_temperature;
      tempVal.textContent = Number(m.default_temperature).toFixed(2);
    }
    if (m.default_top_k !== undefined) topKInput.value = m.default_top_k;
    if (m.default_max_new_tokens !== undefined) maxTokensInput.value = m.default_max_new_tokens;
    if (m.default_system) systemInput.value = m.default_system;
    setBusyControls();
    refreshSnapshots();
  } catch (err) {
    speedBadge.textContent = "offline";
  }
}

function appendStreamingBox(role, headerRight = "") {
  if (emptyState) emptyState.style.display = "none";
  const box = document.createElement("div");
  box.className = `msg ${role}`;
  const title = role === "user" ? "You" : "Polyglot";
  box.innerHTML = `<div class="msg-header"><span>${title}</span><span class="msg-stat">${escHtml(headerRight)}</span></div>` +
                  `<div class="msg-body"></div>`;
  messagesEl.appendChild(box);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return box;
}

function appendDualStreamingBox(turnNum, baseStep, effStep, stepsAhead) {
  if (emptyState) emptyState.style.display = "none";
  const baseColTitle = formatBaselineColTitle(baseStep);
  const liveColTitle = formatTrainedColTitle(effStep, stepsAhead);
  const box = document.createElement("div");
  box.className = "msg assistant dual-msg";
  box.innerHTML =
    `<div class="dual-top-header">` +
      `<div class="dual-meta-pills">` +
        `<span>Polyglot <span style="opacity:0.55;font-weight:400">#${turnNum}</span> · Side-by-Side A/B</span>` +
        `<span class="dual-pill dual-seed-pill">🎲 matching seed...</span>` +
        `<span class="dual-pill dual-diff-pill">streaming live...</span>` +
      `</div>` +
    `</div>` +
    `<div class="dual-grid">` +
      `<div class="dual-col baseline-col">` +
        `<div class="dual-col-head">` +
          `<span class="dual-col-title">${escHtml(baseColTitle)}</span>` +
          `<span class="msg-stat baseline-stat">streaming...</span>` +
        `</div>` +
        `<div class="msg-body baseline-body"></div>` +
      `</div>` +
      `<div class="dual-col trained-col is-active">` +
        `<div class="dual-col-head">` +
          `<span class="dual-col-title">${escHtml(liveColTitle)}</span>` +
          `<div class="msg-actions">` +
            `<span class="msg-stat trained-stat">streaming...</span>` +
            `<span class="active-history-pill">✓ Active in History</span>` +
          `</div>` +
        `</div>` +
        `<div class="msg-body trained-body"></div>` +
      `</div>` +
    `</div>`;
  messagesEl.appendChild(box);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return box;
}

function applyStreamEventToLane(laneState, evt) {
  if (evt.kind === "text") {
    laneState.plainTextAccum += evt.text;
    if (laneState.segments.length && laneState.segments[laneState.segments.length - 1].kind === "text") {
      laneState.segments[laneState.segments.length - 1].text += evt.text;
    } else {
      laneState.segments.push({ kind: "text", text: evt.text });
    }
  } else if (evt.kind === "python_expr") {
    laneState.segments.push({ kind: "calc", expr: evt.text, output: null });
  } else if (evt.kind === "python_output") {
    for (let i = laneState.segments.length - 1; i >= 0; i--) {
      if (laneState.segments[i].kind === "calc" && laneState.segments[i].output === null) {
        laneState.segments[i].output = evt.text;
        break;
      }
    }
  } else if (evt.kind === "done") {
    laneState.finalParts = evt.parts;
    laneState.contextTokens = evt.context_tokens;
  }

  if (evt.tok_per_sec !== undefined) {
    const tps = Number(evt.tok_per_sec).toFixed(1);
    laneState.tps = Number(evt.tok_per_sec);
    laneState.lastStatLabel = `${evt.tokens || 0} tok · ${tps} tok/s`;
  }
}

function finalizeLaneContent(laneState, fallbackText = "") {
  const hasTool = Array.isArray(laneState.finalParts) && laneState.finalParts.some((p) => p.type !== "text");
  if (hasTool) return laneState.finalParts;
  if (laneState.segments.some((s) => s.kind === "calc")) {
    const out = [];
    for (const seg of laneState.segments) {
      if (seg.kind === "text" && seg.text) out.push({ type: "text", text: seg.text });
      else if (seg.kind === "calc") {
        out.push({ type: "python", text: seg.expr || "" });
        if (seg.output !== null && seg.output !== undefined) {
          out.push({ type: "python_output", text: String(seg.output) });
        }
      }
    }
    if (out.length) return out;
  }
  return laneState.plainTextAccum || fallbackText;
}

async function sendPrompt(textOverride = null) {
  if (state.streaming || state.training) return;
  commitActiveInlineEditIfOpen();

  const userText = (textOverride !== null ? String(textOverride) : promptInput.value).trim();
  if (!userText) return;

  const candidateHistory = [...cleanHistoryMessages(), { role: "user", content: userText }];
  const altErr = validateAlternation(candidateHistory, { requireTrailingUser: true });
  if (altErr) {
    renderHistory();
    showBanner(altErr);
    return;
  }

  if (textOverride === null) promptInput.value = "";
  state.history.push({ role: "user", content: userText });
  const asstTurnIdx = state.history.length;
  renderHistory();

  const useDual = Boolean(state.compareBaseline);
  const trainStepsSnapshot = state.trainStepCount;
  const stepsAheadSnapshot = Math.max(state.trainStepCount, Number(state.stepsAheadOfBaseline || 0));
  const baseStepSnapshot = Number(state.baselineStep || 0);
  const effStepSnapshot = Number(state.baseStep + state.trainStepCount);

  state.streaming = true;
  setBusyControls();
  stopBtn.style.display = "inline-block";
  state.aborter = new AbortController();

  const payload = {
    messages: cleanHistoryMessages(),
    system: systemInput.value.trim(),
    temperature: Number(tempInput.value),
    top_k: Number(topKInput.value),
    max_new_tokens: Number(maxTokensInput.value),
    compare_baseline: useDual,
  };

  if (!useDual) {
    const asstBox = appendStreamingBox("assistant", "streaming...");
    const bodyEl = asstBox.querySelector(".msg-body");
    const statEl = asstBox.querySelector(".msg-stat");
    const lane = { segments: [], plainTextAccum: "", finalParts: null, lastStatLabel: "", tps: 0 };

    try {
      const resp = await fetch("/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.aborter.signal,
      });
      if (!resp.ok) {
        const errTxt = await resp.text();
        throw new Error(errTxt || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let sep;
        while ((sep = buf.indexOf("\n\n")) !== -1) {
          const rawEvent = buf.slice(0, sep).trim();
          buf = buf.slice(sep + 2);
          if (!rawEvent.startsWith("data:")) continue;
          const jsonStr = rawEvent.slice(5).trim();
          if (!jsonStr) continue;
          const evt = JSON.parse(jsonStr);

          applyStreamEventToLane(lane, evt);
          if (evt.kind === "done" && evt.context_tokens !== undefined) {
            ctxBadge.textContent = `ctx: ${evt.context_tokens} / ${state.maxSeqLen}`;
          }
          if (lane.lastStatLabel) {
            speedBadge.textContent = `${lane.tps.toFixed(1)} tok/s`;
            statEl.textContent = lane.lastStatLabel;
          }
          bodyEl.innerHTML = renderSegments(lane.segments);
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }
      }

      const asstMsg = {
        role: "assistant",
        content: finalizeLaneContent(lane, ""),
        _stat: lane.lastStatLabel,
      };
      state.history.push(asstMsg);
      if (lane.lastStatLabel) state.statsByIdx[asstTurnIdx] = lane.lastStatLabel;
      state.streaming = false;
      state.aborter = null;
      stopBtn.style.display = "none";
      renderHistory();
      messagesEl.scrollTop = messagesEl.scrollHeight;
    } catch (err) {
      state.streaming = false;
      state.aborter = null;
      stopBtn.style.display = "none";
      if (err.name === "AbortError") {
        state.history.push({
          role: "assistant",
          content: finalizeLaneContent(lane, "(stopped)"),
          _stat: "stopped",
        });
        state.statsByIdx[asstTurnIdx] = "stopped";
        renderHistory();
      } else {
        state.history.pop();
        renderHistory();
        showBanner(`Completion error: ${err.message}`);
      }
    } finally {
      state.streaming = false;
      state.aborter = null;
      stopBtn.style.display = "none";
      setBusyControls();
    }
    return;
  }

  // Dual-Stream Side-by-Side Real-Time Mode (`Original Baseline` vs `Trained Live`)
  const dualBox = appendDualStreamingBox(asstTurnIdx + 1, baseStepSnapshot, effStepSnapshot, stepsAheadSnapshot);
  const baseBodyEl = dualBox.querySelector(".baseline-body");
  const liveBodyEl = dualBox.querySelector(".trained-body");
  const baseStatEl = dualBox.querySelector(".baseline-stat");
  const liveStatEl = dualBox.querySelector(".trained-stat");
  const seedPillEl = dualBox.querySelector(".dual-seed-pill");
  const diffPillEl = dualBox.querySelector(".dual-diff-pill");

  const baseLane = { segments: [], plainTextAccum: "", finalParts: null, lastStatLabel: "", tps: 0, contextTokens: undefined };
  const liveLane = { segments: [], plainTextAccum: "", finalParts: null, lastStatLabel: "", tps: 0, contextTokens: undefined };
  let turnSeed = null;

  try {
    const resp = await fetch("/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: state.aborter.signal,
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      throw new Error(errTxt || `HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let sep;
      while ((sep = buf.indexOf("\n\n")) !== -1) {
        const rawEvent = buf.slice(0, sep).trim();
        buf = buf.slice(sep + 2);
        if (!rawEvent.startsWith("data:")) continue;
        const jsonStr = rawEvent.slice(5).trim();
        if (!jsonStr) continue;
        const evt = JSON.parse(jsonStr);

        if (evt.seed !== undefined && evt.seed !== null && turnSeed === null) {
          turnSeed = evt.seed;
          seedPillEl.textContent = `🎲 seed #${turnSeed}`;
        }

        if (evt.kind === "dual_done") {
          if (evt.seed !== undefined) turnSeed = evt.seed;
          continue;
        }

        if (evt.lane === "baseline") {
          applyStreamEventToLane(baseLane, evt);
          if (baseLane.lastStatLabel) baseStatEl.textContent = baseLane.lastStatLabel;
          baseBodyEl.innerHTML = renderSegments(baseLane.segments);
        } else {
          applyStreamEventToLane(liveLane, evt);
          if (liveLane.lastStatLabel) {
            liveStatEl.textContent = liveLane.lastStatLabel;
            speedBadge.textContent = `A/B ${(baseLane.tps + liveLane.tps).toFixed(1)} tok/s`;
          }
          if (evt.kind === "done" && evt.context_tokens !== undefined) {
            ctxBadge.textContent = `ctx: ${evt.context_tokens} / ${state.maxSeqLen}`;
          }
          liveBodyEl.innerHTML = renderSegments(liveLane.segments);
        }

        const liveDiv = computeDivergenceInfo(baseLane.plainTextAccum, liveLane.plainTextAccum);
        if (liveDiv.identical) {
          diffPillEl.textContent = "≡ Identical so far";
          diffPillEl.className = "dual-pill identical dual-diff-pill";
        } else {
          diffPillEl.textContent = `⚡ Diverged @ char #${liveDiv.diffIdx + 1}`;
          diffPillEl.className = "dual-pill diverged dual-diff-pill";
        }
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }
    }

    const baseContent = finalizeLaneContent(baseLane, "");
    const liveContent = finalizeLaneContent(liveLane, "");
    const finalDiv = computeDivergenceInfo(baseContent, liveContent);

    state.history.push({
      role: "assistant",
      content: cloneMessageContent(liveContent),
      _stat: liveLane.lastStatLabel,
      _dual: {
        activeLane: "trained",
        seed: turnSeed,
        trainStepsAtGen: trainStepsSnapshot,
        stepsAheadAtGen: stepsAheadSnapshot,
        baselineStepAtGen: baseStepSnapshot,
        effectiveStepAtGen: effStepSnapshot,
        identical: finalDiv.identical,
        firstDiffCharIdx: finalDiv.diffIdx,
        baseline: {
          content: baseContent,
          stat: baseLane.lastStatLabel,
        },
        trained: {
          content: liveContent,
          stat: liveLane.lastStatLabel,
        },
      },
    });
    if (liveLane.lastStatLabel) state.statsByIdx[asstTurnIdx] = liveLane.lastStatLabel;
    state.streaming = false;
    state.aborter = null;
    stopBtn.style.display = "none";
    renderHistory();
    messagesEl.scrollTop = messagesEl.scrollHeight;
  } catch (err) {
    state.streaming = false;
    state.aborter = null;
    stopBtn.style.display = "none";
    if (err.name === "AbortError") {
      const baseContent = finalizeLaneContent(baseLane, "(stopped)");
      const liveContent = finalizeLaneContent(liveLane, "(stopped)");
      const finalDiv = computeDivergenceInfo(baseContent, liveContent);
      state.history.push({
        role: "assistant",
        content: cloneMessageContent(liveContent),
        _stat: "stopped",
        _dual: {
          activeLane: "trained",
          seed: turnSeed,
          trainStepsAtGen: trainStepsSnapshot,
          stepsAheadAtGen: stepsAheadSnapshot,
          baselineStepAtGen: baseStepSnapshot,
          effectiveStepAtGen: effStepSnapshot,
          identical: finalDiv.identical,
          firstDiffCharIdx: finalDiv.diffIdx,
          baseline: { content: baseContent, stat: baseLane.lastStatLabel || "stopped" },
          trained: { content: liveContent, stat: liveLane.lastStatLabel || "stopped" },
        },
      });
      state.statsByIdx[asstTurnIdx] = "stopped";
      renderHistory();
    } else {
      state.history.pop();
      renderHistory();
      showBanner(`Completion error: ${err.message}`);
    }
  } finally {
    state.streaming = false;
    state.aborter = null;
    stopBtn.style.display = "none";
    setBusyControls();
  }
}

sendBtn.addEventListener("click", () => sendPrompt());
stopBtn.addEventListener("click", () => { if (state.aborter) state.aborter.abort(); });
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendPrompt();
  }
});
newChatBtn.addEventListener("click", () => {
  if (state.streaming && state.aborter) state.aborter.abort();
  state.conversationId = makeConversationId();
  state.history = [];
  state.statsByIdx = {};
  state.editingIdx = null;
  renderHistory();
  ctxBadge.textContent = `ctx: 0 / ${state.maxSeqLen}`;
});
retryBtn.addEventListener("click", () => {
  if (state.streaming || state.training || state.history.length < 2) return;
  commitActiveInlineEditIfOpen();
  const last = state.history[state.history.length - 1];
  const prev = state.history[state.history.length - 2];
  if (last.role === "assistant" && prev.role === "user") {
    state.history.pop();
    state.history.pop();
    renderHistory();
    sendPrompt(typeof prev.content === "string" ? prev.content : contentToEditableText(prev.content));
  }
});
document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => sendPrompt(btn.getAttribute("data-prompt")));
});

loadHealth();
</script>
</body>
</html>
"""


class ChatHTTPServer(ThreadingHTTPServer):
    """Typed `ThreadingHTTPServer` carrying `LLMChatEngine`, lazy `ChatOnlineTrainer`, and lock."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        engine: LLMChatEngine,
        model_info: dict[str, Any],
        checkpoint_path: str | Path | None = None,
        baseline_checkpoint_path: str | Path | None = None,
        hot_snapshot_path: str | Path | None = None,
        train_log_path: str | Path | None = None,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.engine: LLMChatEngine = engine
        self.model_info: dict[str, Any] = dict(model_info)
        self.checkpoint_path: Path | None = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.baseline_checkpoint_path: Path | None = (
            Path(baseline_checkpoint_path)
            if baseline_checkpoint_path is not None
            else None
        )
        self.train_log_path: Path | None = (
            Path(train_log_path) if train_log_path is not None else None
        )
        self.online_trainer: ChatOnlineTrainer = ChatOnlineTrainer(
            engine,
            checkpoint_path=self.checkpoint_path,
            baseline_checkpoint_path=self.baseline_checkpoint_path,
            train_log_path=self.train_log_path,
            initial_step=int(self.model_info.get("step", 0)),
        )
        if self.checkpoint_path is not None:
            if (
                self.model_info.get("checkpoint") in (None, "", "polyglot-llm")
                and self.online_trainer.active_checkpoint_label
            ):
                self.model_info["checkpoint"] = (
                    self.online_trainer.active_checkpoint_label
                )
            if (
                int(self.model_info.get("step", 0)) == 0
                and self.online_trainer.checkpoint_step > 0
            ):
                self.model_info["step"] = int(self.online_trainer.checkpoint_step)
        if hot_snapshot_path is not None:
            self.online_trainer.load_hot_snapshot(
                hot_snapshot_path,
                allow_external_path=True,
            )
            self.model_info["checkpoint"] = self.online_trainer.active_checkpoint_label
            self.model_info["step"] = int(self.online_trainer.checkpoint_step)
        self.inference_lock: threading.Lock = threading.Lock()


class _ChatRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def chat_server(self) -> ChatHTTPServer:
        assert isinstance(self.server, ChatHTTPServer)
        return self.server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy per-request stderr logs during interactive chat & tests.
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_dict(
        self,
        *,
        allow_empty: bool = False,
    ) -> dict[str, Any] | None:
        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_len = -1

        if content_len < 0 or content_len > 4 * 1024 * 1024:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid request Content-Length."},
            )
            return None

        if content_len == 0:
            if allow_empty:
                return {}
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid or missing request body."},
            )
            return None

        try:
            raw_body = self.rfile.read(content_len)
            if allow_empty and not raw_body.strip():
                return {}
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return None

        if not isinstance(parsed, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Request body must be a JSON object."},
            )
            return None
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed_url = urllib.parse.urlsplit(self.path)
        path = parsed_url.path
        if path == "/":
            body = CHAT_WEB_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/health":
            trainer = self.chat_server.online_trainer
            base_step = int(trainer.checkpoint_step)
            snapshots = trainer.list_snapshots()
            active_ckpt = trainer.active_checkpoint_label or self.chat_server.model_info.get(
                "checkpoint", "polyglot-llm"
            )
            baseline_ckpt = trainer.baseline_label or None
            has_distinct = bool(trainer.has_distinct_baseline)
            steps_ahead = int(trainer.steps_ahead_of_baseline)
            model_meta = {
                **self.chat_server.model_info,
                "checkpoint": active_ckpt,
                "step": base_step,
                "online_train_enabled": True,
                "train_step_count": int(trainer.train_step_count),
                "effective_step": int(trainer.effective_step),
                "baseline_checkpoint": baseline_ckpt,
                "baseline_step": int(trainer.baseline_step),
                "active_checkpoint": active_ckpt,
                "steps_ahead_of_baseline": steps_ahead,
                "can_undo": bool(trainer.can_undo),
                "has_baseline_snapshot": bool(trainer.has_baseline_snapshot),
                "has_distinct_baseline": has_distinct,
                "available_snapshots": len(snapshots),
                "train_log_path": trainer.train_log_path_str,
                "train_log_entries": int(trainer.train_log_entries_count),
            }
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": model_meta,
                    "baseline_checkpoint": baseline_ckpt,
                    "baseline_step": int(trainer.baseline_step),
                    "active_checkpoint": active_ckpt,
                    "steps_ahead_of_baseline": steps_ahead,
                    "has_distinct_baseline": has_distinct,
                    "available_snapshots": len(snapshots),
                },
            )
            return

        if path == "/chat/snapshots":
            trainer = self.chat_server.online_trainer
            snapshots = trainer.list_snapshots()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "snapshots": snapshots,
                    "active_checkpoint": trainer.active_checkpoint_label
                    or self.chat_server.model_info.get("checkpoint"),
                    "baseline_checkpoint": trainer.baseline_label or None,
                    "baseline_step": int(trainer.baseline_step),
                    "effective_step": int(trainer.effective_step),
                    "steps_ahead_of_baseline": int(trainer.steps_ahead_of_baseline),
                    "has_baseline_snapshot": bool(trainer.has_baseline_snapshot),
                    "has_distinct_baseline": bool(trainer.has_distinct_baseline),
                },
            )
            return

        if path == "/chat/train_log":
            query = urllib.parse.parse_qs(parsed_url.query)
            limit_val: int | None = None
            if "limit" in query and query["limit"]:
                try:
                    limit_val = int(query["limit"][0])
                except ValueError:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Query parameter 'limit' must be an integer."},
                    )
                    return
            with self.chat_server.inference_lock:
                payload = self.chat_server.online_trainer.get_train_log(limit=limit_val)
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/chat/train_log.jsonl":
            with self.chat_server.inference_lock:
                raw_bytes = self.chat_server.online_trainer.export_train_log_jsonl_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                'attachment; filename="online_train_log.jsonl"',
            )
            self.send_header("Content-Length", str(len(raw_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if raw_bytes:
                self.wfile.write(raw_bytes)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def _handle_completions(self) -> None:
        req = self._read_json_dict(allow_empty=False)
        if req is None:
            return

        if not isinstance(req.get("messages"), list):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Payload must be a JSON object containing a 'messages' list."},
            )
            return

        raw_messages: list[dict[str, Any]] = [
            dict(m) for m in req["messages"] if isinstance(m, dict)
        ]
        system_prompt = str(req.get("system") or "").strip()
        if system_prompt and (
            not raw_messages or raw_messages[0].get("role") != "system"
        ):
            messages = [{"role": "system", "content": system_prompt}, *raw_messages]
        else:
            messages = raw_messages

        defaults = self.chat_server.model_info
        try:
            temperature = max(
                0.0,
                float(req.get("temperature", defaults.get("default_temperature", 0.6))),
            )
            top_k_raw = int(req.get("top_k", defaults.get("default_top_k", 50)))
            top_k = top_k_raw if top_k_raw > 0 else None
            max_new_tokens = max(
                1,
                min(
                    int(self.chat_server.engine.max_seq_len),
                    int(
                        req.get(
                            "max_new_tokens",
                            defaults.get("default_max_new_tokens", 512),
                        )
                    ),
                ),
            )
            seed_val = req.get("seed")
            seed = int(seed_val) if seed_val is not None else None
            raw_compare = req.get("compare_baseline", False)
            if not isinstance(raw_compare, bool):
                raise ValueError("compare_baseline must be a boolean.")
            compare_baseline = bool(raw_compare)
            # Validate conversation structure upfront before sending 200 SSE headers.
            _ = self.chat_server.engine.tokenizer.render_for_completion(
                {"messages": messages}
            )
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        try:
            with self.chat_server.inference_lock:
                if not compare_baseline:
                    for chunk in self.chat_server.engine.stream_reply(
                        messages,
                        temperature=temperature,
                        top_k=top_k,
                        max_new_tokens=max_new_tokens,
                        seed=seed,
                    ):
                        frame = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        self.wfile.write(frame.encode("utf-8"))
                        self.wfile.flush()
                else:
                    turn_seed = (
                        int(seed)
                        if seed is not None
                        else random.SystemRandom().randint(1, 2**31 - 1)
                    )
                    trainer = self.chat_server.online_trainer
                    baseline_engine = trainer.get_baseline_engine()
                    live_engine = self.chat_server.engine
                    train_steps_at_gen = int(trainer.train_step_count)
                    has_snapshot = bool(trainer.has_baseline_snapshot)

                    gen_base = baseline_engine.stream_reply(
                        messages,
                        temperature=temperature,
                        top_k=top_k,
                        max_new_tokens=max_new_tokens,
                        seed=turn_seed,
                    )
                    gen_live = live_engine.stream_reply(
                        messages,
                        temperature=temperature,
                        top_k=top_k,
                        max_new_tokens=max_new_tokens,
                        seed=turn_seed,
                    )
                    try:
                        base_exhausted = False
                        live_exhausted = False
                        base_done_evt: dict[str, Any] | None = None
                        live_done_evt: dict[str, Any] | None = None

                        while not (base_exhausted and live_exhausted):
                            if not base_exhausted:
                                try:
                                    chunk_b = next(gen_base)
                                    evt_b = {
                                        **chunk_b,
                                        "lane": "baseline",
                                        "seed": turn_seed,
                                    }
                                    if chunk_b.get("kind") == "done":
                                        base_done_evt = evt_b
                                    frame_b = f"data: {json.dumps(evt_b, ensure_ascii=False)}\n\n"
                                    self.wfile.write(frame_b.encode("utf-8"))
                                    self.wfile.flush()
                                except StopIteration:
                                    base_exhausted = True

                            if not live_exhausted:
                                try:
                                    chunk_l = next(gen_live)
                                    evt_l = {
                                        **chunk_l,
                                        "lane": "trained",
                                        "seed": turn_seed,
                                    }
                                    if chunk_l.get("kind") == "done":
                                        live_done_evt = evt_l
                                    frame_l = f"data: {json.dumps(evt_l, ensure_ascii=False)}\n\n"
                                    self.wfile.write(frame_l.encode("utf-8"))
                                    self.wfile.flush()
                                except StopIteration:
                                    live_exhausted = True

                        b_parts = (base_done_evt or {}).get("parts", [])
                        l_parts = (live_done_evt or {}).get("parts", [])
                        b_txt = (base_done_evt or {}).get("text", "")
                        l_txt = (live_done_evt or {}).get("text", "")
                        dual_summary = {
                            "kind": "dual_done",
                            "seed": turn_seed,
                            "train_step_count": train_steps_at_gen,
                            "steps_ahead_of_baseline": int(
                                trainer.steps_ahead_of_baseline
                            ),
                            "baseline_step": int(trainer.baseline_step),
                            "effective_step": int(trainer.effective_step),
                            "baseline_checkpoint": trainer.baseline_label or None,
                            "active_checkpoint": trainer.active_checkpoint_label
                            or None,
                            "has_baseline_snapshot": has_snapshot,
                            "has_distinct_baseline": bool(
                                trainer.has_distinct_baseline
                            ),
                            "identical": (b_parts == l_parts) and (b_txt == l_txt),
                            "baseline": base_done_evt,
                            "trained": live_done_evt,
                        }
                        self.wfile.write(
                            f"data: {json.dumps(dual_summary, ensure_ascii=False)}\n\n".encode(
                                "utf-8"
                            )
                        )
                        self.wfile.flush()
                    finally:
                        gen_base.close()
                        gen_live.close()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_fanout(self) -> None:
        req = self._read_json_dict(allow_empty=False)
        if req is None:
            return

        if not isinstance(req.get("messages"), list):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Payload must be a JSON object containing a 'messages' list."},
            )
            return

        raw_messages: list[dict[str, Any]] = [
            dict(m) for m in req["messages"] if isinstance(m, dict)
        ]
        if raw_messages and raw_messages[-1].get("role") == "assistant":
            raw_messages = raw_messages[:-1]
        if not raw_messages:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Fan-out requires a preceding user message."},
            )
            return

        system_prompt = str(req.get("system") or "").strip()
        if system_prompt and raw_messages[0].get("role") != "system":
            messages = [{"role": "system", "content": system_prompt}, *raw_messages]
        else:
            messages = raw_messages

        defaults = self.chat_server.model_info
        try:
            raw_count = req.get("count", 4)
            if isinstance(raw_count, bool) or not isinstance(raw_count, int):
                raise ValueError("count must be an integer in [1, 8].")
            if not (1 <= raw_count <= 8):
                raise ValueError(f"count must be in [1, 8], got {raw_count}.")
            count = int(raw_count)

            raw_temp = max(
                0.0,
                float(req.get("temperature", defaults.get("default_temperature", 0.6))),
            )
            temp_auto_bumped = bool(count > 1 and raw_temp <= 0.05)
            effective_temp = 0.7 if temp_auto_bumped else raw_temp

            top_k_raw = int(req.get("top_k", defaults.get("default_top_k", 50)))
            top_k = top_k_raw if top_k_raw > 0 else None
            max_new_tokens = max(
                1,
                min(
                    int(self.chat_server.engine.max_seq_len),
                    int(
                        req.get(
                            "max_new_tokens",
                            defaults.get("default_max_new_tokens", 512),
                        )
                    ),
                ),
            )
            raw_seeds = req.get("seeds")
            explicit_seeds = raw_seeds is not None
            rng = random.SystemRandom()
            if explicit_seeds:
                if not isinstance(raw_seeds, list) or len(raw_seeds) != count:
                    raise ValueError(
                        f"seeds must be a list of {count} integers when specified."
                    )
                seeds = []
                for s_val in raw_seeds:
                    if isinstance(s_val, bool) or not isinstance(s_val, int):
                        raise ValueError("seeds must contain only integers.")
                    seeds.append(int(s_val))
            else:
                used_init: set[int] = set()
                seeds = []
                while len(seeds) < count:
                    cand_s = rng.randint(1, 2**31 - 1)
                    if cand_s not in used_init:
                        used_init.add(cand_s)
                        seeds.append(cand_s)

            raw_max_retries = req.get("max_retries_per_slot", 6)
            if isinstance(raw_max_retries, bool) or not isinstance(raw_max_retries, int):
                raise ValueError("max_retries_per_slot must be an integer in [0, 12].")
            max_retries = max(0, min(12, int(raw_max_retries)))

            def _norm_fanout_text(val: Any) -> str:
                return " ".join(str(val or "").strip().split())

            raw_exclude = req.get("exclude_texts", [])
            if not isinstance(raw_exclude, list):
                raise ValueError("exclude_texts must be a list of strings.")
            seen_norm: set[str] = {
                _norm_fanout_text(t) for t in raw_exclude if _norm_fanout_text(t)
            }

            raw_avoid = req.get("avoid_texts", [])
            if not isinstance(raw_avoid, list):
                raise ValueError("avoid_texts must be a list of strings.")
            avoid_norm: set[str] = {
                _norm_fanout_text(t) for t in raw_avoid if _norm_fanout_text(t)
            } - seen_norm

            _ = self.chat_server.engine.tokenizer.render_for_completion(
                {"messages": messages}
            )
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        try:
            with self.chat_server.inference_lock:
                start_evt = {
                    "kind": "fanout_start",
                    "count": count,
                    "seeds": seeds,
                    "effective_temperature": round(effective_temp, 4),
                    "temp_auto_bumped": temp_auto_bumped,
                }
                self.wfile.write(
                    f"data: {json.dumps(start_evt, ensure_ascii=False)}\n\n".encode(
                        "utf-8"
                    )
                )
                self.wfile.flush()

                used_seeds: set[int] = set(seeds)

                def _next_unique_seed(prev_s: int, salt: int) -> int:
                    if explicit_seeds:
                        nxt = ((prev_s * 1103515245 + 12345 + salt * 7919) & 0x7FFFFFFF) or 1
                        while nxt in used_seeds:
                            nxt = ((nxt * 1103515245 + 12345) & 0x7FFFFFFF) or 1
                        used_seeds.add(nxt)
                        return nxt
                    while True:
                        nxt = rng.randint(1, 2**31 - 1)
                        if nxt not in used_seeds:
                            used_seeds.add(nxt)
                            return nxt

                done_candidates: list[dict[str, Any]] = []
                final_seeds: list[int] = []
                duplicates_filtered = 0
                soft_cutoff = max(1, max_retries // 2)

                for cand_idx, initial_seed in enumerate(seeds):
                    cur_seed = initial_seed
                    for attempt in range(max_retries + 1):
                        attempt_temp = (
                            effective_temp
                            if attempt == 0
                            else min(1.25, max(effective_temp, 0.6) + 0.10 * attempt)
                        )
                        if attempt > 0:
                            retry_evt = {
                                "kind": "candidate_retry",
                                "candidate_idx": cand_idx,
                                "attempt": attempt,
                                "seed": cur_seed,
                                "temperature": round(attempt_temp, 4),
                            }
                            self.wfile.write(
                                f"data: {json.dumps(retry_evt, ensure_ascii=False)}\n\n".encode(
                                    "utf-8"
                                )
                            )
                            self.wfile.flush()

                        raw_done: dict[str, Any] | None = None
                        for chunk in self.chat_server.engine.stream_reply(
                            messages,
                            temperature=attempt_temp,
                            top_k=top_k,
                            max_new_tokens=max_new_tokens,
                            seed=cur_seed,
                        ):
                            if chunk.get("kind") == "done":
                                raw_done = chunk
                            else:
                                evt = {
                                    **chunk,
                                    "candidate_idx": cand_idx,
                                    "seed": cur_seed,
                                }
                                self.wfile.write(
                                    f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode(
                                        "utf-8"
                                    )
                                )
                                self.wfile.flush()

                        norm_txt = _norm_fanout_text((raw_done or {}).get("text", ""))
                        is_strict_dup = (not norm_txt) or (norm_txt in seen_norm)
                        is_soft_dup = (norm_txt in avoid_norm) and (attempt < soft_cutoff)

                        if (is_strict_dup or is_soft_dup) and attempt < max_retries:
                            duplicates_filtered += 1
                            cur_seed = _next_unique_seed(
                                cur_seed, cand_idx * 37 + attempt + 1
                            )
                            continue

                        if is_strict_dup:
                            duplicates_filtered += 1
                            drop_evt = {
                                "kind": "candidate_dropped",
                                "candidate_idx": cand_idx,
                                "attempts": attempt + 1,
                            }
                            self.wfile.write(
                                f"data: {json.dumps(drop_evt, ensure_ascii=False)}\n\n".encode(
                                    "utf-8"
                                )
                            )
                            self.wfile.flush()
                            break

                        seen_norm.add(norm_txt)
                        final_seeds.append(cur_seed)
                        done_evt = {
                            **(raw_done or {}),
                            "candidate_idx": cand_idx,
                            "seed": cur_seed,
                            "retries": attempt,
                            "effective_temperature": round(attempt_temp, 4),
                        }
                        self.wfile.write(
                            f"data: {json.dumps(done_evt, ensure_ascii=False)}\n\n".encode(
                                "utf-8"
                            )
                        )
                        self.wfile.flush()
                        done_candidates.append(done_evt)
                        break

                summary_evt = {
                    "kind": "fanout_done",
                    "count": count,
                    "unique_count": len(done_candidates),
                    "duplicates_filtered": duplicates_filtered,
                    "seeds": final_seeds,
                    "effective_temperature": round(effective_temp, 4),
                    "temp_auto_bumped": temp_auto_bumped,
                    "candidates": done_candidates,
                }
                self.wfile.write(
                    f"data: {json.dumps(summary_evt, ensure_ascii=False)}\n\n".encode(
                        "utf-8"
                    )
                )
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_train(self) -> None:
        req = self._read_json_dict(allow_empty=False)
        if req is None:
            return

        if not isinstance(req.get("messages"), list):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Payload must contain a 'messages' list."},
            )
            return

        raw_messages: list[dict[str, Any]] = [
            dict(m) for m in req["messages"] if isinstance(m, dict)
        ]
        if len(raw_messages) != len(req["messages"]):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Every item in 'messages' must be a JSON object."},
            )
            return

        system_prompt = str(req.get("system") or "").strip()
        raw_steps = req.get("steps", 1)
        raw_lr_scale = req.get("lr_scale", 1.0)
        raw_readout_lr_scale = req.get("readout_lr_scale", 1.0)
        raw_law8_cap = req.get("enforce_law8_readout_cap", True)
        raw_train_all = req.get("train_all_tokens", False)
        raw_target_indices = req.get("target_message_indices")
        raw_turn_candidates = req.get("target_turn_candidates")
        raw_weight_sync = req.get("weight_sync", "live")
        raw_conv_id = req.get("conversation_id")
        conv_id = str(raw_conv_id).strip() if raw_conv_id is not None else None

        try:
            if isinstance(raw_steps, bool):
                raise ValueError("steps must be an integer in [1, 16].")
            if isinstance(raw_steps, float) and not raw_steps.is_integer():
                raise ValueError(f"steps must be an integer in [1, 16], got {raw_steps!r}.")
            steps = int(raw_steps)
            if isinstance(raw_lr_scale, bool):
                raise ValueError("lr_scale must be a number in [0.05, 5.0].")
            lr_scale = float(raw_lr_scale)
            if isinstance(raw_readout_lr_scale, bool):
                raise ValueError("readout_lr_scale must be a number in [0.0, 5.0].")
            readout_lr_scale = float(raw_readout_lr_scale)
            if not isinstance(raw_law8_cap, bool):
                raise ValueError("enforce_law8_readout_cap must be a boolean.")
            if not isinstance(raw_train_all, bool):
                raise ValueError("train_all_tokens must be a boolean.")
            target_indices: list[int] | None = None
            if raw_target_indices is not None:
                if not isinstance(raw_target_indices, list):
                    raise ValueError("target_message_indices must be a list of integers.")
                target_indices = []
                for idx_item in raw_target_indices:
                    if isinstance(idx_item, bool) or not isinstance(idx_item, int):
                        raise ValueError("target_message_indices must contain only integers.")
                    target_indices.append(int(idx_item))
            turn_candidates: list[Any] | None = None
            if raw_turn_candidates is not None:
                if not isinstance(raw_turn_candidates, list):
                    raise ValueError("target_turn_candidates must be a list.")
                turn_candidates = list(raw_turn_candidates)
            weight_sync = str(raw_weight_sync)

            with self.chat_server.inference_lock:
                res = self.chat_server.online_trainer.train_conversation(
                    raw_messages,
                    system=system_prompt,
                    steps=steps,
                    lr_scale=lr_scale,
                    readout_lr_scale=readout_lr_scale,
                    enforce_law8_readout_cap=raw_law8_cap,
                    train_all_tokens=raw_train_all,
                    target_message_indices=target_indices,
                    target_turn_candidates=turn_candidates,
                    weight_sync=weight_sync,
                    conversation_id=conv_id,
                )
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, res)

    def _handle_undo(self) -> None:
        req = self._read_json_dict(allow_empty=True)
        if req is None:
            return

        raw_msgs = req.get("messages")
        messages = (
            [dict(m) for m in raw_msgs if isinstance(m, dict)]
            if isinstance(raw_msgs, list)
            else None
        )
        system_prompt = str(req.get("system") or "").strip() if req else ""
        train_all = bool(req.get("train_all_tokens", False)) if req else False
        raw_target_indices = req.get("target_message_indices") if req else None
        raw_turn_candidates = req.get("target_turn_candidates") if req else None
        raw_conv_id = req.get("conversation_id") if req else None
        conv_id = str(raw_conv_id).strip() if raw_conv_id is not None else None

        try:
            target_indices: list[int] | None = None
            if raw_target_indices is not None:
                if not isinstance(raw_target_indices, list):
                    raise ValueError("target_message_indices must be a list of integers.")
                target_indices = []
                for idx_item in raw_target_indices:
                    if isinstance(idx_item, bool) or not isinstance(idx_item, int):
                        raise ValueError("target_message_indices must contain only integers.")
                    target_indices.append(int(idx_item))
            turn_candidates: list[Any] | None = None
            if raw_turn_candidates is not None:
                if not isinstance(raw_turn_candidates, list):
                    raise ValueError("target_turn_candidates must be a list.")
                turn_candidates = list(raw_turn_candidates)

            with self.chat_server.inference_lock:
                trainer = self.chat_server.online_trainer
                res = trainer.undo(
                    messages=messages,
                    system=system_prompt,
                    train_all_tokens=train_all,
                    target_message_indices=target_indices,
                    target_turn_candidates=turn_candidates,
                    conversation_id=conv_id,
                )
                if trainer.active_checkpoint_label:
                    self.chat_server.model_info["checkpoint"] = (
                        trainer.active_checkpoint_label
                    )
                self.chat_server.model_info["step"] = int(trainer.checkpoint_step)
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, res)

    def _handle_save_checkpoint(self) -> None:
        req = self._read_json_dict(allow_empty=True)
        if req is None:
            return

        raw_filename = req.get("filename")
        filename = str(raw_filename) if raw_filename is not None else None
        raw_conv_id = req.get("conversation_id") if req else None
        conv_id = str(raw_conv_id).strip() if raw_conv_id is not None else None
        try:
            with self.chat_server.inference_lock:
                res = self.chat_server.online_trainer.save_checkpoint(
                    filename=filename,
                    conversation_id=conv_id,
                )
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, res)

    def _handle_load_snapshot(self) -> None:
        req = self._read_json_dict(allow_empty=False)
        if req is None:
            return

        raw_snapshot = req.get("snapshot", req.get("filename", req.get("path")))
        if not isinstance(raw_snapshot, str) or not raw_snapshot.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "Payload must include a non-empty 'snapshot' filename or path."
                },
            )
            return

        raw_conv_id = req.get("conversation_id")
        conv_id = str(raw_conv_id).strip() if raw_conv_id is not None else None
        try:
            with self.chat_server.inference_lock:
                trainer = self.chat_server.online_trainer
                res = trainer.load_hot_snapshot(
                    raw_snapshot.strip(),
                    conversation_id=conv_id,
                )
                self.chat_server.model_info["checkpoint"] = (
                    trainer.active_checkpoint_label
                )
                self.chat_server.model_info["step"] = int(trainer.checkpoint_step)
        except (FileNotFoundError, TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, res)

    def _handle_reset_baseline(self) -> None:
        req = self._read_json_dict(allow_empty=True)
        if req is None:
            return

        raw_conv_id = req.get("conversation_id") if req else None
        conv_id = str(raw_conv_id).strip() if raw_conv_id is not None else None
        try:
            with self.chat_server.inference_lock:
                trainer = self.chat_server.online_trainer
                res = trainer.reset_to_baseline(conversation_id=conv_id)
                if trainer.active_checkpoint_label:
                    self.chat_server.model_info["checkpoint"] = (
                        trainer.active_checkpoint_label
                    )
                self.chat_server.model_info["step"] = int(trainer.checkpoint_step)
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, res)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/chat/completions":
            self._handle_completions()
            return
        if path == "/chat/fanout":
            self._handle_fanout()
            return
        if path == "/chat/train":
            self._handle_train()
            return
        if path == "/chat/undo":
            self._handle_undo()
            return
        if path == "/chat/save_checkpoint":
            self._handle_save_checkpoint()
            return
        if path == "/chat/load_snapshot":
            self._handle_load_snapshot()
            return
        if path == "/chat/reset_baseline":
            self._handle_reset_baseline()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})


def create_chat_http_server(
    engine: LLMChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_info: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    baseline_checkpoint_path: str | Path | None = None,
    hot_snapshot_path: str | Path | None = None,
    train_log_path: str | Path | None = None,
) -> ChatHTTPServer:
    """Instantiate a bound `ChatHTTPServer` (pass `port=0` in unit tests for an ephemeral port)."""
    info = {
        "checkpoint": "polyglot-llm",
        "arch_summary": "CausalTransformer",
        "max_seq_len": engine.max_seq_len,
        "step": 0,
        "device": str(engine.device),
        "precision": engine.precision,
        "default_temperature": 0.6,
        "default_top_k": 50,
        "default_max_new_tokens": 512,
        "default_system": "",
        **(model_info or {}),
    }
    return ChatHTTPServer(
        (host, int(port)),
        _ChatRequestHandler,
        engine=engine,
        model_info=info,
        checkpoint_path=checkpoint_path,
        baseline_checkpoint_path=baseline_checkpoint_path,
        hot_snapshot_path=hot_snapshot_path,
        train_log_path=train_log_path,
    )


def serve_chat_web(
    engine: LLMChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_info: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    baseline_checkpoint_path: str | Path | None = None,
    hot_snapshot_path: str | Path | None = None,
    train_log_path: str | Path | None = None,
) -> None:
    """Run the blocking `ThreadingHTTPServer` loop until `KeyboardInterrupt`."""
    server = create_chat_http_server(
        engine,
        host=host,
        port=port,
        model_info=model_info,
        checkpoint_path=checkpoint_path,
        baseline_checkpoint_path=baseline_checkpoint_path,
        hot_snapshot_path=hot_snapshot_path,
        train_log_path=train_log_path,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
