"""Zero-dependency stdlib HTTP + SSE web server & dark-mode standalone HTML UI for `polyglot-llm chat --web`.

Endpoints:
  - `GET /`                    : Standalone dark-mode single-page HTML/CSS/JS chat + live training UI.
  - `GET /health`              : JSON model metadata, context length, online-train status, and server health.
  - `POST /chat/completions`   : Server-Sent Events (`text/event-stream`) token + calculator stream.
  - `POST /chat/train`         : Horizon-Free Interactive Online Training (`ChatOnlineTrainer`) over current chat.
  - `POST /chat/undo`          : 1-click `< 50 ms` restoration of pre-train weights (`torch.equal`).
  - `POST /chat/save_checkpoint`: Atomic `.pt` checkpoint export under `<orig_run>_interactive/`.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any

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
            <option value="assistant" selected>Assistant turns</option>
            <option value="all">All turns</option>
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

<script>
const state = {
  history: [],
  statsByIdx: {},
  editingIdx: null,
  maxSeqLen: 1024,
  baseStep: 0,
  trainStepCount: 0,
  canUndo: false,
  deviceLabel: "cpu (fp32)",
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
  retryBtn.disabled = busy;
  messagesEl.querySelectorAll(".msg-action-btn").forEach((b) => { b.disabled = busy; });
}

function updateMetaStepDisplay() {
  const effStep = state.baseStep + state.trainStepCount;
  const plusTag = state.trainStepCount > 0 ? ` (+${state.trainStepCount} live)` : "";
  document.getElementById("metaDevice").textContent = `step ${effStep}${plusTag} · ${state.deviceLabel}`;
  trainStepBadge.textContent = `+${state.trainStepCount} step${state.trainStepCount === 1 ? "" : "s"}`;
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
    state.history[idx].content = editableTextToContent(state.history[idx].role, area.value);
  }
  state.editingIdx = null;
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
    const box = document.createElement("div");
    box.className = `msg ${msg.role}`;
    box.setAttribute("data-idx", String(idx));
    const title = msg.role === "user" ? "You" : "Polyglot";
    const statTxt = state.statsByIdx[idx] || "";
    const disAttr = busy ? "disabled" : "";

    box.innerHTML =
      `<div class="msg-header">` +
        `<span>${title} <span style="opacity:0.55;font-weight:400">#${idx + 1}</span></span>` +
        `<div class="msg-actions">` +
          `<span class="msg-stat">${escHtml(statTxt)}</span>` +
          `<button type="button" class="msg-action-btn edit-msg-btn" data-idx="${idx}" ${disAttr}>Edit</button>` +
          `<button type="button" class="msg-action-btn delete-msg-btn" data-idx="${idx}" ${disAttr}>Delete</button>` +
        `</div>` +
      `</div>` +
      `<div class="msg-body"></div>`;

    const bodyEl = box.querySelector(".msg-body");
    if (state.editingIdx === idx) {
      const rawEditable = contentToEditableText(msg.content);
      bodyEl.innerHTML =
        `<div class="inline-edit-wrap">` +
          `<textarea class="inline-edit-textarea" data-idx="${idx}"></textarea>` +
          `<div class="inline-edit-hint">` +
            `<span>Ctrl+Enter to Save · Esc to Cancel${msg.role === "assistant" ? " · supports &lt;|python_start|&gt;...&lt;|python_end|&gt;" : ""}</span>` +
            `<div class="btn-row">` +
              `<button type="button" class="compact inline-cancel-btn" data-idx="${idx}">Cancel</button>` +
              `<button type="button" class="primary compact inline-save-btn" data-idx="${idx}">Save</button>` +
            `</div>` +
          `</div>` +
        `</div>`;
      const ta = bodyEl.querySelector("textarea");
      ta.value = rawEditable;
      ta.addEventListener("keydown", (ev) => {
        if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
          ev.preventDefault();
          saveInlineEdit(idx, ta.value);
        } else if (ev.key === "Escape") {
          ev.preventDefault();
          state.editingIdx = null;
          renderHistory();
        }
      });
      setTimeout(() => ta.focus(), 0);
    } else if (msg.role === "user") {
      bodyEl.innerHTML = renderMarkdownText(String(msg.content ?? ""));
    } else {
      bodyEl.innerHTML = renderSegments(contentToSegments(msg.content));
    }
    messagesEl.appendChild(box);
  });

  const altWarn = validateAlternation(state.history);
  showBanner(altWarn || "");
  setBusyControls();
}

function saveInlineEdit(idx, newValue) {
  if (!state.history[idx]) return;
  state.history[idx].content = editableTextToContent(state.history[idx].role, newValue);
  state.editingIdx = null;
  renderHistory();
  estimateContextTokens();
}

messagesEl.addEventListener("click", (e) => {
  const target = e.target;
  if (!(target instanceof HTMLElement)) return;
  if (state.streaming || state.training) return;

  if (target.classList.contains("edit-msg-btn")) {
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

async function runOnlineTrain() {
  if (state.streaming || state.training) return;
  commitActiveInlineEditIfOpen();
  renderHistory();

  const trainAll = trainTargetSelect.value === "all";
  const altErr = validateAlternation(state.history, { requireAssistant: !trainAll });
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

  state.training = true;
  setBusyControls();
  speedBadge.textContent = "⚡ training...";
  trainTelemetryEl.textContent = `Running ${steps} Horizon-Free step${steps > 1 ? "s" : ""} (${lrScale.toFixed(2)}× LR, ${weightSync})...`;

  try {
    const resp = await fetch("/chat/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: state.history,
        system: systemInput.value.trim(),
        steps,
        lr_scale: lrScale,
        train_all_tokens: trainAll,
        weight_sync: weightSync,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }

    state.trainStepCount = Number(data.train_step_count ?? state.trainStepCount);
    state.canUndo = Boolean(data.can_undo);
    if (data.checkpoint_step !== undefined) state.baseStep = Number(data.checkpoint_step);
    updateMetaStepDisplay();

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

    trainTelemetryEl.innerHTML =
      `<div>step <strong>#${data.train_step_count}</strong> · sup <strong>${data.supervised_tokens}</strong>/${data.total_tokens} tok · ${ms} ms</div>` +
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
    const trainAll = trainTargetSelect.value === "all";
    const canEval = !validateAlternation(state.history, { requireAssistant: !trainAll });
    const resp = await fetch("/chat/undo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
        canEval
          ? { messages: state.history, system: systemInput.value.trim(), train_all_tokens: trainAll }
          : {}
      ),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);

    state.trainStepCount = Number(data.train_step_count ?? 0);
    state.canUndo = Boolean(data.can_undo);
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
      body: JSON.stringify({}),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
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

composerTrainBtn.addEventListener("click", runOnlineTrain);
sidebarTrainBtn.addEventListener("click", runOnlineTrain);
undoTrainBtn.addEventListener("click", runUndoTrain);
saveCkptBtn.addEventListener("click", runSaveCheckpoint);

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
    state.trainStepCount = Number(m.train_step_count ?? 0);
    state.canUndo = Boolean(m.can_undo);
    state.deviceLabel = `${m.device || "cpu"} (${m.precision || "fp32"})`;
    document.getElementById("metaCkpt").textContent = m.checkpoint || "loaded";
    document.getElementById("metaArch").textContent = m.arch_summary || "CausalTransformer";
    document.getElementById("topArchBadge").textContent = m.arch_summary || "Polyglot-LLM";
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

async function sendPrompt(textOverride = null) {
  if (state.streaming || state.training) return;
  commitActiveInlineEditIfOpen();

  const userText = (textOverride !== null ? String(textOverride) : promptInput.value).trim();
  if (!userText) return;

  const candidateHistory = [...state.history, { role: "user", content: userText }];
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

  const asstBox = appendStreamingBox("assistant", "streaming...");
  const bodyEl = asstBox.querySelector(".msg-body");
  const statEl = asstBox.querySelector(".msg-stat");

  const segments = [];
  state.streaming = true;
  setBusyControls();
  stopBtn.style.display = "inline-block";
  state.aborter = new AbortController();

  const payload = {
    messages: state.history,
    system: systemInput.value.trim(),
    temperature: Number(tempInput.value),
    top_k: Number(topKInput.value),
    max_new_tokens: Number(maxTokensInput.value),
  };

  let finalParts = null;
  let plainTextAccum = "";
  let lastStatLabel = "";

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

        if (evt.kind === "text") {
          plainTextAccum += evt.text;
          if (segments.length && segments[segments.length - 1].kind === "text") {
            segments[segments.length - 1].text += evt.text;
          } else {
            segments.push({ kind: "text", text: evt.text });
          }
        } else if (evt.kind === "python_expr") {
          segments.push({ kind: "calc", expr: evt.text, output: null });
        } else if (evt.kind === "python_output") {
          for (let i = segments.length - 1; i >= 0; i--) {
            if (segments[i].kind === "calc" && segments[i].output === null) {
              segments[i].output = evt.text;
              break;
            }
          }
        } else if (evt.kind === "done") {
          finalParts = evt.parts;
          if (evt.context_tokens !== undefined) {
            ctxBadge.textContent = `ctx: ${evt.context_tokens} / ${state.maxSeqLen}`;
          }
        }

        if (evt.tok_per_sec !== undefined) {
          const tps = Number(evt.tok_per_sec).toFixed(1);
          speedBadge.textContent = `${tps} tok/s`;
          lastStatLabel = `${evt.tokens || 0} tok · ${tps} tok/s`;
          statEl.textContent = lastStatLabel;
        }
        bodyEl.innerHTML = renderSegments(segments);
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }
    }

    const hasTool = Array.isArray(finalParts) && finalParts.some((p) => p.type !== "text");
    state.history.push({
      role: "assistant",
      content: hasTool ? finalParts : plainTextAccum,
    });
    if (lastStatLabel) state.statsByIdx[asstTurnIdx] = lastStatLabel;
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
      state.history.push({ role: "assistant", content: plainTextAccum || "(stopped)" });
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
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.engine: LLMChatEngine = engine
        self.model_info: dict[str, Any] = dict(model_info)
        self.checkpoint_path: Path | None = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.online_trainer: ChatOnlineTrainer = ChatOnlineTrainer(
            engine,
            checkpoint_path=self.checkpoint_path,
        )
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
        path = self.path.split("?", 1)[0]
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
            base_step = (
                trainer.checkpoint_step
                if trainer.is_initialized
                else int(self.chat_server.model_info.get("step", 0))
            )
            model_meta = {
                **self.chat_server.model_info,
                "online_train_enabled": True,
                "train_step_count": int(trainer.train_step_count),
                "effective_step": int(base_step) + int(trainer.train_step_count),
                "can_undo": bool(trainer.can_undo),
            }
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": model_meta,
                },
            )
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
        raw_train_all = req.get("train_all_tokens", False)
        raw_weight_sync = req.get("weight_sync", "live")

        try:
            if isinstance(raw_steps, bool):
                raise ValueError("steps must be an integer in [1, 16].")
            if isinstance(raw_steps, float) and not raw_steps.is_integer():
                raise ValueError(f"steps must be an integer in [1, 16], got {raw_steps!r}.")
            steps = int(raw_steps)
            if isinstance(raw_lr_scale, bool):
                raise ValueError("lr_scale must be a number in [0.05, 5.0].")
            lr_scale = float(raw_lr_scale)
            if not isinstance(raw_train_all, bool):
                raise ValueError("train_all_tokens must be a boolean.")
            weight_sync = str(raw_weight_sync)

            with self.chat_server.inference_lock:
                res = self.chat_server.online_trainer.train_conversation(
                    raw_messages,
                    system=system_prompt,
                    steps=steps,
                    lr_scale=lr_scale,
                    train_all_tokens=raw_train_all,
                    weight_sync=weight_sync,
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

        try:
            with self.chat_server.inference_lock:
                res = self.chat_server.online_trainer.undo(
                    messages=messages,
                    system=system_prompt,
                    train_all_tokens=train_all,
                )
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
        try:
            with self.chat_server.inference_lock:
                res = self.chat_server.online_trainer.save_checkpoint(
                    filename=filename,
                )
        except (TypeError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, res)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/chat/completions":
            self._handle_completions()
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

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})


def create_chat_http_server(
    engine: LLMChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_info: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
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
    )


def serve_chat_web(
    engine: LLMChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_info: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
) -> None:
    """Run the blocking `ThreadingHTTPServer` loop until `KeyboardInterrupt`."""
    server = create_chat_http_server(
        engine,
        host=host,
        port=port,
        model_info=model_info,
        checkpoint_path=checkpoint_path,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
