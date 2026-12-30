"""Zero-dependency stdlib HTTP + SSE web server & dark-mode standalone HTML UI for `polyglot-llm chat --web`.

Endpoints:
  - `GET /`                 : Standalone dark-mode single-page HTML/CSS/JS chat interface.
  - `GET /health`           : JSON model metadata, context length, and server status.
  - `POST /chat/completions`: Server-Sent Events (`text/event-stream`) token + calculator stream.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

from polyglot.llm.chat import LLMChatEngine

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
    --border: #243047;
    --text: #e5e7eb;
    --muted: #94a3b8;
    --accent: #6366f1;
    --accent-hover: #818cf8;
    --user-bg: #1e293b;
    --asst-bg: #111827;
    --calc-bg: #0f2922;
    --calc-border: #10b981;
    --calc-text: #6ee7b7;
    --code-bg: #070a10;
    --danger: #ef4444;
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
    grid-template-columns: 290px 1fr;
    height: 100vh;
    overflow: hidden;
  }
  @media (max-width: 840px) {
    .layout { grid-template-columns: 1fr; }
    .sidebar { display: none; }
  }
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 18px 16px;
    display: flex;
    flex-direction: column;
    gap: 15px;
    overflow-y: auto;
  }
  .brand {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  .brand-logo {
    width: 32px; height: 32px; border-radius: 9px;
    background: linear-gradient(135deg, #6366f1, #10b981);
    display: grid; place-items: center;
    font-weight: 800; color: #fff; font-size: 15px;
  }
  .brand-title { font-weight: 700; font-size: 15px; letter-spacing: 0.2px; }
  .brand-sub { font-size: 11.5px; color: var(--muted); }
  .meta-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 12px;
    color: var(--muted);
    display: grid;
    gap: 4px;
  }
  .meta-card strong { color: var(--text); font-weight: 600; }
  .control-group { display: flex; flex-direction: column; gap: 5px; }
  .control-label {
    display: flex; justify-content: space-between;
    font-size: 12px; color: var(--muted); font-weight: 500;
  }
  .control-label span.val { color: var(--text); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  input[type="number"], textarea {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 9px;
    font-size: 13px;
    font-family: inherit;
  }
  textarea { resize: vertical; min-height: 68px; }
  input:focus, textarea:focus { outline: 1px solid var(--accent); border-color: var(--accent); }
  .btn-row { display: flex; gap: 8px; }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 600;
    background: var(--panel-2);
    color: var(--text);
    transition: background 0.14s, border-color 0.14s;
  }
  button:hover { border-color: var(--accent); }
  button.primary {
    background: var(--accent); border-color: var(--accent); color: #fff;
  }
  button.primary:hover { background: var(--accent-hover); }
  button.danger { border-color: #7f1d1d; color: #fca5a5; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .main {
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  .topbar {
    height: 54px;
    border-bottom: 1px solid var(--border);
    padding: 0 20px;
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(17, 24, 39, 0.78);
    backdrop-filter: blur(8px);
  }
  .badges { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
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
  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 22px 20px 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .empty-state {
    margin: auto;
    max-width: 600px;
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
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; color: var(--muted); margin-bottom: 6px; font-weight: 600;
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
    padding: 12px 20px 16px;
    background: var(--panel);
  }
  .composer {
    max-width: 820px; margin: 0 auto;
    display: flex; gap: 10px; align-items: flex-end;
  }
  .composer textarea {
    flex: 1; min-height: 44px; max-height: 160px;
    padding: 10px 12px; border-radius: 10px; font-size: 14px;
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
      <button id="newChatBtn" style="flex:1">New Chat</button>
      <button id="retryBtn" style="flex:1">Retry</button>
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

  <main class="main">
    <header class="topbar">
      <div class="badges">
        <span class="badge" id="topArchBadge">Polyglot-LLM</span>
        <span class="badge" id="ctxBadge">ctx: 0 / 1024</span>
      </div>
      <div class="badges">
        <span class="badge speed" id="speedBadge">ready</span>
      </div>
    </header>

    <section class="messages" id="messagesEl">
      <div class="empty-state" id="emptyState">
        <h2>Polyglot Causal LLM</h2>
        <div>KV-cached streaming inference with inline AST-verified Python calculator tool calls.</div>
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
        <button id="stopBtn" class="danger" style="display:none">Stop</button>
        <button id="sendBtn" class="primary">Send</button>
      </div>
    </footer>
  </main>
</div>

<script>
const state = {
  history: [],
  maxSeqLen: 1024,
  streaming: false,
  aborter: null,
};

const messagesEl = document.getElementById("messagesEl");
const emptyState = document.getElementById("emptyState");
const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");
const newChatBtn = document.getElementById("newChatBtn");
const retryBtn = document.getElementById("retryBtn");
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

tempInput.addEventListener("input", () => {
  tempVal.textContent = Number(tempInput.value).toFixed(2);
});

async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const m = data.model || {};
    state.maxSeqLen = m.max_seq_len || 1024;
    document.getElementById("metaCkpt").textContent = m.checkpoint || "loaded";
    document.getElementById("metaArch").textContent = m.arch_summary || "CausalTransformer";
    document.getElementById("metaDevice").textContent = `step ${m.step ?? 0} · ${m.device || "cpu"} (${m.precision || "fp32"})`;
    document.getElementById("topArchBadge").textContent = m.arch_summary || "Polyglot-LLM";
    ctxBadge.textContent = `ctx: 0 / ${state.maxSeqLen}`;
    if (m.default_temperature !== undefined) {
      tempInput.value = m.default_temperature;
      tempVal.textContent = Number(m.default_temperature).toFixed(2);
    }
    if (m.default_top_k !== undefined) topKInput.value = m.default_top_k;
    if (m.default_max_new_tokens !== undefined) maxTokensInput.value = m.default_max_new_tokens;
    if (m.default_system) systemInput.value = m.default_system;
  } catch (err) {
    speedBadge.textContent = "offline";
  }
}

function appendMessageBox(role, headerRight = "") {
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
  if (state.streaming) return;
  const userText = (textOverride !== null ? textOverride : promptInput.value).trim();
  if (!userText) return;
  if (textOverride === null) promptInput.value = "";

  state.history.push({ role: "user", content: userText });
  const userBox = appendMessageBox("user");
  userBox.querySelector(".msg-body").innerHTML = renderMarkdownText(userText);

  const asstBox = appendMessageBox("assistant", "streaming...");
  const bodyEl = asstBox.querySelector(".msg-body");
  const statEl = asstBox.querySelector(".msg-stat");

  const segments = [];
  state.streaming = true;
  sendBtn.disabled = true;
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
          statEl.textContent = `${evt.tokens || 0} tok · ${tps} tok/s`;
        }
        bodyEl.innerHTML = renderSegments(segments);
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }
    }

    const hasTool = Array.isArray(finalParts) && finalParts.some(p => p.type !== "text");
    state.history.push({
      role: "assistant",
      content: hasTool ? finalParts : plainTextAccum,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      statEl.textContent = "stopped";
      state.history.push({ role: "assistant", content: plainTextAccum || "(stopped)" });
    } else {
      bodyEl.innerHTML = `<span style="color:#f87171">Error: ${escHtml(err.message)}</span>`;
      state.history.pop();
    }
  } finally {
    state.streaming = false;
    state.aborter = null;
    sendBtn.disabled = false;
    stopBtn.style.display = "none";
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
  messagesEl.innerHTML = "";
  if (emptyState) {
    emptyState.style.display = "block";
    messagesEl.appendChild(emptyState);
  }
  ctxBadge.textContent = `ctx: 0 / ${state.maxSeqLen}`;
});
retryBtn.addEventListener("click", () => {
  if (state.streaming || state.history.length < 2) return;
  const last = state.history[state.history.length - 1];
  const prev = state.history[state.history.length - 2];
  if (last.role === "assistant" && prev.role === "user") {
    state.history.pop();
    state.history.pop();
    const cards = messagesEl.querySelectorAll(".msg");
    if (cards.length >= 2) {
      cards[cards.length - 1].remove();
      cards[cards.length - 2].remove();
    }
    sendPrompt(prev.content);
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
    """Typed `ThreadingHTTPServer` carrying the `LLMChatEngine`, lock, and model metadata."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        engine: LLMChatEngine,
        model_info: dict[str, Any],
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.engine: LLMChatEngine = engine
        self.model_info: dict[str, Any] = dict(model_info)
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
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": self.chat_server.model_info,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/chat/completions":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_len = 0
        if content_len <= 0 or content_len > 4 * 1024 * 1024:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid or missing request body."},
            )
            return

        try:
            raw_body = self.rfile.read(content_len)
            req = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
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


def create_chat_http_server(
    engine: LLMChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_info: dict[str, Any] | None = None,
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
    )


def serve_chat_web(
    engine: LLMChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_info: dict[str, Any] | None = None,
) -> None:
    """Run the blocking `ThreadingHTTPServer` loop until `KeyboardInterrupt`."""
    server = create_chat_http_server(
        engine,
        host=host,
        port=port,
        model_info=model_info,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
