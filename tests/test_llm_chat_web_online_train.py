"""CPU-only unit tests for Interactive Horizon-Free Online Chat Training & Session JSON UI.

Covers:
  1. `GET /` standalone HTML hooks (`Train!`, `Undo`, `Save .pt`, `Copy JSON`,
     `Paste / Edit JSON`, `Save .json`, `Load .json`, inline message `Edit`/`Delete`) +
     JavaScript syntax & JSON schema round-trip (`polyglot_chat_v1`, `{"messages": [...]}`,
     bare `[...]` arrays, and calculator `<|python_start|>` tool tags).
  2. Lazy `ChatOnlineTrainer` warmstart (zero optimizer load until first `POST /chat/train`),
     exact Carnot Phase-2 LR derivation, `loss_after < loss_before` on multi-turn + calculator
     conversations, `train_all_tokens` toggle, `"live"` vs `"ema"` weight sync, in-place
     `nn.Parameter` object identity preservation, and post-train `stream_reply` + static decode.
  3. `POST /chat/undo` bit-exact (`torch.equal`) weight and loss restoration (depth-1 bounded).
  4. `POST /chat/save_checkpoint` atomic resumable export into `<orig_run>_interactive/`
     without touching the source `.pt` checkpoint, plus filename traversal sanitization.
  5. `chat_cmd` calling `configure_cuda_performance(resolved_dev)` immediately after `resolve_device`.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Any
import urllib.error
import urllib.request

import pytest
import torch
from typer.testing import CliRunner

from polyglot.config import OptimConfig
from polyglot.llm.chat import LLMChatEngine
from polyglot.llm.chat_train import ChatOnlineTrainer, compute_carnot_multipliers
from polyglot.llm.chat_web import CHAT_WEB_HTML, ChatHTTPServer, create_chat_http_server
from polyglot.llm.checkpoint import load_llm_checkpoint, save_llm_checkpoint
from polyglot.llm.cli import app
import polyglot.llm.cli as llm_cli_mod
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalTransformer
from polyglot.optim import HybridMuonAdamW


@pytest.fixture(scope="module")
def chat_tokenizer() -> LLMTokenizer:
    return LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)


def _make_tiny_causal_model(tokenizer: LLMTokenizer, *, seed: int = 2026) -> CausalTransformer:
    torch.manual_seed(seed)
    mcfg = LLMModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=128,
    )
    return CausalTransformer(mcfg)


@contextlib.contextmanager
def _running_server(
    engine: LLMChatEngine,
    *,
    checkpoint_path: Path | None = None,
    baseline_checkpoint_path: Path | None = None,
    hot_snapshot_path: Path | None = None,
    train_log_path: Path | None = None,
    model_info: dict[str, Any] | None = None,
) -> Iterator[tuple[str, ChatHTTPServer]]:
    server = create_chat_http_server(
        engine,
        host="127.0.0.1",
        port=0,
        model_info=model_info,
        checkpoint_path=checkpoint_path,
        baseline_checkpoint_path=baseline_checkpoint_path,
        hot_snapshot_path=hot_snapshot_path,
        train_log_path=train_log_path,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _parse_sse_events(raw_sse: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw_sse.split("\n\n"):
        stripped = block.strip()
        if not stripped.startswith("data:"):
            continue
        json_payload = stripped[len("data:") :].strip()
        if json_payload:
            events.append(json.loads(json_payload))
    return events


def _http_post_json(
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        parsed = json.loads(body) if body.strip() else {"error": str(exc)}
        return int(exc.code), parsed


def test_chat_web_html_ui_hooks_and_js_conversation_json_parsers(
    chat_tokenizer: LLMTokenizer,
) -> None:
    model = _make_tiny_causal_model(chat_tokenizer)
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")

    # Backward-compatible 1-arg `create_chat_http_server(engine, port=0)` signature
    with _running_server(engine) as (base_url, server):
        assert server.online_trainer.is_initialized is False

        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200

        for expected_hook in (
            "Horizon-Free Live Train",
            "⚡ Train!",
            "↩ Undo",
            "💾 Save .pt",
            "📋 Copy JSON",
            "📝 Paste / Edit JSON",
            "💾 Save .json",
            "📂 Load .json",
            "Apply Conversation",
            "polyglot_chat_v1",
            "edit-msg-btn",
            "delete-msg-btn",
            "inline-save-btn",
            "Dual-Stream Compare (Orig vs Trained)",
            "Original Baseline (Untrained)",
            "Trained Live (",
            "✓ Active in History",
            "Use Baseline Instead",
            "Logged: 0 steps",
            "📜 Log (.jsonl)",
            "compare_baseline",
            "/chat/completions",
            "/chat/train",
            "/chat/undo",
            "/chat/save_checkpoint",
            "/chat/snapshots",
            "/chat/load_snapshot",
            "Hot Snapshots",
            "hotSnapshotSelect",
            "loadHotSnapshotBtn",
            "🔥 Load Hot",
            "/chat/train_log",
            "/chat/train_log.jsonl",
        ):
            assert expected_hook in html, f"Missing UI hook in CHAT_WEB_HTML: {expected_hook!r}"

        with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert health["status"] == "ok"
            assert health["model"]["online_train_enabled"] is True
            assert health["model"]["train_step_count"] == 0
            assert health["model"]["can_undo"] is False
            assert health["model"]["has_baseline_snapshot"] is False
            assert health["model"]["has_distinct_baseline"] is False
            assert health["model"]["steps_ahead_of_baseline"] == 0
            assert health["model"]["available_snapshots"] == 0
            assert health["has_distinct_baseline"] is False
            assert health["available_snapshots"] == 0
            assert health["model"]["train_log_path"] is None
            assert health["model"]["train_log_entries"] == 0
        # `/health` must not trigger lazy optimizer initialization or baseline duplication
        assert server.online_trainer.is_initialized is False
        assert server.online_trainer.has_baseline_snapshot is False

    # Validate embedded JavaScript syntax & JSON schema parser functions via Node if present
    node_bin = shutil.which("node")
    if node_bin is not None:
        script_match = re.search(r"<script>([\s\S]*?)</script>", CHAT_WEB_HTML)
        assert script_match is not None
        js_code = script_match.group(1)
        harness = f"""
const dummyEl = () => ({{
  textContent: "",
  value: "",
  innerHTML: "",
  style: {{}},
  classList: {{ add() {{}}, remove() {{}}, contains() {{ return false; }} }},
  addEventListener() {{}},
  querySelectorAll() {{ return []; }},
  querySelector() {{ return dummyEl(); }},
  appendChild() {{}},
  setAttribute() {{}},
  getAttribute() {{ return ""; }},
  focus() {{}},
  select() {{}},
}});
globalThis.document = {{
  getElementById: () => dummyEl(),
  querySelectorAll: () => [],
  createElement: () => dummyEl(),
  body: dummyEl(),
}};
globalThis.fetch = async () => ({{ json: async () => ({{ status: "ok", model: {{}} }}) }});
globalThis.navigator = {{ clipboard: {{ writeText: async () => {{}} }} }};

{js_code}

// 1. Test full polyglot_chat_v1 schema
const c1 = parseConversationPayload(JSON.stringify({{
  format: "polyglot_chat_v1",
  system: "Be concise.",
  messages: [
    {{ role: "user", content: "2 + 3?" }},
    {{ role: "assistant", content: [
      {{ type: "python", text: "2+3" }},
      {{ type: "python_output", text: "5" }},
      {{ type: "text", text: "It is 5." }}
    ]}}
  ]
}}));
if (c1.system !== "Be concise." || c1.messages.length !== 2) throw new Error("c1 failed");

// 2. Test bare {{"messages": [...]}}
const c2 = parseConversationPayload(JSON.stringify({{
  messages: [{{ role: "user", content: "Hi" }}, {{ role: "assistant", content: "Hello!" }}]
}}));
if (c2.messages.length !== 2 || c2.messages[1].content !== "Hello!") throw new Error("c2 failed");

// 3. Test bare JSON array [...] + inline tool-tag roundtrip
const c3 = parseConversationPayload(JSON.stringify([
  {{ role: "system", content: "Sys" }},
  {{ role: "user", content: "Calc" }},
  {{ role: "assistant", content: "Let us compute <|python_start|>6*7<|python_end|><|output_start|>42<|output_end|> = 42." }}
]));
if (c3.system !== "Sys" || !Array.isArray(c3.messages[1].content)) throw new Error("c3 failed");
const editable = contentToEditableText(c3.messages[1].content);
if (!editable.includes("<|python_start|>6*7<|python_end|>")) throw new Error("editable failed");
const reparsed = editableTextToContent("assistant", editable);
if (!Array.isArray(reparsed) || reparsed.length !== 4) throw new Error("reparsed failed");

// 4. Test Dual-Stream toggle, divergence detector, and clean history JSON export with _dual metadata
setCompareBaseline(true, {{ fromUser: true }});
if (!state.compareBaseline || !state.userToggledCompare) throw new Error("setCompareBaseline ON failed");
const divDiff = computeDivergenceInfo("Answer: 12", "Answer: 42");
if (divDiff.identical || divDiff.diffIdx !== 8) throw new Error("computeDivergenceInfo diff failed");
const divSame = computeDivergenceInfo("Same reply", "Same reply");
if (!divSame.identical || divSame.diffIdx !== -1) throw new Error("computeDivergenceInfo same failed");

state.history = [
  {{ role: "user", content: "Secret?" }},
  {{
    role: "assistant",
    content: "Trained answer",
    _stat: "5 tok · 50.0 tok/s",
    _dual: {{
      activeLane: "trained",
      seed: 99,
      baseline: {{ content: "Original answer", stat: "5 tok" }},
      trained: {{ content: "Trained answer", stat: "5 tok" }},
    }},
  }},
];
const exported1 = exportConversationObject();
if (exported1.messages[1]._dual !== undefined || exported1.messages[1].content !== "Trained answer") {{
  throw new Error("exportConversationObject leaked _dual or wrong content");
}}
// Simulate 'Use Baseline Instead' swap
state.history[1]._dual.activeLane = "baseline";
state.history[1].content = cloneMessageContent(state.history[1]._dual.baseline.content);
const exported2 = exportConversationObject();
if (exported2.messages[1].content !== "Original answer") {{
  throw new Error("Use Baseline Instead failed to update exported history");
}}

// 5. Test Dual-Stream baseline vs hot-snapshot column titles
if (formatBaselineColTitle(100) !== "Original Baseline (step 100)") {{
  throw new Error("formatBaselineColTitle(100) mismatch");
}}
if (formatBaselineColTitle(0) !== "Original Baseline (Untrained)") {{
  throw new Error("formatBaselineColTitle(0) mismatch");
}}
if (formatTrainedColTitle(116, 16) !== "Trained Live (step 116 · +16 steps)") {{
  throw new Error("formatTrainedColTitle(116, 16) mismatch");
}}
"""
        proc = subprocess.run(
            [node_bin, "-e", harness],
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        assert proc.returncode == 0, f"Embedded JS check failed:\n{proc.stderr}"


def test_online_train_undo_save_checkpoint_and_stream_continuity(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)

    # Build a synthetic Carnot + EquiMuon + NorMuon + Subspace-Torch + EMA Belay checkpoint
    base_model = _make_tiny_causal_model(chat_tokenizer, seed=77)
    cfg = PolyglotLLMConfig(
        model=base_model.cfg,
        data=LLMDataConfig(
            tokenizer_dir=str(tok_dir),
            sft_cache_dir=str(tmp_path / "sft_cache"),
            seq_len=128,
            buffer_size=8,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.012,
            adamw_lr=0.0012,
            muon_ns_steps=5,
            muon_normuon=True,
            muon_beta2=0.95,
            muon_equipartition=True,
            muon_subspace_torch=True,
            muon_torch_beta=0.995,
            muon_torch_trace_norm=True,
            muon_torch_alpha=0.55,
            muon_torch_normalize_rms=True,
            muon_torch_carnot_coupled=True,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(
            phase="sft",
            output_dir=str(tmp_path / "sft_source_run"),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            device_batch_size=2,
            grad_accum_steps=1,
            ema_shadow_decay=0.98,
            ema_elastic_pull=0.02,
            homeostatic_muon_norm=-1.10,
            homeostatic_adamw_norm=-1.20,
            homeostatic_wd_gain=0.25,
            carnot_control=True,
            carnot_muon_knee_mult=1.0,
            carnot_muon_phase2_power=0.70,
            carnot_adamw_phase2_power=0.70,
        ),
    )

    # Populate real optimizer state buffers before saving source checkpoint
    seed_opt = HybridMuonAdamW(base_model, cfg.optim, compile_muon=False)
    x_seed = torch.randint(0, 400, (2, 24))
    y_seed = torch.randint(0, 400, (2, 24))
    out_seed = base_model(x_seed, labels=y_seed)
    assert out_seed.loss is not None
    out_seed.loss.backward()
    seed_opt.step()
    seed_opt.zero_grad(set_to_none=True)

    carnot_c = 0.08
    source_ckpt = tmp_path / "sft_source_run" / "best.pt"
    ema_list = [p.detach().float().clone() for p in base_model.parameters() if p.requires_grad]
    save_llm_checkpoint(
        source_ckpt,
        model=base_model,
        cfg=cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        optimizer=seed_opt,
        live_model_state_dict=base_model.state_dict(),
        ema_shadow_fp32=ema_list,
        trainer_state={
            "carnot_state_c": carnot_c,
            "homeo_muon_cap": 12.0,
            "homeo_adamw_cap": 200.0,
        },
        step=500,
        tokens_seen=16_384_000,
        metrics={"carnot_c": carnot_c},
    )
    source_bytes_before = source_ckpt.read_bytes()
    source_sha_before = hashlib.sha256(source_bytes_before).hexdigest()
    source_mtime_before = source_ckpt.stat().st_mtime_ns

    # Load served model identically to `polyglot-llm chat --web` (`include_optimizer=False`)
    served_model, _, _ = load_llm_checkpoint(
        source_ckpt,
        device="cpu",
        include_optimizer=False,
    )
    # Enable static-buffer decode path (`compile_decode=True`) to verify in-place mutation compatibility
    engine = LLMChatEngine(
        served_model,
        chat_tokenizer,
        device="cpu",
        compile_decode=True,
    )

    param_ids_before = [id(p) for p in engine.model.parameters()]
    pre_train_weights = {
        k: v.detach().clone() for k, v in engine.model.state_dict().items()
    }

    conversation = [
        {"role": "user", "content": "Compute 14 * 3 and state the secret project codename."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me calculate: "},
                {"type": "python", "text": "14 * 3"},
                {"type": "python_output", "text": "42"},
                {"type": "text", "text": " equals 42, and the codename is Borealis-9."},
            ],
        },
        {"role": "user", "content": "Repeat just the codename."},
        {"role": "assistant", "content": "Borealis-9."},
    ]

    with _running_server(
        engine,
        checkpoint_path=source_ckpt,
        model_info={"checkpoint": "sft_source_run/best.pt", "step": 500},
    ) as (base_url, server):
        # 0. Verify lazy warmstart: optimizer NOT loaded yet!
        assert server.online_trainer.is_initialized is False

        # Undo before any training returns HTTP 400
        undo_early_code, undo_early_body = _http_post_json(f"{base_url}/chat/undo", {})
        assert undo_early_code == 400
        assert "undo" in undo_early_body["error"].lower()

        # User-only conversation with `train_all_tokens=False` returns HTTP 400 without initializing
        bad_code, bad_body = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": [{"role": "user", "content": "Only a user prompt"}],
                "steps": 1,
            },
        )
        assert bad_code == 400
        assert "assistant reply" in bad_body["error"]
        assert server.online_trainer.is_initialized is False

        # Out-of-range steps / lr_scale / weight_sync return HTTP 400
        for invalid_payload in (
            {"messages": conversation, "steps": 0},
            {"messages": conversation, "steps": 17},
            {"messages": conversation, "lr_scale": 0.01},
            {"messages": conversation, "lr_scale": 9.0},
            {"messages": conversation, "weight_sync": "bad_mode"},
        ):
            inv_code, _ = _http_post_json(f"{base_url}/chat/train", invalid_payload)
            assert inv_code == 400

        # 1. Execute 3-step Horizon-Free Online Training (`POST /chat/train`)
        code, train_res = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": conversation,
                "system": "You are Polyglot.",
                "steps": 3,
                "lr_scale": 1.5,
                "train_all_tokens": False,
                "weight_sync": "live",
            },
        )
        assert code == 200, train_res
        assert server.online_trainer.is_initialized is True
        assert server.online_trainer.warmstarted_optimizer is True
        assert train_res["status"] == "ok"
        assert train_res["loss_after"] < train_res["loss_before"]
        assert train_res["bpb_after"] < train_res["bpb_before"]
        assert train_res["grad_norm"] > 0.0
        assert train_res["supervised_tokens"] > 0
        assert train_res["total_tokens"] > train_res["supervised_tokens"]
        assert train_res["train_step_count"] == 3
        assert train_res["effective_step"] == 503
        assert train_res["can_undo"] is True
        assert train_res["elapsed_ms"] >= 0.0

        # Verify exact Carnot LR multiplier * lr_scale
        m_muon, m_adamw = compute_carnot_multipliers(cfg, carnot_c)
        assert train_res["lr_muon_eff"] == pytest.approx(0.012 * m_muon * 1.5, rel=1e-5)
        assert train_res["lr_adamw_eff"] == pytest.approx(0.0012 * m_adamw * 1.5, rel=1e-5)

        # Verify `nn.Parameter` object identity & tied embeddings & `eval()` restoration
        assert engine.model.training is False
        assert [id(p) for p in engine.model.parameters()] == param_ids_before
        assert engine.model.lm_head.weight is engine.model.token_embedding.weight
        assert any(
            not torch.equal(v, pre_train_weights[k])
            for k, v in engine.model.state_dict().items()
        )

        # Verify `engine.stream_reply` & `/chat/completions` work cleanly right after training
        stream_chunks = list(
            engine.stream_reply(
                [*conversation, {"role": "user", "content": "And the number?"}],
                temperature=0.0,
                max_new_tokens=6,
            )
        )
        assert stream_chunks[-1]["kind"] == "done"

        sse_req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(
                {
                    "messages": [*conversation, {"role": "user", "content": "Hi again!"}],
                    "temperature": 0.0,
                    "max_new_tokens": 5,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(sse_req, timeout=10.0) as sse_resp:
            assert sse_resp.status == 200
            raw_sse = sse_resp.read().decode("utf-8")
        assert '"kind": "done"' in raw_sse

        # 2. `POST /chat/undo` restores bit-exact pre-train weights (`torch.equal`) & pre-train loss
        undo_code, undo_res = _http_post_json(
            f"{base_url}/chat/undo",
            {
                "messages": conversation,
                "system": "You are Polyglot.",
                "train_all_tokens": False,
            },
        )
        assert undo_code == 200, undo_res
        assert undo_res["undone"] is True
        assert undo_res["can_undo"] is False
        assert undo_res["train_step_count"] == 0
        assert undo_res["effective_step"] == 500
        assert undo_res["restored_loss"] == pytest.approx(train_res["loss_before"], abs=1e-6)
        assert [id(p) for p in engine.model.parameters()] == param_ids_before
        for k, v in engine.model.state_dict().items():
            assert torch.equal(v, pre_train_weights[k]), f"Undo weight mismatch on {k}"

        # Second undo is rejected cleanly (bounded depth-1 snapshot)
        undo2_code, _ = _http_post_json(f"{base_url}/chat/undo", {})
        assert undo2_code == 400

        # 3. Test `train_all_tokens=True` (works even on user-only prompt!) & `weight_sync="ema"`
        all_tok_code, all_tok_res = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": [{"role": "user", "content": "Raw base completion text segment."}],
                "steps": 1,
                "lr_scale": 1.0,
                "train_all_tokens": True,
                "weight_sync": "ema",
            },
        )
        assert all_tok_code == 200, all_tok_res
        assert all_tok_res["loss_after"] < all_tok_res["loss_before"]
        assert all_tok_res["weight_sync"] == "ema"
        assert all_tok_res["train_step_count"] == 1

        # Train 1 more step on full conversation in live mode before saving checkpoint
        live2_code, live2_res = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": conversation,
                "steps": 1,
                "lr_scale": 1.0,
                "weight_sync": "live",
            },
        )
        assert live2_code == 200, live2_res
        assert live2_res["loss_after"] < live2_res["loss_before"]
        assert live2_res["train_step_count"] == 2
        assert live2_res["effective_step"] == 502

        trained_state = {
            k: v.detach().clone() for k, v in engine.model.state_dict().items()
        }

        # 4. `POST /chat/save_checkpoint` writes atomic resumable `.pt` under `<orig_run>_interactive/`
        save_code, save_res = _http_post_json(f"{base_url}/chat/save_checkpoint", {})
        assert save_code == 200, save_res
        saved_path = Path(save_res["path"])
        expected_dir = tmp_path / "sft_source_run_interactive"
        assert saved_path.parent == expected_dir
        assert saved_path.name == "chat_train_step_502.pt"
        assert saved_path.is_file()
        assert (expected_dir / "config.yaml").is_file()

        # Custom filename with traversal characters is sanitized inside `<orig_run>_interactive/`
        custom_code, custom_res = _http_post_json(
            f"{base_url}/chat/save_checkpoint",
            {"filename": "../../evil/../curated_v1.pt"},
        )
        assert custom_code == 200, custom_res
        custom_path = Path(custom_res["path"])
        assert custom_path.parent == expected_dir
        assert custom_path.name == "curated_v1.pt"
        assert custom_path.is_file()

        # Original source `.pt` checkpoint must remain 100% untouched!
        assert source_ckpt.stat().st_mtime_ns == source_mtime_before
        assert hashlib.sha256(source_ckpt.read_bytes()).hexdigest() == source_sha_before

        # Reload saved interactive checkpoint with `include_optimizer=True` to verify full resumability
        reloaded_model, reloaded_cfg, reloaded_meta = load_llm_checkpoint(
            saved_path,
            device="cpu",
            include_optimizer=True,
        )
        assert reloaded_meta["step"] == 502
        assert reloaded_cfg.model.d_model == 64
        assert isinstance(reloaded_meta["optimizer_state_dict"], dict)
        assert isinstance(reloaded_meta["live_model_state_dict"], dict)
        assert isinstance(reloaded_meta["ema_shadow_fp32"], list)
        assert reloaded_meta["trainer_state"]["interactive_train_steps"] == 2
        for k, v in reloaded_model.state_dict().items():
            assert torch.equal(v, trained_state[k]), f"Saved ckpt mismatch on {k}"


def test_in_memory_online_trainer_without_checkpoint_file(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Run inside an isolated empty working directory to guarantee zero stray files in CWD
    empty_cwd = tmp_path / "isolated_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    model = _make_tiny_causal_model(chat_tokenizer, seed=99)
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")
    trainer = ChatOnlineTrainer(engine, checkpoint_path=None)
    assert trainer.train_log_path is None
    trainer.ensure_initialized()
    assert trainer.cfg is not None
    trainer.cfg.training.output_dir = str(tmp_path / "mem_chat")

    conv = [
        {"role": "user", "content": "Hej! Hvad hedder du?"},
        {"role": "assistant", "content": "Jeg hedder Polyglot!"},
    ]
    res = trainer.train_conversation(conv, steps=2, lr_scale=1.0, conversation_id="mem_c1")
    assert res["loss_after"] < res["loss_before"]
    assert res["train_step_count"] == 2
    assert res["train_log_path"] is None
    assert res["train_log_entries"] == 1

    saved = trainer.save_checkpoint(conversation_id="mem_c1")
    assert Path(saved["path"]).parent == tmp_path / "mem_chat_interactive"
    assert Path(saved["path"]).is_file()
    assert saved["train_log_entries"] == 2

    # In-memory ledger stores all events without creating any stray files in CWD
    assert list(empty_cwd.iterdir()) == []
    log_bundle = trainer.get_train_log()
    assert log_bundle["train_log_path"] is None
    assert log_bundle["count"] == 2
    assert [e["event"] for e in log_bundle["entries"]] == ["train", "save_checkpoint"]
    assert log_bundle["entries"][0]["messages"] == conv


def test_online_train_jsonl_ledger_endpoints_persistence_and_cli_flag(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)
    model = _make_tiny_causal_model(chat_tokenizer, seed=314)
    cfg = PolyglotLLMConfig(
        model=model.cfg,
        data=LLMDataConfig(tokenizer_dir=str(tok_dir), seq_len=128, buffer_size=8),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.01,
            adamw_lr=0.001,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(device="cpu", precision="fp32", compile=False),
    )
    source_ckpt = tmp_path / "checkpoints_llm" / "sft_ledger_run" / "best.pt"
    save_llm_checkpoint(
        source_ckpt,
        model=model,
        cfg=cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        step=250,
    )

    expected_interactive_dir = tmp_path / "checkpoints_llm" / "sft_ledger_run_interactive"
    expected_log_path = expected_interactive_dir / "online_train_log.jsonl"

    served_model, _, _ = load_llm_checkpoint(
        source_ckpt,
        device="cpu",
        include_optimizer=False,
    )
    engine = LLMChatEngine(served_model, chat_tokenizer, device="cpu")

    curriculum_conv = [
        {"role": "user", "content": "What is 9 * 8 and our lab motto?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Computing "},
                {"type": "python", "text": "9 * 8"},
                {"type": "python_output", "text": "72"},
                {"type": "text", "text": " -> 72. Motto: Zero HARKing."},
            ],
        },
    ]

    with _running_server(engine, checkpoint_path=source_ckpt) as (base_url, server):
        assert server.online_trainer.train_log_path == expected_log_path
        # Lazy directory creation: parent dir is NOT created until first write!
        assert not expected_interactive_dir.exists()

        with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
            h0 = json.loads(resp.read().decode("utf-8"))
        assert h0["model"]["train_log_path"] == str(expected_log_path)
        assert h0["model"]["train_log_entries"] == 0

        with urllib.request.urlopen(f"{base_url}/chat/train_log", timeout=5.0) as resp:
            empty_log = json.loads(resp.read().decode("utf-8"))
        assert empty_log["count"] == 0
        assert empty_log["entries"] == []
        assert not expected_log_path.exists()

        with urllib.request.urlopen(f"{base_url}/chat/train_log.jsonl", timeout=5.0) as resp:
            assert resp.status == 200
            assert "application/x-ndjson" in resp.headers.get("Content-Type", "")
            assert 'filename="online_train_log.jsonl"' in resp.headers.get(
                "Content-Disposition", ""
            )
            assert resp.read() == b""

        # 1. Train event
        c1, r1 = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": curriculum_conv,
                "system": "Strict scientific assistant.",
                "steps": 2,
                "lr_scale": 1.25,
                "train_all_tokens": False,
                "weight_sync": "live",
                "conversation_id": "conv_alpha",
            },
        )
        assert c1 == 200, r1
        assert r1["train_log_path"] == str(expected_log_path)
        assert r1["train_log_entries"] == 1
        assert expected_log_path.is_file()

        # 2. Undo event
        c2, r2 = _http_post_json(
            f"{base_url}/chat/undo",
            {"messages": curriculum_conv, "conversation_id": "conv_alpha"},
        )
        assert c2 == 200, r2
        assert r2["train_log_entries"] == 2
        assert r2["reverted_to_train_step_count"] == 0

        # 3. Second Train event
        c3, r3 = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": curriculum_conv,
                "system": "Strict scientific assistant.",
                "steps": 1,
                "lr_scale": 1.0,
                "train_all_tokens": True,
                "weight_sync": "ema",
                "conversation_id": "conv_beta",
            },
        )
        assert c3 == 200, r3
        assert r3["train_log_entries"] == 3

        # 4. Save checkpoint event
        c4, r4 = _http_post_json(
            f"{base_url}/chat/save_checkpoint",
            {"filename": "curriculum_v1", "conversation_id": "conv_beta"},
        )
        assert c4 == 200, r4
        assert r4["train_log_entries"] == 4

        # Verify on-disk JSONL lines & HTTP endpoints (`GET /chat/train_log` + `GET /chat/train_log.jsonl`)
        disk_bytes = expected_log_path.read_bytes()
        disk_lines = [
            json.loads(ln)
            for ln in disk_bytes.decode("utf-8").splitlines()
            if ln.strip()
        ]
        assert len(disk_lines) == 4
        assert [e["event"] for e in disk_lines] == [
            "train",
            "undo",
            "train",
            "save_checkpoint",
        ]

        ev_train = disk_lines[0]
        for req_key in (
            "timestamp_utc",
            "session_id",
            "source_checkpoint",
            "train_step_count",
            "steps",
            "lr_scale",
            "lr_muon_eff",
            "lr_adamw_eff",
            "train_all_tokens",
            "weight_sync",
            "supervised_tokens",
            "total_tokens",
            "loss_before",
            "bpb_before",
            "loss_after",
            "bpb_after",
            "delta_loss",
            "delta_bpb",
            "grad_norm",
            "elapsed_ms",
            "system",
            "messages",
        ):
            assert req_key in ev_train, f"Missing {req_key} in train log event"
        assert ev_train["session_id"].endswith(":conv_alpha")
        assert ev_train["source_checkpoint"] == str(source_ckpt)
        assert ev_train["train_step_count"] == 2
        assert ev_train["steps"] == 2
        assert ev_train["lr_scale"] == pytest.approx(1.25)
        assert ev_train["delta_loss"] == pytest.approx(
            ev_train["loss_after"] - ev_train["loss_before"], abs=1e-5
        )
        assert ev_train["delta_bpb"] == pytest.approx(
            ev_train["bpb_after"] - ev_train["bpb_before"], abs=1e-5
        )
        assert ev_train["system"] == "Strict scientific assistant."
        assert ev_train["messages"] == curriculum_conv

        ev_undo = disk_lines[1]
        assert ev_undo["session_id"].endswith(":conv_alpha")
        assert ev_undo["reverted_to_train_step_count"] == 0
        assert ev_undo["source_checkpoint"] == str(source_ckpt)
        assert "timestamp_utc" in ev_undo

        ev_save = disk_lines[3]
        assert ev_save["session_id"].endswith(":conv_beta")
        assert ev_save["saved_path"] == r4["path"]
        assert ev_save["train_step_count"] == 1
        assert ev_save["source_checkpoint"] == str(source_ckpt)

        with urllib.request.urlopen(f"{base_url}/chat/train_log", timeout=5.0) as resp:
            api_log = json.loads(resp.read().decode("utf-8"))
        assert api_log["count"] == 4
        assert api_log["train_events"] == 2
        assert api_log["entries"] == disk_lines

        with urllib.request.urlopen(f"{base_url}/chat/train_log?limit=2", timeout=5.0) as resp:
            tail_log = json.loads(resp.read().decode("utf-8"))
        assert tail_log["count"] == 4
        assert tail_log["entries"] == disk_lines[-2:]

        with urllib.request.urlopen(f"{base_url}/chat/train_log.jsonl", timeout=5.0) as resp:
            raw_dl = resp.read()
        assert raw_dl == disk_bytes

    # Booting a fresh server on the same checkpoint preserves existing JSONL entries (append-only!)
    engine2 = LLMChatEngine(_make_tiny_causal_model(chat_tokenizer, seed=314), chat_tokenizer, device="cpu")
    with _running_server(engine2, checkpoint_path=source_ckpt) as (base_url2, _):
        with urllib.request.urlopen(f"{base_url2}/health", timeout=5.0) as resp:
            h_reopen = json.loads(resp.read().decode("utf-8"))
        assert h_reopen["model"]["train_log_entries"] == 4

    # Custom `--train-log` override via `create_chat_http_server` & CLI `--help`
    custom_log_file = tmp_path / "custom_logs" / "my_session.jsonl"
    with _running_server(
        engine2,
        checkpoint_path=source_ckpt,
        train_log_path=custom_log_file,
    ) as (base_url3, _):
        c_custom, r_custom = _http_post_json(
            f"{base_url3}/chat/train",
            {"messages": curriculum_conv, "steps": 1},
        )
        assert c_custom == 200
        assert r_custom["train_log_path"] == str(custom_log_file)
        assert custom_log_file.is_file()

    runner = CliRunner()
    help_res = runner.invoke(app, ["chat", "--help"])
    assert help_res.exit_code == 0
    assert "--train-log" in help_res.output


def test_dual_stream_compare_baseline_vs_trained_matched_seed_and_lockstep_interleaving(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)
    base_model = _make_tiny_causal_model(chat_tokenizer, seed=2027)
    cfg = PolyglotLLMConfig(
        model=base_model.cfg,
        data=LLMDataConfig(tokenizer_dir=str(tok_dir), seq_len=128, buffer_size=8),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.025,
            adamw_lr=0.004,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(device="cpu", precision="fp32", compile=False),
    )
    ckpt_path = tmp_path / "dual_stream_run" / "best.pt"
    save_llm_checkpoint(
        ckpt_path,
        model=base_model,
        cfg=cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        step=100,
    )

    served_model, _, _ = load_llm_checkpoint(
        ckpt_path,
        device="cpu",
        include_optimizer=False,
    )
    engine = LLMChatEngine(
        served_model,
        chat_tokenizer,
        device="cpu",
        compile_decode=True,
    )

    test_prompt = [{"role": "user", "content": "State the secret launch code."}]
    teach_conv = [
        {"role": "user", "content": "State the secret launch code."},
        {"role": "assistant", "content": "The secret launch code is Zephyr-42!"},
    ]

    def _request_sse(
        base_url: str,
        *,
        compare_baseline: bool,
        seed: int | None = 1337,
        temperature: float = 0.85,
        top_k: int = 30,
        max_new_tokens: int = 12,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "messages": test_prompt,
            "temperature": temperature,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
            "compare_baseline": compare_baseline,
        }
        if seed is not None:
            payload["seed"] = seed
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            assert resp.status == 200
            return _parse_sse_events(resp.read().decode("utf-8"))

    with _running_server(engine, checkpoint_path=ckpt_path) as (base_url, server):
        # 1. Zero startup VRAM duplication before first train step
        assert server.online_trainer.has_baseline_snapshot is False

        # Non-boolean compare_baseline is rejected with HTTP 400
        bad_code, _ = _http_post_json(
            f"{base_url}/chat/completions",
            {"messages": test_prompt, "compare_baseline": "yes"},  # type: ignore[dict-item]
        )
        assert bad_code == 400

        # 2. Pre-train dual-stream (`train_step_count == 0`): both lanes share matched seed
        #    and produce 100% identical outputs even under stochastic sampling (T=0.85, top_k=30),
        #    WITHOUT duplicating the model yet!
        pre_events = _request_sse(base_url, compare_baseline=True, seed=1337)
        assert server.online_trainer.has_baseline_snapshot is False
        assert pre_events[-1]["kind"] == "dual_done"
        assert pre_events[-1]["seed"] == 1337
        assert pre_events[-1]["identical"] is True

        pre_lane_seq = [e["lane"] for e in pre_events if "lane" in e]
        # Verify true lockstep round-robin interleaving (alternates baseline, trained, baseline, trained...)
        assert len(pre_lane_seq) >= 4
        assert pre_lane_seq[0] == "baseline"
        assert pre_lane_seq[1] == "trained"
        assert pre_lane_seq[2] == "baseline"
        assert pre_lane_seq[3] == "trained"

        pre_base_done = pre_events[-1]["baseline"]
        pre_live_done = pre_events[-1]["trained"]
        assert pre_base_done["text"] == pre_live_done["text"]
        assert pre_base_done["parts"] == pre_live_done["parts"]

        # Omitted seed (`seed=None`) chooses a single matched per-turn seed across both lanes
        auto_seed_events = _request_sse(base_url, compare_baseline=True, seed=None)
        assert auto_seed_events[-1]["kind"] == "dual_done"
        assert isinstance(auto_seed_events[-1]["seed"], int) and auto_seed_events[-1]["seed"] > 0
        assert auto_seed_events[-1]["identical"] is True

        # 3. Train online on `teach_conv` so live weights update while frozen baseline is snapshotted at W_0
        t_code, t_res = _http_post_json(
            f"{base_url}/chat/train",
            {"messages": teach_conv, "steps": 6, "lr_scale": 2.0},
        )
        assert t_code == 200, t_res
        assert t_res["loss_after"] < t_res["loss_before"]
        assert server.online_trainer.has_baseline_snapshot is True
        assert server.online_trainer.baseline_engine is not None
        assert server.online_trainer.baseline_engine.model is not engine.model
        assert server.online_trainer.baseline_engine.model.training is False
        assert all(
            not p.requires_grad
            for p in server.online_trainer.baseline_engine.model.parameters()
        )

        # 4. Post-train dual-stream under the same seed=1337:
        #    - `baseline` lane MUST match `pre_base_done` bit-for-bit (`==`)!
        #    - `trained` lane MUST diverge (`!=`) to reflect updated weights AND match standalone single-stream!
        post_events = _request_sse(base_url, compare_baseline=True, seed=1337)
        assert post_events[-1]["kind"] == "dual_done"
        assert post_events[-1]["train_step_count"] == 6
        assert post_events[-1]["has_baseline_snapshot"] is True
        post_base_done = post_events[-1]["baseline"]
        post_live_done = post_events[-1]["trained"]

        assert post_base_done["text"] == pre_base_done["text"]
        assert post_base_done["parts"] == pre_base_done["parts"]
        assert post_base_done["tokens"] == pre_base_done["tokens"]

        assert post_live_done["text"] != post_base_done["text"]
        assert post_events[-1]["identical"] is False

        # Compare `trained` lane against standalone single-stream (`compare_baseline=False`) with same seed=1337
        single_events = _request_sse(base_url, compare_baseline=False, seed=1337)
        assert all("lane" not in e for e in single_events)
        single_done = single_events[-1]
        assert single_done["kind"] == "done"
        assert post_live_done["text"] == single_done["text"]
        assert post_live_done["parts"] == single_done["parts"]
        assert post_live_done["tokens"] == single_done["tokens"]

        # 5. Undo back to step 0 -> dual-stream once again produces bit-identical baseline & trained replies!
        u_code, u_res = _http_post_json(f"{base_url}/chat/undo", {})
        assert u_code == 200, u_res
        assert u_res["train_step_count"] == 0
        undo_events = _request_sse(base_url, compare_baseline=True, seed=1337)
        assert undo_events[-1]["identical"] is True
        assert undo_events[-1]["trained"]["text"] == pre_base_done["text"]


def test_dual_stream_explicit_linear_and_calculator_tool_events(
    chat_tokenizer: LLMTokenizer,
) -> None:
    model = _make_tiny_causal_model(chat_tokenizer, seed=515)
    model.configure_compute_dtype(torch.float32, wrap_fp32_linears=True)
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")
    trainer = ChatOnlineTrainer(engine, checkpoint_path=None)
    snap_engine = trainer.ensure_baseline_snapshot()
    assert snap_engine.model is not engine.model
    assert snap_engine.model.compute_dtype == torch.float32
    for (k1, v1), (k2, v2) in zip(
        engine.model.state_dict().items(),
        snap_engine.model.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2 and torch.equal(v1, v2)


def test_chat_cli_calls_configure_cuda_performance_before_checkpoint_load(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)
    model = _make_tiny_causal_model(chat_tokenizer, seed=11)
    cfg = PolyglotLLMConfig(
        model=model.cfg,
        data=LLMDataConfig(tokenizer_dir=str(tok_dir), seq_len=128, buffer_size=8),
        training=LLMTrainingConfig(device="cpu", precision="fp32", compile=False),
    )
    ckpt_path = tmp_path / "cli_run" / "best.pt"
    save_llm_checkpoint(
        ckpt_path,
        model=model,
        cfg=cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        step=10,
    )

    call_order: list[str] = []
    orig_cfg_cuda = llm_cli_mod.configure_cuda_performance
    orig_load_ckpt = llm_cli_mod.load_llm_checkpoint

    def _spy_cfg_cuda(dev: torch.device, **kwargs: Any) -> None:
        call_order.append(f"configure_cuda:{dev}")
        orig_cfg_cuda(dev, **kwargs)

    def _spy_load_ckpt(*args: Any, **kwargs: Any) -> Any:
        call_order.append("load_checkpoint")
        return orig_load_ckpt(*args, **kwargs)

    monkeypatch.setattr(llm_cli_mod, "configure_cuda_performance", _spy_cfg_cuda)
    monkeypatch.setattr(llm_cli_mod, "load_llm_checkpoint", _spy_load_ckpt)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "chat",
            "--checkpoint",
            str(ckpt_path),
            "--device",
            "cpu",
            "--max-new-tokens",
            "3",
            "--prompt",
            "Hello!",
        ],
    )
    assert res.exit_code == 0, res.output
    assert call_order[:2] == ["configure_cuda:cpu", "load_checkpoint"]


def test_hot_snapshot_live_load_dual_stream_and_continued_training(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)
    base_model = _make_tiny_causal_model(chat_tokenizer, seed=4096)
    cfg = PolyglotLLMConfig(
        model=base_model.cfg,
        data=LLMDataConfig(tokenizer_dir=str(tok_dir), seq_len=128, buffer_size=8),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.025,
            adamw_lr=0.004,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(device="cpu", precision="fp32", compile=False),
    )
    base_ckpt = tmp_path / "sft_pr116c_4b9_delimiter_100" / "best.pt"
    save_llm_checkpoint(
        base_ckpt,
        model=base_model,
        cfg=cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        step=100,
    )

    test_prompt = [{"role": "user", "content": "State the vault passphrase."}]
    teach_conv = [
        {"role": "user", "content": "State the vault passphrase."},
        {"role": "assistant", "content": "The vault passphrase is Hyperion-116!"},
    ]

    def _stream_sse(
        base_url: str,
        *,
        compare_baseline: bool,
        seed: int = 4242,
    ) -> list[dict[str, Any]]:
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(
                {
                    "messages": test_prompt,
                    "temperature": 0.8,
                    "top_k": 25,
                    "max_new_tokens": 12,
                    "compare_baseline": compare_baseline,
                    "seed": seed,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            assert resp.status == 200
            return _parse_sse_events(resp.read().decode("utf-8"))

    # --- Phase 1: Train 16 steps on base checkpoint & save hot snapshot (`chat_train_step_116.pt`) ---
    model1, _, _ = load_llm_checkpoint(base_ckpt, device="cpu", include_optimizer=False)
    engine1 = LLMChatEngine(model1, chat_tokenizer, device="cpu", compile_decode=True)

    with _running_server(
        engine1,
        checkpoint_path=base_ckpt,
        model_info={
            "checkpoint": "sft_pr116c_4b9_delimiter_100/best.pt",
            "step": 100,
        },
    ) as (url1, _):
        orig_events = _stream_sse(url1, compare_baseline=False, seed=4242)
        orig_base_done = orig_events[-1]
        assert orig_base_done["kind"] == "done"

        t_code, t_res = _http_post_json(
            f"{url1}/chat/train",
            {"messages": teach_conv, "steps": 16, "lr_scale": 1.8},
        )
        assert t_code == 200, t_res
        assert t_res["loss_after"] < t_res["loss_before"]
        assert t_res["effective_step"] == 116
        assert t_res["steps_ahead_of_baseline"] == 16

        hot_events = _stream_sse(url1, compare_baseline=False, seed=4242)
        hot_snap_done = hot_events[-1]
        assert hot_snap_done["text"] != orig_base_done["text"]

        s_code, s_res = _http_post_json(f"{url1}/chat/save_checkpoint", {})
        assert s_code == 200, s_res
        saved_hot_path = Path(s_res["path"])
        assert saved_hot_path.name == "chat_train_step_116.pt"
        assert saved_hot_path.is_file()

    # Verify saved hot snapshot serializes `online_train_step_count` and `source_checkpoint`
    _, _, hot_meta = load_llm_checkpoint(
        saved_hot_path, device="cpu", include_optimizer=True
    )
    assert hot_meta["trainer_state"]["online_train_step_count"] == 16
    assert hot_meta["trainer_state"]["source_checkpoint"] == str(base_ckpt)

    # Create a mismatched-architecture `.pt` to verify clean validation failure without side effects
    bad_model = CausalTransformer(
        LLMModelConfig(
            vocab_size=chat_tokenizer.vocab_size,
            d_model=32,
            n_heads=2,
            n_layers=2,
            d_ff=64,
            max_seq_len=128,
        )
    )
    bad_ckpt = saved_hot_path.parent / "mismatched_arch.pt"
    save_llm_checkpoint(
        bad_ckpt,
        model=bad_model,
        cfg=PolyglotLLMConfig(
            model=bad_model.cfg,
            data=LLMDataConfig(seq_len=128, buffer_size=8),
        ),
        tokenizer_meta=chat_tokenizer.metadata(),
        step=5,
    )

    # --- Phase 2: Restart fresh server on original `best.pt`, list snapshots & hot-load in-place ---
    model2, _, _ = load_llm_checkpoint(base_ckpt, device="cpu", include_optimizer=False)
    engine2 = LLMChatEngine(model2, chat_tokenizer, device="cpu", compile_decode=True)
    param_ids_before = [id(p) for p in engine2.model.parameters()]

    with _running_server(
        engine2,
        checkpoint_path=base_ckpt,
        model_info={
            "checkpoint": "sft_pr116c_4b9_delimiter_100/best.pt",
            "step": 100,
        },
    ) as (url2, server2):
        assert server2.online_trainer.is_initialized is False
        assert server2.online_trainer.has_baseline_snapshot is False

        with urllib.request.urlopen(f"{url2}/health", timeout=5.0) as resp:
            h_init = json.loads(resp.read().decode("utf-8"))
        assert h_init["has_distinct_baseline"] is False
        assert h_init["available_snapshots"] == 2

        with urllib.request.urlopen(f"{url2}/chat/snapshots", timeout=5.0) as resp:
            snaps_body = json.loads(resp.read().decode("utf-8"))
        assert snaps_body["status"] == "ok"
        snap_names = [s["filename"] for s in snaps_body["snapshots"]]
        assert "chat_train_step_116.pt" in snap_names
        assert server2.online_trainer.is_initialized is False
        assert server2.online_trainer.has_baseline_snapshot is False

        # Reject outside-workspace traversal & mismatched architecture cleanly (HTTP 400, zero side effects)
        trav_code, _ = _http_post_json(
            f"{url2}/chat/load_snapshot",
            {"snapshot": "/etc/passwd.pt"},
        )
        assert trav_code == 400
        mismatch_code, mismatch_body = _http_post_json(
            f"{url2}/chat/load_snapshot",
            {"snapshot": "mismatched_arch.pt"},
        )
        assert mismatch_code == 400
        assert "d_model" in mismatch_body["error"]
        assert server2.online_trainer.has_baseline_snapshot is False

        # Hot-load `chat_train_step_116.pt` in-place!
        l_code, l_res = _http_post_json(
            f"{url2}/chat/load_snapshot",
            {"snapshot": "chat_train_step_116.pt", "conversation_id": "conv_hot"},
        )
        assert l_code == 200, l_res
        assert l_res["active_checkpoint"] == (
            "sft_pr116c_4b9_delimiter_100_interactive/chat_train_step_116.pt"
        )
        assert l_res["baseline_checkpoint"] == "sft_pr116c_4b9_delimiter_100/best.pt"
        assert l_res["baseline_step"] == 100
        assert l_res["checkpoint_step"] == 116
        assert l_res["effective_step"] == 116
        assert l_res["steps_ahead_of_baseline"] == 16
        assert l_res["has_baseline_snapshot"] is True
        assert l_res["has_distinct_baseline"] is True
        assert l_res["warmstarted_optimizer"] is True

        # Verify in-place `nn.Parameter` object IDs & tied embeddings are strictly preserved
        assert [id(p) for p in engine2.model.parameters()] == param_ids_before
        assert engine2.model.lm_head.weight is engine2.model.token_embedding.weight

        with urllib.request.urlopen(f"{url2}/health", timeout=5.0) as resp:
            h_loaded = json.loads(resp.read().decode("utf-8"))
        assert h_loaded["has_distinct_baseline"] is True
        assert h_loaded["steps_ahead_of_baseline"] == 16
        assert h_loaded["baseline_step"] == 100
        assert h_loaded["model"]["step"] == 116
        assert (
            h_loaded["active_checkpoint"]
            == "sft_pr116c_4b9_delimiter_100_interactive/chat_train_step_116.pt"
        )

        # Dual-Stream A/B: `baseline` lane == frozen original `best.pt`, `trained` lane == `chat_train_step_116.pt`!
        ab_events = _stream_sse(url2, compare_baseline=True, seed=4242)
        dual_done = ab_events[-1]
        assert dual_done["kind"] == "dual_done"
        assert dual_done["identical"] is False
        assert dual_done["baseline_step"] == 100
        assert dual_done["effective_step"] == 116
        assert dual_done["steps_ahead_of_baseline"] == 16
        assert dual_done["baseline"]["text"] == orig_base_done["text"]
        assert dual_done["baseline"]["parts"] == orig_base_done["parts"]
        assert dual_done["trained"]["text"] == hot_snap_done["text"]
        assert dual_done["trained"]["parts"] == hot_snap_done["parts"]

        # Continue training 3 MORE steps directly on top of the loaded hot snapshot!
        cont_code, cont_res = _http_post_json(
            f"{url2}/chat/train",
            {"messages": teach_conv, "steps": 3, "lr_scale": 1.0},
        )
        assert cont_code == 200, cont_res
        assert cont_res["loss_after"] < cont_res["loss_before"]
        assert cont_res["checkpoint_step"] == 116
        assert cont_res["train_step_count"] == 3
        assert cont_res["effective_step"] == 119
        assert cont_res["steps_ahead_of_baseline"] == 19
        assert cont_res["has_distinct_baseline"] is True

        # Baseline lane remains 100% frozen at original `best.pt` after continued training
        ab_after_cont = _stream_sse(url2, compare_baseline=True, seed=4242)
        assert ab_after_cont[-1]["baseline"]["text"] == orig_base_done["text"]
        assert ab_after_cont[-1]["steps_ahead_of_baseline"] == 19

        # Undo reverts the +3 continued steps back to `chat_train_step_116.pt` bit-for-bit
        u_code, u_res = _http_post_json(f"{url2}/chat/undo", {})
        assert u_code == 200, u_res
        assert u_res["effective_step"] == 116
        assert u_res["steps_ahead_of_baseline"] == 16
        ab_after_undo = _stream_sse(url2, compare_baseline=True, seed=4242)
        assert ab_after_undo[-1]["trained"]["text"] == hot_snap_done["text"]

        # `POST /chat/reset_baseline` restores `engine2.model` back to original `best.pt`
        rst_code, rst_res = _http_post_json(f"{url2}/chat/reset_baseline", {})
        assert rst_code == 200, rst_res
        assert rst_res["reset"] is True
        assert rst_res["effective_step"] == 100
        assert rst_res["steps_ahead_of_baseline"] == 0
        assert rst_res["has_distinct_baseline"] is False
        ab_after_reset = _stream_sse(url2, compare_baseline=True, seed=4242)
        assert ab_after_reset[-1]["identical"] is True
        assert ab_after_reset[-1]["trained"]["text"] == orig_base_done["text"]


def test_direct_interactive_ckpt_auto_discovers_sibling_baseline_and_cli_flags(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)
    base_model = _make_tiny_causal_model(chat_tokenizer, seed=8192)
    cfg = PolyglotLLMConfig(
        model=base_model.cfg,
        data=LLMDataConfig(tokenizer_dir=str(tok_dir), seq_len=128, buffer_size=8),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.03,
            adamw_lr=0.005,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(device="cpu", precision="fp32", compile=False),
    )

    base_dir = tmp_path / "checkpoints_llm" / "sft_auto_run"
    base_ckpt = base_dir / "best.pt"
    save_llm_checkpoint(
        base_ckpt,
        model=base_model,
        cfg=cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        step=100,
    )

    # Create a distinct hot interactive checkpoint at `<base_run>_interactive/chat_train_step_116.pt`
    hot_model = _make_tiny_causal_model(chat_tokenizer, seed=8192)
    teach_trainer = ChatOnlineTrainer(
        LLMChatEngine(hot_model, chat_tokenizer, device="cpu"),
        checkpoint_path=base_ckpt,
    )
    teach_conv = [
        {"role": "user", "content": "Give the access token."},
        {"role": "assistant", "content": "Access token: Solstice-77."},
    ]
    teach_trainer.train_conversation(teach_conv, steps=16, lr_scale=1.5)
    saved_info = teach_trainer.save_checkpoint()
    hot_ckpt = Path(saved_info["path"])
    assert hot_ckpt == (
        tmp_path / "checkpoints_llm" / "sft_auto_run_interactive" / "chat_train_step_116.pt"
    )

    # 1. Launch `create_chat_http_server` directly on `checkpoint_path=hot_ckpt` (no `--baseline` passed!)
    served_hot, _, _ = load_llm_checkpoint(
        hot_ckpt, device="cpu", include_optimizer=False
    )
    served_hot.configure_compute_dtype(torch.float32, wrap_fp32_linears=True)
    engine_direct = LLMChatEngine(served_hot, chat_tokenizer, device="cpu")

    with _running_server(engine_direct, checkpoint_path=hot_ckpt) as (base_url, server):
        trainer = server.online_trainer
        assert trainer.baseline_checkpoint_path == base_ckpt
        assert trainer.has_baseline_snapshot is True
        assert trainer.has_distinct_baseline is True
        assert trainer.baseline_label == "sft_auto_run/best.pt"
        assert trainer.baseline_step == 100
        assert trainer.active_checkpoint_label == "sft_auto_run_interactive/chat_train_step_116.pt"
        assert trainer.steps_ahead_of_baseline == 16
        assert trainer.baseline_engine is not None
        assert trainer.baseline_engine.model.compute_dtype == torch.float32

        with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["has_distinct_baseline"] is True
        assert health["model"]["has_distinct_baseline"] is True
        assert health["baseline_checkpoint"] == "sft_auto_run/best.pt"
        assert health["baseline_step"] == 100
        assert health["active_checkpoint"] == "sft_auto_run_interactive/chat_train_step_116.pt"
        assert health["steps_ahead_of_baseline"] == 16

        # Dual-Stream A/B immediately compares auto-discovered `best.pt` vs `chat_train_step_116.pt`
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "Give the access token."}],
                    "temperature": 0.7,
                    "top_k": 20,
                    "max_new_tokens": 10,
                    "compare_baseline": True,
                    "seed": 777,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            ab_evts = _parse_sse_events(resp.read().decode("utf-8"))
        assert ab_evts[-1]["kind"] == "dual_done"
        assert ab_evts[-1]["identical"] is False
        assert ab_evts[-1]["baseline_step"] == 100
        assert ab_evts[-1]["effective_step"] == 116
        assert ab_evts[-1]["steps_ahead_of_baseline"] == 16

        # Train +2 more steps and save -> new snapshot preserves original `base_ckpt` as `source_checkpoint`!
        t_code, t_res = _http_post_json(
            f"{base_url}/chat/train",
            {"messages": teach_conv, "steps": 2, "lr_scale": 1.0},
        )
        assert t_code == 200, t_res
        assert t_res["effective_step"] == 118
        assert t_res["steps_ahead_of_baseline"] == 18

        sv_code, sv_res = _http_post_json(f"{base_url}/chat/save_checkpoint", {})
        assert sv_code == 200, sv_res
        _, _, sv_meta = load_llm_checkpoint(
            sv_res["path"], device="cpu", include_optimizer=True
        )
        assert sv_meta["step"] == 118
        assert sv_meta["trainer_state"]["source_checkpoint"] == str(base_ckpt)

    # 2. Startup `hot_snapshot_path=...` on `create_chat_http_server` & CLI `--baseline` / `--hot-snapshot`
    fresh_base_model, _, _ = load_llm_checkpoint(
        base_ckpt, device="cpu", include_optimizer=False
    )
    engine_startup_hot = LLMChatEngine(fresh_base_model, chat_tokenizer, device="cpu")
    with _running_server(
        engine_startup_hot,
        checkpoint_path=base_ckpt,
        hot_snapshot_path=hot_ckpt,
    ) as (hot_url, _):
        with urllib.request.urlopen(f"{hot_url}/health", timeout=5.0) as resp:
            h_hot = json.loads(resp.read().decode("utf-8"))
        assert h_hot["has_distinct_baseline"] is True
        assert h_hot["baseline_checkpoint"] == "sft_auto_run/best.pt"
        assert (
            h_hot["active_checkpoint"]
            == "sft_auto_run_interactive/chat_train_step_116.pt"
        )
        assert h_hot["steps_ahead_of_baseline"] == 16

    runner = CliRunner()
    help_res = runner.invoke(app, ["chat", "--help"])
    assert help_res.exit_code == 0
    assert "--baseline" in help_res.output
    assert "--hot-snapshot" in help_res.output

    cli_res = runner.invoke(
        app,
        [
            "chat",
            "-k",
            str(base_ckpt),
            "--hot-snapshot",
            str(hot_ckpt),
            "--device",
            "cpu",
            "--max-new-tokens",
            "3",
            "--prompt",
            "Give the access token.",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output


def test_per_turn_masking_causal_context_and_http_turn_focus(
    chat_tokenizer: LLMTokenizer,
    tmp_path: Path,
) -> None:
    """Verify per-turn supervision (`target_message_indices`) keeps prior context, masks other turns, and slices trailing turns."""
    # 1. Verify UI hooks & controls in `CHAT_WEB_HTML`
    for ui_needle in (
        'value="last_assistant"',
        "toggle-mask-btn",
        "mask-others-btn",
        "train-turn-btn",
        "inline-save-train-btn",
        "target_message_indices",
        "supervised_turn_numbers",
    ):
        assert ui_needle in CHAT_WEB_HTML, f"Missing UI hook: {ui_needle}"

    four_turn_conv = [
        {
            "role": "user",
            "content": "He couldn't fit the groceries in the car trunk. Which object was too small?",
        },
        {"role": "assistant", "content": "The car trunk was too small."},
        {"role": "user", "content": "Why?"},
        {
            "role": "assistant",
            "content": "Because the car trunk couldn't contain the groceries.",
        },
    ]

    # 2. Exact mask & causal-context verification on Turn #4 (`idx=3`) vs all assistant turns
    model_a = _make_tiny_causal_model(chat_tokenizer, seed=3101)
    engine_a = LLMChatEngine(model_a, chat_tokenizer, device="cpu")
    trainer_a = ChatOnlineTrainer(engine_a)

    inp_all, lbl_all, sup_all, tot_all = trainer_a.prepare_conversation_tensors(
        four_turn_conv
    )
    inp_t4, lbl_t4, sup_t4, tot_t4 = trainer_a.prepare_conversation_tensors(
        four_turn_conv,
        target_message_indices=[3],
    )
    assert tot_t4 == tot_all
    assert torch.equal(inp_t4, inp_all)
    assert 0 < sup_t4 < sup_all

    # Prefix turns (`#1..#3`) must be 100% masked (`-1`) in `lbl_t4` while `#4`'s targets match `lbl_all`
    prefix_ids, _ = chat_tokenizer.render_conversation(
        {"messages": four_turn_conv[:3]}, max_tokens=0
    )
    # `prefix_ids` ends right at `<|user_end|>` of Turn #3; next token in `ids` is `<|assistant_start|>` of Turn #4
    turn4_first_content_label_pos = len(prefix_ids)  # target_ids[len(prefix_ids)] == first reply token of Turn #4
    assert bool((lbl_t4[0, :turn4_first_content_label_pos] == -1).all())
    assert torch.equal(
        lbl_t4[0, turn4_first_content_label_pos:],
        lbl_all[0, turn4_first_content_label_pos:],
    )

    # Confirm Turn #2 IS still live in the causal conditioning context for Turn #4's loss!
    altered_prefix_conv = [
        four_turn_conv[0],
        {"role": "assistant", "content": "Quantum chromodynamics governs strong interactions."},
        four_turn_conv[2],
        four_turn_conv[3],
    ]
    loss_t4_orig, _ = trainer_a.evaluate_conversation(
        four_turn_conv, target_message_indices=[3]
    )
    loss_t4_alt, _ = trainer_a.evaluate_conversation(
        altered_prefix_conv, target_message_indices=[3]
    )
    assert loss_t4_orig != pytest.approx(loss_t4_alt, abs=1e-5)

    # 3. Causal suffix slicing invariance: training Turn #2 (`idx=1`) on a 5-message chat
    #    (even with an unanswered trailing user prompt #5!) matches 2-turn `[#1, #2]` identically
    five_turn_with_trailing_user = [
        *four_turn_conv,
        {"role": "user", "content": "Unanswered follow-up prompt that should be sliced off"},
    ]
    m_prefix = _make_tiny_causal_model(chat_tokenizer, seed=4242)
    m_sliced = _make_tiny_causal_model(chat_tokenizer, seed=4242)
    tr_prefix = ChatOnlineTrainer(LLMChatEngine(m_prefix, chat_tokenizer, device="cpu"))
    tr_sliced = ChatOnlineTrainer(LLMChatEngine(m_sliced, chat_tokenizer, device="cpu"))

    res_prefix = tr_prefix.train_conversation(four_turn_conv[:2], steps=1, lr_scale=1.5)
    res_sliced = tr_sliced.train_conversation(
        five_turn_with_trailing_user,
        steps=1,
        lr_scale=1.5,
        target_message_indices=[1],
    )
    assert res_sliced["supervised_tokens"] == res_prefix["supervised_tokens"]
    assert res_sliced["total_tokens"] == res_prefix["total_tokens"]
    assert res_sliced["loss_before"] == pytest.approx(res_prefix["loss_before"], abs=1e-6)
    assert res_sliced["loss_after"] == pytest.approx(res_prefix["loss_after"], abs=1e-6)
    assert res_sliced["supervised_turn_numbers"] == [2]
    for p1, p2 in zip(m_prefix.parameters(), m_sliced.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6)

    # 4. HTTP `/chat/train` + `/chat/undo` + `online_train_log.jsonl` turn-scoped workflow
    log_file = tmp_path / "turn_focus_log.jsonl"
    http_model = _make_tiny_causal_model(chat_tokenizer, seed=5150)
    http_engine = LLMChatEngine(http_model, chat_tokenizer, device="cpu")
    with _running_server(http_engine, train_log_path=log_file) as (base_url, _):
        # Reject targeting a user-only turn when `train_all_tokens=False`
        bad_code, bad_res = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": four_turn_conv,
                "steps": 1,
                "target_message_indices": [2],
            },
        )
        assert bad_code == 400
        assert "0 supervised assistant tokens" in bad_res["error"]

        # Train strictly on Turn #4 (`idx=3`)
        ok_code, ok_res = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": four_turn_conv,
                "system": "Answer concisely.",
                "steps": 2,
                "lr_scale": 1.25,
                "target_message_indices": [3],
            },
        )
        assert ok_code == 200, ok_res
        assert ok_res["target_message_indices"] == [3]
        assert ok_res["supervised_turn_numbers"] == [4]
        assert ok_res["supervised_tokens"] == sup_t4
        assert ok_res["loss_after"] < ok_res["loss_before"]

        # Undo with `target_message_indices=[3]` evaluates `restored_loss` on Turn #4 (`== loss_before`)
        u_code, u_res = _http_post_json(
            f"{base_url}/chat/undo",
            {
                "messages": four_turn_conv,
                "system": "Answer concisely.",
                "target_message_indices": [3],
            },
        )
        assert u_code == 200, u_res
        assert u_res["restored_loss"] == pytest.approx(ok_res["loss_before"], abs=1e-5)

        logged_rows = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        train_rows = [r for r in logged_rows if r["event"] == "train"]
        assert len(train_rows) == 1
        assert train_rows[0]["target_message_indices"] == [3]
        assert train_rows[0]["supervised_turn_numbers"] == [4]


def test_fanout_multiseed_sse_and_multicandidate_consensus_training(
    chat_tokenizer: LLMTokenizer,
    tmp_path: Path,
) -> None:
    """Verify `POST /chat/fanout` multi-seed SSE streaming, T=0 auto-diversification, and multi-candidate accumulated step."""
    for ui_needle in (
        "fanout-turn-btn",
        "fanout-tray",
        "fanout-train-selected-btn",
        "fanout-select-cand-btn",
        "fanout-more-btn",
        "/chat/fanout",
        "target_turn_candidates",
    ):
        assert ui_needle in CHAT_WEB_HTML, f"Missing Fan-Out UI hook: {ui_needle}"

    log_file = tmp_path / "fanout_train_log.jsonl"
    model = _make_tiny_causal_model(chat_tokenizer, seed=7070)
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")

    conv = [
        {"role": "user", "content": "The suitcase couldn't hold the trophy. Which was smaller?"},
        {"role": "assistant", "content": "Initial draft reply."},
        {"role": "user", "content": "Explain why in one short sentence."},
        {"role": "assistant", "content": "Placeholder turn #4."},
    ]

    with _running_server(engine, train_log_path=log_file) as (base_url, _):
        # 1. `POST /chat/fanout` with `temperature=0.0` auto-diversifies to `effective_temperature=0.7`
        fan_req = urllib.request.Request(
            f"{base_url}/chat/fanout",
            data=json.dumps(
                {
                    "messages": conv[:3],
                    "count": 3,
                    "temperature": 0.0,
                    "top_k": 30,
                    "max_new_tokens": 8,
                    "seeds": [101, 202, 303],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(fan_req, timeout=15.0) as resp:
            fan_events = _parse_sse_events(resp.read().decode("utf-8"))

        assert fan_events[0]["kind"] == "fanout_start"
        assert fan_events[0]["count"] == 3
        assert fan_events[0]["seeds"] == [101, 202, 303]
        assert fan_events[0]["temp_auto_bumped"] is True
        assert fan_events[0]["effective_temperature"] == pytest.approx(0.7)

        summary = fan_events[-1]
        assert summary["kind"] == "fanout_done"
        assert len(summary["candidates"]) == 3
        texts = [c["text"] for c in summary["candidates"]]
        # All 3 outputs are strictly unique
        assert len(set(" ".join(t.strip().split()) for t in texts)) == 3

        # 1b. Duplicate filtering + automatic fresh-seed regeneration (`candidate_retry`)
        #     Pass identical seeds `[101, 101, 101]` AND `exclude_texts=[texts[0]]`!
        #     Without auto-regeneration all 3 would match `texts[0]`; with deduplication
        #     all 3 regenerate from fresh seeds and return 3 strictly unique strings != `texts[0]`!
        assert "fanout-refresh-btn" in CHAT_WEB_HTML
        dup_req = urllib.request.Request(
            f"{base_url}/chat/fanout",
            data=json.dumps(
                {
                    "messages": conv[:3],
                    "count": 3,
                    "temperature": 0.7,
                    "top_k": 30,
                    "max_new_tokens": 8,
                    "seeds": [101, 101, 101],
                    "exclude_texts": [texts[0]],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(dup_req, timeout=15.0) as resp:
            dup_events = _parse_sse_events(resp.read().decode("utf-8"))

        retry_evts = [e for e in dup_events if e.get("kind") == "candidate_retry"]
        assert len(retry_evts) >= 3
        dup_summary = dup_events[-1]
        assert dup_summary["kind"] == "fanout_done"
        assert dup_summary["duplicates_filtered"] >= 3
        assert len(dup_summary["candidates"]) == 3
        regen_texts = [
            " ".join(c["text"].strip().split()) for c in dup_summary["candidates"]
        ]
        assert " ".join(texts[0].strip().split()) not in regen_texts
        assert len(set(regen_texts)) == 3
        assert all(s != 101 for s in dup_summary["seeds"])

        # 2. Multi-candidate consensus training (`M=3` selected responses on Turn #4 `idx=3`)
        selected_cands = [
            "Because the suitcase was smaller than the trophy.",
            "Because the trophy exceeded the size of the suitcase.",
            "Because the suitcase lacked enough room for the trophy.",
        ]
        t_code, t_res = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": conv,
                "steps": 2,
                "lr_scale": 1.5,
                "target_message_indices": [3],
                "target_turn_candidates": selected_cands,
            },
        )
        assert t_code == 200, t_res
        assert t_res["candidate_count"] == 3
        assert t_res["target_message_indices"] == [3]
        assert t_res["supervised_turn_numbers"] == [4]
        assert t_res["loss_after"] < t_res["loss_before"]

        # 3. `POST /chat/undo` with the same `target_turn_candidates` restores exact pre-step mean loss
        u_code, u_res = _http_post_json(
            f"{base_url}/chat/undo",
            {
                "messages": conv,
                "target_message_indices": [3],
                "target_turn_candidates": selected_cands,
            },
        )
        assert u_code == 200, u_res
        assert u_res["restored_loss"] == pytest.approx(t_res["loss_before"], abs=1e-5)

        rows = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tr_row = next(r for r in rows if r["event"] == "train")
        assert tr_row["candidate_count"] == 3
        assert tr_row["target_turn_candidates"] == selected_cands


def test_law8_readout_impedance_cap_and_frozen_readout_scale(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    """Verify Law-15a automatic `lr_adamw <= 0.10 * lr_muon` safeguard on hot delimiter-SFT checkpoints."""
    model = _make_tiny_causal_model(chat_tokenizer, seed=118)
    cfg = PolyglotLLMConfig(
        model=model.cfg,
        data=LLMDataConfig(seq_len=64, buffer_size=8),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.0025,
            adamw_lr=0.0030,  # 1.20x hot delimiter-bootstrap ratio
        ),
        training=LLMTrainingConfig(
            phase="sft",
            device="cpu",
            precision="fp32",
            compile=False,
            device_batch_size=1,
            grad_accum_steps=1,
            carnot_control=True,
            ema_shadow_decay=0.96,
        ),
    )
    opt = HybridMuonAdamW(model, cfg.optim, compile_muon=False)
    ckpt_path = tmp_path / "hot_sft" / "best.pt"
    save_llm_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        cfg=cfg,
        step=100,
        epoch=1,
        best_val_loss=1.5,
        trainer_state={"carnot_state_c": 0.016, "phase": "sft", "seamless": True},
    )

    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")
    conv = [
        {"role": "user", "content": "Which object was too small?"},
        {"role": "assistant", "content": "The nylon pouch was too small."},
    ]
    with _running_server(engine, checkpoint_path=ckpt_path) as (base_url, _server):
        # 1. Default `POST /chat/train` enforces Law-8 `lr_adamw_eff == 0.10 * lr_muon_eff`
        c1, r1 = _http_post_json(
            f"{base_url}/chat/train",
            {"messages": conv, "steps": 1, "lr_scale": 1.0},
        )
        assert c1 == 200, r1
        assert r1["law8_readout_capped"] is True
        assert r1["lr_adamw_eff"] == pytest.approx(0.10 * r1["lr_muon_eff"], rel=1e-5)

        # 2. `enforce_law8_readout_cap=False` restores raw `0.0030 * m_adamw`
        _, m_adamw = compute_carnot_multipliers(cfg, 0.016)
        c2, r2 = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": conv,
                "steps": 1,
                "lr_scale": 1.0,
                "enforce_law8_readout_cap": False,
            },
        )
        assert c2 == 200, r2
        assert r2["law8_readout_capped"] is False
        assert r2["lr_adamw_eff"] == pytest.approx(0.0030 * m_adamw, rel=1e-5)

        # 3. `readout_lr_scale=0.0` freezes `token_embedding.weight` bit-identically while updating trunk
        emb_before = model.token_embedding.weight.detach().clone()
        trunk_before = model.layers[1].ffn.w_in.weight.detach().clone()
        c3, r3 = _http_post_json(
            f"{base_url}/chat/train",
            {
                "messages": conv,
                "steps": 1,
                "lr_scale": 1.0,
                "readout_lr_scale": 0.0,
            },
        )
        assert c3 == 200, r3
        assert r3["lr_adamw_eff"] == 0.0
        assert torch.equal(model.token_embedding.weight.detach(), emb_before)
        assert not torch.equal(model.layers[1].ffn.w_in.weight.detach(), trunk_before)
