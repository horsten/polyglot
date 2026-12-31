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
    model_info: dict[str, Any] | None = None,
) -> Iterator[tuple[str, ChatHTTPServer]]:
    server = create_chat_http_server(
        engine,
        host="127.0.0.1",
        port=0,
        model_info=model_info,
        checkpoint_path=checkpoint_path,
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
            "/chat/completions",
            "/chat/train",
            "/chat/undo",
            "/chat/save_checkpoint",
        ):
            assert expected_hook in html, f"Missing UI hook in CHAT_WEB_HTML: {expected_hook!r}"

        with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert health["status"] == "ok"
            assert health["model"]["online_train_enabled"] is True
            assert health["model"]["train_step_count"] == 0
            assert health["model"]["can_undo"] is False
        # `/health` must not trigger lazy optimizer initialization
        assert server.online_trainer.is_initialized is False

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
) -> None:
    model = _make_tiny_causal_model(chat_tokenizer, seed=99)
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")
    trainer = ChatOnlineTrainer(engine, checkpoint_path=None)
    trainer.ensure_initialized()
    assert trainer.cfg is not None
    trainer.cfg.training.output_dir = str(tmp_path / "mem_chat")

    conv = [
        {"role": "user", "content": "Hej! Hvad hedder du?"},
        {"role": "assistant", "content": "Jeg hedder Polyglot!"},
    ]
    res = trainer.train_conversation(conv, steps=2, lr_scale=1.0)
    assert res["loss_after"] < res["loss_before"]
    assert res["train_step_count"] == 2

    saved = trainer.save_checkpoint()
    assert Path(saved["path"]).parent == tmp_path / "mem_chat_interactive"
    assert Path(saved["path"]).is_file()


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
