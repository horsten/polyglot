"""Comprehensive CPU unit tests for `polyglot.quantize`, edge export, and CLI quantization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

from polyglot.chat import estimate_model_bytes
from polyglot.checkpoint import load_checkpoint, save_checkpoint
from polyglot.cli import app
from polyglot.config import (
    DataConfig,
    FFNType,
    InferenceConfig,
    ModelConfig,
    PolyglotConfig,
    TrainingConfig,
)
from polyglot.inference import Translator
from polyglot.model import Seq2SeqTransformer
from polyglot.model.ffn import StandardFFN, SwiGLUFFN
from polyglot.quantize import (
    QUANTIZED_FORMAT_V1,
    DynamicFakeQuantInt8Linear,
    PerTokenDynamicFakeQuantInt8Linear,
    PerTokenDynamicQuantizedLinear,
    QuantizeMode,
    WeightOnlyInt4Embedding,
    WeightOnlyInt4Linear,
    WeightOnlyInt8Embedding,
    WeightOnlyInt8Linear,
    dequantize_groupwise_int4,
    export_quantized_checkpoint,
    quantize_groupwise_int4,
    quantize_seq2seq_model,
)
from polyglot.tokenizer import PolyglotTokenizer

runner = CliRunner()

_SAMPLE_SENTENCES: tuple[str, ...] = (
    "Hej København, hvordan går det i dag?",
    "Hello Copenhagen, how are things going today?",
    "I morgen tager vi toget til Aarhus, hvis vejret ellers tillader det.",
    "We need to get over to the station before the last train leaves.",
    "Rødgrød med fløde smager fantastisk om sommeren.",
    "Traditional Danish berry pudding with cream tastes wonderful in summer.",
)


@pytest.fixture(scope="module")
def mini_tokenizer() -> PolyglotTokenizer:
    return PolyglotTokenizer.train_from_iterator(
        _SAMPLE_SENTENCES,
        vocab_size=320,
        min_frequency=1,
    )


@pytest.fixture(scope="module")
def export_tokenizer() -> PolyglotTokenizer:
    return PolyglotTokenizer.train_from_iterator(
        _SAMPLE_SENTENCES * 4,
        vocab_size=1024,
        min_frequency=1,
    )


@pytest.mark.parametrize("ffn_type", ["swiglu", "relu_sq"])
@pytest.mark.parametrize("tie_embeddings", [True, False])
@pytest.mark.parametrize("mode", ["int8", "int8-raw", "int8-weight-only", "int4"])
def test_quantize_modes_across_architectures_and_tying(
    ffn_type: FFNType,
    tie_embeddings: bool,
    mode: QuantizeMode,
) -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=320,
        d_model=64,
        n_heads=4,
        n_encoder_layers=3,
        n_decoder_layers=3,
        encoder_loops=2,
        d_ff=128,
        ffn_type=ffn_type,
        tie_embeddings=tie_embeddings,
        dropout=0.0,
    )
    fp32_model = Seq2SeqTransformer(cfg, pad_id=0).eval()
    src_ids = torch.tensor([[4, 15, 29, 44, 3], [5, 19, 31, 3, 0]], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 22, 35, 41], [2, 18, 27, 3]], dtype=torch.long)

    with torch.no_grad():
        ref_logits = fp32_model(src_ids, tgt_ids).logits

    q_model = quantize_seq2seq_model(fp32_model, mode, device="cpu")
    # Default inplace=False must keep caller's FP32 model untouched
    assert isinstance(fp32_model.lm_head, nn.Linear)
    assert isinstance(fp32_model.encoder_embedding, nn.Embedding)

    with torch.no_grad():
        q_logits = q_model(src_ids, tgt_ids).logits

    assert q_logits.shape == ref_logits.shape
    assert torch.isfinite(q_logits).all()
    mse = (q_logits - ref_logits).pow(2).mean().item()
    ref_var = ref_logits.pow(2).mean().item()
    max_rel_mse = 0.35 if mode == "int4" else 0.05
    assert mse < max_rel_mse * ref_var

    # Also verify CUDA-equivalent fake-quant backend on CPU for dynamic int8 modes
    if mode in ("int8", "int8-raw"):
        q_fake = quantize_seq2seq_model(fp32_model, mode, device="cpu", backend="fake")
        with torch.no_grad():
            fake_logits = q_fake(src_ids, tgt_ids).logits
        assert fake_logits.shape == ref_logits.shape
        assert torch.isfinite(fake_logits).all()


def test_int4_non_divisible_columns_roundtrip() -> None:
    """Verify W4g64 group packing handles arbitrary non-multiple-of-64 dimensions cleanly."""
    torch.manual_seed(11)
    w = torch.randn(17, 100) * 0.5
    qw, sc = quantize_groupwise_int4(w, group_size=64)
    assert qw.dtype == torch.uint8
    assert sc.dtype == torch.float16
    assert sc.shape == (17, 2)
    assert qw.shape == (17, 64)  # 2 * 64 = 128 grouped cols -> 64 packed bytes per row

    dq = dequantize_groupwise_int4(qw, sc, cols=100, group_size=64)
    assert dq.shape == (17, 100)
    rel_err = (dq - w).norm() / w.norm()
    assert rel_err.item() < 0.16

    lin = nn.Linear(100, 17, bias=True)
    qlin = WeightOnlyInt4Linear.from_linear(lin, group_size=64)
    x = torch.randn(3, 5, 100)
    assert qlin(x).shape == (3, 5, 17)


@pytest.mark.parametrize("ffn_type", ["swiglu", "relu_sq"])
def test_degree2_ffn_per_token_outlier_rescue_int8_vs_int8_raw(ffn_type: FFNType) -> None:
    """Verify `int8` isolates sink-token spikes on BOTH `SwiGLUFFN.w_down` and `relu_sq` `StandardFFN.w_out`."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=128,
        ffn_type=ffn_type,
        tie_embeddings=True,
        dropout=0.0,
    )
    model = Seq2SeqTransformer(cfg, pad_id=0).eval()

    # Reproduce empirical PR-34 / PR-46 balanced-weight coherent sink-token degree-2 crest spike:
    # Muon-orthogonalized weights have balanced entry magnitudes (zero single-entry weight outliers),
    # while sink tokens (`<2en>=4`, `<2da>=5`, `<bos>=2`) align coherently across all `d_model` coords
    # with `w_gate[0]`/`w_up[0]` (SwiGLU) or `w_in[0]` (ReLU²), producing `~1,280` degree-2 spikes on
    # token 0 (`crest > 140x`) while content tokens (`t >= 1`) have `~0.4` activations.
    with torch.no_grad():
        assert model.shared_embedding is not None
        model.shared_embedding.weight.normal_(0.0, 0.125)
        model.shared_embedding.weight[0].zero_()
        for sink_id in (2, 4, 5):
            model.shared_embedding.weight[sink_id].fill_(1.0)
        for layer in [*model.encoder_layers, *model.decoder_layers]:
            layer.ffn_norm.weight.fill_(2.0)  # type: ignore[union-attr]

        for mod in model.modules():
            if isinstance(mod, SwiGLUFFN):
                mod.w_gate.weight.normal_(0.0, 0.08)
                mod.w_up.weight.normal_(0.0, 0.08)
                mod.w_gate.weight[0].fill_(0.28)
                mod.w_up.weight[0].fill_(0.28)
                mod.w_down.weight.normal_(0.0, 0.10)
                mod.w_down.weight[:, 0].zero_()
            elif isinstance(mod, StandardFFN):
                assert mod.activation == "relu_sq"
                mod.w_in.weight.normal_(0.0, 0.08)
                mod.w_in.weight[0].fill_(0.28)
                mod.w_out.weight.normal_(0.0, 0.10)
                mod.w_out.weight[:, 0].zero_()

    src_ids = torch.tensor(
        [[4, 12, 25, 37, 49, 61, 72, 83, 94, 3], [5, 18, 33, 41, 55, 66, 77, 88, 3, 0]],
        dtype=torch.long,
    )
    tgt_ids = torch.tensor(
        [
            [2, 14, 28, 52, 63, 74, 85, 96, 107, 118, 129, 140],
            [2, 21, 39, 47, 58, 69, 80, 91, 102, 113, 124, 3],
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        fp32_logits = model(src_ids, tgt_ids).logits

    for backend in ("ao", "fake"):
        q_smart = quantize_seq2seq_model(model, "int8", device="cpu", backend=backend)  # type: ignore[arg-type]
        q_raw = quantize_seq2seq_model(model, "int8-raw", device="cpu", backend=backend)  # type: ignore[arg-type]

        for mod in q_smart.modules():
            if isinstance(mod, SwiGLUFFN):
                if backend == "ao":
                    assert isinstance(mod.w_down, PerTokenDynamicQuantizedLinear)
                    assert hasattr(mod.w_down.qlinear, "_packed_params")
                    # Verify 1-token fast path equals direct C++ qlinear execution
                    x1 = torch.randn(1, 1, cfg.d_ff)
                    assert torch.equal(mod.w_down(x1), mod.w_down.qlinear(x1))
                else:
                    assert isinstance(mod.w_down, PerTokenDynamicFakeQuantInt8Linear)
            elif isinstance(mod, StandardFFN):
                if backend == "ao":
                    assert isinstance(mod.w_out, PerTokenDynamicQuantizedLinear)
                    assert hasattr(mod.w_out.qlinear, "_packed_params")
                    x1 = torch.randn(1, 1, cfg.d_ff)
                    assert torch.equal(mod.w_out(x1), mod.w_out.qlinear(x1))
                else:
                    assert isinstance(mod.w_out, PerTokenDynamicFakeQuantInt8Linear)

        for mod in q_raw.modules():
            if isinstance(mod, SwiGLUFFN):
                assert not isinstance(
                    mod.w_down,
                    (PerTokenDynamicQuantizedLinear, PerTokenDynamicFakeQuantInt8Linear),
                )
                if backend == "fake":
                    assert isinstance(mod.w_down, DynamicFakeQuantInt8Linear)
            elif isinstance(mod, StandardFFN):
                assert not isinstance(
                    mod.w_out,
                    (PerTokenDynamicQuantizedLinear, PerTokenDynamicFakeQuantInt8Linear),
                )
                if backend == "fake":
                    assert isinstance(mod.w_out, DynamicFakeQuantInt8Linear)

        # Verify estimate_model_bytes still discovers C++ `_packed_params` inside PerTokenDynamicQuantizedLinear
        if backend == "ao":
            assert abs(estimate_model_bytes(q_smart) - estimate_model_bytes(q_raw)) == 0

        with torch.no_grad():
            smart_logits = q_smart(src_ids, tgt_ids).logits
            raw_logits = q_raw(src_ids, tgt_ids).logits

        # Compare non-sink content token logits (positions 1..T-1) AND full-sequence logits
        mse_smart_content = (smart_logits[:, 1:] - fp32_logits[:, 1:]).pow(2).mean().item()
        mse_raw_content = (raw_logits[:, 1:] - fp32_logits[:, 1:]).pow(2).mean().item()
        mse_smart_all = (smart_logits - fp32_logits).pow(2).mean().item()
        mse_raw_all = (raw_logits - fp32_logits).pow(2).mean().item()

        assert mse_smart_content < 0.10 * mse_raw_content, (
            f"ffn={ffn_type} backend={backend}: expected smart content MSE ({mse_smart_content:.6e}) "
            f"<< raw content MSE ({mse_raw_content:.6e})"
        )
        assert mse_smart_all < 0.15 * mse_raw_all, (
            f"ffn={ffn_type} backend={backend}: expected smart total MSE ({mse_smart_all:.6e}) "
            f"<< raw total MSE ({mse_raw_all:.6e})"
        )


@pytest.mark.parametrize("mode", ["int8-weight-only", "int4"])
def test_tied_embeddings_share_underlying_qweight_and_scale_buffers(mode: QuantizeMode) -> None:
    torch.manual_seed(99)
    cfg = ModelConfig(
        vocab_size=384,
        d_model=64,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=128,
        ffn_type="swiglu",
        tie_embeddings=True,
    )
    model = Seq2SeqTransformer(cfg, pad_id=0).eval()
    q_model = quantize_seq2seq_model(model, mode, device="cpu")

    assert q_model.shared_embedding is not None
    assert q_model.encoder_embedding is q_model.shared_embedding
    assert q_model.decoder_embedding is q_model.shared_embedding

    if mode == "int8-weight-only":
        assert isinstance(q_model.shared_embedding, WeightOnlyInt8Embedding)
        assert isinstance(q_model.lm_head, WeightOnlyInt8Linear)
    else:
        assert isinstance(q_model.shared_embedding, WeightOnlyInt4Embedding)
        assert isinstance(q_model.lm_head, WeightOnlyInt4Linear)

    assert q_model.shared_embedding.qweight.data_ptr() == q_model.lm_head.qweight.data_ptr()
    assert q_model.shared_embedding.scale.data_ptr() == q_model.lm_head.scale.data_ptr()

    # Verify estimate_model_bytes counts shared tied buffers only once (1x, not 2x)
    untied_cfg = ModelConfig(
        vocab_size=384,
        d_model=64,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=128,
        ffn_type="swiglu",
        tie_embeddings=False,
    )
    untied_q = quantize_seq2seq_model(Seq2SeqTransformer(untied_cfg, pad_id=0).eval(), mode, device="cpu")
    assert estimate_model_bytes(q_model) < estimate_model_bytes(untied_q)

    # Verify cross-device `.to("meta")` keeps shared_embedding and lm_head buffers tied
    q_meta = quantize_seq2seq_model(model, mode, device="cpu")
    q_meta.to("meta")
    assert q_meta.shared_embedding.qweight is q_meta.lm_head.qweight  # type: ignore[union-attr]
    assert q_meta.shared_embedding.scale is q_meta.lm_head.scale  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("bits", "max_fp32_ratio"),
    [
        (8, 0.30),
        (4, 0.18),
    ],
)
def test_export_quantized_checkpoint_size_roundtrip_and_kv_beam_decoding(
    tmp_path: Path,
    export_tokenizer: PolyglotTokenizer,
    bits: Literal[8, 4],
    max_fp32_ratio: float,
) -> None:
    torch.manual_seed(123)
    cfg = PolyglotConfig(
        model=ModelConfig(
            vocab_size=export_tokenizer.vocab_size,
            d_model=128,
            n_heads=4,
            n_encoder_layers=3,
            n_decoder_layers=3,
            encoder_loops=2,
            d_ff=384,
            ffn_type="relu_sq",
            tie_embeddings=True,
            max_seq_len=64,
            dropout=0.0,
        ),
        data=DataConfig(direction="both"),
    )
    fp32_model = Seq2SeqTransformer(cfg.model, pad_id=export_tokenizer.pad_id).eval()

    # Save a bloated training-like checkpoint with optimizer + synthetic EMA/live/trainer buffers
    full_ckpt = tmp_path / "full_train.pt"
    opt = torch.optim.AdamW(fp32_model.parameters(), lr=1e-3)
    for p in fp32_model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    save_checkpoint(
        full_ckpt,
        model=fp32_model,
        tokenizer=export_tokenizer,
        cfg=cfg,
        optimizer=opt,
        step=5000,
        epoch=3,
        best_val_loss=1.875,
        metrics={"val_loss": 1.875},
    )
    bloated = torch.load(full_ckpt, map_location="cpu", weights_only=True)
    bloated["ema_shadow_fp32"] = {k: v.clone() for k, v in bloated["model_state_dict"].items()}
    bloated["live_model_state_dict"] = {k: v.clone() for k, v in bloated["model_state_dict"].items()}
    bloated["trainer_state"] = {"carnot_c": 0.42}
    torch.save(bloated, full_ckpt)
    del bloated

    edge_ckpt = tmp_path / f"model_int{bits}.pt"
    telemetry = export_quantized_checkpoint(full_ckpt, edge_ckpt, bits=bits, group_size=64)

    assert edge_ckpt.exists()
    for required_key in (
        "raw_checkpoint_mib",
        "fp32_weights_mib",
        "exported_mib",
        "compression_vs_fp32",
        "compression_vs_ckpt",
    ):
        assert required_key in telemetry
        assert float(telemetry[required_key]) > 0.0

    ratio_vs_fp32 = telemetry["exported_mib"] / telemetry["fp32_weights_mib"]
    assert ratio_vs_fp32 < max_fp32_ratio, (
        f"bits={bits}: exported_mib/fp32_weights_mib = {ratio_vs_fp32:.4f} >= {max_fp32_ratio}"
    )
    assert telemetry["compression_vs_ckpt"] > 3.0 * telemetry["compression_vs_fp32"]

    # Inspect raw serialized payload to verify stripping and tied deduplication
    raw_edge = torch.load(edge_ckpt, map_location="cpu", weights_only=True)
    assert raw_edge["quantized_format"] == QUANTIZED_FORMAT_V1
    assert raw_edge["bits"] == bits
    assert raw_edge["group_size"] == 64
    for stripped_key in (
        "optimizer_state_dict",
        "ema_shadow_fp32",
        "live_model_state_dict",
        "trainer_state",
    ):
        assert stripped_key not in raw_edge
    edge_sd = raw_edge["model_state_dict"]
    assert "shared_embedding.qweight" in edge_sd
    assert "lm_head.qweight" not in edge_sd
    assert "lm_head.weight" not in edge_sd
    assert "encoder_embedding.qweight" not in edge_sd
    assert "decoder_embedding.qweight" not in edge_sd

    # Round-trip through load_checkpoint() and verify bit-exact logits vs in-memory quantized model
    loaded_model, loaded_tok, loaded_cfg, loaded_meta = load_checkpoint(edge_ckpt, device="cpu")
    assert loaded_meta["quantized_format"] == QUANTIZED_FORMAT_V1
    assert loaded_meta["bits"] == bits
    assert loaded_meta["step"] == 5000
    assert loaded_cfg.model.d_model == 128
    assert loaded_model.shared_embedding is not None
    assert loaded_model.shared_embedding.qweight.data_ptr() == loaded_model.lm_head.qweight.data_ptr()  # type: ignore[attr-defined]

    expected_mode: QuantizeMode = "int8-weight-only" if bits == 8 else "int4"
    in_mem_q = quantize_seq2seq_model(fp32_model, expected_mode, device="cpu", group_size=64)

    src_ids = torch.tensor([[4, 15, 29, 44, 3], [5, 19, 31, 3, 0]], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 22, 35, 41], [2, 18, 27, 3]], dtype=torch.long)
    with torch.no_grad():
        logits_loaded = loaded_model(src_ids, tgt_ids).logits
        logits_in_mem = in_mem_q(src_ids, tgt_ids).logits
    assert torch.equal(logits_loaded, logits_in_mem)

    # End-to-end KV-cached Greedy (num_beams=1) and Beam-4 (num_beams=4) decoding
    translator = Translator(loaded_model, loaded_tok, device=torch.device("cpu"), precision="fp32")
    prompts = [
        "Hej København, hvordan går det i dag?",
        "Rødgrød med fløde smager fantastisk om sommeren.",
    ]
    greedy_res = translator.translate_batch(
        prompts,
        target_lang="en",
        cfg=InferenceConfig(num_beams=1, max_new_tokens=10, do_sample=False),
    )
    beam4_res = translator.translate_batch(
        prompts,
        target_lang="en",
        cfg=InferenceConfig(num_beams=4, max_new_tokens=10, do_sample=False),
    )
    assert len(greedy_res.translations) == 2
    assert len(beam4_res.translations) == 2
    assert greedy_res.generated_tokens > 0
    assert beam4_res.generated_tokens > 0

    # Also verify promoting an already-loaded edge checkpoint into CPU hardware dynamic int8
    promoted = quantize_seq2seq_model(loaded_model, "int8", device="cpu")
    tr_promoted = Translator(promoted, loaded_tok, device=torch.device("cpu"), precision="fp32")
    prom_res = tr_promoted.translate_batch(
        prompts[:1],
        target_lang="en",
        cfg=InferenceConfig(num_beams=2, max_new_tokens=8),
    )
    assert len(prom_res.translations) == 1


def test_cli_quantize_translate_evaluate_and_inspect(
    tmp_path: Path,
    mini_tokenizer: PolyglotTokenizer,
) -> None:
    """Exercise `polyglot quantize`, `translate --quantize`, `evaluate --compare-quantize`, and `inspect`."""
    torch.manual_seed(2026)
    data_root = tmp_path / "data"
    cfg = PolyglotConfig(
        model=ModelConfig(
            vocab_size=mini_tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_encoder_layers=2,
            n_decoder_layers=2,
            d_ff=128,
            ffn_type="relu_sq",
            max_seq_len=48,
            dropout=0.0,
        ),
        data=DataConfig(data_dir=str(data_root), direction="both"),
        training=TrainingConfig(canary_prompts=[]),
        inference=InferenceConfig(max_new_tokens=10, num_beams=2),
    )
    cache_dir = data_root / f"v{cfg.model.vocab_size}_len{cfg.model.max_seq_len}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    test_pairs_path = cache_dir / "test_pairs.jsonl"
    test_pairs = [
        ("Hej København, hvordan går det i dag?", "Hello Copenhagen, how are things going today?"),
        ("Rødgrød med fløde smager fantastisk om sommeren.", "Traditional Danish berry pudding with cream tastes wonderful in summer."),
    ]
    test_pairs_path.write_text(
        "\n".join(json.dumps({"da": da, "en": en}, ensure_ascii=False) for da, en in test_pairs)
        + "\n",
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "run"
    best_pt = ckpt_dir / "best.pt"
    model = Seq2SeqTransformer(cfg.model, pad_id=mini_tokenizer.pad_id).eval()
    save_checkpoint(
        best_pt,
        model=model,
        tokenizer=mini_tokenizer,
        cfg=cfg,
        step=1200,
        epoch=1,
        best_val_loss=2.5,
    )

    # 1. `polyglot quantize` default bits=8 with CPU Greedy + Beam-4 smoke benchmark
    res_q8 = runner.invoke(app, ["quantize", "-k", str(best_pt)])
    assert res_q8.exit_code == 0, res_q8.stdout
    out_int8 = ckpt_dir / "model_int8.pt"
    assert out_int8.exists()
    assert "polyglot_edge_v1" in res_q8.stdout
    assert "CPU Smoke Benchmark" in res_q8.stdout

    # 2. `polyglot quantize --bits 4 --no-benchmark`
    out_int4 = ckpt_dir / "custom_int4.pt"
    res_q4 = runner.invoke(
        app,
        ["quantize", "-k", str(best_pt), "-o", str(out_int4), "--bits", "4", "--no-benchmark"],
    )
    assert res_q4.exit_code == 0, res_q4.stdout
    assert out_int4.exists()

    # 3. `polyglot inspect` on exported edge checkpoint
    res_insp = runner.invoke(app, ["inspect", "-k", str(out_int8), "--device", "cpu"])
    assert res_insp.exit_code == 0, res_insp.stdout
    assert "polyglot_edge_v1" in res_insp.stdout

    # 4. `polyglot translate` with `--quantize int8` and directly on `custom_int4.pt`
    res_tr = runner.invoke(
        app,
        [
            "translate",
            "Hej København, hvordan går det i dag?",
            "-k",
            str(best_pt),
            "--quantize",
            "int8",
            "--device",
            "cpu",
            "--beams",
            "2",
            "--max-new-tokens",
            "8",
            "--raw",
        ],
    )
    assert res_tr.exit_code == 0, res_tr.stdout

    res_tr_edge = runner.invoke(
        app,
        [
            "translate",
            "Hello Copenhagen!",
            "-k",
            str(out_int4),
            "--device",
            "cpu",
            "--beams",
            "1",
            "--max-new-tokens",
            "8",
        ],
    )
    assert res_tr_edge.exit_code == 0, res_tr_edge.stdout

    # 5. `polyglot evaluate` single `--quantize int8` AND `--compare-quantize int4`
    res_ev_single = runner.invoke(
        app,
        [
            "evaluate",
            "-k",
            str(best_pt),
            "--quantize",
            "int8",
            "--split",
            "test",
            "--beams",
            "1",
            "--device",
            "cpu",
        ],
    )
    assert res_ev_single.exit_code == 0, res_ev_single.stdout
    assert "quantize=int8" in res_ev_single.stdout

    hyps_cmp_json = tmp_path / "cmp_hyps.json"
    res_ev_cmp = runner.invoke(
        app,
        [
            "evaluate",
            "-k",
            str(best_pt),
            "--compare-quantize",
            "int4",
            "--split",
            "test",
            "--beams",
            "1",
            "--bootstrap-samples",
            "20",
            "--save-hyps",
            str(hyps_cmp_json),
            "--device",
            "cpu",
        ],
    )
    assert res_ev_cmp.exit_code == 0, res_ev_cmp.stdout
    assert "q=int4" in res_ev_cmp.stdout
    saved_cmp = json.loads(hyps_cmp_json.read_text(encoding="utf-8"))
    assert saved_cmp["quantize_a"] == "none"
    assert saved_cmp["quantize_b"] == "int4"


@pytest.mark.parametrize("pos_encoding", ["learned", "sinusoidal"])
def test_edge_export_non_rope_positional_and_bias_and_chat_cli(
    tmp_path: Path,
    mini_tokenizer: PolyglotTokenizer,
    monkeypatch: pytest.MonkeyPatch,
    pos_encoding: Literal["learned", "sinusoidal"],
) -> None:
    """Verify learned/sinusoidal positional encodings, linear biases, decoder_loops=2, and `chat --quantize`."""
    torch.manual_seed(314)
    cfg = PolyglotConfig(
        model=ModelConfig(
            vocab_size=mini_tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_encoder_layers=3,
            n_decoder_layers=3,
            decoder_loops=2,
            d_ff=100,  # non-multiple of 64
            ffn_type="swiglu",
            pos_encoding=pos_encoding,
            bias=True,
            tie_embeddings=True,
            max_seq_len=32,
            dropout=0.0,
        ),
        inference=InferenceConfig(max_new_tokens=6, num_beams=2),
    )
    model = Seq2SeqTransformer(cfg.model, pad_id=mini_tokenizer.pad_id).eval()
    edge_pt = tmp_path / f"edge_{pos_encoding}_int4.pt"
    export_quantized_checkpoint((model, mini_tokenizer, cfg), edge_pt, bits=4, group_size=64)

    loaded, tok, _, _ = load_checkpoint(edge_pt, device="cpu")
    src_ids = torch.tensor([[4, 15, 29, 3]], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 22, 35]], dtype=torch.long)
    with torch.no_grad():
        logits = loaded(src_ids, tgt_ids).logits
    assert logits.shape == (1, 3, mini_tokenizer.vocab_size)
    assert torch.isfinite(logits).all()

    inputs = iter(["Hej København", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    res_chat = runner.invoke(
        app,
        [
            "chat",
            "-k",
            str(edge_pt),
            "--quantize",
            "int8",
            "--device",
            "cpu",
            "--beams",
            "1",
            "--history-file",
            str(tmp_path / "hist.txt"),
        ],
    )
    assert res_chat.exit_code == 0, res_chat.stdout



def test_int4_cpu_aten_int4pack_fast_path_accuracy_and_cache_invalidation() -> None:
    """Verify WeightOnlyInt4Linear uses native ATen _weight_int4pack_mm_for_cpu on 16x64-aligned shapes."""
    torch.manual_seed(2026)
    lin = nn.Linear(128, 64, bias=True)
    qlin = WeightOnlyInt4Linear.from_linear(lin, group_size=64)
    x = torch.randn(3, 5, 128)

    with torch.no_grad():
        y_fast = qlin(x)
        y_ref = torch.nn.functional.linear(x, qlin.dequantize(), qlin.bias)

    if hasattr(torch.ops.aten, "_weight_int4pack_mm_for_cpu"):
        assert getattr(qlin, "_cpu_int4pack_cache", None) is not None
    assert torch.allclose(y_fast, y_ref, atol=3e-2, rtol=3e-2)

    # Fallback when requires_grad=True preserves autograd through x
    x_grad = x.clone().requires_grad_(True)
    y_grad = qlin(x_grad)
    y_grad.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()

    # Reassigning qweight invalidates the data_ptr-keyed cache automatically
    old_cache = getattr(qlin, "_cpu_int4pack_cache", None)
    qlin.qweight = torch.full_like(qlin.qweight, 0x88)  # 8 - 8 = 0 everywhere
    with torch.no_grad():
        y_zero = qlin(x)
    if old_cache is not None:
        assert getattr(qlin, "_cpu_int4pack_cache")[0] != old_cache[0]
    expected_bias = qlin.bias.view(1, 1, -1).expand_as(y_zero)  # type: ignore[union-attr]
    assert torch.allclose(y_zero, expected_bias, atol=1e-5)
