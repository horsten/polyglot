"""Unit tests for the SVD-free Apochromatic Polar Notch lens and cross-batch-size continuation handoff."""

from __future__ import annotations

from pathlib import Path
import torch

from polyglot.config import OptimConfig
from polyglot.llm.checkpoint import save_llm_checkpoint
from polyglot.llm.config import PolyglotLLMConfig
from polyglot.llm.trainer import LLMTrainer
from polyglot.optim.muon import (
    Muon,
    apply_polar_spectral_notch_batched,
    zeropower_via_polar_express,
)


def test_polar_spectral_notch_zero_kappa_is_identity() -> None:
    torch.manual_seed(0)
    u = torch.randn(3, 32, 48, dtype=torch.float32)
    o = zeropower_via_polar_express(u, steps=8, dtype=torch.float32)
    out = apply_polar_spectral_notch_batched(u, o, kappa=0.0, power=2)
    assert torch.equal(out, o)


def test_polar_spectral_notch_damps_common_head_and_sharpens_rare_tail_across_srank() -> None:
    """Verify exact singular-value band-pass behavior across both low-SRank and high-SRank matrices."""
    torch.manual_seed(7)
    d = 64
    q_left, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    q_right, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))

    for n_common in (1, 12):
        sigmas = torch.full((d,), 0.02, dtype=torch.float64)
        sigmas[:n_common] = 1.0
        sigmas[-8:] = 0.0  # pure zero/noise modes
        g = (q_left * sigmas.unsqueeze(0)) @ q_right.T
        o = zeropower_via_polar_express(g, steps=12, l0="1e-4", dtype=torch.float64)

        kappa = 0.45
        o_lens = apply_polar_spectral_notch_batched(g, o, kappa=kappa, power=2)

        # 1. Exact Frobenius norm conservation (`||O_lens||_F == ||O||_F`)
        frob_before = float(torch.linalg.matrix_norm(o, ord="fro"))
        frob_after = float(torch.linalg.matrix_norm(o_lens, ord="fro"))
        assert abs(frob_before - frob_after) / frob_before < 1e-10

        # 2. Strictly positive-definite descent (`<O_lens, G> > 0`)
        inner = float((o_lens * g).sum())
        assert inner > 0.0

        # 3. Project back into `(q_left, q_right)` singular basis to inspect transfer gains
        gains = torch.diagonal(q_left.T @ o_lens @ q_right)
        common_gain = float(gains[:n_common].mean())
        rare_gain = float(gains[n_common : d - 8].mean())
        zero_gain = float(gains[-8:].abs().max())

        # Rare coherent tail modes receive ~1.8x higher gain than dominant common modes!
        ratio = rare_gain / common_gain
        expected_ratio = (1.0 - kappa * (0.02**2)) / (1.0 - kappa / (1.01**2))
        assert abs(ratio - expected_ratio) < 0.04, (
            f"n_common={n_common}: expected rare/common ratio ~{expected_ratio:.3f}, got {ratio:.3f}"
        )
        # Frobenius redistribution strictly boosts rare tail gain above 1.0!
        assert rare_gain > 1.005
        assert common_gain < 0.92
        assert zero_gain < 1e-10


def test_polar_notch_fused_vs_unfused_muon_step_parity() -> None:
    """Fused persistent-3D bucket step and unfused fallback produce matching notched updates."""
    torch.manual_seed(123)
    w_init = torch.randn(48, 32, dtype=torch.float32)
    g = torch.randn(48, 32, dtype=torch.float32)

    p_fused = torch.nn.Parameter(w_init.clone())
    p_unfused = torch.nn.Parameter(w_init.clone())
    p_fused.grad = g.clone()
    p_unfused.grad = g.clone()

    opt_fused = Muon(
        [p_fused],
        lr=0.02,
        weight_decay=0.0,
        ortho_method="polar_express",
        ns_steps=8,
        polar_notch_kappa=0.45,
        polar_notch_power=2,
        fused_step=True,
        compile_ns=False,
    )
    opt_unfused = Muon(
        [p_unfused],
        lr=0.02,
        weight_decay=0.0,
        ortho_method="polar_express",
        ns_steps=8,
        polar_notch_kappa=0.45,
        polar_notch_power=2,
        fused_step=False,
        compile_ns=False,
    )
    opt_fused.step()
    opt_unfused.step()
    assert torch.allclose(p_fused.data, p_unfused.data, atol=2e-3, rtol=2e-3)


def test_cross_batch_size_carnot_history_rescaling_on_resume(tmp_path: Path) -> None:
    """Resuming a 32k-tok/step checkpoint under a 128k-tok/step superbatch rescales Carnot history cleanly."""
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rich.console import Console
    from polyglot.storage import StorageConfig

    class _DummyTok:
        vocab_size = 128
        bos_token_id = 1

        def encode(self, text: str | list[str], *, prepend_bos: bool = False, num_threads: int = 1):
            _ = num_threads
            enc1 = lambda s: ([1] if prepend_bos else []) + [2 + (ord(c) % 120) for c in s]
            return enc1(text) if isinstance(text, str) else [enc1(t) for t in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids if i != 1)

        def compute_token_bytes(self, device="cpu"):
            tb = torch.ones(self.vocab_size, dtype=torch.int64, device=device)
            tb[1] = 0
            return tb

        def metadata(self):
            return {"vocab_size": 128, "bos_token_id": 1}

    sdir = tmp_path / "shards"
    sdir.mkdir(parents=True, exist_ok=True)
    docs = [f"document {i} " * 20 for i in range(48)]
    tr_p = sdir / "shard_00000.parquet"
    va_p = sdir / "shard_00001.parquet"
    pq.write_table(pa.table({"text": docs}), tr_p, row_group_size=16)
    pq.write_table(pa.table({"text": docs}), va_p, row_group_size=16)
    tok = _DummyTok()

    base_out = tmp_path / "run_32k"
    cfg_32k = PolyglotLLMConfig.from_dict(
        {
            "model": {
                "vocab_size": 128,
                "d_model": 32,
                "n_layers": 2,
                "n_loops": 2,
                "n_heads": 4,
                "d_ff": 64,
                "max_seq_len": 16,
                "ffn_type": "relu_sq",
            },
            "data": {
                "seq_len": 16,
                "buffer_size": 16,
            },
            "optim": {
                "muon_lr": 0.01,
                "adamw_lr": 0.001,
                "scheduler": "constant",
                "warmup_steps": 0,
                "muon_ortho": "polar_express",
                "muon_ns_steps": 5,
                "muon_equipartition": True,
                "muon_subspace_torch": True,
                "muon_torch_trace_norm": True,
            },
            "training": {
                "output_dir": str(base_out),
                "archive_dir": None,
                "device": "cpu",
                "precision": "fp32",
                "compile": False,
                "device_batch_size": 2,
                "grad_accum_steps": 1,  # 32 tok/step
                "max_steps": 2,
                "eval_tokens": 128,
                "ema_shadow_decay": 0.99,
                "carnot_control": True,
                "carnot_monitor_sequences": 0,
            },
            "storage": StorageConfig(library_dir="none").to_dict(),
        }
    )
    tr_32k = LLMTrainer(
        cfg_32k,
        tokenizer=tok,  # type: ignore[arg-type]
        train_shards=[tr_p],
        val_shard=va_p,
        console=Console(file=io.StringIO(), force_terminal=False),
    )
    ckpt_p = base_out / "step_092000.pt"
    save_llm_checkpoint(
        ckpt_p,
        model=tr_32k.raw_model,
        cfg=cfg_32k,
        tokenizer_meta=tr_32k.tokenizer.metadata(),
        optimizer=tr_32k.optimizer,
        dataloader_state=tr_32k.train_stream.state_dict(include_buffer=True),
        live_model_state_dict=tr_32k._export_live_model_state_dict(),
        ema_shadow_fp32=tr_32k._ema_shadow_fp32,
        trainer_state={
            "carnot_state_c": 0.011,
            "carnot_val_history": [(90000, 2.755), (91000, 2.750), (92000, 2.745)],
            "homeo_muon_cap": 15.0,
            "homeo_adamw_cap": 8.0,
        },
        step=92000,
        epoch=1,
        tokens_seen=92000 * 32,
        best_val_loss=2.745,
        best_val_bpb=0.836,
        best_core_metric=0.18,
    )

    fork_out = tmp_path / "fork_128k"
    raw_128k = cfg_32k.to_dict()
    raw_128k["optim"]["muon_polar_notch_kappa"] = 0.45
    raw_128k["optim"]["muon_polar_notch_power"] = 2
    raw_128k["training"].update(
        {
            "output_dir": str(fork_out),
            "archive_dir": None,
            "device_batch_size": 2,
            "grad_accum_steps": 4,  # 128 tok/step (4x batch size!)
            "batch_scale_ref_tokens": 32,
            "batch_lr_scale_power": 0.5,
            "batch_ema_scale_power": 1.0,
            "max_steps": 92002,
        }
    )
    cfg_128k = PolyglotLLMConfig.from_dict(raw_128k)
    tr_128k = LLMTrainer(
        cfg_128k,
        resume_from=ckpt_p,
        tokenizer=tok,  # type: ignore[arg-type]
        train_shards=[tr_p],
        val_shard=va_p,
        console=Console(file=io.StringIO(), force_terminal=False),
    )
    assert tr_128k.start_step == 92000
    assert tr_128k.tokens_seen == 92000 * 32
    # 1000 steps @ 32 tok/step == 250 steps @ 128 tok/step!
    assert tr_128k._carnot_val_history == [
        (91500, 2.755),
        (91750, 2.750),
        (92000, 2.745),
    ]
    assert abs(tr_128k._carnot_state_c - 0.011) < 1e-9
    assert abs(tr_128k._eff_ema_shadow_decay - (0.99**4)) < 1e-9
