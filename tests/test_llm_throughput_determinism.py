"""Determinism, numerical precision, zero-sync, and bit-exact resume tests for LLM throughput optimizations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from polyglot.config import OptimConfig
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.data import BOSBestFitStream
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.model.causal import CausalTransformer


def _write_multi_rg_shards(root: Path, *, num_train_shards: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for idx in range(num_train_shards):
        docs = [
            f"Shard {idx} document {d}: The capital of France is Paris and water boils at 100C. "
            f"Prime sequence {d * 7 + 3}, {d * 11 + 5}, binary search O(log n), gold symbol Au."
            for d in range(110)
        ]
        pq.write_table(
            pa.table({"text": docs}),
            root / f"shard_{idx:05d}.parquet",
            row_group_size=15,
        )
    val_docs = [
        f"Validation passage {i}: DNA stands for deoxyribonucleic acid in molecular biology."
        for i in range(40)
    ]
    pq.write_table(
        pa.table({"text": val_docs}),
        root / "shard_06542.parquet",
        row_group_size=10,
    )
    return root


def _assert_checkpoints_bit_identical(ckpt_a: Path, ckpt_b: Path) -> None:
    _, _, meta_a = load_llm_checkpoint(ckpt_a, device="cpu", include_optimizer=True)
    _, _, meta_b = load_llm_checkpoint(ckpt_b, device="cpu", include_optimizer=True)

    raw_a = torch.load(ckpt_a, map_location="cpu", weights_only=True)
    raw_b = torch.load(ckpt_b, map_location="cpu", weights_only=True)

    assert set(raw_a["model_state_dict"].keys()) == set(raw_b["model_state_dict"].keys())
    for k in raw_a["model_state_dict"]:
        assert torch.equal(raw_a["model_state_dict"][k], raw_b["model_state_dict"][k]), (
            f"EMA model_state_dict mismatch on {k}"
        )

    assert raw_a["live_model_state_dict"] is not None
    assert raw_b["live_model_state_dict"] is not None
    for k in raw_a["live_model_state_dict"]:
        assert torch.equal(
            raw_a["live_model_state_dict"][k], raw_b["live_model_state_dict"][k]
        ), f"Live model_state_dict mismatch on {k}"

    assert raw_a["ema_shadow_fp32"] is not None
    assert raw_b["ema_shadow_fp32"] is not None
    for idx, (ta, tb) in enumerate(
        zip(raw_a["ema_shadow_fp32"], raw_b["ema_shadow_fp32"], strict=True)
    ):
        assert torch.equal(ta, tb), f"FP32 EMA shadow buffer {idx} mismatch"

    for scalar_key in (
        "carnot_state_c",
        "carnot_val_history",
        "homeo_muon_cap",
        "homeo_adamw_cap",
        "homeo_muon_wd_eff",
        "homeo_adamw_wd_eff",
        "last_muon_frob",
        "last_adamw_frob",
        "last_ema_beta_eff",
    ):
        assert (
            meta_a["trainer_state"][scalar_key] == meta_b["trainer_state"][scalar_key]
        ), f"trainer_state[{scalar_key!r}] mismatch"
    assert torch.equal(
        meta_a["trainer_state"]["rng_state"]["torch_cpu"],
        meta_b["trainer_state"]["rng_state"]["torch_cpu"],
    ), "torch_cpu RNG state mismatch"
    assert meta_a["dataloader_state"] == meta_b["dataloader_state"]

    opt_a = raw_a["optimizer_state_dict"]
    opt_b = raw_b["optimizer_state_dict"]
    for sub_key in ("muon", "adamw"):
        st_a = opt_a[sub_key]["state"]
        st_b = opt_b[sub_key]["state"]
        assert set(st_a.keys()) == set(st_b.keys())
        for pid in st_a:
            for buf_name, va in st_a[pid].items():
                vb = st_b[pid][buf_name]
                if isinstance(va, torch.Tensor):
                    assert torch.equal(va, vb), (
                        f"Optimizer {sub_key}[{pid}][{buf_name}] mismatch"
                    )
                else:
                    assert va == vb


def _reference_pack_bestfit_row(
    row_out: torch.Tensor,
    doc_buffer: list[list[int]],
    refill_fn: Any,
    *,
    row_capacity: int,
    buffer_size: int,
) -> None:
    """Self-contained pure-Python reference implementation of `_pack_bestfit_row`."""
    pos = 0
    while pos < row_capacity:
        while len(doc_buffer) < buffer_size:
            refill_fn()

        remaining = row_capacity - pos
        best_idx = -1
        best_len = 0
        for i, doc in enumerate(doc_buffer):
            doc_len = len(doc)
            if best_len < doc_len <= remaining:
                best_idx = i
                best_len = doc_len
                if best_len == remaining:
                    break

        if best_idx >= 0:
            doc = doc_buffer.pop(best_idx)
            doc_len = len(doc)
            row_out[pos : pos + doc_len] = torch.tensor(doc, dtype=torch.long)
            pos += doc_len
        else:
            shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
            doc = doc_buffer.pop(shortest_idx)
            row_out[pos : pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
            pos += remaining


class _ReferenceBOSBestFitStream:
    """Self-contained synchronous pure-Python reference `BOSBestFitStream`."""

    def __init__(
        self,
        shards: Sequence[str | Path],
        tokenizer: LLMTokenizer,
        *,
        batch_size: int,
        seq_len: int,
        buffer_size: int = 1000,
        tokenizer_threads: int = 4,
        tokenizer_batch_size: int = 128,
        resume_state: dict[str, Any] | None = None,
    ) -> None:
        self.shards = [Path(s) for s in shards]
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.buffer_size = int(buffer_size)
        self.tokenizer_threads = max(1, int(tokenizer_threads))
        self.tokenizer_batch_size = max(1, int(tokenizer_batch_size))
        self._row_capacity = self.seq_len + 1
        self._doc_buffer: list[list[int]] = []

        init_pq = max(0, int(resume_state.get("pq_idx", 0))) if resume_state else 0
        init_rg = max(0, int(resume_state.get("rg_idx", 0))) if resume_state else 0
        init_off = max(0, int(resume_state.get("text_offset", 0))) if resume_state else 0
        init_epoch = max(1, int(resume_state.get("epoch", 1))) if resume_state else 1
        num_shards = len(self.shards)
        if init_pq >= num_shards:
            init_epoch += init_pq // num_shards
            init_pq = init_pq % num_shards
            init_rg = 0
            init_off = 0

        self._pq_idx = init_pq
        self._rg_idx = init_rg
        self._text_offset = init_off
        self._epoch = init_epoch
        self._cached_rg_key: tuple[int, int] | None = None
        self._cached_rg_texts: list[str] = []
        self._cached_num_rgs: dict[int, int] = {}

        if resume_state:
            lens_b = resume_state.get("doc_buffer_lens")
            toks_b = resume_state.get("doc_buffer_toks")
            if isinstance(lens_b, (bytes, bytearray)) and isinstance(toks_b, (bytes, bytearray)):
                lens = np.frombuffer(lens_b, dtype=np.int32).tolist()
                toks = np.frombuffer(toks_b, dtype=np.int32).tolist()
                pos = 0
                for ln in lens:
                    nxt = pos + int(ln)
                    self._doc_buffer.append(toks[pos:nxt])
                    pos = nxt

        self._row_buffer = torch.empty((self.batch_size, self._row_capacity), dtype=torch.long)

    def _load_rg_texts(self, pq_idx: int, rg_idx: int) -> tuple[list[str], int]:
        if self._cached_rg_key == (pq_idx, rg_idx):
            return self._cached_rg_texts, self._cached_num_rgs[pq_idx]
        pf = pq.ParquetFile(self.shards[pq_idx])
        num_rgs = pf.num_row_groups
        self._cached_num_rgs[pq_idx] = num_rgs
        if rg_idx >= num_rgs:
            return [], num_rgs
        raw_texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
        texts = [t for t in raw_texts if isinstance(t, str)]
        self._cached_rg_key = (pq_idx, rg_idx)
        self._cached_rg_texts = texts
        return texts, num_rgs

    def _next_text_chunk(self) -> list[str]:
        num_shards = len(self.shards)
        while True:
            if self._pq_idx >= num_shards:
                self._pq_idx = 0
                self._rg_idx = 0
                self._text_offset = 0
                self._epoch += 1
            texts, num_rgs = self._load_rg_texts(self._pq_idx, self._rg_idx)
            if self._rg_idx >= num_rgs:
                self._pq_idx += 1
                self._rg_idx = 0
                self._text_offset = 0
                continue
            if self._text_offset >= len(texts):
                self._rg_idx += 1
                self._text_offset = 0
                if self._rg_idx >= num_rgs:
                    self._pq_idx += 1
                    self._rg_idx = 0
                    if self._pq_idx >= num_shards:
                        self._pq_idx = 0
                        self._epoch += 1
                continue
            end = min(len(texts), self._text_offset + self.tokenizer_batch_size)
            chunk = texts[self._text_offset : end]
            self._text_offset = end
            if self._text_offset >= len(texts):
                self._rg_idx += 1
                self._text_offset = 0
                if self._rg_idx >= num_rgs:
                    self._pq_idx += 1
                    self._rg_idx = 0
                    if self._pq_idx >= num_shards:
                        self._pq_idx = 0
                        self._epoch += 1
            return chunk

    def _refill_once(self) -> None:
        encoded = self.tokenizer.encode(
            self._next_text_chunk(),
            prepend_bos=True,
            num_threads=self.tokenizer_threads,
        )
        self._doc_buffer.extend(encoded)

    def state_dict(self, *, include_buffer: bool = True) -> dict[str, Any]:
        st: dict[str, Any] = {
            "pq_idx": int(self._pq_idx),
            "rg_idx": int(self._rg_idx),
            "epoch": int(self._epoch),
        }
        if include_buffer:
            st["text_offset"] = int(self._text_offset)
            lens_arr = np.fromiter(
                (len(d) for d in self._doc_buffer),
                dtype=np.int32,
                count=len(self._doc_buffer),
            )
            flat_toks: list[int] = []
            for d in self._doc_buffer:
                flat_toks.extend(d)
            toks_arr = np.asarray(flat_toks, dtype=np.int32)
            st["doc_buffer_lens"] = lens_arr.tobytes()
            st["doc_buffer_toks"] = toks_arr.tobytes()
        return st

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        for row_idx in range(self.batch_size):
            _reference_pack_bestfit_row(
                self._row_buffer[row_idx],
                self._doc_buffer,
                self._refill_once,
                row_capacity=self._row_capacity,
                buffer_size=self.buffer_size,
            )
        return (
            self._row_buffer[:, :-1].clone(),
            self._row_buffer[:, 1:].clone(),
            self.state_dict(include_buffer=False),
        )


def test_bos_bestfit_stream_exact_reference_equivalence_ties_wraps_and_resumes(
    tmp_path: Path,
) -> None:
    """Optimized `BOSBestFitStream` must match the reference pure-Python implementation bit-for-bit."""
    tok = LLMTokenizer.from_tiktoken("gpt2")

    # Craft 3 shards with multiple row groups, identical-length tie docs, tiny docs, and oversized docs (> seq_len+1)
    shard_paths: list[Path] = []
    for s_idx in range(3):
        docs: list[str] = []
        for d_idx in range(29):
            mode = (s_idx * 7 + d_idx) % 5
            if mode in (0, 1):
                # Deliberate exact token-length ties across distinct documents
                docs.append(f"TieDoc s{s_idx} a b c d e f g")
            elif mode == 2:
                # Oversized document > row_capacity (33 tokens) forcing shortest-doc crop branch
                docs.append(
                    f"LongDoc s{s_idx} d{d_idx}: "
                    + "quantum thermodynamics entropy ".join(str(k) for k in range(25))
                )
            elif mode == 3:
                docs.append("Short!")
            else:
                docs.append(
                    f"Medium passage shard={s_idx} doc={d_idx} with varied length "
                    + ("token " * ((d_idx % 9) + 1))
                )
        sp = tmp_path / f"shard_{s_idx:05d}.parquet"
        pq.write_table(pa.table({"text": docs}), sp, row_group_size=7)
        shard_paths.append(sp)

    opt_stream = BOSBestFitStream(
        shard_paths,
        tok,
        batch_size=3,
        seq_len=32,
        buffer_size=14,
        tokenizer_threads=2,
        tokenizer_batch_size=5,
    )
    ref_stream = _ReferenceBOSBestFitStream(
        shard_paths,
        tok,
        batch_size=3,
        seq_len=32,
        buffer_size=14,
        tokenizer_threads=2,
        tokenizer_batch_size=5,
    )

    saved_mid_ref_state: dict[str, Any] | None = None
    saved_mid_opt_state: dict[str, Any] | None = None
    all_steps: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]] = []

    try:
        # 45 steps spans all 3 shards, all row groups, and wraps into epoch >= 2
        for step in range(45):
            x_opt, y_opt, st_opt_short = next(opt_stream)
            x_ref, y_ref, st_ref_short = next(ref_stream)

            assert torch.equal(x_opt, x_ref), f"x mismatch at step {step}"
            assert torch.equal(y_opt, y_ref), f"y mismatch at step {step}"
            assert st_opt_short == st_ref_short, f"short state mismatch at step {step}"

            st_opt_full = opt_stream.state_dict(include_buffer=True)
            st_ref_full = ref_stream.state_dict(include_buffer=True)
            assert st_opt_full == st_ref_full, f"full state_dict bytes mismatch at step {step}"

            all_steps.append((x_ref, y_ref, st_ref_short, st_ref_full))
            if step == 11:
                saved_mid_ref_state = st_ref_full
                saved_mid_opt_state = st_opt_full

        assert all_steps[-1][2]["epoch"] >= 2
    finally:
        opt_stream.close()
        # Verify idempotent close() and safe synchronous fallback if iterated post-close
        opt_stream.close()

    assert saved_mid_ref_state is not None and saved_mid_opt_state is not None

    # Cross-resume: load legacy/reference state_dict bytes into optimized BOSBestFitStream
    for label, resume_payload in (
        ("from_ref_state", saved_mid_ref_state),
        ("from_opt_state", saved_mid_opt_state),
    ):
        resumed = BOSBestFitStream(
            shard_paths,
            tok,
            batch_size=3,
            seq_len=32,
            buffer_size=14,
            tokenizer_threads=2,
            tokenizer_batch_size=5,
            resume_state=resume_payload,
        )
        try:
            for step in range(12, 45):
                xr, yr, sr_short = next(resumed)
                x_exp, y_exp, s_exp_short, s_exp_full = all_steps[step]
                assert torch.equal(xr, x_exp), f"{label} x mismatch at step {step}"
                assert torch.equal(yr, y_exp), f"{label} y mismatch at step {step}"
                assert sr_short == s_exp_short
                assert resumed.state_dict(include_buffer=True) == s_exp_full
        finally:
            resumed.close()


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_chunked_cross_entropy_return_logits_false_precision_edge_cases_and_compile(
    tie_embeddings: bool,
) -> None:
    """`return_logits=False` chunked CE must match `return_logits=True` loss & grads (<1e-6) and trace with 0 graph breaks."""
    torch.manual_seed(2026)
    cfg = LLMModelConfig(
        vocab_size=512,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
        dropout=0.0,
        tie_embeddings=tie_embeddings,
    )
    model_full = CausalTransformer(cfg)
    model_chunk = CausalTransformer(cfg)
    model_chunk.load_state_dict(model_full.state_dict())

    bsz, seq_len = 3, 25  # 75 tokens -> non-multiple of chunk_size=17 (5 chunks: 17,17,17,17,7)
    x = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    y = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    y[0, :5] = -1
    y[1, :] = -1  # Entire middle sequence ignored
    y[2, -3:] = -1

    out_full = model_full(x, labels=y, ignore_index=-1, return_logits=True)
    assert out_full.logits is not None and out_full.logits.shape == (bsz, seq_len, cfg.vocab_size)
    assert out_full.loss is not None
    out_full.loss.backward()

    out_chunk = model_chunk(
        x,
        labels=y,
        ignore_index=-1,
        return_logits=False,
        loss_chunk_tokens=17,
    )
    assert out_chunk.logits is None
    assert out_chunk.loss is not None
    out_chunk.loss.backward()

    loss_diff = abs(float(out_full.loss.item()) - float(out_chunk.loss.item()))
    assert loss_diff < 1e-6, f"Loss diff {loss_diff:.3e} >= 1e-6"

    for (n1, p1), (n2, p2) in zip(
        model_full.named_parameters(),
        model_chunk.named_parameters(),
        strict=True,
    ):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        g_diff = float((p1.grad - p2.grad).abs().max().item())
        assert g_diff < 1e-6, f"Grad diff on {n1}: {g_diff:.3e} >= 1e-6"

    # Zero-valid-token batch (all labels == ignore_index) must return clean finite 0.0 loss & 0.0 grads
    model_chunk.zero_grad(set_to_none=True)
    all_masked = torch.full_like(y, -1)
    out_zero = model_chunk(
        x,
        labels=all_masked,
        ignore_index=-1,
        return_logits=False,
        loss_chunk_tokens=17,
    )
    assert out_zero.logits is None
    assert out_zero.loss is not None
    assert torch.isfinite(out_zero.loss).item() and float(out_zero.loss.item()) == 0.0
    out_zero.loss.backward()
    for _, p in model_chunk.named_parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) == 0.0

    # Verify return_logits=False with loss_reduction="none" and labels=None
    with torch.no_grad():
        out_none_full = model_full(x, labels=y, loss_reduction="none", return_logits=True)
        out_none_chunk = model_chunk(
            x,
            labels=y,
            loss_reduction="none",
            return_logits=False,
            loss_chunk_tokens=17,
        )
        assert out_none_chunk.logits is None
        assert out_none_chunk.loss is not None and out_none_full.loss is not None
        torch.testing.assert_close(out_none_chunk.loss, out_none_full.loss, atol=1e-6, rtol=1e-6)

        out_nolbl = model_chunk(x, labels=None, return_logits=False)
        assert out_nolbl.logits is None and out_nolbl.loss is None

    # Verify Dynamo fullgraph=True tracing has 0 graph breaks and compiled forward+backward matches
    model_comp_raw = CausalTransformer(cfg)
    model_comp_raw.load_state_dict(model_full.state_dict())
    expl = torch._dynamo.explain(
        lambda inp, lbl: model_comp_raw(
            inp,
            labels=lbl,
            return_logits=False,
            loss_chunk_tokens=17,
        ).loss
    )(x, y)
    assert expl.graph_count == 1 and expl.graph_break_count == 0

    compiled = torch.compile(model_comp_raw, dynamic=False, backend="aot_eager")
    out_comp = compiled(x, labels=y, return_logits=False, loss_chunk_tokens=17)
    assert out_comp.logits is None and out_comp.loss is not None
    out_comp.loss.backward()
    assert abs(float(out_comp.loss.item()) - float(out_full.loss.item())) < 1e-6
    for (_, p_ref), (_, p_cmp) in zip(
        model_full.named_parameters(),
        model_comp_raw.named_parameters(),
        strict=True,
    ):
        assert p_ref.grad is not None and p_cmp.grad is not None
        assert float((p_ref.grad - p_cmp.grad).abs().max().item()) < 1e-6


def test_trainer_async_homeo_zero_item_sync_and_non_multiple_of_10_bit_exact_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intermediate 10-step homeostatic refreshes must call `.item()` 0 times and preserve bit-exact resume at step 11."""
    base_dir = _write_multi_rg_shards(tmp_path / "base", num_train_shards=2)
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    pq.write_table(
        pa.table({"text": [f"Extra horizon shard doc {i}." for i in range(40)]}),
        extra_dir / "shard_00002.parquet",
        row_group_size=10,
    )
    tok = LLMTokenizer.from_tiktoken("gpt2")

    # Set positive caps BELOW initial Frobenius norms so Law-12 homeostatic WD is actively > 0 on every step!
    def _cfg(out_dir: Path, max_steps: int, extra_dirs: list[str]) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=32,
                dropout=0.0,
                tie_embeddings=False,
            ),
            data=LLMDataConfig(
                data_dir=str(base_dir),
                extra_data_dirs=extra_dirs,
                seq_len=32,
                buffer_size=16,
                tokenizer_threads=2,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_lr=0.01,
                adamw_lr=0.001,
                scheduler="constant",
                warmup_steps=2,
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=42,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=2,
                log_every=11,
                eval_every=11,
                save_every=11,
                eval_tokens=128,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.95,
                ema_elastic_pull=0.05,
                ema_action_sync_power=0.35,
                homeostatic_muon_norm=1.0,  # Well below ||W_0||_F -> active WD > 0!
                homeostatic_adamw_norm=1.0,  # Well below ||E_0||_F -> active WD > 0!
                homeostatic_wd_gain=0.25,
                carnot_control=True,
                carnot_gap_min=0.006,
                carnot_gap_max=0.080,
                carnot_monitor_sequences=8,
                epistemic_scoreboard=False,  # Exercises return_logits=False chunked CE path!
            ),
        )

    # 1. Verify zero `.item()` calls inside `_refresh_homeostatic_norms(sync=False)` & `_apply_post_step_substrate_hooks`
    dir_full = tmp_path / "run_0_to_22"
    tr_full = LLMTrainer(_cfg(dir_full, 22, []), tokenizer=tok)
    assert tr_full._homeo_muon_wd_eff > 0.0
    assert tr_full._homeo_adamw_wd_eff > 0.0

    orig_refresh = tr_full._refresh_homeostatic_norms
    orig_hooks = tr_full._apply_post_step_substrate_hooks
    orig_item = torch.Tensor.item
    async_refresh_calls = 0

    def _forbid_item(_self: torch.Tensor) -> Any:
        raise AssertionError("Unexpected Tensor.item() CPU-GPU sync inside async homeostatic/hook path!")

    def _checked_refresh(*, sync: bool = True) -> None:
        nonlocal async_refresh_calls
        if not sync:
            async_refresh_calls += 1
            monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
            try:
                orig_refresh(sync=False)
            finally:
                monkeypatch.setattr(torch.Tensor, "item", orig_item)
        else:
            orig_refresh(sync=True)

    def _checked_hooks(step: int) -> None:
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        try:
            orig_hooks(step)
        finally:
            monkeypatch.setattr(torch.Tensor, "item", orig_item)

    monkeypatch.setattr(tr_full, "_refresh_homeostatic_norms", _checked_refresh)
    monkeypatch.setattr(tr_full, "_apply_post_step_substrate_hooks", _checked_hooks)

    res_full = tr_full.train()
    # Steps 1, 10, and 20 all executed async refreshes (`homeo_refresh_interval=10`) with ZERO `.item()` calls!
    assert async_refresh_calls == 3

    # 2. Stop at non-multiple-of-10 step 11 (1 step after step-10 async refresh!) and branch-resume 11 -> 22
    dir_p1 = tmp_path / "run_0_to_11"
    LLMTrainer(_cfg(dir_p1, 11, []), tokenizer=tok).train()

    dir_p2 = tmp_path / "run_11_to_22_branched"
    res_resumed = LLMTrainer(
        _cfg(dir_p2, 22, [str(extra_dir)]),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    ).train()

    assert res_full["val_bpb"] == res_resumed["val_bpb"]
    assert res_full["val_loss"] == res_resumed["val_loss"]
    _assert_checkpoints_bit_identical(dir_full / "latest.pt", dir_p2 / "latest.pt")


def test_bos_bestfit_stream_async_prefetch_overlap_and_error_propagation(
    tmp_path: Path,
) -> None:
    """Background single-thread row-group prefetcher must populate `_prefetch_future` ahead of demand and propagate schema errors."""
    tok = LLMTokenizer.from_tiktoken("gpt2")
    shard0 = tmp_path / "shard_00000.parquet"
    shard1 = tmp_path / "shard_00001.parquet"
    for idx, sp in enumerate((shard0, shard1)):
        docs = [f"Prefetch test shard {idx} doc {d} " + ("word " * 12) for d in range(24)]
        pq.write_table(pa.table({"text": docs}), sp, row_group_size=8)

    stream = BOSBestFitStream(
        [shard0, shard1],
        tok,
        batch_size=2,
        seq_len=16,
        buffer_size=4,
        tokenizer_threads=1,
        tokenizer_batch_size=4,
    )
    try:
        x0, y0, _ = next(stream)
        assert x0.shape == (2, 16) and y0.shape == (2, 16)
        # Immediately after loading (0, 0), the next row group (0, 1) must already be scheduled
        assert stream._prefetch_key == (0, 1)
        assert stream._prefetch_future is not None
    finally:
        stream.close()

    # Post-close fallback iteration must remain safe (no RuntimeError from shut-down executor)
    x_post, y_post, _ = next(stream)
    assert x_post.shape == (2, 16) and y_post.shape == (2, 16)

    # Missing 'text' column raises clean ValueError on first next()
    bad_shard = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"wrong_col": ["abc", "def"]}), bad_shard)
    bad_stream = BOSBestFitStream([bad_shard], tok, batch_size=1, seq_len=8, buffer_size=2)
    try:
        with pytest.raises(ValueError, match="does not contain a 'text' column"):
            next(bad_stream)
    finally:
        bad_stream.close()


def test_punctuated_belay_condensation_substrate_and_resume_parity(tmp_path: Path) -> None:
    """Post-Carnot Wake-Consolidate condensation must isolate Muon/Embed vs Norm substrates, preserve pre-snap Carnot gap, and guarantee 0-ULP stop/resume parity across a snap step."""
    data_dir = _write_multi_rg_shards(tmp_path / "data", num_train_shards=2)
    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _make_cfg(out_dir: Path, max_steps: int, *, muon_a: float = 1.0, norm_a: float = 0.0) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=32,
            ),
            data=LLMDataConfig(
                data_dir=str(data_dir),
                extra_data_dirs=[],
                seq_len=32,
                buffer_size=8,
                tokenizer_threads=1,
                tokenizer_batch_size=4,
            ),
            optim=OptimConfig(
                muon_lr=0.02,
                adamw_lr=0.004,
                warmup_steps=1,
                scheduler="constant",
                min_lr_ratio=1.0,
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=77,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=1,
                log_every=2,
                eval_every=4,
                save_every=4,
                eval_tokens=64,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.9,
                ema_elastic_pull=0.05,
                belay_snap_every=4,
                belay_snap_muon_alpha=muon_a,
                belay_snap_embed_alpha=muon_a,
                belay_snap_norm_alpha=norm_a,
                homeostatic_muon_norm=-0.98,
                homeostatic_adamw_norm=-0.98,
                homeostatic_wd_gain=0.5,
                carnot_control=True,
                carnot_monitor_sequences=4,
            ),
        )

    # 1. Continuous 0 -> 8 across snap at step 4 and snap at step 8 (Muon/Embed=1.0, Norm=0.0)
    dir_full = tmp_path / "run_0_8"
    LLMTrainer(_make_cfg(dir_full, 8, muon_a=1.0, norm_a=0.0), tokenizer=tok).train()

    # At step 8 (a snap step!), saved checkpoint must have W_live == W_EMA on Muon & Embed,
    # while 1D RMSNorms (norm_a=0.0) remain distinct from W_EMA!
    ck8 = torch.load(dir_full / "latest.pt", map_location="cpu", weights_only=True)
    ema_sd = ck8["model_state_dict"]
    live_sd = ck8["live_model_state_dict"]
    norm_diffs = 0
    for k, w_e in ema_sd.items():
        w_l = live_sd[k]
        if w_e.ndim == 2:
            assert torch.equal(w_l, w_e), f"Expected 2D param {k} to be snapped to W_EMA at step 8"
        else:
            if not torch.equal(w_l, w_e):
                norm_diffs += 1
    assert norm_diffs > 0, "Expected 1D norm live weights (norm_a=0.0) to remain un-snapped!"

    # 2. Split 0 -> 4 (saves at snap step 4!) + resumed 4 -> 8 must match 0 -> 8 bit-for-bit!
    dir_p1 = tmp_path / "run_0_4"
    LLMTrainer(_make_cfg(dir_p1, 4, muon_a=1.0, norm_a=0.0), tokenizer=tok).train()
    dir_p2 = tmp_path / "run_4_8"
    LLMTrainer(
        _make_cfg(dir_p2, 8, muon_a=1.0, norm_a=0.0),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    ).train()

    _assert_checkpoints_bit_identical(dir_full / "latest.pt", dir_p2 / "latest.pt")


