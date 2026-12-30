#!/usr/bin/env python3
"""PR-110: Cross-Scale, Cross-Activation (SwiGLU vs ReLU^2), & EquiMuon (n=4)
Seq2Seq Post-Training Quantization + Physical Gracemont N100-Class Edge-CPU Benchmark.

Committed in `scripts/` for independent Zero-HARKing reproducibility (`commit 6d21a2e` pre-reg).

Modes:
  --phase gpu : Run on RTX 4090 (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1)
                Evaluates full 1,951-pair Held-Out TEST (T=1.0 NLL, Beam-4 SacreBLEU, chrF2++)
                and 56-Probe Deep Tiebreaker across:
                  - 4 Solidified Flagship Scales (25.8M PR-47, 49.3M ReLU^2 PR-46,
                    60.3M SwiGLU PR-34, 118.7M PR-39) + Asym PR-103
                  - n=4 Paired EquiMuon vs StdMuon Seeds (42, 43, 44, 45)
                under: FP32/BF16, W8A32 (tied per-row INT8), W8A8-Global (quantize_dynamic semantics),
                W8A8-wout-exempt (ReLU^2-safe w_out W8A32), W8A8-PerToken, and W4g64 (4-bit group-64).
  --phase cpu : Run strictly on CPU (CUDA_VISIBLE_DEVICES="", pinned via taskset to Gracemont E-cores
                CPU 28 [1-core] or CPUs 28-31 [4-core N100-class]) using REAL PyTorch C++ x86 AVX-VNNI
                `torch.ao.quantization.quantize_dynamic` kernels (`FP32` vs `INT8-Dynamic` vs `INT8-Hybrid`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.checkpoint import load_checkpoint
from polyglot.config import InferenceConfig
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    PreBatchedSeq2SeqDataset,
    TokenizedCorpus,
    load_jsonl_pairs,
)
from polyglot.inference import Translator
from polyglot.training import compute_corpus_metrics

_SAVED_CVD = os.environ.get("CUDA_VISIBLE_DEVICES")
from tiebreak import grade_hypothesis, load_tiebreaker_probes  # noqa: E402
if _SAVED_CVD is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _SAVED_CVD
else:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "pr110_quant_audit"
DEFAULT_ARCHIVE_ROOT = Path("/run/media/th/Library/scratch/polyglot/checkpoints")


# ---------------------------------------------------------------------------
# Quantization Primitives (Exact Fake-Quant for Full-Split GPU Audit & Real CPU INT8)
# ---------------------------------------------------------------------------


def quantize_per_row_int8_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 [-127, 127] with FP16 row scales. Returns (q_int8, scale_fp16, w_deq)."""
    orig_dtype = w.dtype
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale_fp16 = (amax / 127.0).to(torch.float16)
    scale = scale_fp16.float().clamp(min=1e-8)
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0).to(torch.int8)
    w_deq = (q.float() * scale).to(orig_dtype)
    return q, scale_fp16, w_deq


def quantize_group_int4_tensor(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, int]:
    """Symmetric group-wise INT4 [-7, +7] with FP16 per-group scales. Returns (w_deq, packed_bytes)."""
    orig_dtype = w.dtype
    wf = w.float()
    rows, cols = wf.shape
    pad = (group_size - (cols % group_size)) % group_size
    wf_pad = F.pad(wf, (0, pad)) if pad > 0 else wf
    g = wf_pad.view(rows, -1, group_size)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale_fp16 = (amax / 7.0).to(torch.float16)
    scale = scale_fp16.float().clamp(min=1e-8)
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
    deq = (q * scale).view(rows, cols + pad)[:, :cols].to(orig_dtype)
    num_groups = rows * ((cols + pad) // group_size)
    packed_bytes = (rows * cols + 1) // 2 + num_groups * 2
    return deq, packed_bytes


def dynamic_quant_act_global_uint8(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch `DynamicQuantizedLinear` per-call global asymmetric UINT8 [0..255] activation quant."""
    orig_dtype = x.dtype
    xf = x.float()
    xmin = torch.minimum(xf.amin(), torch.zeros((), device=xf.device, dtype=xf.dtype))
    xmax = torch.maximum(xf.amax(), torch.zeros((), device=xf.device, dtype=xf.dtype))
    span = (xmax - xmin).clamp(min=1e-8)
    scale = span / 255.0
    zp = torch.clamp(torch.round(-xmin / scale), 0.0, 255.0)
    xq = torch.clamp(torch.round(xf / scale) + zp, 0.0, 255.0)
    return ((xq - zp) * scale).to(orig_dtype)


def dynamic_quant_act_pertoken_int8(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric INT8 [-127..127] dynamic activation quantization (llama.cpp / ORT style)."""
    orig_dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    xq = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return (xq * scale).to(orig_dtype)


class FakeActQuantLinear(nn.Module):
    """Linear layer with pre-quantized INT8 weights and dynamic activation quantization."""

    def __init__(self, base: nn.Linear, act_mode: str) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.act_mode = act_mode  # "none" | "global_u8" | "pertoken_i8"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_mode == "global_u8":
            x = dynamic_quant_act_global_uint8(x)
        elif self.act_mode == "pertoken_i8":
            x = dynamic_quant_act_pertoken_int8(x)
        return F.linear(x, self.weight, self.bias)


class CPUWeightOnlyInt8Linear(nn.Module):
    """Compact CPU INT8 weight-only Linear (`int8` weight + `fp16` row scale) for ReLU^2 `w_out` exemption."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        q, scale_fp16, _ = quantize_per_row_int8_tensor(base.weight.detach().cpu())
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale_fp16)
        if base.bias is not None:
            self.register_buffer("bias", base.bias.detach().cpu().float())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.float() * self.scale.float()
        return F.linear(x, w, self.bias)


def compute_compact_serialized_mib(model: nn.Module, group_size: int = 64) -> dict[str, float]:
    """Compute exact standalone inference weight size (MiB) for FP32, FP16, Tied-W8, and Tied-W4g64."""
    seen_ptrs: set[int] = set()
    fp32_bytes = 0
    fp16_bytes = 0
    w8_bytes = 0
    w4_bytes = 0
    for _, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        numel = p.numel()
        fp32_bytes += numel * 4
        fp16_bytes += numel * 2
        if p.ndim == 2:
            rows, cols = p.shape
            w8_bytes += numel * 1 + rows * 2  # int8 + fp16 per-row scale
            num_groups = rows * ((cols + group_size - 1) // group_size)
            w4_bytes += (numel + 1) // 2 + num_groups * 2
        else:
            w8_bytes += numel * 4  # keep 1D norms/biases in FP32
            w4_bytes += numel * 4
    mib = 1024.0 * 1024.0
    return {
        "fp32_mib": fp32_bytes / mib,
        "fp16_mib": fp16_bytes / mib,
        "w8_tied_mib": w8_bytes / mib,
        "w4g64_tied_mib": w4_bytes / mib,
    }


def build_fake_quant_model(base_model: nn.Module, mode: str) -> nn.Module:
    """Return a deep-copied model transformed to `mode`."""
    m = copy.deepcopy(base_model)
    m.eval()
    if mode == "fp_base":
        return m

    seen_ptrs: set[int] = set()
    with torch.no_grad():
        for _, p in m.named_parameters():
            ptr = p.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            if p.ndim == 2:
                if mode == "w4g64":
                    deq, _ = quantize_group_int4_tensor(p.data, group_size=64)
                    p.data.copy_(deq)
                else:
                    _, _, deq = quantize_per_row_int8_tensor(p.data)
                    p.data.copy_(deq)

    if mode in ("w8a32", "w4g64"):
        return m

    def _wrap_children(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                if mode == "w8a8_global":
                    act_mode = "global_u8"
                elif mode == "w8a8_wout_only_exempt":
                    act_mode = "none" if full.endswith("ffn.w_out") else "global_u8"
                elif mode == "w8a8_pertoken":
                    act_mode = "pertoken_i8"
                else:
                    raise ValueError(f"Unknown mode {mode}")
                if act_mode != "none":
                    setattr(parent, child_name, FakeActQuantLinear(child, act_mode=act_mode))
            else:
                _wrap_children(child, full)

    _wrap_children(m)
    return m


def build_real_cpu_quantized_model(base_model: nn.Module, mode: str, engine: str = "x86") -> nn.Module:
    """Build a REAL PyTorch C++ CPU quantized model (`AVX-VNNI` x86 or ARM `qnnpack`)."""
    torch.backends.quantized.engine = engine
    m = copy.deepcopy(base_model).cpu().float()
    m.eval()
    if mode == "fp32":
        return m

    if mode == "int8_hybrid":
        def _replace_wout(parent: nn.Module) -> None:
            for cname, child in list(parent.named_children()):
                if cname == "w_out" and isinstance(child, nn.Linear):
                    setattr(parent, cname, CPUWeightOnlyInt8Linear(child))
                else:
                    _replace_wout(child)
        _replace_wout(m)

    qconfig_spec: dict[Any, Any] = {
        nn.Linear: torch.ao.quantization.default_dynamic_qconfig,
        nn.Embedding: torch.ao.quantization.float_qparams_weight_only_qconfig,
    }
    qm = torch.ao.quantization.quantize_dynamic(m, qconfig_spec=qconfig_spec, inplace=False)
    qm.eval()
    return qm


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------


def eval_test_nll(model: nn.Module, pre: PreBatchedSeq2SeqDataset, pad_id: int, dev: torch.device) -> tuple[float, float, float]:
    """Compute exact unsmoothed T=1.0 Held-Out TEST NLL and post-hoc T* calibrated NLL."""
    temps = [round(0.975 + 0.0025 * i, 4) for i in range(31)]
    nll_sums = [0.0 for _ in temps]
    tot_toks = 0
    use_amp = dev.type == "cuda"
    with torch.no_grad():
        for i in range(len(pre)):
            mb = pre[i]
            src = mb.src_ids.to(dev)
            smask = mb.src_mask.to(dev)
            tgt = mb.tgt_ids.to(dev)
            lbl = mb.labels.to(dev)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(src, tgt, src_mask=smask)
            else:
                out = model(src, tgt, src_mask=smask)
            z = out.logits.float().reshape(-1, out.logits.size(-1))
            y = lbl.reshape(-1)
            valid = y.ne(pad_id)
            zv, yv = z[valid], y[valid]
            tot_toks += int(yv.numel())
            for ti, tval in enumerate(temps):
                nll_sums[ti] += float(F.cross_entropy(zv / tval, yv, reduction="sum").item())
    nlls = [s / max(1, tot_toks) for s in nll_sums]
    nll_t1 = nlls[temps.index(1.0)]
    best_i = min(range(len(temps)), key=lambda i: nlls[i])
    return nll_t1, nlls[best_i], temps[best_i]


def eval_test_bleu(
    model: nn.Module,
    tok: Any,
    pairs: list[tuple[str, str]],
    dev: torch.device,
    beams: int = 4,
    batch_size: int = 64,
) -> dict[str, Any]:
    icfg = InferenceConfig(max_new_tokens=128, num_beams=beams, length_penalty=0.6, batch_size=batch_size)
    prec = "bf16" if dev.type == "cuda" else "fp32"
    trans = Translator(model, tok, device=dev, precision=prec)
    da_srcs = [p[0] for p in pairs]
    en_refs = [p[1] for p in pairs]
    en_srcs = [p[1] for p in pairs]
    da_refs = [p[0] for p in pairs]
    res_en = trans.translate_batch(da_srcs, target_lang="en", cfg=icfg)
    res_da = trans.translate_batch(en_srcs, target_lang="da", cfg=icfg)
    m_en = compute_corpus_metrics(res_en.translations, en_refs)
    m_da = compute_corpus_metrics(res_da.translations, da_refs)
    return {
        "bleu_da_en": m_en["bleu"],
        "bleu_en_da": m_da["bleu"],
        "bleu_mean": 0.5 * (m_en["bleu"] + m_da["bleu"]),
        "chrf_da_en": m_en["chrf2pp"],
        "chrf_en_da": m_da["chrf2pp"],
        "tok_per_sec": (res_en.generated_tokens + res_da.generated_tokens)
        / max(1e-6, res_en.elapsed_sec + res_da.elapsed_sec),
    }


def eval_tiebreaker_56(model: nn.Module, tok: Any, probes: list[Any], dev: torch.device) -> dict[str, Any]:
    icfg = InferenceConfig(max_new_tokens=128, num_beams=4, length_penalty=0.6, batch_size=32)
    prec = "bf16" if dev.type == "cuda" else "fp32"
    trans = Translator(model, tok, device=dev, precision=prec)
    da_probes = [p for p in probes if p.direction == "da->en"]
    en_probes = [p for p in probes if p.direction == "en->da"]
    hyps: dict[str, str] = {}
    if da_probes:
        r_en = trans.translate_batch([p.src for p in da_probes], target_lang="en", cfg=icfg)
        for p, h in zip(da_probes, r_en.translations):
            hyps[p.id] = h
    if en_probes:
        r_da = trans.translate_batch([p.src for p in en_probes], target_lang="da", cfg=icfg)
        for p, h in zip(en_probes, r_da.translations):
            hyps[p.id] = h

    tot_credit = 0.0
    reas_credit = 0.0
    reas_n = 0
    traps = 0
    spotlights: dict[str, str] = {}
    for p in probes:
        g = grade_hypothesis(p, hyps[p.id])
        tot_credit += g.credit
        if p.coverage_tier in ("COMMON", "ATTESTED"):
            reas_credit += g.credit
            reas_n += 1
        if g.has_warn:
            traps += 1
        if any(k in p.src.lower() for k in ("fluer med", "three decks", "ticket was fine")):
            spotlights[p.id] = hyps[p.id]

    idiom_srcs_da = [
        "Hvis vi henter pakken på vej hjem fra arbejde, kan vi slå to fluer med ét smæk.",
    ]
    idiom_srcs_en = [
        "She thought her ticket was fine, but the inspector gave her a fine because her phone had no charge left.",
        "I have three decks of cards.",
    ]
    c_en = trans.translate_batch(idiom_srcs_da, target_lang="en", cfg=icfg).translations
    c_da = trans.translate_batch(idiom_srcs_en, target_lang="da", cfg=icfg).translations
    spotlights["canary_two_birds"] = c_en[0]
    spotlights["canary_triple_fine"] = c_da[0]
    spotlights["canary_three_decks"] = c_da[1]

    return {
        "total_pct": 100.0 * tot_credit / len(probes),
        "reasoning_pct": 100.0 * reas_credit / max(1, reas_n),
        "traps": traps,
        "spotlights": spotlights,
    }


def _resolve_ckpt(rel_or_abs: str, archive_root: Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    local = REPO_ROOT / rel_or_abs
    if local.exists():
        return local
    # Fallback to archive_root/<run_name>/<filename>
    parts = Path(rel_or_abs).parts
    if len(parts) >= 3 and parts[0] == "checkpoints":
        cand = archive_root / parts[1] / parts[2]
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Checkpoint not found locally or in archive: {rel_or_abs}")


def run_gpu_phase(out_dir: Path, archive_root: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    print(f"=== [PR-110 GPU Phase] Device: {torch.cuda.get_device_name(dev)} ===", flush=True)

    probes = load_tiebreaker_probes(REPO_ROOT / "configs" / "tiebreaker_probes.yaml")

    flagships = [
        ("PR-47_25.8M_SwiGLU", "checkpoints/probe_26m_unvitrified_adamw_carnot_v43_solidified_95k/best.pt"),
        ("PR-46_49.3M_ReLUsq", "checkpoints/arch_relu_sq_49m_looped_nodrop_carnot_v42_solidified_170k/best.pt"),
        ("PR-34_60.3M_SwiGLU", "checkpoints/flagship_looped_nodrop_carnot_v42_solidified_270k/best.pt"),
        ("PR-103_60.3M_Asym_SwiGLU_ReLUsq", "checkpoints/asym_swiglu_enc_relusq_dec_equimuon_seed43_60k/best.pt"),
        ("PR-39_118.7M_SwiGLU", "checkpoints/flagship_119m_looped_nodrop_carnot_v42_solidified_140k/best.pt"),
    ]

    first_ckpt = _resolve_ckpt(flagships[0][1], archive_root)
    _, tok0, cfg0, _ = load_checkpoint(first_ckpt, device="cpu", include_optimizer=False)
    cache_dir = REPO_ROOT / cfg0.data.data_dir / f"v{cfg0.model.vocab_size}_len{cfg0.model.max_seq_len}"
    test_pairs = load_jsonl_pairs(cache_dir / "test_pairs.jsonl")
    test_corpus = TokenizedCorpus.load(cache_dir / "test.pt")
    ds = BidirectionalSeq2SeqDataset(test_corpus, direction="both")
    sampler = LengthBucketBatchSampler(
        ds.lengths_tensor,
        max_tokens_per_batch=32768,
        batch_size=128,
        pool_multiplier=16,
        shuffle=False,
        drop_last=False,
        seed=42,
    )
    pre = PreBatchedSeq2SeqDataset(
        ds, sampler.build_batches(), pad_id=tok0.pad_id, max_seq_len=cfg0.model.max_seq_len, pad_to_multiple_of=8
    )

    gpu_summary: dict[str, Any] = {"flagships": {}, "equimuon_n4": {}}

    for tag, rel_ckpt in flagships:
        ckpt_path = _resolve_ckpt(rel_ckpt, archive_root)
        ckpt_disk_mib = ckpt_path.resolve().stat().st_size / (1024.0 * 1024.0)
        base_m, tok, _, meta = load_checkpoint(ckpt_path, device=dev, include_optimizer=False)
        base_m.eval()
        sizes = compute_compact_serialized_mib(base_m)
        sizes["raw_ckpt_mib"] = ckpt_disk_mib
        print(
            f"\n--- {tag} (step={meta['step']}) | raw_ckpt={ckpt_disk_mib:.1f} MiB -> "
            f"FP32={sizes['fp32_mib']:.2f} MiB | W8-Tied={sizes['w8_tied_mib']:.2f} MiB | W4g64={sizes['w4g64_tied_mib']:.2f} MiB ---",
            flush=True,
        )

        modes = ["fp_base", "w8a32", "w8a8_global", "w8a8_wout_only_exempt", "w8a8_pertoken", "w4g64"]
        if "ReLUsq" not in tag:
            modes = ["fp_base", "w8a32", "w8a8_global", "w8a8_pertoken", "w4g64"]

        run_res: dict[str, Any] = {"sizes": sizes, "modes": {}}
        base_nll = 0.0
        base_bleu = 0.0
        for mode in modes:
            t0 = time.perf_counter()
            qm = build_fake_quant_model(base_m, mode)
            nll1, nll_cal, t_star = eval_test_nll(qm, pre, tok.pad_id, dev)
            b = eval_test_bleu(qm, tok, test_pairs, dev, beams=4, batch_size=64)
            tb = eval_tiebreaker_56(qm, tok, probes, dev)
            if mode == "fp_base":
                base_nll = nll1
                base_bleu = b["bleu_mean"]
            dnll = (nll1 - base_nll) * 1000.0
            dbleu = b["bleu_mean"] - base_bleu
            dt = time.perf_counter() - t0
            print(
                f"  [{mode:21s}] TEST_NLL={nll1:.5f} ({dnll:+6.2f} mnat, T*={t_star:.4f}) | "
                f"B4={b['bleu_da_en']:.2f}/{b['bleu_en_da']:.2f} (mean={b['bleu_mean']:.3f}, {dbleu:+.3f}) | "
                f"chrF={b['chrf_da_en']:.2f}/{b['chrf_en_da']:.2f} | "
                f"TB={tb['total_pct']:.1f}% (Reas={tb['reasoning_pct']:.1f}%, {tb['traps']}w) [{dt:.1f}s]",
                flush=True,
            )
            if mode in ("fp_base", "w8a32", "w8a8_global", "w8a8_wout_only_exempt", "w4g64"):
                print(f"      birds: {tb['spotlights']['canary_two_birds']}", flush=True)
                print(f"      decks: {tb['spotlights']['canary_three_decks']}", flush=True)
                print(f"      fine : {tb['spotlights']['canary_triple_fine']}", flush=True)
            run_res["modes"][mode] = {
                "test_nll": nll1,
                "dnll_mnat": dnll,
                "test_nll_cal": nll_cal,
                "t_star": t_star,
                "bleu_da_en": b["bleu_da_en"],
                "bleu_en_da": b["bleu_en_da"],
                "bleu_mean": b["bleu_mean"],
                "dbleu_mean": dbleu,
                "chrf_da_en": b["chrf_da_en"],
                "chrf_en_da": b["chrf_en_da"],
                "tiebreaker": tb,
            }
            del qm
            torch.cuda.empty_cache()
        gpu_summary["flagships"][tag] = run_res
        del base_m
        torch.cuda.empty_cache()

    print("\n=== [PR-110 n=4 EquiMuon vs StdMuon Quantization Resilience (Seeds 42, 43, 44, 45)] ===", flush=True)
    seed_pairs = [
        (
            42,
            "checkpoints/flagship_looped_nodrop_carnot_v42_250k/step_060000.pt",
            "checkpoints/equimuon_seed42_looped_nodrop_carnot_v42_60k/best.pt",
        ),
        (
            43,
            "checkpoints/seed43_looped_nodrop_carnot_v42_60k/best.pt",
            "checkpoints/equimuon_seed43_looped_nodrop_carnot_v42_60k/best.pt",
        ),
        (
            44,
            "checkpoints/seed44_looped_nodrop_carnot_v42_60k/best.pt",
            "checkpoints/equimuon_seed44_looped_nodrop_carnot_v42_60k/best.pt",
        ),
        (
            45,
            "checkpoints/stdmuon_seed45_looped_nodrop_carnot_v42_60k/best.pt",
            "checkpoints/equimuon_seed45_looped_nodrop_carnot_v42_60k/best.pt",
        ),
    ]

    for seed, std_p, equ_p in seed_pairs:
        sp = _resolve_ckpt(std_p, archive_root)
        ep = _resolve_ckpt(equ_p, archive_root)
        ms, tok_s, _, _ = load_checkpoint(sp, device=dev, include_optimizer=False)
        me, tok_e, _, _ = load_checkpoint(ep, device=dev, include_optimizer=False)
        seed_rec: dict[str, Any] = {}
        for mode in ("fp_base", "w8a32", "w8a8_global", "w4g64"):
            qms = build_fake_quant_model(ms, mode)
            qme = build_fake_quant_model(me, mode)
            nll_s, _, _ = eval_test_nll(qms, pre, tok_s.pad_id, dev)
            nll_e, _, _ = eval_test_nll(qme, pre, tok_e.pad_id, dev)
            seed_rec[mode] = {
                "std_nll": nll_s,
                "equ_nll": nll_e,
                "diff_mnat": (nll_e - nll_s) * 1000.0,
            }
            del qms, qme
        q4_pen_s = (seed_rec["w4g64"]["std_nll"] - seed_rec["fp_base"]["std_nll"]) * 1000.0
        q4_pen_e = (seed_rec["w4g64"]["equ_nll"] - seed_rec["fp_base"]["equ_nll"]) * 1000.0
        seed_rec["q4_penalty_std_mnat"] = q4_pen_s
        seed_rec["q4_penalty_equ_mnat"] = q4_pen_e
        seed_rec["q4_excess_equ_mnat"] = q4_pen_e - q4_pen_s
        gpu_summary["equimuon_n4"][str(seed)] = seed_rec
        print(
            f"  [seed={seed}] FP={seed_rec['fp_base']['diff_mnat']:+.2f}m | "
            f"W8A32={seed_rec['w8a32']['diff_mnat']:+.2f}m | "
            f"W8A8={seed_rec['w8a8_global']['diff_mnat']:+.2f}m | "
            f"W4g64={seed_rec['w4g64']['diff_mnat']:+.2f}m "
            f"(q4_pen: Std={q4_pen_s:+.2f}m, Equ={q4_pen_e:+.2f}m, excess={q4_pen_e - q4_pen_s:+.2f}m)",
            flush=True,
        )
        del ms, me
        torch.cuda.empty_cache()

    def t_two_sided_df3(diffs: list[float]) -> tuple[float, float, float, float]:
        n = len(diffs)
        mean = sum(diffs) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
        se = sd / math.sqrt(n)
        t = mean / max(1e-12, se)
        x = abs(t) / math.sqrt(3.0)
        p = 2.0 * (0.5 - (1.0 / math.pi) * (x / (1.0 + x * x) + math.atan(x)))
        return mean, se, t, p

    stats_rec: dict[str, Any] = {}
    for mode in ("fp_base", "w8a32", "w8a8_global", "w4g64"):
        diffs = [gpu_summary["equimuon_n4"][str(s)][mode]["diff_mnat"] for s, _, _ in seed_pairs]
        mean, se, t, p = t_two_sided_df3(diffs)
        stats_rec[mode] = {"diffs": diffs, "mean": mean, "se": se, "t3": t, "p_two_sided": p}
        print(f"  [n=4 {mode:11s}] mean={mean:+.3f} ± {se:.3f} mnat | t_3={t:+.3f} | p={p:.5f}", flush=True)
    q4_ex = [gpu_summary["equimuon_n4"][str(s)]["q4_excess_equ_mnat"] for s, _, _ in seed_pairs]
    mean_ex, se_ex, t_ex, p_ex = t_two_sided_df3(q4_ex)
    stats_rec["q4_excess_equ"] = {"diffs": q4_ex, "mean": mean_ex, "se": se_ex, "t3": t_ex, "p_two_sided": p_ex}
    print(f"  [n=4 W4_excess  ] mean={mean_ex:+.3f} ± {se_ex:.3f} mnat | t_3={t_ex:+.3f} | p={p_ex:.5f}", flush=True)
    gpu_summary["equimuon_n4_stats"] = stats_rec

    out_file = out_dir / "gpu_phase.json"
    out_file.write_text(json.dumps(gpu_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n✓ Saved GPU phase results -> {out_file}", flush=True)


def _serialized_torch_state_mib(m: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(buf.getvalue()) / (1024.0 * 1024.0)


def run_cpu_phase(num_threads: int, tag_threads: str, out_dir: Path, archive_root: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    dev = torch.device("cpu")
    print(
        f"\n=== [PR-110 Physical Gracemont Edge-CPU Phase: {tag_threads} (threads={torch.get_num_threads()}, engine=x86 AVX-VNNI)] ===",
        flush=True,
    )

    flagships = [
        ("PR-47_25.8M_SwiGLU", "checkpoints/probe_26m_unvitrified_adamw_carnot_v43_solidified_95k/best.pt"),
        ("PR-46_49.3M_ReLUsq", "checkpoints/arch_relu_sq_49m_looped_nodrop_carnot_v42_solidified_170k/best.pt"),
        ("PR-34_60.3M_SwiGLU", "checkpoints/flagship_looped_nodrop_carnot_v42_solidified_270k/best.pt"),
        ("PR-39_118.7M_SwiGLU", "checkpoints/flagship_119m_looped_nodrop_carnot_v42_solidified_140k/best.pt"),
    ]

    first_ckpt = _resolve_ckpt(flagships[0][1], archive_root)
    _, tok0, cfg0, _ = load_checkpoint(first_ckpt, device="cpu", include_optimizer=False)
    cache_dir = REPO_ROOT / cfg0.data.data_dir / f"v{cfg0.model.vocab_size}_len{cfg0.model.max_seq_len}"
    test_pairs = load_jsonl_pairs(cache_dir / "test_pairs.jsonl")[:32]  # 32 da->en + 32 en->da = 64 sentences!
    da_srcs = [p[0] for p in test_pairs]
    en_refs = [p[1] for p in test_pairs]
    en_srcs = [p[1] for p in test_pairs]
    da_refs = [p[0] for p in test_pairs]

    cpu_res: dict[str, Any] = {"threads": num_threads, "tag": tag_threads, "models": {}}

    for mtag, rel_ckpt in flagships:
        ckpt_path = _resolve_ckpt(rel_ckpt, archive_root)
        base_m, tok, _, _ = load_checkpoint(ckpt_path, device="cpu", include_optimizer=False)
        base_m = base_m.cpu().float()
        base_m.eval()

        modes = ["fp32", "int8_dynamic"]
        if "ReLUsq" in mtag:
            modes.append("int8_hybrid")

        m_rec: dict[str, Any] = {}
        for mode in modes:
            qm = build_real_cpu_quantized_model(base_m, mode=mode, engine="x86")
            state_mib = _serialized_torch_state_mib(qm)
            trans = Translator(qm, tok, device=dev, precision="fp32")

            _ = trans.translate_batch(da_srcs[:2], target_lang="en", cfg=InferenceConfig(num_beams=1, batch_size=1, max_new_tokens=96))
            _ = trans.translate_batch(da_srcs[:2], target_lang="en", cfg=InferenceConfig(num_beams=4, batch_size=1, max_new_tokens=96))

            icfg_g1 = InferenceConfig(num_beams=1, batch_size=1, max_new_tokens=96, length_penalty=0.6)
            t0 = time.perf_counter()
            rg_en = trans.translate_batch(da_srcs, target_lang="en", cfg=icfg_g1)
            rg_da = trans.translate_batch(en_srcs, target_lang="da", cfg=icfg_g1)
            el_g1 = time.perf_counter() - t0
            tok_g1 = rg_en.generated_tokens + rg_da.generated_tokens
            tps_g1 = tok_g1 / el_g1
            ms_sent_g1 = 1000.0 * el_g1 / 64.0

            icfg_b1 = InferenceConfig(num_beams=4, batch_size=1, max_new_tokens=96, length_penalty=0.6)
            t0 = time.perf_counter()
            rb1_en = trans.translate_batch(da_srcs, target_lang="en", cfg=icfg_b1)
            rb1_da = trans.translate_batch(en_srcs, target_lang="da", cfg=icfg_b1)
            el_b1 = time.perf_counter() - t0
            tok_b1 = rb1_en.generated_tokens + rb1_da.generated_tokens
            tps_b1 = tok_b1 / el_b1
            ms_sent_b1 = 1000.0 * el_b1 / 64.0
            bleu_en = compute_corpus_metrics(rb1_en.translations, en_refs)["bleu"]
            bleu_da = compute_corpus_metrics(rb1_da.translations, da_refs)["bleu"]
            bleu_mean = 0.5 * (bleu_en + bleu_da)

            icfg_b8 = InferenceConfig(num_beams=4, batch_size=8, max_new_tokens=96, length_penalty=0.6)
            t0 = time.perf_counter()
            rb8_en = trans.translate_batch(da_srcs, target_lang="en", cfg=icfg_b8)
            rb8_da = trans.translate_batch(en_srcs, target_lang="da", cfg=icfg_b8)
            el_b8 = time.perf_counter() - t0
            tps_b8 = (rb8_en.generated_tokens + rb8_da.generated_tokens) / el_b8

            m_rec[mode] = {
                "torch_state_mib": state_mib,
                "greedy_bs1_tok_s": tps_g1,
                "greedy_bs1_ms_sent": ms_sent_g1,
                "beam4_bs1_tok_s": tps_b1,
                "beam4_bs1_ms_sent": ms_sent_b1,
                "beam4_bs8_tok_s": tps_b8,
                "subset64_bleu_mean": bleu_mean,
                "subset64_bleu_da_en": bleu_en,
                "subset64_bleu_en_da": bleu_da,
            }
            del qm
            gc.collect()

        fp = m_rec["fp32"]
        for mode in modes:
            r = m_rec[mode]
            sp_g1 = r["greedy_bs1_tok_s"] / fp["greedy_bs1_tok_s"]
            sp_b1 = r["beam4_bs1_tok_s"] / fp["beam4_bs1_tok_s"]
            sp_b8 = r["beam4_bs8_tok_s"] / fp["beam4_bs8_tok_s"]
            r["speedup_greedy_bs1"] = sp_g1
            r["speedup_beam4_bs1"] = sp_b1
            r["speedup_beam4_bs8"] = sp_b8
            print(
                f"  [{mtag:20s} | {mode:12s}] state={r['torch_state_mib']:6.1f} MiB | "
                f"Greedy(bs=1)={r['greedy_bs1_tok_s']:6.1f} tok/s ({r['greedy_bs1_ms_sent']:6.1f} ms/s, {sp_g1:.2f}x) | "
                f"Beam4(bs=1)={r['beam4_bs1_tok_s']:5.1f} tok/s ({r['beam4_bs1_ms_sent']:6.1f} ms/s, {sp_b1:.2f}x) | "
                f"Beam4(bs=8)={r['beam4_bs8_tok_s']:6.1f} tok/s ({sp_b8:.2f}x) | "
                f"64-sent BLEU={r['subset64_bleu_mean']:.2f}",
                flush=True,
            )
        cpu_res["models"][mtag] = m_rec
        del base_m
        gc.collect()

    out_file = out_dir / f"cpu_phase_{tag_threads}.json"
    out_file.write_text(json.dumps(cpu_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"✓ Saved CPU phase ({tag_threads}) -> {out_file}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gpu", "cpu"), required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", type=str, default="1_ecore")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    args = ap.parse_args()
    if args.phase == "gpu":
        run_gpu_phase(args.out_dir, args.archive_root)
    else:
        run_cpu_phase(args.threads, args.tag, args.out_dir, args.archive_root)


if __name__ == "__main__":
    main()
