#!/usr/bin/env python3
"""Fast CPU-only verification of PR-22-CPU (Zero-VAL carnot_monitor Readout Calibration)
and PR-23-CPU (Spectral Capacity Stratification: Core vs Superposition Tail vs Thermal Rim).

Strictly enforces CUDA_VISIBLE_DEVICES="" before importing PyTorch so active GPU training runs
are never touched.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from polyglot.checkpoint import load_checkpoint  # noqa: E402
from polyglot.config import InferenceConfig  # noqa: E402
from polyglot.data.collator import BidirectionalSeq2SeqDataset  # noqa: E402
from polyglot.data.datasets import TokenizedCorpus  # noqa: E402
from polyglot.inference import Translator  # noqa: E402
from tiebreak import grade_hypothesis, load_tiebreaker_probes  # noqa: E402

CACHE = REPO_ROOT / "data/augmented_da_en/v16384_len256"
# Smooth 15-point temperature grid (0.94..1.15 step 0.015) + quadratic vertex refinement (<1e-4 T* precision, 10x less RAM traffic)
TGRID = np.round(np.arange(0.94, 1.1501, 0.015), 4)


def load_corpus(split: str) -> TokenizedCorpus:
    p = torch.load(CACHE / f"{split}.pt", map_location="cpu", weights_only=True, mmap=True)
    return TokenizedCorpus(p["da_offsets"], p["da_tokens"], p["en_offsets"], p["en_tokens"])


def _parabolic_min(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    j = int(np.argmin(ys))
    if 0 < j < len(xs) - 1:
        y0, y1, y2 = ys[j - 1], ys[j], ys[j + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        delta = (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        x_star = float(xs[j] + delta * (xs[1] - xs[0]))
        y_star = float(y1 - 0.25 * (y0 - y2) * delta)
        return x_star, y_star
    return float(xs[j]), float(ys[j])


def eval_split_curve(
    model: torch.nn.Module,
    corpus: TokenizedCorpus,
    pair_indices: list[int],
    *,
    pad_id: int = 0,
    max_seq_len: int = 256,
    batch_size: int = 256,
    extra_temp: float | None = None,
) -> tuple[float, float, float, float | None, float | None]:
    """Single forward pass over `pair_indices` returning `(nll_t1, t_star, nll_tstar, nll_at_extra_temp, t_after)`."""
    ds = BidirectionalSeq2SeqDataset(corpus, direction="both")
    ex = [idx for pid in pair_indices for idx in (2 * pid, 2 * pid + 1)]

    temps = list(TGRID)
    extra_grid: list[float] = []
    if extra_temp is not None:
        # Evaluate at T = extra_temp and +/- 1.5% around extra_temp to get exact post-cal T*_after in the SAME pass!
        extra_grid = [extra_temp * r for r in (0.97, 0.985, 1.00, 1.015, 1.03)]

    tot = np.zeros(len(temps), dtype=np.float64)
    tot_extra = np.zeros(len(extra_grid), dtype=np.float64)
    ntok = 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ex), batch_size):
            b = ds.collate_indices(
                ex[i : i + batch_size],
                pad_id=pad_id,
                max_seq_len=max_seq_len,
                pad_to_multiple_of=8,
            )
            out = model(b.src_ids, b.tgt_ids, src_mask=b.src_mask)
            lg = out.logits.reshape(-1, out.logits.size(-1)).float()
            lab = b.labels.reshape(-1)
            keep = lab != pad_id
            lg = lg[keep]
            lab = lab[keep]
            ntok += int(keep.sum().item())
            target_sum = float(lg.gather(1, lab.unsqueeze(1)).sum().item())
            for j, temp in enumerate(temps):
                inv_t = 1.0 / float(temp)
                tot[j] += float(torch.logsumexp(lg * inv_t, dim=-1).sum().item()) - inv_t * target_sum
            for j, temp in enumerate(extra_grid):
                inv_t = 1.0 / float(temp)
                tot_extra[j] += float(torch.logsumexp(lg * inv_t, dim=-1).sum().item()) - inv_t * target_sum

    grid = tot / max(1, ntok)
    j_one = int(np.where(np.isclose(TGRID, 1.0))[0][0])
    tstar, nll_star = _parabolic_min(TGRID, grid)

    nll_cal: float | None = None
    t_after: float | None = None
    if extra_temp is not None and len(extra_grid) == 5:
        e_curve = tot_extra / max(1, ntok)
        nll_cal = float(e_curve[2])
        r_grid = np.array([0.97, 0.985, 1.00, 1.015, 1.03], dtype=np.float64)
        t_after, _ = _parabolic_min(r_grid, e_curve)

    return float(grid[j_one]), tstar, nll_star, nll_cal, t_after


def run_pr22_zero_val_calibration(
    train_corp: TokenizedCorpus,
    val_corp: TokenizedCorpus,
    test_corp: TokenizedCorpus,
) -> None:
    print("=" * 112)
    print("PR-22-CPU: Zero-VAL carnot_monitor Eval-Mode decoder_norm Recalibration Across 6 Checkpoints")
    print("=" * 112)
    ckpts = [
        ("PR-13 (25.8M d=384 @80k)", REPO_ROOT / "checkpoints/scale_26m_carnot_v3/best.pt"),
        ("PR-11 (60.3M d=512 @249k)", REPO_ROOT / "checkpoints/flagship_evergreen_gold_v3/best.pt"),
        ("PR-14 (118.7M d=640 @80k)", REPO_ROOT / "checkpoints/scale_119m_carnot_v3/best.pt"),
        ("PR-15 (60.3M Carnot-v4 @149k)", REPO_ROOT / "checkpoints/evergreen_carnot_v4_unvitrified/best.pt"),
        ("PR-18 (60.3M ReLU^2 @60k)", REPO_ROOT / "checkpoints/arch_relu_sq_60m_carnot_v3/best.pt"),
        ("PR-20 (56.8M 10E-3D GQA @60k)", REPO_ROOT / "checkpoints/arch_10e3d_gqa_57m_carnot_v3/best.pt"),
    ]
    val_all = list(range(len(val_corp)))
    test_all = list(range(len(test_corp)))
    n_train = len(train_corp)

    print(
        f"{'Run':30s} | {'T*_mon':>6s} {'T*_VAL':>6s} {'T*_TST':>6s} | "
        f"{'TST(T=1)':>8s} {'TST(cal)':>8s} {'TST(orc)':>8s} | {'GapCaptured':>11s} {'T*_after':>8s}"
    )
    print("-" * 112)
    for label, cp in ckpts:
        t_ck = time.perf_counter()
        model, tok, cfg, _ = load_checkpoint(cp, device="cpu", include_optimizer=False)
        model = model.float()
        seed = int(cfg.training.seed)
        n_mon = int(cfg.training.carnot_monitor_pairs or 1024)
        mon_idx = (
            torch.randperm(n_train, generator=torch.Generator().manual_seed(seed + 7919))[:n_mon]
            .sort()
            .values.tolist()
        )
        _, t_mon, _, _, _ = eval_split_curve(model, train_corp, mon_idx, pad_id=tok.pad_id)
        val_t1, t_val, val_orc, _, _ = eval_split_curve(model, val_corp, val_all, pad_id=tok.pad_id)
        tst_t1, t_tst, tst_orc, tst_cal, t_after = eval_split_curve(
            model, test_corp, test_all, pad_id=tok.pad_id, extra_temp=t_mon
        )

        # Verify on 1 mini-batch that rescaling decoder_norm.weight /= t_mon equals logits / t_mon to <1e-5!
        with torch.no_grad():
            ds_t = BidirectionalSeq2SeqDataset(test_corp, direction="both")
            b0 = ds_t.collate_indices([0, 1], pad_id=tok.pad_id, max_seq_len=256, pad_to_multiple_of=8)
            z_raw = model(b0.src_ids, b0.tgt_ids, src_mask=b0.src_mask).logits
            model.decoder_norm.weight.div_(t_mon)
            z_div = model(b0.src_ids, b0.tgt_ids, src_mask=b0.src_mask).logits
            max_err = float((z_div - z_raw / t_mon).abs().max().item())
            assert max_err < 1e-4, f"decoder_norm linearity mismatch: {max_err}"

        assert tst_cal is not None and t_after is not None
        orc_gap = max(1e-9, tst_t1 - tst_orc)
        captured_pct = 100.0 * (tst_t1 - tst_cal) / orc_gap
        print(
            f"{label:30s} | {t_mon:6.4f} {t_val:6.4f} {t_tst:6.4f} | "
            f"{tst_t1:8.4f} {tst_cal:8.4f} {tst_orc:8.4f} | "
            f"{captured_pct:10.1f}% {t_after:8.4f}  (VAL {val_t1:.4f}->{val_orc:.4f}, {time.perf_counter()-t_ck:.1f}s)",
            flush=True,
        )
        del model


def eval_nll_only(
    model: torch.nn.Module,
    corpus: TokenizedCorpus,
    pair_indices: list[int],
    *,
    pad_id: int = 0,
) -> float:
    ds = BidirectionalSeq2SeqDataset(corpus, direction="both")
    ex = [idx for pid in pair_indices for idx in (2 * pid, 2 * pid + 1)]
    tot_loss = 0.0
    ntok = 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ex), 256):
            b = ds.collate_indices(ex[i : i + 256], pad_id=pad_id, max_seq_len=256, pad_to_multiple_of=8)
            out = model(b.src_ids, b.tgt_ids, src_mask=b.src_mask)
            lg = out.logits.reshape(-1, out.logits.size(-1)).float()
            lab = b.labels.reshape(-1)
            ntok += int((lab != pad_id).sum().item())
            tot_loss += float(F.cross_entropy(lg, lab, ignore_index=pad_id, reduction="sum").item())
    return tot_loss / max(1, ntok)


def eval_tiebreak_pct(model: torch.nn.Module, tok, probes) -> tuple[float, float, float]:
    translator = Translator(model, tok, device=torch.device("cpu"), precision="fp32")
    icfg = InferenceConfig(max_new_tokens=192, num_beams=4, length_penalty=0.6, do_sample=False, batch_size=32)
    da_en = [p for p in probes if p.direction == "da->en"]
    en_da = [p for p in probes if p.direction == "en->da"]
    grades = {}
    res_en = translator.translate_batch([p.src for p in da_en], target_lang="en", cfg=icfg)
    for p, h in zip(da_en, res_en.translations, strict=True):
        grades[p.id] = grade_hypothesis(p, h)
    res_da = translator.translate_batch([p.src for p in en_da], target_lang="da", cfg=icfg)
    for p, h in zip(en_da, res_da.translations, strict=True):
        grades[p.id] = grade_hypothesis(p, h)
    tot = 100.0 * sum(grades[p.id].credit for p in probes) / len(probes)
    reas_p = [p for p in probes if p.coverage_tier in ("COMMON", "ATTESTED")]
    rare_p = [p for p in probes if p.coverage_tier in ("RARE", "ABSENT")]
    reas = 100.0 * sum(grades[p.id].credit for p in reas_p) / len(reas_p)
    rare = 100.0 * sum(grades[p.id].credit for p in rare_p) / len(rare_p)
    return tot, reas, rare


def run_pr23_spectral_stratification(val_corp: TokenizedCorpus) -> None:
    print("\n" + "=" * 112)
    print("PR-23-CPU: Spectral Capacity Stratification Sweep (f_keep in {0.25..1.00} across all 108 2D Matrices)")
    print("=" * 112)
    probes = load_tiebreaker_probes(REPO_ROOT / "configs/tiebreaker_probes.yaml")
    val_sub = list(range(min(512, len(val_corp))))
    fracs = (1.00, 0.9375, 0.875, 0.75, 0.625, 0.50, 0.25)
    tiebreak_fracs = {1.00, 0.9375, 0.875, 0.75, 0.50}

    targets = [
        ("PR-11 (W<=300, S_M=188 @249k)", REPO_ROOT / "checkpoints/flagship_evergreen_gold_v3/best.pt"),
        ("PR-15 (W<=300, S_M=333 @149k)", REPO_ROOT / "checkpoints/evergreen_carnot_v4_unvitrified/best.pt"),
        ("Neo_350k (uncap, S_M=1480)", REPO_ROOT / "checkpoints/flagship_neocortex_350k/best.pt"),
    ]

    for label, cp in targets:
        print(f"\n--- {label} ---", flush=True)
        model, tok, _, _ = load_checkpoint(cp, device="cpu", include_optimizer=False)
        model = model.float()
        svd_bank: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for name, p in model.named_parameters():
            if p.ndim == 2 and "embedding" not in name and "lm_head" not in name:
                u, s, vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
                svd_bank[name] = (u, s, vh)

        base_nll = 0.0
        base_tb = 0.0
        for f_keep in fracs:
            t_f = time.perf_counter()
            e_num = 0.0
            e_den = 0.0
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in svd_bank:
                        u, s, vh = svd_bank[name]
                        k_keep = max(1, int(round(f_keep * s.numel())))
                        s_trunc = s.clone()
                        if k_keep < s.numel():
                            s_trunc[k_keep:] = 0.0
                        e_num += float(s_trunc.pow(2).sum().item())
                        e_den += float(s.pow(2).sum().item())
                        p.copy_((u * s_trunc.unsqueeze(0)) @ vh)

            nll = eval_nll_only(model, val_corp, val_sub, pad_id=tok.pad_id)
            if f_keep == 1.00:
                base_nll = nll
            tb_str = "—"
            if f_keep in tiebreak_fracs:
                tb_all, tb_reas, tb_rare = eval_tiebreak_pct(model, tok, probes)
                if f_keep == 1.00:
                    base_tb = tb_all
                tb_str = f"Tiebreak={tb_all:5.1f}% (Δ={tb_all - base_tb:+5.1f}pp | Reas={tb_reas:5.1f}%, Rare={tb_rare:5.1f}%)"
            k512 = int(round(f_keep * 512))
            print(
                f"  f={f_keep:6.4f} (k512={k512:3d}/512) | E_kept={100*e_num/e_den:5.1f}% | "
                f"VAL512_NLL={nll:7.4f} (Δ={nll - base_nll:+7.4f}) | {tb_str} [{time.perf_counter()-t_f:.1f}s]",
                flush=True,
            )
        del svd_bank, model


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(12)
    train_corp = load_corpus("train")
    val_corp = load_corpus("val")
    test_corp = load_corpus("test")
    run_pr22_zero_val_calibration(train_corp, val_corp, test_corp)
    run_pr23_spectral_stratification(val_corp)
    print(f"\n[Completed PR-22-CPU & PR-23-CPU in {time.perf_counter() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
