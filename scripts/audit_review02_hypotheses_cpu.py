#!/usr/bin/env python3
"""CPU-only verification of PR-22-CPU (Zero-VAL carnot_monitor Readout Calibration)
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
TGRID = np.round(np.arange(0.90, 1.18001, 0.002), 4)


def load_corpus(split: str) -> TokenizedCorpus:
    p = torch.load(CACHE / f"{split}.pt", map_location="cpu", weights_only=True, mmap=True)
    return TokenizedCorpus(p["da_offsets"], p["da_tokens"], p["en_offsets"], p["en_tokens"])


def fit_tstar_and_nll(
    model: torch.nn.Module,
    corpus: TokenizedCorpus,
    pair_indices: list[int],
    *,
    pad_id: int = 0,
    max_seq_len: int = 256,
    batch_size: int = 128,
) -> tuple[float, float, float]:
    """Return `(nll_t1, t_star, nll_tstar)` across bidirectional `pair_indices`."""
    ds = BidirectionalSeq2SeqDataset(corpus, direction="both")
    ex: list[int] = []
    for pid in pair_indices:
        ex.append(2 * pid)
        ex.append(2 * pid + 1)

    tot = np.zeros(len(TGRID), dtype=np.float64)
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
            # Vectorized logsumexp across temperatures: logsumexp(lg / T) - lg_target / T
            target_lg = lg.gather(1, lab.unsqueeze(1)).squeeze(1)
            target_sum = float(target_lg.sum().item())
            for j, temp in enumerate(TGRID):
                inv_t = 1.0 / float(temp)
                lse_sum = float(torch.logsumexp(lg * inv_t, dim=-1).sum().item())
                tot[j] += lse_sum - inv_t * target_sum

    grid = tot / max(1, ntok)
    j_best = int(np.argmin(grid))
    j_one = int(np.where(np.isclose(TGRID, 1.0))[0][0])
    if 0 < j_best < len(TGRID) - 1:
        y0, y1, y2 = grid[j_best - 1], grid[j_best], grid[j_best + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        delta = (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        tstar = float(TGRID[j_best] + delta * (TGRID[1] - TGRID[0]))
        nll_star = float(y1 - 0.25 * (y0 - y2) * delta)
    else:
        tstar = float(TGRID[j_best])
        nll_star = float(grid[j_best])
    return float(grid[j_one]), tstar, nll_star


def run_pr22_zero_val_calibration(
    train_corp: TokenizedCorpus,
    val_corp: TokenizedCorpus,
    test_corp: TokenizedCorpus,
) -> None:
    print("=" * 108)
    print("PR-22-CPU: Zero-VAL carnot_monitor Eval-Mode decoder_norm Recalibration Across 6 Checkpoints")
    print("=" * 108)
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
    print("-" * 108)
    for label, cp in ckpts:
        model, tok, cfg, _ = load_checkpoint(cp, device="cpu", include_optimizer=False)
        model = model.float()
        seed = int(cfg.training.seed)
        n_mon = int(cfg.training.carnot_monitor_pairs or 1024)
        mon_idx = (
            torch.randperm(n_train, generator=torch.Generator().manual_seed(seed + 7919))[:n_mon]
            .sort()
            .values.tolist()
        )
        _, t_mon, _ = fit_tstar_and_nll(model, train_corp, mon_idx, pad_id=tok.pad_id)
        val_t1, t_val, val_orc = fit_tstar_and_nll(model, val_corp, val_all, pad_id=tok.pad_id)
        tst_t1, t_tst, tst_orc = fit_tstar_and_nll(model, test_corp, test_all, pad_id=tok.pad_id)

        # Apply zero-VAL post-hoc calibration directly to decoder_norm.weight!
        with torch.no_grad():
            model.decoder_norm.weight.div_(t_mon)
        tst_cal, t_after, _ = fit_tstar_and_nll(model, test_corp, test_all, pad_id=tok.pad_id)
        orc_gap = max(1e-9, tst_t1 - tst_orc)
        captured_pct = 100.0 * (tst_t1 - tst_cal) / orc_gap
        print(
            f"{label:30s} | {t_mon:6.4f} {t_val:6.4f} {t_tst:6.4f} | "
            f"{tst_t1:8.4f} {tst_cal:8.4f} {tst_orc:8.4f} | "
            f"{captured_pct:10.1f}% {t_after:8.4f}  (VAL {val_t1:.4f}->{val_orc:.4f})"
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
        for i in range(0, len(ex), 128):
            b = ds.collate_indices(ex[i : i + 128], pad_id=pad_id, max_seq_len=256, pad_to_multiple_of=8)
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
    print("\n" + "=" * 108)
    print("PR-23-CPU: Spectral Capacity Stratification Sweep (f_keep in {0.25..1.00} across all 108 2D Matrices)")
    print("=" * 108)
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
        print(f"\n--- {label} ---")
        model, tok, _, _ = load_checkpoint(cp, device="cpu", include_optimizer=False)
        model = model.float()
        # Pre-compute SVD of all 108 2D Muon matrices once!
        svd_bank: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for name, p in model.named_parameters():
            if p.ndim == 2 and "embedding" not in name and "lm_head" not in name:
                u, s, vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
                svd_bank[name] = (u, s, vh)

        base_nll = 0.0
        base_tb = 0.0
        for f_keep in fracs:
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
                f"VAL512_NLL={nll:7.4f} (Δ={nll - base_nll:+7.4f}) | {tb_str}"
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
    print(f"\n[Completed PR-22-CPU & PR-23-CPU in {time.perf_counter() - t0:.1f}s]")


if __name__ == "__main__":
    main()
