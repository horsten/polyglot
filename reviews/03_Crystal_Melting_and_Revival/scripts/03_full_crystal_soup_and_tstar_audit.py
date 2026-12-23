"""03_full_crystal_soup_and_tstar_audit.py — Full crystal-melting soup, Law 7 SVD k-sweep, & Law 9 T* audit.

Reproduces every neural forward-pass forensic test in `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.2–5.9:
  1. Exact post-hoc softmax temperature `T*` optimization (`VAL` & `TEST` splits, single forward pass
     per checkpoint via 27-point temperature grid `T in [0.85, 1.11]` + quadratic vertex refinement)
     across `flagship_tempered_200k`, `probe_tempered_resurrect_300k`, `R1..R4`, and `neocortex_350k`.
  2. Law 7 Post-Hoc Top-k SVD Core-Lock Sweep (`U_k^T W V_k <- Sigma_k`, `k in {16, 32, 64, 128, 256}`)
     on `W_R1` (`1.3658 -> 1.3524` @ `k=64`), `W_R3` (`1.3560 -> 1.3517`), and `W_R4` (`1.3169 -> 1.3195`
     degradation proving `R4`'s principal core genuinely evolved downhill without hiss inflation).
  3. Archive Trajectory-Soup, Valley-Secant, Linear Plastic Barrier, & Core-Tail Graft Forensics
     (requires `/run/media/th/Library/scratch/polyglot/checkpoints/...`; automatically executed when
     accessible, e.g. outside workspace sandbox, or gracefully skipped if unmounted/sandboxed).

GPU Etiquette Warning (see `AGENTS.md` §1 & `REVIEWER_PROMPT.md`):
  Always check `nvidia-smi` and `ps aux | grep polyglot` BEFORE passing `--device 4090` or `--device 5090`!
  Never allocate VRAM on a GPU currently running an active training job; pass `--device cpu` whenever
  both GPUs are busy.

Usage:
    # On free RTX 4090 (recommended when RTX 4090 is verified idle; ~25s total):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/03_Crystal_Melting_and_Revival/scripts/03_full_crystal_soup_and_tstar_audit.py --device 4090

    # Strictly on CPU (zero GPU memory; use `--max-batches 8` for a ~45s quick check or omit for full split):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/03_Crystal_Melting_and_Revival/scripts/03_full_crystal_soup_and_tstar_audit.py --device cpu
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

# Honor `--device cpu` BEFORE importing torch CUDA context if requested
if "--device" in sys.argv:
    _idx = sys.argv.index("--device")
    if _idx + 1 < len(sys.argv) and sys.argv[_idx + 1].strip().lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F

from polyglot.checkpoint import load_checkpoint
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    PreBatchedSeq2SeqDataset,
    Seq2SeqBatch,
    prepare_data,
)
from polyglot.hardware import get_autocast_context, resolve_device

REPO_ROOT = Path(__file__).resolve().parents[3]
CKPT_ROOT = REPO_ROOT / "checkpoints"
ARCHIVE_ROOT = Path("/run/media/th/Library/scratch/polyglot/checkpoints")

T_GRID = np.round(np.arange(0.85, 1.115, 0.01), 2)


def build_eval_batches(
    corpus_pairs: list[tuple[str, str]],
    direction: str,
    pad_id: int,
    max_seq_len: int,
    max_tokens: int = 16384,
    max_batches: int | None = None,
) -> list[Seq2SeqBatch]:
    ds = BidirectionalSeq2SeqDataset(corpus_pairs, direction=direction)  # type: ignore[arg-type]
    sampler = LengthBucketBatchSampler(
        ds.lengths_tensor,
        max_tokens_per_batch=max_tokens,
        batch_size=None,
        pool_multiplier=32,
        shuffle=False,
        drop_last=False,
        seed=42,
    )
    sampler.set_epoch(0)
    pre = PreBatchedSeq2SeqDataset(
        ds,
        sampler.build_batches(),
        pad_id=pad_id,
        max_seq_len=max_seq_len,
        pad_to_multiple_of=8,
    )
    limit = len(pre) if max_batches is None else min(len(pre), max_batches)
    return [pre[i] for i in range(limit)]


@torch.no_grad()
def eval_nll_and_tstar(
    model: torch.nn.Module,
    batches: list[Seq2SeqBatch],
    *,
    device: torch.device,
    precision: str,
    pad_id: int,
    vocab_size: int,
    compute_tstar: bool = True,
) -> tuple[float, float, float]:
    """Return `(nll_T1, nll_Tstar, Tstar)` in a single forward pass with 0 MB cached-logit overhead."""
    model.eval()
    t_vals = T_GRID if compute_tstar else np.array([1.00])
    inv_t = [float(1.0 / t) for t in t_vals]
    nll_sums = np.zeros(len(t_vals), dtype=np.float64)
    total_tokens = 0

    for b in batches:
        db = b.to(device)
        with get_autocast_context(device, precision):
            out = model(db.src_ids, db.tgt_ids, src_mask=db.src_mask, labels=None)
        logits_f = out.logits.reshape(-1, vocab_size).float()
        labels_f = db.labels.reshape(-1)
        valid = labels_f != pad_id
        v_logits = logits_f[valid]
        v_labels = labels_f[valid]
        ntok = int(v_labels.numel())
        if ntok == 0:
            continue
        # Shared target logit extraction avoids repeating gather across temperatures:
        # CE(z / T, y) = logsumexp(z / T) - z_y / T
        z_y_sum = float(v_logits.gather(1, v_labels.unsqueeze(1)).sum().double().item())
        for idx, inv in enumerate(inv_t):
            lse_sum = float(torch.logsumexp(v_logits * inv, dim=-1).sum().double().item())
            nll_sums[idx] += lse_sum - inv * z_y_sum
        total_tokens += ntok

    nlls = nll_sums / max(1, total_tokens)
    if not compute_tstar:
        return float(nlls[0]), float(nlls[0]), 1.00

    idx_t1 = int(np.argmin(np.abs(t_vals - 1.00)))
    nll_t1 = float(nlls[idx_t1])
    best_i = int(np.argmin(nlls))
    t_star = float(t_vals[best_i])
    nll_star = float(nlls[best_i])

    # Parabolic vertex refinement across `(best_i - 1, best_i, best_i + 1)`
    if 0 < best_i < len(t_vals) - 1:
        y_m, y_0, y_p = nlls[best_i - 1], nlls[best_i], nlls[best_i + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if denom > 1e-12:
            dt = float(t_vals[1] - t_vals[0])
            shift = 0.5 * (y_m - y_p) / denom
            if abs(shift) <= 1.0:
                t_star = float(t_vals[best_i]) + shift * dt
                nll_star = float(y_0 - 0.25 * (y_m - y_p) * shift)

    return nll_t1, nll_star, t_star


def clean_fp32_sd(ckpt_path: Path) -> tuple[dict[str, torch.Tensor], int]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v.detach().float().clone()
        for k, v in raw["model_state_dict"].items()
    }
    step = int(raw.get("step", 0))
    del raw
    return sd, step


def is_muon_key(k: str, v: torch.Tensor) -> bool:
    return v.ndim == 2 and "embedding" not in k and "lm_head" not in k


def apply_svd_core_lock(
    sd_target: dict[str, torch.Tensor],
    sd_anchor: dict[str, torch.Tensor],
    svd_anchor: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    k_rank: int,
) -> dict[str, torch.Tensor]:
    """Surgically restore `U_k^T W_target V_k <- Sigma_k(W_anchor)` across all 108 Muon matrices."""
    out: dict[str, torch.Tensor] = {}
    for key, w in sd_target.items():
        if key in svd_anchor and k_rank > 0:
            u, s, vh = svd_anchor[key]
            uk = u[:, :k_rank]
            vhk = vh[:k_rank, :]
            sk = torch.diag(s[:k_rank])
            cur_kk = uk.T @ w @ vhk.T
            out[key] = w + uk @ (sk - cur_kk) @ vhk
        else:
            out[key] = w.clone()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Full crystal-melting soup, SVD core-lock & T* audit.")
    parser.add_argument(
        "--device",
        choices=("cpu", "4090", "5090"),
        default="cpu",
        help="Execution device. Check `nvidia-smi` first; NEVER target a busy training GPU!",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on VAL/TEST batches for rapid CPU smoke checks (omit for exact full splits).",
    )
    parser.add_argument(
        "--skip-archive",
        action="store_true",
        help="Skip `/run/media/th/Library/scratch` trajectory-soup & secant checks.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cpu") if args.device == "cpu" else resolve_device(args.device)
    precision = "bf16" if device.type == "cuda" else "fp32"
    print(f"[Device] Running on `{device}` (precision={precision}, max_batches={args.max_batches})")

    model, tok, cfg, meta_200k = load_checkpoint(
        CKPT_ROOT / "flagship_tempered_200k" / "best.pt",
        device=device,
        include_optimizer=False,
    )
    cfg.data.num_workers = 0
    artifacts = prepare_data(cfg)
    val_batches = build_eval_batches(
        artifacts.val, cfg.data.direction, tok.pad_id, cfg.model.max_seq_len, max_batches=args.max_batches
    )
    test_batches = build_eval_batches(
        artifacts.test, cfg.data.direction, tok.pad_id, cfg.model.max_seq_len, max_batches=args.max_batches
    )
    print(
        f"Loaded model & data in {time.perf_counter() - t0:.1f}s | "
        f"VAL: {len(val_batches)} batches ({sum(b.ntokens for b in val_batches):,} tok) | "
        f"TEST: {len(test_batches)} batches ({sum(b.ntokens for b in test_batches):,} tok)"
    )

    def load_into_model(sd_cpu: dict[str, torch.Tensor]) -> None:
        dev_sd = {k: v.to(device=device) for k, v in sd_cpu.items()}
        model.load_state_dict(dev_sd, strict=True)

    print("\n" + "=" * 108)
    print("PART 1 — PROPER-SCORING CALIBRATION & TEMPERATURE-INVARIANT STRUCTURAL GAIN (LAWS 8, 9 & 10)")
    print("=" * 108)
    ckpts = [
        ("flagship_tempered_200k (ls=0.100)", CKPT_ROOT / "flagship_tempered_200k" / "best.pt"),
        ("probe_resurrect_300k   (ls=0.100)", CKPT_ROOT / "probe_tempered_resurrect_300k" / "latest.pt"),
        ("revival_r1_spring      (ls=0.100)", CKPT_ROOT / "revival_r1_tikhonov_spring" / "best.pt"),
        ("revival_r2_corelock64  (ls=0.100)", CKPT_ROOT / "revival_r2_svd_corelock" / "best.pt"),
        ("revival_r3_zpd_kl      (ls~0.0325)", CKPT_ROOT / "revival_r3_zpd_kl_practice" / "best.pt"),
        ("revival_r4_neocortex   (ls=0.0450)", CKPT_ROOT / "revival_r4_neocortex_ema" / "best.pt"),
        ("flagship_neocortex_350k(ls=0.0385)", CKPT_ROOT / "flagship_neocortex_350k" / "best.pt"),
    ]

    cached_sds: dict[str, dict[str, torch.Tensor]] = {}
    print(
        f"{'Run (Effective Smoothing)':<36} | {'Step':>6} | {'VAL (T=1)':>10} | {'VAL (T*)':>10} | "
        f"{'T*_val':>7} | {'TEST (T=1)':>10} | {'TEST (T*)':>10}"
    )
    print("-" * 108)
    for label, path in ckpts:
        sd, step = clean_fp32_sd(path)
        if any(tag in label for tag in ("tempered_200k", "revival_r1", "revival_r3", "revival_r4")):
            cached_sds[label] = sd
        load_into_model(sd)
        v_t1, v_ts, ts_v = eval_nll_and_tstar(
            model, val_batches, device=device, precision=precision, pad_id=tok.pad_id, vocab_size=tok.vocab_size
        )
        te_t1, te_ts, _ = eval_nll_and_tstar(
            model, test_batches, device=device, precision=precision, pad_id=tok.pad_id, vocab_size=tok.vocab_size
        )
        print(
            f"{label:<36} | {step:>6,d} | {v_t1:>10.5f} | {v_ts:>10.5f} | "
            f"{ts_v:>7.3f} | {te_t1:>10.5f} | {te_ts:>10.5f}"
        )

    print("\n" + "=" * 108)
    print("PART 2 — POST-HOC TOP-k SVD CORE-LOCK SWEEP ON `R1`, `R3`, AND `R4` (LAW 7 VERIFICATION)")
    print("=" * 108)
    sd_200k = cached_sds["flagship_tempered_200k (ls=0.100)"]
    svd_200k: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for k, v in sd_200k.items():
        if is_muon_key(k, v):
            u, s, vh = torch.linalg.svd(v.to(device=device), full_matrices=False)
            svd_200k[k] = (u.cpu(), s.cpu(), vh.cpu())

    for target_key, ranks in (
        ("revival_r1_spring      (ls=0.100)", (0, 16, 32, 64, 128, 256)),
        ("revival_r3_zpd_kl      (ls~0.0325)", (0, 64)),
        ("revival_r4_neocortex   (ls=0.0450)", (0, 64)),
    ):
        sd_tgt = cached_sds[target_key]
        print(f"\n  Target: {target_key}")
        print(f"    {'Locked Rank k':<16} | {'VAL (T=1)':>10} | {'VAL (T*)':>10} | {'T*':>6} | {'TEST (T=1)':>10} | {'TEST (T*)':>10}")
        for r_k in ranks:
            sd_proj = sd_tgt if r_k == 0 else apply_svd_core_lock(sd_tgt, sd_200k, svd_200k, r_k)
            load_into_model(sd_proj)
            v1, vs, tv = eval_nll_and_tstar(
                model, val_batches, device=device, precision=precision, pad_id=tok.pad_id, vocab_size=tok.vocab_size
            )
            t1, ts, _ = eval_nll_and_tstar(
                model, test_batches, device=device, precision=precision, pad_id=tok.pad_id, vocab_size=tok.vocab_size
            )
            print(f"    k = {r_k:<12d} | {v1:>10.5f} | {vs:>10.5f} | {tv:>6.3f} | {t1:>10.5f} | {ts:>10.5f}")

    arch_t200 = ARCHIVE_ROOT / "flagship_tempered_200k"
    arch_res = ARCHIVE_ROOT / "probe_tempered_resurrect_300k"
    if not args.skip_archive and os.access(arch_t200 / "step_190000.pt", os.R_OK):
        print("\n" + "=" * 108)
        print("PART 3 — ARCHIVE TRAJECTORY-SOUP, VALLEY-SECANT, PLASTIC BARRIER & CORE-TAIL GRAFT FORENSICS")
        print("=" * 108)
        load_into_model(sd_200k)
        base_v1, _, _ = eval_nll_and_tstar(
            model, val_batches, device=device, precision=precision,
            pad_id=tok.pad_id, vocab_size=tok.vocab_size, compute_tstar=False
        )

        def eval_quick(sd_cand: dict[str, torch.Tensor], tag: str) -> None:
            load_into_model(sd_cand)
            v1, vs, tv = eval_nll_and_tstar(
                model, val_batches, device=device, precision=precision, pad_id=tok.pad_id, vocab_size=tok.vocab_size
            )
            print(f"  {tag:<56} | VAL(T=1)={v1:.5f} (Δ={v1 - base_v1:+.5f}) | VAL(T*={tv:.2f})={vs:.5f}")

        # 1. Cold parent trajectory soup (195k..200k)
        cold_sds = [sd_200k]
        for s in (195000, 196000, 197000, 198000, 200000):
            p = arch_t200 / f"step_{s:06d}.pt"
            if p.is_file():
                cold_sds.append(clean_fp32_sd(p)[0])
        if len(cold_sds) > 1:
            sd_cold_soup = {k: sum(d[k] for d in cold_sds) / len(cold_sds) for k in sd_200k}
            eval_quick(sd_cold_soup, f"Cold Parent Soup ({len(cold_sds)} ckpts, ~195k..200k)")

        # 2. Zero-step Valley-Secant extrapolation from step_190000.pt
        sd_190k, _ = clean_fp32_sd(arch_t200 / "step_190000.pt")
        for gamma in (0.15, 0.30):
            sd_sec = {k: sd_200k[k] + gamma * (sd_200k[k] - sd_190k[k]) for k in sd_200k}
            eval_quick(sd_sec, f"Zero-Step Valley-Secant W_199k + {gamma:.2f}*(W_199k - W_190k)")

        # 3. Hot Resurrect 7-checkpoint soup (224k..230k), linear plastic barrier, & SVD core-tail graft
        res_files = sorted(arch_res.glob("step_*.pt"))[-6:]
        res_sds = [clean_fp32_sd(p)[0] for p in res_files]
        res_sds.append(clean_fp32_sd(CKPT_ROOT / "probe_tempered_resurrect_300k" / "latest.pt")[0])
        sd_res_soup = {k: sum(d[k] for d in res_sds) / len(res_sds) for k in sd_200k}
        eval_quick(sd_res_soup, f"Hot Resurrect Soup ({len(res_sds)} ckpts, 224k..230k)")

        for alpha in (0.20, 0.50):
            sd_lin = {k: (1.0 - alpha) * sd_200k[k] + alpha * sd_res_soup[k] for k in sd_200k}
            eval_quick(sd_lin, f"Linear Blend (1-{alpha:.2f})*W_199k + {alpha:.2f}*W_res_soup")

        # Core-Tail Graft: Keep W_199k top-50% (k=256) SVD core + graft W_res_soup orthogonal complement
        sd_graft: dict[str, torch.Tensor] = {}
        for k, w0 in sd_200k.items():
            if k in svd_200k:
                u, _, vh = svd_200k[k]
                uk, vhk = u[:, :256], vh[:256, :]
                dw = sd_res_soup[k] - w0
                dw_perp = dw - uk @ (uk.T @ dw)
                dw_perp = dw_perp - (dw_perp @ vhk.T) @ vhk
                sd_graft[k] = w0 + dw_perp
            else:
                sd_graft[k] = w0.clone()
        eval_quick(sd_graft, "Spectral Graft: W_199k Top-50% Core + Resurrect Orthogonal Tail")
    else:
        print(
            "\n[Note] Skipping Part 3 archive soup/secant checks (`/run/media/th/Library/scratch` not accessible "
            "or `--skip-archive` set). Run outside workspace sandbox to execute Part 3."
        )

    print(f"\n[OK] Completed 03_full_crystal_soup_and_tstar_audit.py in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
