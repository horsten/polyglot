"""03_zero_step_svd_graft_eval.py — Zero-Step Principal-Core SVD Restoration & T* Calibration Sweep (Law 7 & Law 8).

Parameterized `--device {cpu,4090,5090}` evaluation script reproducing Law 7 (`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`
§5.4–5.5):
  - Loads base crystal `W_0` (`checkpoints/flagship_tempered_200k/best.pt`, `s = 199,000`),
    unlocked revival endpoint `W_R1` (`checkpoints/revival_r1_tikhonov_spring/best.pt`, `s = 224,000`),
    and optional in-situ locked endpoint `W_R2` (`checkpoints/revival_r2_svd_corelock/best.pt`, `s = 224,000`).
  - Performs the exact zero-step principal-core restoration graft on all 108 Muon 2D weight matrices:
        W_graft(k) = W_target + U_k (Sigma_k - U_k^T W_target V_k) V_k^T
    across `k in {0, 32, 64, 128, 256, 512}` (where `k = 0` is unmodified `W_R1` and `k = 512` restores the
    entire `512x512` active singular span of `W_0`, leaving only `W_R1`'s `RMSNorm`/embeddings + rectangular
    `1280`-dim SwiGLU nullspace displacement!).
  - Evaluates token-weighted cross-entropy NLL in `FP64` on both `VAL` (`1,963` pairs = `3,926` bidirectional
    examples) and leak-free held-out `TEST` (`1,951` pairs = `3,902` bidirectional examples) at:
      1. Native unit temperature (`T = 1.000`), AND
      2. Exact post-hoc optimal calibration temperature `T* = argmin_T NLL(logits / T)` evaluated simultaneously
         in a single forward pass over a fine 61-point grid `T in [0.850, 1.150]` (`dT = 0.005`) with 3-point
         parabolic sub-grid refinement!

Dual-GPU Safety Note (`hal9001`):
  - Before passing `--device 4090` (`cuda:0`) or `--device 5090` (`cuda:1`), ALWAYS inspect `nvidia-smi` and
    `ps aux | grep polyglot` to verify the target GPU has no active training process!
  - `--device auto` is explicitly rejected so an active training GPU is never touched accidentally.
  - `--device cpu` runs safely at any time with zero VRAM allocation.

Usage:
    # When RTX 4090 is verified idle (~25s total across VAL + TEST):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/03_zero_step_svd_graft_eval.py --device 4090

    # Pure CPU execution (or quick 2-batch smoke check via `--max-batches 2`):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/03_zero_step_svd_graft_eval.py --device cpu
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from polyglot.checkpoint import load_checkpoint
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    PreBatchedSeq2SeqDataset,
    Seq2SeqBatch,
    prepare_data,
)
from polyglot.hardware import get_autocast_context, resolve_device

DEFAULT_RANKS = [0, 32, 64, 128, 256, 512]


def _is_muon_matrix(name: str, tensor: torch.Tensor) -> bool:
    return tensor.ndim == 2 and "embedding" not in name and "lm_head" not in name


def _build_eval_batches(
    cfg: Any,
    artifacts: Any,
    split: str,
    pad_id: int,
    max_batches: int | None = None,
) -> list[Seq2SeqBatch]:
    corpus = artifacts.val if split == "val" else artifacts.test
    ds = BidirectionalSeq2SeqDataset(corpus, direction=cfg.data.direction)
    sampler = LengthBucketBatchSampler(
        ds.lengths_tensor,
        max_tokens_per_batch=cfg.training.max_tokens_per_batch,
        batch_size=cfg.training.batch_size,
        pool_multiplier=cfg.training.bucket_pool_multiplier,
        shuffle=False,
        drop_last=False,
        seed=cfg.training.seed,
    )
    sampler.set_epoch(0)
    batch_indices = sampler.build_batches()
    if max_batches is not None:
        batch_indices = batch_indices[: max(1, max_batches)]
    prebatched = PreBatchedSeq2SeqDataset(
        ds,
        batch_indices,
        pad_id=pad_id,
        max_seq_len=cfg.model.max_seq_len,
        pad_to_multiple_of=8,
    )
    loader: DataLoader[Seq2SeqBatch] = DataLoader(prebatched, batch_size=None, num_workers=0)
    return list(loader)


@torch.no_grad()
def evaluate_nll_and_tstar(
    model: torch.nn.Module,
    batches: list[Seq2SeqBatch],
    dev: torch.device,
    precision: str,
    pad_id: int,
    t_grid: torch.Tensor,
) -> tuple[float, float, float, int]:
    """Compute `(nll_t1, t_star, nll_tstar, total_tokens)` in a single forward pass."""
    model.eval()
    t_grid_dev = t_grid.to(device=dev, dtype=torch.float32)
    inv_t = (1.0 / t_grid_dev)  # (G,)
    g_len = int(t_grid.numel())
    idx_t1 = int((t_grid - 1.0).abs().argmin().item())

    tot_nll_grid = torch.zeros((g_len,), device=dev, dtype=torch.float64)
    total_tokens = 0

    for batch in batches:
        db = batch.to(dev)
        with get_autocast_context(dev, precision):
            out = model(db.src_ids, db.tgt_ids, src_mask=db.src_mask)
        logits_f = out.logits.float()  # (B, T, V)
        vocab_size = logits_f.size(-1)
        flat_logits = logits_f.reshape(-1, vocab_size)
        flat_labels = db.labels.reshape(-1)
        valid_mask = flat_labels.ne(pad_id)
        v_logits = flat_logits[valid_mask]  # (N_tok, V)
        v_labels = flat_labels[valid_mask]  # (N_tok,)
        n_tok = int(v_labels.numel())
        if n_tok == 0:
            continue

        # Exact temperature scaling without allocating `(G, N_tok, V)`:
        # For each T, log_softmax(z / T)_y = z_y / T - logsumexp(z / T)
        target_z = v_logits.gather(1, v_labels.unsqueeze(1)).squeeze(1).double()  # (N_tok,)
        sum_target_z = target_z.sum()

        # Chunk over tokens so `[chunk, V]` stays tiny in L2/VRAM across all temperatures
        chunk = 2048
        lse_sums = torch.zeros((g_len,), device=dev, dtype=torch.float64)
        for i0 in range(0, n_tok, chunk):
            z_c = v_logits[i0 : i0 + chunk]  # (C, V)
            for gi in range(g_len):
                lse_sums[gi] += torch.logsumexp(z_c * inv_t[gi], dim=-1).double().sum()

        tot_nll_grid += lse_sums - sum_target_z * inv_t.double()
        total_tokens += n_tok

    avg_grid = (tot_nll_grid / max(1, total_tokens)).cpu()
    nll_t1 = float(avg_grid[idx_t1].item())

    best_i = int(avg_grid.argmin().item())
    t_star = float(t_grid[best_i].item())
    nll_tstar = float(avg_grid[best_i].item())

    # 3-point parabolic refinement when interior to grid
    if 0 < best_i < g_len - 1:
        y_m, y_0, y_p = float(avg_grid[best_i - 1]), float(avg_grid[best_i]), float(avg_grid[best_i + 1])
        denom = y_m - 2.0 * y_0 + y_p
        if denom > 1e-12:
            dt = float(t_grid[1] - t_grid[0])
            shift = 0.5 * (y_m - y_p) / denom
            shift = max(-0.5, min(0.5, shift))
            t_star = float(t_grid[best_i].item()) + shift * dt
            nll_tstar = y_0 - 0.25 * (y_m - y_p) * shift

    return nll_t1, t_star, nll_tstar, total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="4090",
        choices=("cpu", "4090", "5090", "cuda:0", "cuda:1"),
        help="Execution device ('cpu', '4090', or '5090'; verify GPU is idle via nvidia-smi first!)",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path("checkpoints/flagship_tempered_200k/best.pt"),
    )
    parser.add_argument(
        "--target-checkpoint",
        type=Path,
        default=Path("checkpoints/revival_r1_tikhonov_spring/best.pt"),
    )
    parser.add_argument(
        "--r2-checkpoint",
        type=Path,
        default=Path("checkpoints/revival_r2_svd_corelock/best.pt"),
        help="Optional in-situ k=64 core-locked checkpoint for head-to-head Law 8 comparison.",
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=DEFAULT_RANKS)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=("val", "test"))
    parser.add_argument(
        "--precision",
        default="fp32",
        choices=("fp32", "bf16"),
        help="Forward-pass precision on CUDA (default: fp32 for exact benchmark reproduction; CPU always uses fp32).",
    )
    parser.add_argument("--max-batches", type=int, default=None, help="Optional batch cap for fast CPU smoke test.")
    parser.add_argument("--t-steps", type=int, default=25, help="Odd number of temperature grid points in [0.85, 1.15] (default: 25 -> dT=0.0125 + parabolic refinement).")
    parser.add_argument("--threads", type=int, default=8, help="CPU thread limit when --device cpu.")
    args = parser.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(max(1, args.threads))
    dev = resolve_device(args.device)
    precision = "fp32" if dev.type == "cpu" else args.precision

    print("=============================================================================================")
    print("  PACKAGE 04 — SCRIPT 03: ZERO-STEP TOP-k SVD CORE RESTORATION & T* CALIBRATION SWEEP")
    dev_desc = f"{dev} ({torch.cuda.get_device_name(dev)})" if dev.type == "cuda" else "cpu"
    print(f"  Device: {args.device} -> {dev_desc} | Forward Precision: {precision} | Loss Accum: fp64")
    print("=============================================================================================", flush=True)

    model_0, tok_0, cfg_0, meta_0 = load_checkpoint(args.base_checkpoint, device="cpu", include_optimizer=False)
    model_t, _tok_t, _cfg_t, meta_t = load_checkpoint(args.target_checkpoint, device="cpu", include_optimizer=False)

    sd_0 = {k: v.detach().float() for k, v in model_0.state_dict().items()}
    sd_target = {k: v.detach().float() for k, v in model_t.state_dict().items()}
    muon_names = [k for k, v in sd_0.items() if _is_muon_matrix(k, v)]

    print(f"  Base Crystal W_0   : {args.base_checkpoint} (step={meta_0['step']:,d})")
    print(f"  Target Revival W_t : {args.target_checkpoint} (step={meta_t['step']:,d})", flush=True)

    t0_svd = time.perf_counter()
    svd_0: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for name in muon_names:
        svd_0[name] = torch.linalg.svd(sd_0[name], full_matrices=False)
    print(f"  Precomputed 108 exact base-crystal SVDs on CPU in {time.perf_counter() - t0_svd:.2f}s.", flush=True)

    artifacts = prepare_data(cfg_0)
    split_batches: dict[str, list[Seq2SeqBatch]] = {
        sp: _build_eval_batches(cfg_0, artifacts, sp, tok_0.pad_id, max_batches=args.max_batches)
        for sp in args.splits
    }
    for sp, blist in split_batches.items():
        ntok = sum(b.ntokens for b in blist)
        print(f"  Prepared split `{sp.upper()}`: {len(blist)} batches ({ntok:,d} target tokens).", flush=True)

    n_grid = max(7, int(args.t_steps) | 1)  # force odd so T=1.000 is an exact midpoint of [0.85, 1.15]
    t_grid = torch.linspace(0.850, 1.150, steps=n_grid, dtype=torch.float32)
    eval_model = model_t.to(dev)
    del model_0

    def run_eval_row(label: str, state_dict_cpu: dict[str, torch.Tensor], drift_frob: float) -> None:
        eval_model.load_state_dict(state_dict_cpu, strict=True)
        parts = [f"  {label:28s} | {drift_frob:9.3f}"]
        for sp in args.splits:
            nll_1, t_opt, nll_opt, _ = evaluate_nll_and_tstar(
                eval_model, split_batches[sp], dev, precision, tok_0.pad_id, t_grid
            )
            cal_gap = nll_1 - nll_opt
            parts.append(f"{nll_1:9.5f} | {t_opt:6.3f} | {nll_opt:9.5f} ({cal_gap:+7.5f})")
        print(" | ".join(parts), flush=True)

    hdr_splits = " | ".join(
        f"{sp.upper()} T=1.000 |  T*   | {sp.upper()} @ T*  (CalGap)" for sp in args.splits
    )
    print("\n  Model / Zero-Step Graft      | ||W-W0||_F | " + hdr_splits)
    print("  " + "-" * (44 + 43 * len(args.splits)))

    # 1. Base crystal W_0
    run_eval_row("W_0 (base @ 199k)", sd_0, 0.0)

    # 2. Optional in-situ R2 comparison
    if args.r2_checkpoint.exists():
        m_r2, _, _, meta_r2 = load_checkpoint(args.r2_checkpoint, device="cpu", include_optimizer=False)
        sd_r2 = {k: v.detach().float() for k, v in m_r2.state_dict().items()}
        del m_r2
        d_r2 = math.sqrt(sum(float((sd_r2[n] - sd_0[n]).double().square().sum().item()) for n in muon_names))
        run_eval_row(f"W_R2 (in-situ k=64 @{meta_r2['step']//1000}k)", sd_r2, d_r2)
        del sd_r2

    # 3. Sweep k across DEFAULT_RANKS on target checkpoint (W_R1)
    for k in args.ranks:
        if k <= 0:
            sd_k = sd_target
            lbl = "W_target (k=0, unmodified)"
        else:
            sd_k = dict(sd_target)
            for name in muon_names:
                u_all, s_all, vh_all = svd_0[name]
                eff_k = min(k, s_all.numel())
                uk = u_all[:, :eff_k]
                sk = torch.diag(s_all[:eff_k])
                vhk = vh_all[:eff_k, :]
                wt = sd_target[name]
                cur_kk = uk.T @ wt @ vhk.T
                sd_k[name] = wt + uk @ (sk - cur_kk) @ vhk
            lbl = f"Graft U_{k}^T W V_{k} <- Sig_{k}"

        drift_k = math.sqrt(sum(float((sd_k[n] - sd_0[n]).double().square().sum().item()) for n in muon_names))
        run_eval_row(lbl, sd_k, drift_k)


if __name__ == "__main__":
    main()
