"""03_live_ou_and_thermal_surface_gpu.py — Live GPU Reproduction of Theorem 11a.2 OU Gauge Floor & Law 12b Surface.

Cleanly parameterized GPU probe combining the two empirical calibration experiments behind
`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` §6.4 and §6.5.1:
  1. `--mode ou` (800-step live minibatch probe across 5 training stages: `0k`, `20k`, `60k`, `199k`, `350k`):
     Measures cascaded weight-space shadow velocity `V^2(tau=100)` and `V^2(tau=250)` alongside `800`-step
     chord displacement `||Delta W_tilde||_F`, reproducing the zero-curvature Transformer gauge-diffusion
     pinning onto the Ornstein-Uhlenbeck contour floor (`~0.3955 - 0.4058`).
  2. `--mode thermal` (20-point, 300-step live-vs-shadow response surface across `5k`, `37k`, `100k`, `350k`
     and `lr_muon in {0.0008, 0.0016, 0.0032, 0.0064, 0.0110}`):
     Maps condensed shadow progress `d_300` vs. gauge-invariant functional thermal cloud height
     `Delta L_thermal = L_val(W_live) - L_val(W_shadow)` and static-AdamW late thermal elevation.

SAFETY WARNING — CHECK ACTIVE GPU TRAINING FIRST:
  - NEVER run this script on a GPU that has an active `polyglot train` job!
  - Before invoking, check `nvidia-smi` and `ps aux | grep "polyglot train"`.
  - Remember `hal9001` inverted enumeration:
      * `--device 4090` -> RTX 4090 (`nvidia-smi` GPU 1 / PyTorch `cuda:0`)
      * `--device 5090` -> RTX 5090 (`nvidia-smi` GPU 0 / PyTorch `cuda:1`)
  - Note: Reading archived checkpoints (`step_020000.pt`, `step_005000.pt`, `step_037000.pt`, `step_100000.pt`)
    under `/run/media/th/Library/scratch/polyglot/checkpoints` requires `BypassSandbox: true` if run from
    an Antigravity sandboxed terminal; missing archived files are skipped gracefully.

Usage (ONLY when the selected GPU is verified IDLE):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/02_Theorem11a_and_Law12_Carnot/scripts/03_live_ou_and_thermal_surface_gpu.py \
        --device 4090 --mode both
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch

from polyglot.checkpoint import load_checkpoint
from polyglot.config import PolyglotConfig
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    PreBatchedSeq2SeqDataset,
    PreparedDataArtifacts,
    prepare_data,
)
from polyglot.hardware import configure_cuda_performance, get_autocast_context, resolve_device
from polyglot.model import Seq2SeqTransformer
from polyglot.optim import HybridMuonAdamW


def run_ou_stage(
    label: str,
    ckpt_path: Path | None,
    base_cfg: PolyglotConfig,
    artifacts: PreparedDataArtifacts,
    device: torch.device,
    n_steps: int,
) -> None:
    cfg = PolyglotConfig.from_dict(base_cfg.to_dict())
    cfg.optim.muon_lr = 0.015
    cfg.optim.muon_momentum = 0.97
    cfg.optim.muon_weight_decay = 0.022
    cfg.optim.muon_tikhonov_gate = 1.5
    cfg.optim.muon_coherence_gamma = 0.0
    cfg.optim.adamw_lr = 0.0013
    cfg.optim.adamw_weight_decay = 0.022

    model = Seq2SeqTransformer(cfg.model, pad_id=artifacts.tokenizer.pad_id).to(device)
    if ckpt_path is not None:
        loaded, _, _, _ = load_checkpoint(ckpt_path, device="cpu", include_optimizer=False)
        model.load_state_dict(loaded.state_dict(), strict=True)
        del loaded

    opt = HybridMuonAdamW(model, cfg.optim, compile_muon=False)
    opt.set_lr_multiplier(1.0)

    muon_params = list(opt.routing.muon_params)
    sh_100 = [p.detach().float().clone() for p in muon_params]
    sl_100 = [s.clone() for s in sh_100]
    sh_250 = [s.clone() for s in sh_100]
    sl_250 = [s.clone() for s in sh_100]
    w0 = [s.clone() for s in sh_100]

    ds = BidirectionalSeq2SeqDataset(artifacts.train, direction="both")
    sampler = LengthBucketBatchSampler(ds.lengths_tensor, max_tokens_per_batch=32768, shuffle=True, seed=123)
    sampler.set_epoch(0)
    batches = sampler.build_batches()[: n_steps + 50]
    pre = PreBatchedSeq2SeqDataset(
        ds, batches, pad_id=artifacts.tokenizer.pad_id, max_seq_len=256, pad_to_multiple_of=16
    )

    pull = 0.08
    lr_m = 0.015
    precision = "bf16" if device.type == "cuda" else "fp32"
    model.train()

    t0 = time.perf_counter()
    for step in range(n_steps):
        mb = pre[step]
        src_ids = mb.src_ids.to(device, non_blocking=True)
        src_mask = mb.src_mask.to(device, non_blocking=True)
        tgt_ids = mb.tgt_ids.to(device, non_blocking=True)
        labels = mb.labels.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with get_autocast_context(device, precision):
            out = model(src_ids, tgt_ids, src_mask=src_mask, labels=labels, label_smoothing=0.0385)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=(device.type == "cuda"))
        opt.step()
        with torch.no_grad():
            m_shad = [s.to(muon_params[0].dtype) for s in sh_250]
            torch._foreach_lerp_(muon_params, m_shad, min(1.0, lr_m * pull))
            live_fp32 = [p.detach().float() for p in muon_params]
            ramp = (1.0 + step) / (10.0 + step) if ckpt_path is None else 1.0
            b100 = min(0.99, ramp)
            b250 = min(0.996, ramp)
            torch._foreach_lerp_(sh_100, live_fp32, 1.0 - b100)
            torch._foreach_lerp_(sl_100, sh_100, 1.0 - b100)
            torch._foreach_lerp_(sh_250, live_fp32, 1.0 - b250)
            torch._foreach_lerp_(sl_250, sh_250, 1.0 - b250)

    with torch.no_grad():
        live_fp32 = [p.detach().float() for p in muon_params]
        n100 = sum(float((s - sl).pow(2).sum().item()) for s, sl in zip(sh_100, sl_100))
        d100 = sum(float((lv - s).pow(2).sum().item()) for lv, s in zip(live_fp32, sh_100))
        n250 = sum(float((s - sl).pow(2).sum().item()) for s, sl in zip(sh_250, sl_250))
        d250 = sum(float((lv - s).pow(2).sum().item()) for lv, s in zip(live_fp32, sh_250))
        chord_sq = sum(float((s - init_s).pow(2).sum().item()) for s, init_s in zip(sh_250, w0))
        w_sq = sum(float(s.pow(2).sum().item()) for s in sh_250)
        per_mat_v2 = sorted(
            float((s - sl).pow(2).sum().item()) / (float((lv - s).pow(2).sum().item()) + 1e-12)
            for lv, s, sl in zip(live_fp32, sh_250, sl_250)
        )
    v2_100 = n100 / (d100 + 1e-12)
    v2_250 = n250 / (d250 + 1e-12)
    p10 = per_mat_v2[int(0.10 * len(per_mat_v2))]
    p50 = per_mat_v2[len(per_mat_v2) // 2]
    p90 = per_mat_v2[int(0.90 * len(per_mat_v2))]
    print(
        f"[{label:<18s}] V2(tau=100)={v2_100:.4f} V2(tau=250)={v2_250:.4f} | "
        f"mat_V2(p10/med/p90)={p10:.4f}/{p50:.4f}/{p90:.4f} | "
        f"||shad-slow||={n250**0.5:5.2f} ||live-shad||={d250**0.5:5.2f} "
        f"||chord_{n_steps}||={chord_sq**0.5:5.2f} ||W||={w_sq**0.5:5.1f} ({time.perf_counter()-t0:.1f}s)"
    )
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def eval_val_nll(model: Seq2SeqTransformer, val_batches: list, device: torch.device) -> float:
    precision = "bf16" if device.type == "cuda" else "fp32"
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    for src_ids, src_mask, tgt_ids, labels, ntok in val_batches:
        with get_autocast_context(device, precision):
            out = model(src_ids, tgt_ids, src_mask=src_mask, labels=labels, label_smoothing=0.0)
        assert out.loss is not None
        tot_nll += float(out.loss.float().item()) * ntok
        tot_tok += ntok
    model.train()
    return tot_nll / max(1, tot_tok)


def run_thermal_surface(
    cfg: PolyglotConfig,
    artifacts: PreparedDataArtifacts,
    device: torch.device,
    ckpt_root: Path,
    arch_root: Path,
    n_steps: int,
) -> None:
    pad_id = artifacts.tokenizer.pad_id
    precision = "bf16" if device.type == "cuda" else "fp32"

    val_ds = BidirectionalSeq2SeqDataset(artifacts.val, direction="both")
    val_sampler = LengthBucketBatchSampler(val_ds.lengths_tensor, max_tokens_per_batch=32768, shuffle=False, seed=42)
    val_pre = PreBatchedSeq2SeqDataset(
        val_ds, val_sampler.build_batches(), pad_id=pad_id, max_seq_len=256, pad_to_multiple_of=8
    )
    val_gpu = [
        (
            val_pre[i].src_ids.to(device),
            val_pre[i].src_mask.to(device),
            val_pre[i].tgt_ids.to(device),
            val_pre[i].labels.to(device),
            val_pre[i].ntokens,
        )
        for i in range(len(val_pre))
    ]

    tr_ds = BidirectionalSeq2SeqDataset(artifacts.train, direction="both")
    g = torch.Generator().manual_seed(20261223)
    perm = torch.randint(0, len(tr_ds), (n_steps * 96,), generator=g).tolist()
    tr_batches = [perm[k * 96 : (k + 1) * 96] for k in range(n_steps)]
    tr_pre = PreBatchedSeq2SeqDataset(tr_ds, tr_batches, pad_id=pad_id, max_seq_len=256, pad_to_multiple_of=8)
    tr_cpu = [tr_pre[i] for i in range(n_steps)]

    stages = [
        ("v2 @ 5k", arch_root / "evergreen_neocortex_v2/step_005000.pt"),
        ("v1 @ 37k", arch_root / "evergreen_neocortex_60k/step_037000.pt"),
        ("v1 @ 100k", arch_root / "evergreen_neocortex_60k/step_100000.pt"),
        ("neocortex @ 350k", ckpt_root / "flagship_neocortex_350k/best.pt"),
    ]
    candidate_lrs = [0.0008, 0.0016, 0.0032, 0.0064, 0.0110]

    for label, ckpt_path in stages:
        if not ckpt_path.exists():
            print(f"[SKIP] Missing {ckpt_path} (pass BypassSandbox=true if archive mount is restricted)")
            continue
        base_model, _, _, meta = load_checkpoint(ckpt_path, device="cpu", include_optimizer=True)
        base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}
        opt_sd = meta.get("optimizer_state_dict")
        del base_model

        probe_model = Seq2SeqTransformer(cfg.model, pad_id=pad_id).to(device)
        probe_model.load_state_dict(base_sd, strict=True)
        nll0 = eval_val_nll(probe_model, val_gpu, device)
        print(f"\n=== {label} (initial val_nll = {nll0:.4f}) | static adamw_lr=0.0011, homeostatic wd=0 ===")

        for lr_m in candidate_lrs:
            t0 = time.perf_counter()
            probe_model.load_state_dict(base_sd, strict=True)
            pcfg = PolyglotConfig.from_dict(cfg.to_dict())
            pcfg.optim.muon_lr = lr_m
            pcfg.optim.muon_momentum = 0.96
            pcfg.optim.muon_weight_decay = 0.0
            pcfg.optim.muon_coherence_gamma = 0.0
            pcfg.optim.muon_tikhonov_gate = 1.5
            pcfg.optim.adamw_lr = 0.0011
            pcfg.optim.adamw_weight_decay = 0.022

            opt = HybridMuonAdamW(probe_model, pcfg.optim, compile_muon=False)
            if opt_sd is not None:
                try:
                    opt.load_state_dict(opt_sd)
                except Exception:
                    pass
            opt.set_lr_multiplier(1.0)

            live_params = [p for p in probe_model.parameters() if p.requires_grad]
            shadow_fp32 = [p.detach().float().clone() for p in live_params]
            muon_ids = {id(p) for p in opt.routing.muon_params}
            m_idx = [i for i, p in enumerate(live_params) if id(p) in muon_ids]
            a_idx = [i for i, p in enumerate(live_params) if id(p) not in muon_ids]

            pull = 0.06
            beta = 0.996
            for step in range(n_steps):
                mb = tr_cpu[step]
                src_ids = mb.src_ids.to(device, non_blocking=True)
                src_mask = mb.src_mask.to(device, non_blocking=True)
                tgt_ids = mb.tgt_ids.to(device, non_blocking=True)
                labels = mb.labels.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with get_autocast_context(device, precision):
                    out = probe_model(src_ids, tgt_ids, src_mask=src_mask, labels=labels, label_smoothing=0.0385)
                assert out.loss is not None
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(probe_model.parameters(), 1.0, foreach=(device.type == "cuda"))
                opt.step()
                with torch.no_grad():
                    m_live = [live_params[i] for i in m_idx]
                    m_shad = [shadow_fp32[i].to(m_live[0].dtype) for i in m_idx]
                    torch._foreach_lerp_(m_live, m_shad, min(1.0, lr_m * pull))
                    w_a = min(1.0, 0.0011 * pull)
                    for i in a_idx:
                        p = live_params[i]
                        p.lerp_(shadow_fp32[i].to(p.dtype), w_a)
                    torch._foreach_lerp_(shadow_fp32, [p.detach().float() for p in live_params], 1.0 - beta)

            nll_live = eval_val_nll(probe_model, val_gpu, device)
            with torch.no_grad():
                torch._foreach_copy_(live_params, [s.to(p.dtype) for s, p in zip(shadow_fp32, live_params)])
            nll_shad = eval_val_nll(probe_model, val_gpu, device)
            d_shad = nll_shad - nll0
            gap = nll_live - nll_shad
            print(
                f"  lr_muon={lr_m:.4f} | val_shad={nll_shad:.4f} (d_{n_steps}={d_shad:+.4f}) | "
                f"val_live={nll_live:.4f} | thermal_gap={gap:+.4f} ({time.perf_counter()-t0:.1f}s)"
            )
            del opt
        del probe_model, base_sd, opt_sd
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--device",
        required=True,
        choices=("4090", "5090"),
        help="Explicit target GPU (`4090` -> cuda:0 or `5090` -> cuda:1). Verify GPU is IDLE via nvidia-smi first!",
    )
    parser.add_argument("--mode", default="both", choices=("both", "ou", "thermal"))
    parser.add_argument("--ou-steps", type=int, default=800)
    parser.add_argument("--thermal-steps", type=int, default=300)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("/run/media/th/Library/scratch/polyglot/checkpoints"),
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    configure_cuda_performance(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"Resolved `--device {args.device}` -> `{device}` ({gpu_name})")

    cfg = PolyglotConfig.from_yaml("configs/evergreen_neocortex_60k.yaml")
    artifacts = prepare_data(cfg)

    if args.mode in ("both", "ou"):
        print(f"\n=== [Mode: OU] {args.ou_steps}-Step Cascaded Neocortical Velocity V^2 Calibration ===")
        ou_stages = [
            ("init_0k (fresh)", None),
            ("s2_quad @ 20k", args.archive_dir / "s2_quad_lr/step_020000.pt"),
            ("s5_fast @ 60k", args.checkpoints_dir / "s5_fast_adamw/best.pt"),
            ("tempered @ 199k", args.checkpoints_dir / "flagship_tempered_200k/best.pt"),
            ("neocortex @ 350k", args.checkpoints_dir / "flagship_neocortex_350k/best.pt"),
        ]
        for label, p in ou_stages:
            if p is not None and not p.exists():
                print(f"[SKIP] Missing {p}")
                continue
            run_ou_stage(label, p, cfg, artifacts, device, n_steps=args.ou_steps)

    if args.mode in ("both", "thermal"):
        print(f"\n=== [Mode: Thermal] {args.thermal_steps}-Step Live-vs-Shadow Response Surface ===")
        run_thermal_surface(
            cfg,
            artifacts,
            device,
            ckpt_root=args.checkpoints_dir,
            arch_root=args.archive_dir,
            n_steps=args.thermal_steps,
        )


if __name__ == "__main__":
    main()
