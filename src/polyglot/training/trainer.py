"""RTX 5090 BF16 AMP Trainer with Dynamic `torch.compile`, Batched Muon, and Async Prefetching.

GPU Utilization Design Notes:
    1. **Dynamic Compilation + Upfront Asymmetric Warmup**: Passing `dynamic=True` to
       `torch.compile` generates symbolic-shape Triton kernels instead of recompiling for
       every `(batch_size, src_len, tgt_len)` combination. Warming up upfront on `S=32 != T=48`
       prevents Dynamo's duck-sizing from assuming `src_len == tgt_len`, eliminating mid-run
       0% GPU compilation stalls without mutating model or resumed optimizer state.
    2. **Zero Per-Step CPU–GPU Syncs**: Calling `.item()` on loss, gradient norm, or mask sums
       forces a blocking `cudaStreamSynchronize` every step, draining the GPU queue. Here loss
       accumulates in a 0-D GPU tensor and synchronizes only once every `log_every` steps.
    3. **Side-Stream CUDA Prefetching + Worker CSR Pre-Batching**: Workers assemble whole
       pinned `Seq2SeqBatch` tensors directly from shared CSR storage while a dedicated CUDA
       copy stream transfers step `k + 1` to VRAM concurrently with step `k`'s compute.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader

from polyglot.checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from polyglot.config import InferenceConfig, PolyglotConfig
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    ParallelPair,
    PreBatchedSeq2SeqDataset,
    PreparedDataArtifacts,
    Seq2SeqBatch,
    prepare_data,
)
from polyglot.hardware import (
    configure_cuda_performance,
    get_autocast_context,
    resolve_device,
    seed_everything,
)
from polyglot.inference import Translator
from polyglot.model import Seq2SeqTransformer
from polyglot.optim import HybridMuonAdamW, LRSchedule
from polyglot.optim.muon import _run_orthogonalizer
from polyglot.training.focus_sampling import (
    compute_focus_blend_rho,
    forward_split_readout_loss,
)
from polyglot.training.metrics import compute_corpus_metrics, loss_to_perplexity


class _CUDAStreamPrefetcher:
    """Overlaps PCIe Host-to-Device batch transfers on a dedicated CUDA stream."""

    def __init__(self, source: Iterator[Seq2SeqBatch], device: torch.device) -> None:
        self.source = source
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._next_batch: Seq2SeqBatch | None = None
        self._preload()

    def _preload(self) -> None:
        try:
            host_batch = next(self.source)
        except StopIteration:
            self._next_batch = None
            return

        if self.stream is None:
            self._next_batch = host_batch.to(self.device, non_blocking=False)
        else:
            with torch.cuda.stream(self.stream):
                self._next_batch = host_batch.to(self.device, non_blocking=True)

    def next(self) -> Seq2SeqBatch:
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self._next_batch
        if batch is None:
            raise StopIteration
        if self.stream is not None:
            batch.record_stream(torch.cuda.current_stream(self.device))
        self._preload()
        return batch


class Trainer:
    """Clean, high-throughput single-GPU PyTorch trainer for bidirectional Da-En NMT."""

    def __init__(
        self,
        cfg: PolyglotConfig,
        *,
        artifacts: PreparedDataArtifacts | None = None,
        resume_from: str | Path | None = None,
        overwrite: bool = False,
        console: Console | None = None,
    ) -> None:
        self.cfg = cfg
        self.console = console or Console()
        self.output_dir = Path(self.cfg.training.output_dir)

        if self.cfg.training.muon_focus_sampling and (
            self.cfg.training.self_distill_kl_weight > 0.0
            or self.cfg.training.zpd_surprise_curriculum
        ):
            raise ValueError(
                "training.muon_focus_sampling=True cannot be combined with "
                "training.self_distill_kl_weight > 0 or training.zpd_surprise_curriculum=True."
            )

        if resume_from is None:
            existing_files = [
                name
                for name in ("latest.pt", "best.pt", "metrics.jsonl")
                if (self.output_dir / name).exists()
                and (name != "metrics.jsonl" or (self.output_dir / name).stat().st_size > 0)
            ]
            if existing_files and not overwrite:
                last_step_note = ""
                metrics_file = self.output_dir / "metrics.jsonl"
                if metrics_file.exists():
                    try:
                        with metrics_file.open("rb") as fh:
                            fh.seek(0, os.SEEK_END)
                            size = fh.tell()
                            fh.seek(max(0, size - 16384))
                            tail_lines = [
                                ln for ln in fh.read().decode("utf-8", errors="ignore").splitlines() if ln.strip()
                            ]
                        if tail_lines:
                            last_rec = json.loads(tail_lines[-1])
                            if "step" in last_rec:
                                last_step_note = f" up to step {int(last_rec['step']):,}"
                    except Exception:
                        pass
                ckpt_hint = (
                    self.output_dir / "latest.pt"
                    if (self.output_dir / "latest.pt").exists()
                    else (self.output_dir / "best.pt")
                )
                raise FileExistsError(
                    f"Run directory '{self.output_dir}' already exists "
                    f"({', '.join(existing_files)}{last_step_note}). "
                    f"Did you mean to pass `--resume {ckpt_hint}`? "
                    f"(Or pass `--set training.output_dir=checkpoints/<new_name>` to start a new run, "
                    f"or `--overwrite` to wipe and restart '{self.output_dir}' from step 0.)"
                )
            if existing_files and overwrite:
                for stale_name in (
                    "latest.pt",
                    "best.pt",
                    "best_bleu.pt",
                    "best_mastery.pt",
                    "metrics.jsonl",
                    "backfill_cache.json",
                ):
                    (self.output_dir / stale_name).unlink(missing_ok=True)

        seed_everything(cfg.training.seed)

        self.device = resolve_device(cfg.training.device)
        configure_cuda_performance(self.device)

        self.precision = (
            "fp32" if self.device.type == "cpu" else cfg.training.precision
        )

        self.artifacts = artifacts or prepare_data(cfg)
        self.tokenizer = self.artifacts.tokenizer

        self._train_allowed_indices: torch.Tensor | None = None
        self._carnot_monitor_indices: torch.Tensor | None = None
        if self.cfg.training.carnot_monitor_pairs > 0:
            n_total_pairs = len(self.artifacts.train)
            if n_total_pairs >= 2:
                n_mon = min(
                    int(self.cfg.training.carnot_monitor_pairs),
                    max(1, n_total_pairs // 4),
                )
                mon_gen = torch.Generator().manual_seed(int(self.cfg.training.seed) + 7919)
                mon_pairs = torch.randperm(n_total_pairs, generator=mon_gen)[:n_mon].sort().values
                is_mon = torch.zeros(n_total_pairs, dtype=torch.bool)
                is_mon[mon_pairs] = True
                tr_pairs = torch.nonzero(~is_mon, as_tuple=False).squeeze(1)
                if self.cfg.data.direction == "both":
                    self._carnot_monitor_indices = torch.stack(
                        (2 * mon_pairs, 2 * mon_pairs + 1), dim=1
                    ).reshape(-1)
                    self._train_allowed_indices = torch.stack(
                        (2 * tr_pairs, 2 * tr_pairs + 1), dim=1
                    ).reshape(-1)
                else:
                    self._carnot_monitor_indices = mon_pairs
                    self._train_allowed_indices = tr_pairs

        if self.cfg.model.vocab_size != self.tokenizer.vocab_size:
            self.cfg.model.vocab_size = self.tokenizer.vocab_size

        self.raw_model = Seq2SeqTransformer(
            self.cfg.model, pad_id=self.tokenizer.pad_id
        ).to(self.device)

        self.start_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.best_mean_bleu = float("-inf")
        self.best_mastery_key: tuple[float, int] = (-1.0, -1)
        knee_init = max(1e-6, float(self.cfg.training.carnot_muon_knee_mult))
        self._carnot_state_c: float = 1.0 / knee_init
        self._carnot_muon_mult: float = 1.0
        self._carnot_adamw_mult: float = 1.0
        self._carnot_val_history: list[tuple[int, float]] = []
        resume_opt_state: dict[str, Any] | None = None

        if resume_from is not None:
            loaded_model, _, _, meta = load_checkpoint(resume_from, device=self.device)
            self.raw_model.load_state_dict(loaded_model.state_dict(), strict=True)
            self.start_step = int(meta["step"])
            self.epoch = int(meta["epoch"])
            # Preserve existing run's high-water marks on in-place resume; reset when branching to a fresh folder
            self.best_val_loss = (
                float(meta["best_val_loss"])
                if (self.output_dir / "best.pt").exists()
                else float("inf")
            )
            resumed_metrics = meta.get("metrics") or {}
            if isinstance(resumed_metrics, dict) and "carnot_state_c" in resumed_metrics:
                self._carnot_state_c = float(resumed_metrics["carnot_state_c"])
                self._carnot_muon_mult, self._carnot_adamw_mult = self._carnot_multipliers(
                    self._carnot_state_c
                )
            if (self.output_dir / "metrics.jsonl").exists():
                from polyglot.reporting import score_online_eval_mastery

                try:
                    for raw_ln in (self.output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
                        if not raw_ln.strip():
                            continue
                        row = json.loads(raw_ln)
                        if row.get("type") != "eval":
                            continue
                        r_step = int(row.get("step", 0))
                        hist_key = (
                            "carnot_mon_loss"
                            if (self._carnot_monitor_indices is not None and "carnot_mon_loss" in row)
                            else "val_loss"
                        )
                        if r_step <= self.start_step and hist_key in row:
                            self._carnot_val_history.append((r_step, float(row[hist_key])))
                            if "carnot_state_c" in row:
                                self._carnot_state_c = float(row["carnot_state_c"])
                                self._carnot_muon_mult, self._carnot_adamw_mult = (
                                    self._carnot_multipliers(self._carnot_state_c)
                                )
                        if (self.output_dir / "best_bleu.pt").exists():
                            b_vals = [float(row[k]) for k in ("da_en_bleu", "en_da_bleu") if k in row]
                            if b_vals:
                                self.best_mean_bleu = max(self.best_mean_bleu, sum(b_vals) / len(b_vals))
                        if (self.output_dir / "best_mastery.pt").exists():
                            m_pct, m_good, m_ev = score_online_eval_mastery(row)
                            if m_ev > 0:
                                self.best_mastery_key = max(self.best_mastery_key, (m_pct, m_good))
                except Exception:
                    pass
            resume_opt_state = meta.get("optimizer_state_dict")
            del loaded_model

        # Optional Valley-Secant Weight-Space Extrapolation (`W_0 <- W_0 + gamma * (W_0 - W_prev)`)
        secant_deltas: dict[str, torch.Tensor] = {}
        if (
            self.cfg.training.secant_prev_checkpoint
            and abs(self.cfg.training.secant_extrapolation) > 1e-12
        ):
            gamma_sec = float(self.cfg.training.secant_extrapolation)
            prev_model, _, _, prev_meta = load_checkpoint(
                self.cfg.training.secant_prev_checkpoint,
                device="cpu",
                include_optimizer=False,
            )
            prev_sd = prev_model.state_dict()
            with torch.no_grad():
                for pname, param in self.raw_model.named_parameters():
                    if pname in prev_sd:
                        p_prev = prev_sd[pname].to(device=self.device, dtype=torch.float32)
                        delta = param.detach().float() - p_prev
                        param.copy_((param.detach().float() + gamma_sec * delta).to(param.dtype))
                        if param.ndim == 2:
                            secant_deltas[pname] = (-delta).to(param.dtype)
            self.console.print(
                f"[cyan]✓ Valley-Secant Preprocessing:[/cyan] extrapolated W_0 by "
                f"γ={gamma_sec:+.3f} × (W_{self.start_step} - W_{prev_meta.get('step', '?')})"
            )
            del prev_model, prev_sd

        self.use_compile = bool(self.cfg.training.compile and self.device.type == "cuda")
        self.optimizer = HybridMuonAdamW(
            self.raw_model, self.cfg.optim, compile_muon=self.use_compile
        )
        if resume_opt_state is not None:
            self.optimizer.load_state_dict(resume_opt_state)

        if self.cfg.optim.reset_momentum_on_resume:
            with torch.no_grad():
                if self.optimizer.muon_opt is not None:
                    for p_state in self.optimizer.muon_opt.state.values():
                        mbuf = p_state.get("momentum_buffer")
                        if isinstance(mbuf, torch.Tensor):
                            mbuf.zero_()
                if self.optimizer.adamw_opt is not None:
                    for p_state in self.optimizer.adamw_opt.state.values():
                        ea = p_state.get("exp_avg")
                        if isinstance(ea, torch.Tensor):
                            ea.zero_()
                # If secant preprocessing ran with reset_momentum, seed Muon momentum along downhill valley tangent
                if secant_deltas and self.optimizer.muon_opt is not None:
                    for pname, param in self.raw_model.named_parameters():
                        if pname in secant_deltas and param in self.optimizer.muon_opt.state:
                            mbuf = self.optimizer.muon_opt.state[param].get("momentum_buffer")
                            if isinstance(mbuf, torch.Tensor):
                                mbuf.copy_(secant_deltas[pname].to(dtype=mbuf.dtype))
        del secant_deltas

        # 1. Elastic Crystal-Spring Anchor (`-lr * crystal_anchor_wd * (W - W_crystal)`)
        self._muon_crystal_pairs: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._adamw_crystal_pairs: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        if self.cfg.optim.crystal_anchor_wd > 0.0:
            m_ps = list(self.optimizer.routing.muon_params)
            a_ps = list(self.optimizer.routing.adamw_decay_params)
            if m_ps:
                self._muon_crystal_pairs = (m_ps, [p.detach().clone() for p in m_ps])
            if a_ps:
                self._adamw_crystal_pairs = (a_ps, [p.detach().clone() for p in a_ps])

        # 2. In-Situ SVD Core-Lock (`U_k^T W(t) V_k == Sigma_k`, batched by shape for 3-kernel projection)
        self._svd_lock_buckets: list[
            tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        if self.cfg.optim.svd_lock_rank_ratio > 0.0:
            ratio = float(self.cfg.optim.svd_lock_rank_ratio)
            by_shape: dict[tuple[int, int], list[torch.Tensor]] = {}
            for p in self.optimizer.routing.muon_params:
                by_shape.setdefault((p.size(0), p.size(1)), []).append(p)
            with torch.no_grad():
                for (m_dim, n_dim), plist in by_shape.items():
                    k_rank = max(1, min(min(m_dim, n_dim) - 1, int(round(min(m_dim, n_dim) * ratio))))
                    w_batch = torch.stack([p.detach().float() for p in plist], dim=0)
                    u_all, s_all, vh_all = torch.linalg.svd(w_batch, full_matrices=False)
                    uk = u_all[:, :, :k_rank].contiguous()
                    vhk = vh_all[:, :k_rank, :].contiguous()
                    sk = torch.diag_embed(s_all[:, :k_rank]).contiguous()
                    self._svd_lock_buckets.append((plist, uk, vhk, sk))
            self.console.print(
                f"[cyan]✓ In-Situ SVD Core-Lock:[/cyan] locked top {ratio*100:.0f}% singular circuit "
                f"across {len(self.optimizer.routing.muon_params)} Muon matrices (0° gauge drift)."
            )

        # 3. Frozen Crystal Teacher for Functional KL Memory & ZPD Deliberate-Practice Curriculum
        self.teacher_model: nn.Module | None = None
        if self.cfg.training.self_distill_kl_weight > 0.0 or self.cfg.training.zpd_surprise_curriculum:
            raw_teacher = Seq2SeqTransformer(
                self.cfg.model, pad_id=self.tokenizer.pad_id
            ).to(device=self.device, dtype=torch.bfloat16 if self.precision == "bf16" else torch.float32)
            raw_teacher.load_state_dict(
                {k: v.to(dtype=next(raw_teacher.parameters()).dtype) for k, v in self.raw_model.state_dict().items()},
                strict=True,
            )
            raw_teacher.eval()
            raw_teacher.requires_grad_(False)
            self.teacher_model = (
                torch.compile(raw_teacher, dynamic=True) if self.use_compile else raw_teacher  # type: ignore[assignment]
            )

        # 4. FP32 Neocortical EMA Shadow Crystal (`Hippocampus <-> Neocortex` dual-timescale system)
        self._ema_live_params: list[torch.Tensor] = []
        self._ema_shadow_fp32: list[torch.Tensor] = []
        self._ema_muon_idx: list[int] = []
        self._ema_adamw_idx: list[int] = []
        if self.cfg.training.ema_shadow_decay > 0.0:
            muon_ids = {id(p) for p in self.optimizer.routing.muon_params}
            for idx, p in enumerate(self.raw_model.parameters()):
                if not p.requires_grad:
                    continue
                self._ema_live_params.append(p)
                self._ema_shadow_fp32.append(p.detach().float().clone())
                if id(p) in muon_ids:
                    self._ema_muon_idx.append(idx)
                else:
                    self._ema_adamw_idx.append(idx)

        # 5. Homeostatic Sphere-Cap Weight Decay (`0` origin erasure inside target sphere radius)
        self._homeo_muon_wd_eff: float = 0.0
        self._homeo_adamw_wd_eff: float = 0.0
        self._last_muon_frob: float = 0.0
        self._last_emb_frob: float = 0.0
        self._last_adamw_frob: float = 0.0
        self._last_ema_beta_eff: float = 0.0
        self._focus_win_calls: int = 0
        self._focus_win_knife_sum: float = 0.0
        self._focus_win_w_max: float = 0.0
        self._refresh_homeostatic_norms()

        self.scheduler = LRSchedule(self.cfg.optim, max_steps=self.cfg.training.max_steps)
        self.grad_scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.device.type == "cuda" and self.precision == "fp16")
        )

        self.model: nn.Module = self.raw_model
        if self.use_compile:
            import torch._inductor.config as inductor_cfg

            torch._dynamo.config.cache_size_limit = max(
                64, torch._dynamo.config.cache_size_limit
            )
            # Skip Inductor's 5 MiB (`512 * B * L >= 5242880`) mixed-order reduction guard
            # so asymmetric (encoder_tokens, decoder_tokens) pairs never split into 4 graphs
            inductor_cfg.triton.mix_order_reduction_non_strict_mode = True
            self.model = torch.compile(self.raw_model, dynamic=True)  # type: ignore[assignment]

        self.output_dir = Path(self.cfg.training.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Clean up any orphaned `*.tmp.pt` left behind by an earlier hard kill
        for stale_tmp in self.output_dir.glob("*.tmp.pt"):
            stale_tmp.unlink(missing_ok=True)
        self.cfg.save_yaml(self.output_dir / "config.yaml")
        self.metrics_log_path = self.output_dir / "metrics.jsonl"
        from polyglot.checkpoint import get_git_provenance
        import datetime as _dt

        self._git_prov = get_git_provenance()
        now_init = round(time.time(), 3)
        prov_rec = {
            "event": "resume" if resume_from is not None else "init",
            "start_step": self.start_step,
            "max_steps": self.cfg.training.max_steps,
            "resume_from": str(resume_from) if resume_from is not None else None,
            "device": str(self.device),
            "wall_time": now_init,
            "timestamp_utc": _dt.datetime.fromtimestamp(now_init, tz=_dt.timezone.utc).isoformat(),
            "git_sha": self._git_prov["git_sha"],
            "git_dirty": self._git_prov["git_dirty"],
        }
        with (self.output_dir / "provenance.jsonl").open("a", encoding="utf-8") as prov_fh:
            prov_fh.write(json.dumps(prov_rec, ensure_ascii=False) + "\n")

        self._stop_requested = False
        self._interrupt_count = 0
        self._in_critical_io = False

        self.archive_run_dir: Path | None = self._resolve_archive_run_dir()
        self._prev_latest_step: int | None = (
            self.start_step
            if (self.start_step > 0 and (self.output_dir / "latest.pt").exists())
            else None
        )
        self._archive_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-archiver")
            if self.archive_run_dir is not None
            else None
        )

    def _resolve_archive_run_dir(self) -> Path | None:
        raw_arch = self.cfg.training.archive_dir
        if not raw_arch:
            return None
        arch_base = Path(raw_arch)
        # If targeting an external removable mount (/run/media/<user>/<label>/...), check mount first
        if len(arch_base.parts) >= 5 and arch_base.parts[:3] == ("/", "run", "media"):
            mount_root = Path(*arch_base.parts[:5])
            if not mount_root.exists():
                self.console.print(
                    f"[yellow]⚠ External archive mount {mount_root} not available; skipping checkpoint archival.[/yellow]"
                )
                return None
        try:
            target_dir = arch_base / self.output_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            return target_dir
        except OSError as exc:
            self.console.print(
                f"[yellow]⚠ Cannot write to archive_dir {arch_base} ({exc}); skipping archival.[/yellow]"
            )
            return None

    @staticmethod
    def _atomic_hardlink_or_copy(src: Path, dst: Path) -> bool:
        """Atomically point `dst` to `src`'s inode via hardlink (`0` extra NVMe writes; copy fallback)."""
        tmp_link = dst.with_suffix(".link.tmp.pt")
        tmp_link.unlink(missing_ok=True)
        hardlinked = False
        try:
            try:
                os.link(src, tmp_link)
                hardlinked = True
            except OSError:
                shutil.copyfile(src, tmp_link)
            tmp_link.replace(dst)
        except BaseException:
            tmp_link.unlink(missing_ok=True)
            raise
        return hardlinked

    def _stage_previous_latest_for_archive(self, latest_path: Path | None = None) -> None:
        """Stage outgoing `latest.pt` via hardlink without unlinking `latest.pt` before replacement.

        Must be called ONLY after `latest.tmp.pt` is completely written on disk, right before
        `latest.tmp.pt.replace(latest.pt)` atomically swaps the directory entry.
        """
        if (
            self.archive_run_dir is None
            or self._archive_pool is None
            or self._prev_latest_step is None
        ):
            return
        target_latest = latest_path or (self.output_dir / "latest.pt")
        if not target_latest.exists():
            return
        retired_step = self._prev_latest_step
        dest_path = self.archive_run_dir / f"step_{retired_step:06d}.pt"
        if dest_path.exists():
            return
        staging = self.output_dir / f".retiring_step_{retired_step:06d}.pt"
        staging.unlink(missing_ok=True)
        try:
            # Zero-gap hardlink: `latest.pt` stays valid until `tmp.replace(latest.pt)` overwrites it!
            os.link(target_latest, staging)
        except OSError:
            try:
                shutil.copy2(target_latest, staging)
            except OSError:
                return

        def _move_worker(src_p: Path, dst_p: Path) -> None:
            tmp_dst = dst_p.with_suffix(".tmp.pt")
            try:
                shutil.move(str(src_p), str(tmp_dst))
                tmp_dst.replace(dst_p)
            finally:
                src_p.unlink(missing_ok=True)
                tmp_dst.unlink(missing_ok=True)

        self._archive_pool.submit(_move_worker, staging, dest_path)

    def _warmup_compiled_kernels(self) -> None:
        """Pre-compile dynamic Transformer & 3D Batched-Muon Triton kernels before step 1.

        Uses asymmetric `(src_len=32, tgt_len=48)` dummy inputs across both large and small
        token counts so PyTorch Dynamo neither equates `src_len == tgt_len` nor stalls mid-run
        on Inductor fusion thresholds—without modifying model weights or optimizer state.
        """
        if not self.use_compile:
            return

        t0 = time.perf_counter()
        with self.console.status(
            "[cyan]Compiling dynamic Transformer & batched 3D Muon kernels (one-time ~20-40s)...[/cyan]"
        ):
            self.model.train()
            vocab = self.cfg.model.vocab_size
            max_len = self.cfg.model.max_seq_len
            ws = min(32, max_len)
            wt = min(48, max_len) if max_len >= 48 else max(16, ws - 8)

            wb = max(32, min(384, self.cfg.training.max_tokens_per_batch // max(1, 2 * wt)))
            w_src = torch.randint(1, vocab, (wb, ws), device=self.device)
            w_mask = torch.ones((wb, ws), dtype=torch.bool, device=self.device)
            w_tgt = torch.randint(1, vocab, (wb, wt), device=self.device)
            w_lbl = torch.randint(1, vocab, (wb, wt), device=self.device)
            with get_autocast_context(self.device, self.precision):
                if self.cfg.training.muon_focus_sampling:
                    w_trunk = self.model(
                        w_src,
                        w_tgt,
                        src_mask=w_mask,
                        return_pre_norm_hidden=True,
                    )
                    assert isinstance(w_trunk, torch.Tensor)
                    w_gate = w_trunk.clone()
                    w_logits = self.raw_model.lm_head(self.raw_model.decoder_norm(w_gate))
                    w_loss = F.cross_entropy(
                        w_logits.reshape(-1, vocab),
                        w_lbl.reshape(-1),
                        ignore_index=self.tokenizer.pad_id,
                        label_smoothing=self.cfg.training.label_smoothing,
                    )
                else:
                    out = self.model(
                        w_src,
                        w_tgt,
                        src_mask=w_mask,
                        labels=w_lbl,
                        label_smoothing=self.cfg.training.label_smoothing,
                    )
                    assert out.loss is not None
                    w_loss = out.loss
            w_loss.backward()
            self.raw_model.zero_grad(set_to_none=True)

            # Also pre-compile the no_grad eval forward graph so first eval step doesn't stall
            self.model.eval()
            with torch.no_grad(), get_autocast_context(self.device, self.precision):
                _ = self.model(
                    w_src,
                    w_tgt,
                    src_mask=w_mask,
                    labels=w_lbl,
                    label_smoothing=self.cfg.training.label_smoothing,
                )
                if self.teacher_model is not None:
                    _ = self.teacher_model(
                        w_src,
                        w_tgt,
                        src_mask=w_mask,
                        labels=w_lbl,
                        label_smoothing=self.cfg.training.label_smoothing,
                    )
            self.model.train()
            del w_src, w_mask, w_tgt, w_lbl, w_loss

            # Warm up compiled 3D orthogonalizer for each unique matrix shape group without stepping weights
            if self.cfg.optim.muon_backend == "custom" and self.optimizer.routing.muon_params:
                use_fp64 = self.cfg.optim.muon_fp64
                ortho_dtype = torch.float64 if use_fp64 else torch.bfloat16
                ortho_eps = 1e-16 if use_fp64 else 1e-7
                shape_counts: dict[tuple[torch.Size, torch.dtype], int] = {}
                for p in self.optimizer.routing.muon_params:
                    in_dtype = torch.float64 if use_fp64 else p.dtype
                    key = (p.shape, in_dtype)
                    shape_counts[key] = shape_counts.get(key, 0) + 1
                with torch.no_grad():
                    for (shape, in_dtype), count in shape_counts.items():
                        dummy = torch.randn((count, *shape), device=self.device, dtype=in_dtype)
                        _ = _run_orthogonalizer(
                            dummy,
                            method=self.cfg.optim.muon_ortho,
                            steps=self.cfg.optim.muon_ns_steps,
                            eps=ortho_eps,
                            dtype=ortho_dtype,
                            fp64_stages=self.cfg.optim.muon_fp64_stages,
                            fp64_square_only=self.cfg.optim.muon_fp64_square_only,
                            tikhonov_gate=self.cfg.optim.muon_tikhonov_gate,
                            use_compile=True,
                        )
                        del dummy

            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        self.console.print(
            f"[green]✓ Compiled dynamic GPU kernels in {time.perf_counter() - t0:.1f}s (zero mid-run recompiles).[/green]"
        )

    def _build_epoch_batches(self, split: str, shuffle: bool, epoch: int = 0) -> tuple[BidirectionalSeq2SeqDataset, list[list[int]]]:
        is_train = split == "train"
        corpus = (
            self.artifacts.train
            if split in ("train", "carnot_monitor")
            else self.artifacts.val
        )
        allowed = (
            self._train_allowed_indices
            if split == "train"
            else (self._carnot_monitor_indices if split == "carnot_monitor" else None)
        )
        ds = BidirectionalSeq2SeqDataset(corpus, direction=self.cfg.data.direction)
        n_eff = int(allowed.numel()) if allowed is not None else len(ds)
        sampler = LengthBucketBatchSampler(
            ds.lengths_tensor,
            max_tokens_per_batch=self.cfg.training.max_tokens_per_batch,
            batch_size=self.cfg.training.batch_size,
            pool_multiplier=self.cfg.training.bucket_pool_multiplier,
            shuffle=shuffle,
            drop_last=(is_train and n_eff > 256),
            seed=self.cfg.training.seed,
            allowed_indices=allowed,
        )
        sampler.set_epoch(epoch)
        return ds, sampler.build_batches()

    def _wrap_prebatched_loader(
        self,
        ds: BidirectionalSeq2SeqDataset,
        batches: list[list[int]],
        *,
        is_train: bool,
    ) -> DataLoader[Seq2SeqBatch]:
        prebatched = PreBatchedSeq2SeqDataset(
            ds,
            batches,
            pad_id=self.tokenizer.pad_id,
            max_seq_len=self.cfg.model.max_seq_len,
            pad_to_multiple_of=16 if self.use_compile else 8,
        )
        num_workers = self.cfg.data.num_workers if (self.device.type == "cuda" and is_train) else 0
        return DataLoader(
            prebatched,
            batch_size=None,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
            prefetch_factor=4 if num_workers > 0 else None,
            persistent_workers=False,
        )

    def _build_dataloader(self, split: str, shuffle: bool, epoch: int = 0) -> DataLoader[Seq2SeqBatch]:
        is_train = split == "train"
        ds, batches = self._build_epoch_batches(split, shuffle=shuffle, epoch=epoch)
        return self._wrap_prebatched_loader(ds, batches, is_train=is_train)

    def _infinite_train_batches(self) -> Iterator[Seq2SeqBatch]:
        # Deterministically fast-forward past microbatches already consumed before `start_step`
        # so mid-epoch `--resume` continues on the exact unseen remainder of the current epoch.
        consumed = self.start_step * max(1, self.cfg.training.grad_accum_steps)
        if consumed > 0:
            ep = 0
            while True:
                ds, batches = self._build_epoch_batches("train", shuffle=True, epoch=ep)
                n_ep = max(1, len(batches))
                if consumed >= n_ep:
                    consumed -= n_ep
                    ep += 1
                    continue
                self.epoch = ep
                if consumed > 0:
                    yield from self._wrap_prebatched_loader(ds, batches[consumed:], is_train=True)
                    self.epoch = ep + 1
                break

        while True:
            loader = self._build_dataloader("train", shuffle=True, epoch=self.epoch)
            yield from loader
            self.epoch += 1

    @torch.no_grad()
    def _refresh_homeostatic_norms(self) -> None:
        """Update 108-matrix & embedding Frobenius norms and deadband hoop stiffness (sync-amortized)."""
        gain = float(self.cfg.training.homeostatic_wd_gain)
        m_target = float(self.cfg.training.homeostatic_muon_norm)
        a_target = float(self.cfg.training.homeostatic_adamw_norm)
        if self.optimizer.routing.muon_params:
            m_norms = torch._foreach_norm(self.optimizer.routing.muon_params)
            m_frob = float(torch.linalg.vector_norm(torch.stack([n.float() for n in m_norms])).item())
            self._last_muon_frob = m_frob
            self._homeo_muon_wd_eff = (
                gain * max(0.0, m_frob / m_target - 1.0) if m_target > 0.0 else 0.0
            )
        if self.optimizer.routing.adamw_decay_params:
            a_norms = torch._foreach_norm(self.optimizer.routing.adamw_decay_params)
            a_frob = float(torch.linalg.vector_norm(torch.stack([n.float() for n in a_norms])).item())
            self._last_emb_frob = a_frob
            self._last_adamw_frob = a_frob
            self._homeo_adamw_wd_eff = (
                gain * max(0.0, a_frob / a_target - 1.0) if a_target > 0.0 else 0.0
            )

    @torch.no_grad()
    def _evaluate_split_nll_only(self, split: str) -> float:
        """Fast teacher-forced unsmoothed NLL pass (~15-40ms on GPU, zero decoding)."""
        self.model.eval()
        loader = self._build_dataloader(split, shuffle=False, epoch=0)
        total_nll_gpu = torch.zeros((), device=self.device, dtype=torch.float64)
        total_tokens = 0
        vocab_size = self.cfg.model.vocab_size
        for batch in loader:
            dev_batch = batch.to(self.device)
            with get_autocast_context(self.device, self.precision):
                out = self.model(
                    dev_batch.src_ids,
                    dev_batch.tgt_ids,
                    src_mask=dev_batch.src_mask,
                    labels=dev_batch.labels,
                    label_smoothing=self.cfg.training.label_smoothing,
                )
                unsmoothed_nll = F.cross_entropy(
                    out.logits.reshape(-1, vocab_size),
                    dev_batch.labels.reshape(-1),
                    ignore_index=self.tokenizer.pad_id,
                    label_smoothing=0.0,
                )
            total_nll_gpu += unsmoothed_nll.double() * dev_batch.ntokens
            total_tokens += dev_batch.ntokens
        self.model.train()
        return float(total_nll_gpu.item()) / max(1, total_tokens)

    @torch.no_grad()
    def _evaluate_val_nll_only(self) -> float:
        """Fast teacher-forced unsmoothed validation NLL pass (~40ms on GPU, zero decoding)."""
        return self._evaluate_split_nll_only("val")

    def _carnot_multipliers(self, state_c: float) -> tuple[float, float]:
        """Map scalar Carnot lever `c` onto `(m_muon, m_adamw)` with C0 hand-off at `c = 1.0`."""
        tcfg = self.cfg.training
        knee = max(1e-6, float(tcfg.carnot_muon_knee_mult))
        if state_c >= 1.0:
            return min(1.0, knee * state_c), 1.0
        c_pos = max(1e-9, state_c)
        p_m = float(tcfg.carnot_muon_phase2_power)
        p_a = float(tcfg.carnot_adamw_phase2_power)
        return min(1.0, knee * (c_pos**p_m)), min(1.0, c_pos**p_a)

    def _step_carnot_controller(
        self,
        done_step: int,
        shad_nll: float,
        thermal_gap: float,
    ) -> tuple[float, float]:
        """Update 1D piecewise Carnot lever `c` from real-time `(progress_per_1k, thermal_gap)`."""
        hist = self._carnot_val_history
        if hist:
            look_idx = max(0, len(hist) - 3)
            prev_step, prev_nll = hist[look_idx]
            span_k = max(0.25, (done_step - prev_step) / 1000.0)
            prog_1k = max(0.0, (prev_nll - shad_nll) / span_k)
        else:
            prog_1k = 1.0
        hist.append((done_step, shad_nll))

        tcfg = self.cfg.training
        target_gap = min(
            float(tcfg.carnot_gap_max),
            max(
                float(tcfg.carnot_gap_min),
                float(tcfg.carnot_gap_min) + float(tcfg.carnot_progress_scale) * prog_1k,
            ),
        )
        if done_step > self.cfg.optim.warmup_steps:
            eff_gap = max(1e-4, thermal_gap)
            factor = min(
                1.15,
                max(0.80, (target_gap / eff_gap) ** float(tcfg.carnot_damping)),
            )
            knee = max(1e-6, float(tcfg.carnot_muon_knee_mult))
            c_min = float(tcfg.carnot_min_mult)
            c_max = 1.0 / knee
            self._carnot_state_c = min(c_max, max(c_min, self._carnot_state_c * factor))
            self._carnot_muon_mult, self._carnot_adamw_mult = self._carnot_multipliers(
                self._carnot_state_c
            )
        return prog_1k, target_gap

    @torch.no_grad()
    def evaluate_validation(self) -> dict[str, Any]:
        """Compute token-weighted validation NLL loss, perplexity, and sample BLEU/chrF2++."""
        self.model.eval()
        val_loader = self._build_dataloader("val", shuffle=False, epoch=0)

        total_nll_gpu = torch.zeros((), device=self.device, dtype=torch.float64)
        total_smooth_gpu = torch.zeros((), device=self.device, dtype=torch.float64)
        total_tokens = 0
        vocab_size = self.cfg.model.vocab_size

        for batch in val_loader:
            dev_batch = batch.to(self.device)
            with get_autocast_context(self.device, self.precision):
                # Pass identical training kwargs so Dynamo reuses the compiled forward graph
                out = self.model(
                    dev_batch.src_ids,
                    dev_batch.tgt_ids,
                    src_mask=dev_batch.src_mask,
                    labels=dev_batch.labels,
                    label_smoothing=self.cfg.training.label_smoothing,
                )
                assert out.loss is not None
                unsmoothed_nll = F.cross_entropy(
                    out.logits.reshape(-1, vocab_size),
                    dev_batch.labels.reshape(-1),
                    ignore_index=self.tokenizer.pad_id,
                    label_smoothing=0.0,
                )
            total_nll_gpu += unsmoothed_nll.double() * dev_batch.ntokens
            total_smooth_gpu += out.loss.double() * dev_batch.ntokens
            total_tokens += dev_batch.ntokens

        avg_nll = float(total_nll_gpu.item()) / max(1, total_tokens)
        avg_smooth = float(total_smooth_gpu.item()) / max(1, total_tokens)
        metrics: dict[str, Any] = {
            "_exact_val_nll": avg_nll,
            "val_loss": round(avg_nll, 4),
            "val_smoothed_loss": round(avg_smooth, 4),
            "val_ppl": round(loss_to_perplexity(avg_nll), 2),
        }

        n_bleu = min(self.cfg.training.eval_bleu_samples, len(self.artifacts.val_pairs))
        if n_bleu > 0:
            sample_pairs: list[ParallelPair] = self.artifacts.val_pairs[:n_bleu]
            translator = Translator(
                unwrap_model(self.model),
                self.tokenizer,
                device=self.device,
                precision=self.precision,  # type: ignore[arg-type]
            )
            eval_icfg = InferenceConfig(
                max_new_tokens=min(128, self.cfg.inference.max_new_tokens),
                num_beams=1,
                batch_size=max(64, self.cfg.inference.batch_size),
            )

            if self.cfg.data.direction in ("both", "da-en"):
                da_srcs = [p[0] for p in sample_pairs]
                en_refs = [p[1] for p in sample_pairs]
                en_hyps = translator.translate_batch(
                    da_srcs, target_lang="en", cfg=eval_icfg
                ).translations
                da2en = compute_corpus_metrics(en_hyps, en_refs)
                metrics["da_en_bleu"] = da2en["bleu"]
                metrics["da_en_chrf2pp"] = da2en["chrf2pp"]
                metrics["sample_da_en"] = {
                    "src": da_srcs[0],
                    "ref": en_refs[0],
                    "hyp": en_hyps[0],
                }

            if self.cfg.data.direction in ("both", "en-da"):
                en_srcs = [p[1] for p in sample_pairs]
                da_refs = [p[0] for p in sample_pairs]
                da_hyps = translator.translate_batch(
                    en_srcs, target_lang="da", cfg=eval_icfg
                ).translations
                en2da = compute_corpus_metrics(da_hyps, da_refs)
                metrics["en_da_bleu"] = en2da["bleu"]
                metrics["en_da_chrf2pp"] = en2da["chrf2pp"]
                metrics["sample_en_da"] = {
                    "src": en_srcs[0],
                    "ref": da_refs[0],
                    "hyp": da_hyps[0],
                }

            if self.cfg.training.canary_prompts:
                canary_results: list[dict[str, str]] = []
                for direction_tag, tgt_lang in (("en->da", "da"), ("da->en", "en")):
                    allowed = (
                        self.cfg.data.direction == "both"
                        or self.cfg.data.direction == direction_tag.replace("->", "-")
                    )
                    if not allowed:
                        continue
                    prompts = [
                        item["text"]
                        for item in self.cfg.training.canary_prompts
                        if item.get("to") == tgt_lang and item.get("text")
                    ]
                    if prompts:
                        hyps = translator.translate_batch(
                            prompts,
                            target_lang=tgt_lang,  # type: ignore[arg-type]
                            cfg=eval_icfg,
                        ).translations
                        for src_text, hyp_text in zip(prompts, hyps, strict=True):
                            canary_results.append(
                                {"dir": direction_tag, "src": src_text, "hyp": hyp_text}
                            )
                if canary_results:
                    metrics["canaries"] = canary_results

        self.model.train()
        return metrics

    def _log_metrics(self, record: dict[str, Any]) -> None:
        stamped = {
            **record,
            "wall_time": round(time.time(), 3),
            "git_sha": str(self._git_prov.get("git_sha", "unknown"))[:12],
        }
        if self._git_prov.get("git_dirty"):
            stamped["git_dirty"] = True
        with self.metrics_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(stamped, ensure_ascii=False) + "\n")

    def _print_banner(self) -> None:
        routing = self.optimizer.routing
        table = Table(title="Polyglot Training Session", show_header=False, border_style="cyan")
        dev_label = str(self.device)
        if self.device.type == "cuda":
            idx = self.device.index or 0
            dev_label = f"{self.device} ({torch.cuda.get_device_name(idx)})"
        table.add_row(
            "Device & Precision",
            f"{dev_label} | {self.precision} | compile={self.use_compile} (dynamic)",
        )
        table.add_row("Total Parameters", f"{routing.total_numel:,} ({routing.total_numel / 1e6:.2f}M)")
        muon_tags = [
            self.cfg.optim.muon_ortho if self.cfg.optim.muon_backend == "custom" else "torch.optim.Muon",
            f"ns={self.cfg.optim.muon_ns_steps}",
        ]
        if self.cfg.optim.muon_fp64:
            if self.cfg.optim.muon_fp64_stages is None:
                muon_tags.append("fp64")
            else:
                sq_tag = ",sq" if self.cfg.optim.muon_fp64_square_only else ""
                muon_tags.append(f"fp64(k={self.cfg.optim.muon_fp64_stages}{sq_tag}+fp32)")
        if self.cfg.optim.muon_normuon:
            muon_tags.append(f"normuon(b2={self.cfg.optim.muon_beta2})")
        if self.cfg.optim.muon_cautious_wd:
            muon_tags.append("cautious_wd")
        if self.cfg.optim.muon_equipartition:
            muon_tags.append("equipartition")
        if self.cfg.optim.muon_subspace_torch:
            rms_tag = ",rms" if self.cfg.optim.muon_torch_normalize_rms else ""
            cc_tag = ",1-c" if self.cfg.optim.muon_torch_carnot_coupled else ""
            if self.cfg.optim.muon_torch_trace_norm:
                muon_tags.append(
                    f"torch_trace(a={self.cfg.optim.muon_torch_alpha:g},b={self.cfg.optim.muon_torch_beta:g}{rms_tag}{cc_tag})"
                )
            else:
                muon_tags.append(
                    f"torch(s={self.cfg.optim.muon_torch_simmer:g},g={self.cfg.optim.muon_torch_gain:g},b={self.cfg.optim.muon_torch_beta:g}{rms_tag}{cc_tag})"
                )
        table.add_row(
            "Muon (2D Matrices)",
            f"{routing.muon_numel:,} ({routing.muon_percentage:.1f}%) across {len(routing.muon_params)} tensors | lr={self.cfg.optim.muon_lr} ({', '.join(muon_tags)})",
        )
        table.add_row(
            "AdamW (Embeds & Norms)",
            f"{routing.adamw_numel:,} ({100.0 - routing.muon_percentage:.1f}%) | lr={self.cfg.optim.adamw_lr}",
        )
        table.add_row(
            "Parallel Corpus",
            f"train={len(self.artifacts.train):,} pairs | val={len(self.artifacts.val):,} | test={len(self.artifacts.test):,} | direction={self.cfg.data.direction}",
        )
        sched_desc = self.cfg.optim.scheduler.upper()
        if self.scheduler.is_decoupled_adamw:
            sched_desc = f"Muon={sched_desc}, AdamW={self.scheduler.adamw_mode.upper()}"
        if self.cfg.optim.cooldown_start_step is not None:
            sched_desc += (
                f" [cooldown@{self.cfg.optim.cooldown_start_step:,}:"
                f"m0={self.cfg.optim.cooldown_start_mult:g}]"
            )
        table.add_row(
            "Schedule & Batching",
            f"{sched_desc} ({self.start_step} -> {self.cfg.training.max_steps:,} steps) | max_tokens={self.cfg.training.max_tokens_per_batch:,} x accum={self.cfg.training.grad_accum_steps}",
        )
        self.console.print(table)

    def _antiskip_weight(self, step: int) -> float:
        """Linearly annealed Epoch-1 anti-skip unlikelihood weight `lambda_0 * max(0, 1 - step / s_off)`."""
        lam0 = float(self.cfg.training.antiskip_lambda)
        s_off = int(self.cfg.training.antiskip_steps)
        if lam0 <= 0.0 or step >= s_off:
            return 0.0
        return lam0 * max(0.0, 1.0 - float(step) / float(max(1, s_off)))

    def _compute_antiskip_unlikelihood(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lam: float,
    ) -> torch.Tensor:
        """Damped lookahead-skip & premature-termination unlikelihood (`<0.15%` FLOPs, zero `[B,T,V]` prob alloc).

        Penalizes assigning early probability mass at position `(b, t)` to the deduplicated skip set
        `{y_{b,t+1}, y_{b,t+2}, y_{b,t+3}, y_{b,term}, EOS} \\ {y_{b,t}, PAD}` via smooth Tikhonov-damped
        unlikelihood `-lam * sum_{u} log(1 - 0.85 * p(u | y_{<t}, x))`, bounding max repulsive logit
        gradient to `5.67 * lam` even on noisy web-scraped sentence alignments while forcing Epoch-1
        cross-attention to allocate slots for modifiers/containers before exact lexical convergence.
        """
        pad_id = self.tokenizer.pad_id
        eos_id = self.tokenizer.eos_id
        bsz, seq_len = labels.shape

        y_n1 = torch.full_like(labels, pad_id)
        y_n2 = torch.full_like(labels, pad_id)
        y_n3 = torch.full_like(labels, pad_id)
        if seq_len > 1:
            y_n1[:, :-1] = labels[:, 1:]
        if seq_len > 2:
            y_n2[:, :-2] = labels[:, 2:]
        if seq_len > 3:
            y_n3[:, :-3] = labels[:, 3:]

        valid_b = labels != pad_id
        lengths = valid_b.sum(dim=1)
        penult_idx = (lengths - 2).clamp(min=0, max=max(0, seq_len - 1)).unsqueeze(1)
        y_term = labels.gather(1, penult_idx).expand(bsz, seq_len)
        y_eos = torch.full_like(labels, eos_id)

        cands = torch.stack([y_n1, y_n2, y_n3, y_term, y_eos], dim=-1)  # [B, T, 5]
        dup = (cands.unsqueeze(-1) == cands.unsqueeze(-2)).tril(diagonal=-1).any(dim=-1)
        c_mask = (
            valid_b.unsqueeze(-1)
            & (cands != pad_id)
            & (cands != labels.unsqueeze(-1))
            & (~dup)
        )

        lg_f = logits.float()
        lse = torch.logsumexp(lg_f, dim=-1, keepdim=True)  # [B, T, 1]
        cand_lg = lg_f.gather(-1, cands.clamp_min(0))  # [B, T, 5]
        p_damped = 0.85 * (cand_lg - lse).exp()
        ul_tok = -torch.log1p(-p_damped.clamp(max=0.9999)) * c_mask.to(torch.float32)
        valid_count = valid_b.to(torch.float32).sum().clamp_min(1.0)
        return lam * (ul_tok.sum() / valid_count)

    def _compute_microbatch_loss(self, mb: Seq2SeqBatch, step: int = 0) -> torch.Tensor:
        """Compute training loss (standard CE, split-readout Muon-Focus, anti-skip, or ZPD/KL)."""
        if self.cfg.training.muon_focus_sampling:
            tcfg = self.cfg.training
            if tcfg.self_distill_kl_weight > 0.0 or tcfg.zpd_surprise_curriculum:
                raise ValueError(
                    "training.muon_focus_sampling=True cannot be combined with "
                    "training.self_distill_kl_weight > 0 or training.zpd_surprise_curriculum=True."
                )
            x_trunk = self.model(
                mb.src_ids,
                mb.tgt_ids,
                src_mask=mb.src_mask,
                return_pre_norm_hidden=True,
            )
            assert isinstance(x_trunk, torch.Tensor)
            blend_rho = compute_focus_blend_rho(step, tcfg.muon_focus_warmup_steps)
            unif_loss, logits, _w_focus, focus_stats = forward_split_readout_loss(
                x_trunk,
                mb.labels,
                norm_module=self.raw_model.decoder_norm,
                lm_head=self.raw_model.lm_head,
                ignore_index=self.tokenizer.pad_id,
                label_smoothing=tcfg.label_smoothing,
                cast_logits_fp32=False,
                easy_floor=tcfg.muon_focus_easy_floor,
                boost=tcfg.muon_focus_boost,
                margin_center=tcfg.muon_focus_margin_center,
                margin_width=tcfg.muon_focus_margin_width,
                outlier_floor=tcfg.muon_focus_outlier_floor,
                blend_rho=blend_rho,
            )
            self._focus_win_calls += 1
            self._focus_win_knife_sum += focus_stats.knife_frac
            if focus_stats.w_max > self._focus_win_w_max:
                self._focus_win_w_max = focus_stats.w_max
            lam_skip = self._antiskip_weight(step)
            if lam_skip > 0.0:
                return unif_loss + self._compute_antiskip_unlikelihood(
                    logits, mb.labels, lam_skip
                )
            return unif_loss

        out = self.model(
            mb.src_ids,
            mb.tgt_ids,
            src_mask=mb.src_mask,
            labels=mb.labels,
            label_smoothing=self.cfg.training.label_smoothing,
        )
        assert out.loss is not None
        lam_skip = self._antiskip_weight(step)
        ul_term = (
            self._compute_antiskip_unlikelihood(out.logits, mb.labels, lam_skip)
            if lam_skip > 0.0
            else None
        )
        if self.teacher_model is None:
            return out.loss + ul_term if ul_term is not None else out.loss

        with torch.no_grad():
            t_out = self.teacher_model(
                mb.src_ids,
                mb.tgt_ids,
                src_mask=mb.src_mask,
                labels=mb.labels,
                label_smoothing=self.cfg.training.label_smoothing,
            )

        vocab_size = self.cfg.model.vocab_size
        pad_id = self.tokenizer.pad_id
        flat_labels = mb.labels.reshape(-1)
        valid_f = (flat_labels != pad_id).to(torch.float32)
        valid_count = valid_f.sum().clamp_min(1.0)
        s_logits = out.logits.reshape(-1, vocab_size)
        t_logits = t_out.logits.reshape(-1, vocab_size)

        if self.cfg.training.zpd_surprise_curriculum:
            s_ce_tok = F.cross_entropy(
                s_logits,
                flat_labels,
                ignore_index=pad_id,
                reduction="none",
                label_smoothing=self.cfg.training.label_smoothing,
            ).float()
            with torch.no_grad():
                t_nll_tok = F.cross_entropy(
                    t_logits,
                    flat_labels,
                    ignore_index=pad_id,
                    reduction="none",
                    label_smoothing=0.0,
                ).float()
                w = (
                    torch.where(
                        t_nll_tok < 0.35,
                        0.25,
                        torch.where(
                            t_nll_tok <= 3.8,
                            1.60,
                            torch.where(t_nll_tok <= 5.2, 0.85, 0.12),
                        ),
                    )
                    * valid_f
                )
                w_sum = w.sum().clamp_min(1e-6)
            ce_loss = (s_ce_tok * w).sum() / w_sum
        else:
            ce_loss = out.loss.float()

        alpha_kl = float(self.cfg.training.self_distill_kl_weight)
        if alpha_kl <= 0.0:
            return ce_loss + ul_term if ul_term is not None else ce_loss

        kl_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        chunk = 8192
        for i0 in range(0, s_logits.size(0), chunk):
            i1 = i0 + chunk
            vm = valid_f[i0:i1]
            log_ps = F.log_softmax(s_logits[i0:i1].float(), dim=-1)
            with torch.no_grad():
                pt = F.softmax(t_logits[i0:i1].float(), dim=-1)
                log_pt = F.log_softmax(t_logits[i0:i1].float(), dim=-1)
            kl_tok = (pt * (log_pt - log_ps)).sum(dim=-1)
            kl_sum = kl_sum + (kl_tok * vm).sum()
        kl_loss = kl_sum / valid_count
        base_tot = (1.0 - alpha_kl) * ce_loss + alpha_kl * kl_loss
        return base_tot + ul_term if ul_term is not None else base_tot

    def _project_svd_locked_grads(self) -> None:
        """Project Muon gradients out of the locked top-k singular circuit `U_k (U_k^T G V_k) V_k^T`."""
        if not self._svd_lock_buckets:
            return
        with torch.no_grad():
            for plist, uk, vhk, _sk in self._svd_lock_buckets:
                grads = [p.grad for p in plist if p.grad is not None]
                if len(grads) != len(plist):
                    continue
                g_stack = torch.stack([g.float() for g in grads], dim=0)
                core_kk = torch.bmm(torch.bmm(uk.mT, g_stack), vhk.mT)
                g_perp = g_stack - torch.bmm(torch.bmm(uk, core_kk), vhk)
                torch._foreach_copy_(grads, [t.to(grads[0].dtype) for t in g_perp.unbind(0)])

    def _apply_post_step_substrate_hooks(self, step: int = 0) -> None:
        """Apply elastic crystal spring, exact SVD core invariant, and Neocortical EMA shadow update."""
        lrs = self.optimizer.current_lrs()
        lr_m = lrs.get("muon", 0.0)
        lr_a = lrs.get("adamw", 0.0)
        if lr_m <= 0.0 and lr_a <= 0.0:
            return

        with torch.no_grad():
            c_wd = float(self.cfg.optim.crystal_anchor_wd)
            if c_wd > 0.0:
                if self._muon_crystal_pairs is not None and lr_m > 0.0:
                    torch._foreach_lerp_(
                        self._muon_crystal_pairs[0],
                        self._muon_crystal_pairs[1],
                        min(1.0, lr_m * c_wd),
                    )
                if self._adamw_crystal_pairs is not None and lr_a > 0.0:
                    torch._foreach_lerp_(
                        self._adamw_crystal_pairs[0],
                        self._adamw_crystal_pairs[1],
                        min(1.0, lr_a * c_wd),
                    )

            if self._svd_lock_buckets and lr_m > 0.0:
                for plist, uk, vhk, sk in self._svd_lock_buckets:
                    w_stack = torch.stack([p.detach().float() for p in plist], dim=0)
                    cur_kk = torch.bmm(torch.bmm(uk.mT, w_stack), vhk.mT)
                    w_fixed = w_stack + torch.bmm(torch.bmm(uk, sk - cur_kk), vhk)
                    torch._foreach_copy_(plist, [t.to(plist[0].dtype) for t in w_fixed.unbind(0)])

            if self._homeo_muon_wd_eff > 0.0 and lr_m > 0.0 and self.optimizer.routing.muon_params:
                torch._foreach_mul_(
                    self.optimizer.routing.muon_params,
                    max(0.5, 1.0 - lr_m * self._homeo_muon_wd_eff),
                )
            if self._homeo_adamw_wd_eff > 0.0 and lr_a > 0.0 and self.optimizer.routing.adamw_decay_params:
                torch._foreach_mul_(
                    self.optimizer.routing.adamw_decay_params,
                    max(0.5, 1.0 - lr_a * self._homeo_adamw_wd_eff),
                )

            if self._ema_live_params:
                pull = float(self.cfg.training.ema_elastic_pull)
                if self.start_step == 0 and self.cfg.optim.warmup_steps > 0 and step < self.cfg.optim.warmup_steps:
                    pull *= float(step + 1) / float(self.cfg.optim.warmup_steps)
                if pull > 0.0:
                    if self._ema_muon_idx and lr_m > 0.0:
                        m_live = [self._ema_live_params[i] for i in self._ema_muon_idx]
                        m_shad = [self._ema_shadow_fp32[i].to(m_live[0].dtype) for i in self._ema_muon_idx]
                        torch._foreach_lerp_(m_live, m_shad, min(1.0, lr_m * pull))
                    if self._ema_adamw_idx and lr_a > 0.0:
                        w_a = min(1.0, lr_a * pull)
                        for i in self._ema_adamw_idx:
                            p = self._ema_live_params[i]
                            p.lerp_(self._ema_shadow_fp32[i].to(p.dtype), w_a)
                raw_beta = float(self.cfg.training.ema_shadow_decay)
                sync_pow = float(self.cfg.training.ema_action_sync_power)
                if (
                    sync_pow > 0.0
                    and step >= self.cfg.optim.warmup_steps
                    and self.cfg.optim.muon_lr > 0.0
                    and lr_m > 0.0
                ):
                    m_ratio = min(1.0, max(1e-6, lr_m / float(self.cfg.optim.muon_lr)))
                    alpha_eff = (1.0 - raw_beta) * (m_ratio**sync_pow)
                    raw_beta = min(float(self.cfg.training.ema_max_decay), max(raw_beta, 1.0 - alpha_eff))
                # Standard EMA warmup ramp `(1 + step) / (10 + step)` sheds random Gaussian W_0 on
                # from-scratch runs while leaving resumed crystal runs (`step >> 10k`) untouched.
                beta = min(raw_beta, (1.0 + step) / (10.0 + step))
                self._last_ema_beta_eff = beta
                live_fp32 = [p.detach().float() for p in self._ema_live_params]
                torch._foreach_lerp_(self._ema_shadow_fp32, live_fp32, 1.0 - beta)

    @contextmanager
    def _shadow_weights_context(self) -> Iterator[None]:
        """Temporarily swap FP32 Neocortical EMA shadow crystal weights in for evaluation & saving."""
        if not self._ema_live_params:
            yield
            return
        with torch.no_grad():
            backup = [p.detach().clone() for p in self._ema_live_params]
            shadow_cast = [
                s.to(dtype=p.dtype) for s, p in zip(self._ema_shadow_fp32, self._ema_live_params)
            ]
            torch._foreach_copy_(self._ema_live_params, shadow_cast)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self._ema_live_params, backup)

    def _has_logged_eval_at_step(self, target_step: int) -> bool:
        """Return True if `metrics.jsonl` already has an `"eval"` entry at `target_step`."""
        if not self.metrics_log_path.is_file():
            return False
        try:
            for raw_ln in self.metrics_log_path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if not raw_ln.strip():
                    continue
                row = json.loads(raw_ln)
                if (
                    isinstance(row, dict)
                    and row.get("type") == "eval"
                    and int(row.get("step", -1)) == target_step
                ):
                    return True
        except Exception:
            return False
        return False

    def _run_resume_baseline_eval(self) -> dict[str, Any]:
        """Evaluate the resumed checkpoint at `start_step` under the continuation config's eval suite."""
        if self.cfg.training.eval_every <= 0:
            return {}

        self.scheduler.step_optimizer(self.optimizer, self.start_step)
        if self.cfg.training.carnot_control and self.start_step >= self.cfg.optim.warmup_steps:
            base_m = self.scheduler.multiplier(self.start_step)
            base_a = self.scheduler.adamw_multiplier(self.start_step)
            self.optimizer.set_lr_multiplier(
                base_m * self._carnot_muon_mult,
                adamw_multiplier=base_a * self._carnot_adamw_mult,
            )
        if self.optimizer.muon is not None:
            live_c = float(self._carnot_state_c) if self.cfg.training.carnot_control else 0.0
            for mg in self.optimizer.muon.param_groups:
                mg["torch_carnot_c"] = live_c

        val_live_nll: float | None = None
        mon_live_nll: float | None = None
        use_train_mon = (
            self.cfg.training.carnot_control
            and self._carnot_monitor_indices is not None
        )
        if self._ema_live_params:
            val_live_nll = self._evaluate_val_nll_only()
            if use_train_mon:
                mon_live_nll = self._evaluate_split_nll_only("carnot_monitor")

        with self._shadow_weights_context():
            eval_metrics = self.evaluate_validation()
            exact_shad_nll = float(
                eval_metrics.pop("_exact_val_nll", eval_metrics["val_loss"])
            )
            val_loss = float(eval_metrics["val_loss"])
            if val_live_nll is not None:
                thermal_gap = val_live_nll - exact_shad_nll
                eval_metrics["val_live_loss"] = round(val_live_nll, 4)
                eval_metrics["thermal_gap"] = round(thermal_gap, 5)
                if self.cfg.training.carnot_control:
                    if use_train_mon and mon_live_nll is not None:
                        mon_shad_nll = self._evaluate_split_nll_only("carnot_monitor")
                        mon_gap = mon_live_nll - mon_shad_nll
                        eval_metrics["carnot_mon_loss"] = round(mon_shad_nll, 4)
                        eval_metrics["carnot_mon_live_loss"] = round(mon_live_nll, 4)
                        eval_metrics["carnot_mon_gap"] = round(mon_gap, 5)
                        ctrl_shad_nll = mon_shad_nll
                    else:
                        ctrl_shad_nll = exact_shad_nll
                    if (
                        not self._carnot_val_history
                        or self._carnot_val_history[-1][0] != self.start_step
                    ):
                        self._carnot_val_history.append((self.start_step, ctrl_shad_nll))
                    eval_metrics["carnot_state_c"] = round(self._carnot_state_c, 5)
                    eval_metrics["carnot_muon_mult"] = round(self._carnot_muon_mult, 5)
                    eval_metrics["carnot_adamw_mult"] = round(self._carnot_adamw_mult, 5)

            bleu_parts = []
            if "da_en_bleu" in eval_metrics:
                bleu_parts.append(
                    f"da->en BLEU={eval_metrics['da_en_bleu']:.1f} chrF++={eval_metrics['da_en_chrf2pp']:.1f}"
                )
            if "en_da_bleu" in eval_metrics:
                bleu_parts.append(
                    f"en->da BLEU={eval_metrics['en_da_bleu']:.1f} chrF++={eval_metrics['en_da_chrf2pp']:.1f}"
                )
            bleu_str = (" | " + " | ".join(bleu_parts)) if bleu_parts else ""
            self.console.print(
                f"[green]baseline eval step {self.start_step}[/green] | "
                f"val_nll={val_loss:.4f} (ppl={eval_metrics['val_ppl']:.2f}){bleu_str}"
            )

            from polyglot.reporting import score_online_eval_mastery

            cur_mastery_pct, cur_good_probes, cur_eval_cnt = score_online_eval_mastery(
                eval_metrics
            )
            if cur_eval_cnt > 0:
                eval_metrics["mastery_composite"] = cur_mastery_pct
                eval_metrics["mastery_good_probes"] = cur_good_probes

            self._in_critical_io = True
            try:
                self._log_metrics(
                    {
                        "type": "eval",
                        "step": self.start_step,
                        "baseline_eval": True,
                        "epoch": self.epoch,
                        **eval_metrics,
                    }
                )
            finally:
                self._in_critical_io = False
            self.model.train()
            return eval_metrics

    def train(self) -> dict[str, Any]:
        """Execute the async-pipelined training loop and return final evaluation metrics."""
        self._print_banner()
        self._warmup_compiled_kernels()
        self.model.train()

        prefetcher = _CUDAStreamPrefetcher(self._infinite_train_batches(), self.device)
        accum_steps = max(1, self.cfg.training.grad_accum_steps)
        max_steps = self.cfg.training.max_steps

        # Keep running loss & grad-norm on GPU to avoid per-step cudaStreamSynchronize!
        window_loss_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        last_gnorm_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        window_steps = 0
        window_tokens = 0
        window_t0 = time.perf_counter()
        last_eval_metrics: dict[str, Any] = {}
        last_done_step = self.start_step

        self._stop_requested = False
        self._interrupt_count = 0
        can_handle_signals = threading.current_thread() is threading.main_thread()
        prev_sigint: Any = None
        prev_sigterm: Any = None

        def _handle_stop_signal(signum: int, _frame: Any) -> None:
            self._interrupt_count += 1
            self._stop_requested = True
            sig_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
            if self._interrupt_count == 1:
                self.console.print(
                    f"\n[yellow]⚠ {sig_name} received — finishing current step & pending checkpoint saves "
                    f"before exiting (press Ctrl+C again to force abort)...[/yellow]"
                )
            elif not self._in_critical_io:
                raise KeyboardInterrupt
            else:
                self.console.print(
                    "[yellow]⚠ Checkpoint write in progress — deferring abort until atomic save completes...[/yellow]"
                )

        if can_handle_signals:
            prev_sigint = signal.signal(signal.SIGINT, _handle_stop_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop_signal)

        try:
            if (
                self.start_step > 0
                and self.start_step < max_steps
                and not self._has_logged_eval_at_step(self.start_step)
            ):
                last_eval_metrics = self._run_resume_baseline_eval()
                window_t0 = time.perf_counter()

            for step in range(self.start_step, max_steps):
                self.scheduler.step_optimizer(self.optimizer, step)
                if self.cfg.training.carnot_control and step >= self.cfg.optim.warmup_steps:
                    base_m = self.scheduler.multiplier(step)
                    base_a = self.scheduler.adamw_multiplier(step)
                    self.optimizer.set_lr_multiplier(
                        base_m * self._carnot_muon_mult,
                        adamw_multiplier=base_a * self._carnot_adamw_mult,
                    )
                if self.optimizer.muon is not None:
                    live_c = (
                        float(self._carnot_state_c)
                        if self.cfg.training.carnot_control
                        else 0.0
                    )
                    for mg in self.optimizer.muon.param_groups:
                        mg["torch_carnot_c"] = live_c
                self.optimizer.zero_grad(set_to_none=True)

                if accum_steps == 1:
                    mb = prefetcher.next()
                    with get_autocast_context(self.device, self.precision):
                        mb_loss = self._compute_microbatch_loss(mb, step)
                    self.grad_scaler.scale(mb_loss).backward()
                    window_loss_gpu += mb_loss.detach().float()
                    window_tokens += mb.src_ntokens + mb.ntokens
                else:
                    microbatches = [prefetcher.next() for _ in range(accum_steps)]
                    step_target_tokens = max(1, sum(m.ntokens for m in microbatches))
                    for mb in microbatches:
                        weight = mb.ntokens / float(step_target_tokens)
                        with get_autocast_context(self.device, self.precision):
                            mb_loss = self._compute_microbatch_loss(mb, step)
                            scaled_loss = mb_loss * weight
                        self.grad_scaler.scale(scaled_loss).backward()
                        window_loss_gpu += scaled_loss.detach().float()
                        window_tokens += mb.src_ntokens + mb.ntokens

                if self.grad_scaler.is_enabled():
                    for sub_opt in self.optimizer.optimizers:
                        self.grad_scaler.unscale_(sub_opt)

                self._project_svd_locked_grads()

                if self.cfg.optim.max_grad_norm > 0.0:
                    last_gnorm_gpu = torch.nn.utils.clip_grad_norm_(
                        self.raw_model.parameters(),
                        self.cfg.optim.max_grad_norm,
                        foreach=(self.device.type == "cuda"),
                    ).detach()

                if self.grad_scaler.is_enabled():
                    for sub_opt in self.optimizer.optimizers:
                        self.grad_scaler.step(sub_opt)
                    self.grad_scaler.update()
                else:
                    self.optimizer.step()

                self._apply_post_step_substrate_hooks(step)

                done_step = step + 1
                last_done_step = done_step
                window_steps += 1

                if done_step % self.cfg.training.log_every == 0 or done_step == 1:
                    # Single synchronization point once every `log_every` steps!
                    avg_loss = float((window_loss_gpu / max(1, window_steps)).item())
                    grad_norm = float(last_gnorm_gpu.item())
                    dt = max(1e-6, time.perf_counter() - window_t0)
                    tok_s = window_tokens / dt
                    lrs = self.optimizer.current_lrs()
                    vram_str = ""
                    if self.device.type == "cuda":
                        gb = torch.cuda.max_memory_allocated(self.device) / (1024**3)
                        vram_str = f" | vram={gb:.1f}G"
                    self.console.print(
                        f"[bold]step {done_step:>6d}/{max_steps}[/bold] | "
                        f"ep={self.epoch} | loss={avg_loss:.4f} | gnorm={grad_norm:.2f} | "
                        f"lr_muon={lrs.get('muon', 0.0):.4e} lr_adamw={lrs.get('adamw', 0.0):.2e} | "
                        f"{tok_s:,.0f} tok/s{vram_str}"
                    )
                    self._refresh_homeostatic_norms()
                    self._in_critical_io = True
                    try:
                        train_rec: dict[str, Any] = {
                            "type": "train",
                            "step": done_step,
                            "epoch": self.epoch,
                            "loss": round(avg_loss, 4),
                            "grad_norm": round(grad_norm, 4),
                            "tok_per_sec": round(tok_s, 1),
                            **lrs,
                        }
                        if self.cfg.training.homeostatic_muon_norm > 0.0:
                            train_rec["muon_frob"] = round(self._last_muon_frob, 2)
                            train_rec["homeo_muon_wd"] = round(self._homeo_muon_wd_eff, 6)
                        if self.cfg.training.homeostatic_adamw_norm > 0.0:
                            train_rec["emb_frob"] = round(self._last_emb_frob, 2)
                            train_rec["homeo_adamw_wd"] = round(self._homeo_adamw_wd_eff, 6)
                        if self.cfg.training.ema_action_sync_power > 0.0:
                            train_rec["ema_beta_eff"] = round(getattr(self, "_last_ema_beta_eff", 0.0), 6)
                        if self.cfg.training.antiskip_lambda > 0.0:
                            train_rec["antiskip_lam"] = round(self._antiskip_weight(step), 5)
                        if self.cfg.training.muon_focus_sampling:
                            train_rec["focus_knife_frac"] = round(
                                self._focus_win_knife_sum / max(1, self._focus_win_calls), 4
                            )
                            train_rec["focus_w_max"] = round(self._focus_win_w_max, 4)
                            self._focus_win_calls = 0
                            self._focus_win_knife_sum = 0.0
                            self._focus_win_w_max = 0.0
                        self._log_metrics(train_rec)
                    finally:
                        self._in_critical_io = False
                    window_loss_gpu.zero_()
                    window_steps = 0
                    window_tokens = 0
                    window_t0 = time.perf_counter()

                is_last = done_step == max_steps
                is_eval_step = done_step % self.cfg.training.eval_every == 0 or is_last
                is_save_step = done_step % self.cfg.training.save_every == 0 or is_last
                is_new_best = False
                is_new_best_bleu = False
                is_new_best_mastery = False
                best_path = self.output_dir / "best.pt"
                best_bleu_path = self.output_dir / "best_bleu.pt"
                best_mastery_path = self.output_dir / "best_mastery.pt"
                latest_path = self.output_dir / "latest.pt"

                if is_eval_step or is_save_step:
                    if done_step % self.cfg.training.log_every != 0 and done_step != 1:
                        self._refresh_homeostatic_norms()
                    val_live_nll: float | None = None
                    mon_live_nll: float | None = None
                    use_train_mon = (
                        self.cfg.training.carnot_control
                        and self._carnot_monitor_indices is not None
                    )
                    if is_eval_step and self._ema_live_params:
                        val_live_nll = self._evaluate_val_nll_only()
                        if use_train_mon:
                            mon_live_nll = self._evaluate_split_nll_only("carnot_monitor")
                    with self._shadow_weights_context():
                        if is_eval_step:
                            last_eval_metrics = self.evaluate_validation()
                            exact_shad_nll = float(
                                last_eval_metrics.pop("_exact_val_nll", last_eval_metrics["val_loss"])
                            )
                            val_loss = float(last_eval_metrics["val_loss"])
                            if val_live_nll is not None:
                                thermal_gap = val_live_nll - exact_shad_nll
                                last_eval_metrics["val_live_loss"] = round(val_live_nll, 4)
                                last_eval_metrics["thermal_gap"] = round(thermal_gap, 5)
                                if self.cfg.training.carnot_control:
                                    if use_train_mon and mon_live_nll is not None:
                                        mon_shad_nll = self._evaluate_split_nll_only("carnot_monitor")
                                        mon_gap = mon_live_nll - mon_shad_nll
                                        last_eval_metrics["carnot_mon_loss"] = round(mon_shad_nll, 4)
                                        last_eval_metrics["carnot_mon_live_loss"] = round(mon_live_nll, 4)
                                        last_eval_metrics["carnot_mon_gap"] = round(mon_gap, 5)
                                        ctrl_shad_nll, ctrl_gap = mon_shad_nll, mon_gap
                                    else:
                                        ctrl_shad_nll, ctrl_gap = exact_shad_nll, thermal_gap
                                    prog_1k, target_gap = self._step_carnot_controller(
                                        done_step, ctrl_shad_nll, ctrl_gap
                                    )
                                    last_eval_metrics["carnot_prog_1k"] = round(prog_1k, 5)
                                    last_eval_metrics["carnot_target_gap"] = round(target_gap, 5)
                                    last_eval_metrics["carnot_state_c"] = round(self._carnot_state_c, 5)
                                    last_eval_metrics["carnot_muon_mult"] = round(self._carnot_muon_mult, 5)
                                    last_eval_metrics["carnot_adamw_mult"] = round(self._carnot_adamw_mult, 5)
                            bleu_parts = []
                            if "da_en_bleu" in last_eval_metrics:
                                bleu_parts.append(
                                    f"da->en BLEU={last_eval_metrics['da_en_bleu']:.1f} chrF++={last_eval_metrics['da_en_chrf2pp']:.1f}"
                                )
                            if "en_da_bleu" in last_eval_metrics:
                                bleu_parts.append(
                                    f"en->da BLEU={last_eval_metrics['en_da_bleu']:.1f} chrF++={last_eval_metrics['en_da_chrf2pp']:.1f}"
                                )
                            bleu_str = (" | " + " | ".join(bleu_parts)) if bleu_parts else ""
                            self.console.print(
                                f"[green]eval step {done_step}[/green] | "
                                f"val_nll={val_loss:.4f} (ppl={last_eval_metrics['val_ppl']:.2f}){bleu_str}"
                            )
                            if "thermal_gap" in last_eval_metrics:
                                gap_msg = (
                                    f"  [cyan][Thermal][/cyan] live_nll={last_eval_metrics['val_live_loss']:.4f} | "
                                    f"gap={last_eval_metrics['thermal_gap']:+.4f}"
                                )
                                if self.cfg.training.carnot_control:
                                    gap_msg += (
                                        f" -> target={last_eval_metrics['carnot_target_gap']:.4f} "
                                        f"(prog={last_eval_metrics['carnot_prog_1k']:+.4f}/1k) | "
                                        f"m_muon={self._carnot_muon_mult:.3f} m_adamw={self._carnot_adamw_mult:.3f}"
                                    )
                                self.console.print(gap_msg)
                            for key, label in (("sample_da_en", "da->en"), ("sample_en_da", "en->da")):
                                if key in last_eval_metrics:
                                    s = last_eval_metrics[key]
                                    self.console.print(
                                        f"  [dim][{label}] src:[/dim] {s['src']}\n"
                                        f"  [dim][{label}] hyp:[/dim] [yellow]{s['hyp']}[/yellow]"
                                    )
                            for c in last_eval_metrics.get("canaries", []):
                                self.console.print(
                                    f"  [dim][{c['dir']} canary] src:[/dim] {c['src']}\n"
                                    f"  [dim][{c['dir']} canary] hyp:[/dim] [cyan]{c['hyp']}[/cyan]"
                                )

                            if val_loss < self.best_val_loss:
                                self.best_val_loss = val_loss
                                is_new_best = True

                            bleu_vals = [
                                float(last_eval_metrics[k])
                                for k in ("da_en_bleu", "en_da_bleu")
                                if k in last_eval_metrics
                            ]
                            if bleu_vals:
                                cur_mean_bleu = sum(bleu_vals) / len(bleu_vals)
                                if cur_mean_bleu > self.best_mean_bleu:
                                    self.best_mean_bleu = cur_mean_bleu
                                    is_new_best_bleu = True

                            from polyglot.reporting import score_online_eval_mastery

                            cur_mastery_pct, cur_good_probes, cur_eval_cnt = score_online_eval_mastery(
                                last_eval_metrics
                            )
                            if cur_eval_cnt > 0:
                                last_eval_metrics["mastery_composite"] = cur_mastery_pct
                                last_eval_metrics["mastery_good_probes"] = cur_good_probes
                                cur_m_key = (cur_mastery_pct, cur_good_probes)
                                if cur_m_key > self.best_mastery_key:
                                    self.best_mastery_key = cur_m_key
                                    is_new_best_mastery = True

                            self._in_critical_io = True
                            try:
                                self._log_metrics(
                                    {"type": "eval", "step": done_step, "epoch": self.epoch, **last_eval_metrics}
                                )
                            finally:
                                self._in_critical_io = False
                            window_t0 = time.perf_counter()

                        any_new_champion = is_new_best or is_new_best_bleu or is_new_best_mastery
                        if is_save_step or any_new_champion:
                            ckpt_metrics_payload: dict[str, Any] = {
                                **last_eval_metrics,
                                "muon_frob": round(self._last_muon_frob, 4),
                                "adamw_frob": round(self._last_adamw_frob, 4),
                                "homeo_muon_wd": round(self._homeo_muon_wd_eff, 6),
                                "homeo_adamw_wd": round(self._homeo_adamw_wd_eff, 6),
                                "carnot_c": round(self._carnot_state_c, 5),
                            }
                            if hasattr(self, "_last_ema_beta_eff"):
                                ckpt_metrics_payload["ema_beta_eff"] = round(
                                    self._last_ema_beta_eff, 6
                                )
                            self._in_critical_io = True
                            try:
                                if is_save_step:
                                    save_checkpoint(
                                        latest_path,
                                        model=self.raw_model,
                                        tokenizer=self.tokenizer,
                                        cfg=self.cfg,
                                        optimizer=self.optimizer,
                                        step=done_step,
                                        epoch=self.epoch,
                                        best_val_loss=self.best_val_loss,
                                        metrics=ckpt_metrics_payload,
                                        before_replace=self._stage_previous_latest_for_archive,
                                    )
                                    self._prev_latest_step = done_step
                                    if is_new_best:
                                        linked = self._atomic_hardlink_or_copy(latest_path, best_path)
                                        link_tag = " (hardlinked to latest.pt)" if linked else ""
                                        self.console.print(
                                            f"  [bold green]Saved new best checkpoint[/bold green] -> {best_path}{link_tag}"
                                        )
                                    if is_new_best_bleu:
                                        linked = self._atomic_hardlink_or_copy(latest_path, best_bleu_path)
                                        link_tag = " (hardlinked)" if linked else ""
                                        self.console.print(
                                            f"  [bold cyan]Saved new peak-BLEU checkpoint[/bold cyan] "
                                            f"(mean={self.best_mean_bleu:.2f}) -> {best_bleu_path}{link_tag}"
                                        )
                                    if is_new_best_mastery:
                                        linked = self._atomic_hardlink_or_copy(latest_path, best_mastery_path)
                                        link_tag = " (hardlinked)" if linked else ""
                                        self.console.print(
                                            f"  [bold magenta]Saved new peak-Mastery checkpoint[/bold magenta] "
                                            f"({self.best_mastery_key[0]:.1f}%, ✓{self.best_mastery_key[1]}) -> {best_mastery_path}{link_tag}"
                                        )
                                    if is_last and self.archive_run_dir is not None and self._archive_pool is not None:
                                        final_dest = self.archive_run_dir / f"step_{done_step:06d}.pt"
                                        if not final_dest.exists():
                                            self._archive_pool.submit(
                                                shutil.copy2, str(latest_path), str(final_dest)
                                            )
                                else:
                                    src_champ: Path | None = None
                                    for flag, dest_p, label in (
                                        (is_new_best, best_path, "best"),
                                        (is_new_best_bleu, best_bleu_path, "peak-BLEU"),
                                        (is_new_best_mastery, best_mastery_path, "peak-Mastery"),
                                    ):
                                        if not flag:
                                            continue
                                        if src_champ is None:
                                            save_checkpoint(
                                                dest_p,
                                                model=self.raw_model,
                                                tokenizer=self.tokenizer,
                                                cfg=self.cfg,
                                                optimizer=self.optimizer,
                                                step=done_step,
                                                epoch=self.epoch,
                                                best_val_loss=self.best_val_loss,
                                                metrics=ckpt_metrics_payload,
                                            )
                                            src_champ = dest_p
                                        else:
                                            self._atomic_hardlink_or_copy(src_champ, dest_p)
                                        self.console.print(
                                            f"  [bold green]Saved new {label} checkpoint[/bold green] -> {dest_p}"
                                        )
                            finally:
                                self._in_critical_io = False

                if self._stop_requested:
                    latest_ckpt = self.output_dir / "latest.pt"
                    saved_note = (
                        f"latest.pt @ step {self._prev_latest_step:,}"
                        if (latest_ckpt.exists() and self._prev_latest_step is not None)
                        else ("latest.pt" if latest_ckpt.exists() else "no latest.pt saved yet")
                    )
                    self.console.print(
                        f"[bold yellow]✓ Stopped cleanly after step {last_done_step:,} "
                        f"({saved_note}). Flushing pending archive writes...[/bold yellow]"
                    )
                    break
        finally:
            if self._archive_pool is not None:
                self._archive_pool.shutdown(wait=True)
            if can_handle_signals:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        return last_eval_metrics
