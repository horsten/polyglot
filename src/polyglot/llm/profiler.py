"""Microsecond-Accurate GPU/CPU Training Pipeline & Optimizer Sub-Phase Profiler (`polyglot-llm profile`).

Spins up an isolated, throwaway training session in a temporary directory (never touching
`checkpoints_llm/` or external archive mounts) from any `PolyglotLLMConfig` and measures:

1. **Compile & Warmup Duration (`compile_and_warmup_sec`)**: Isolated from steady-state step timing.
2. **Un-Instrumented Wall-Clock Baseline (`baseline_steps`)**: Runs the unmodified single-graph
   `CausalTransformer` and unmodified `HybridMuonAdamW.step()` with zero inner timers or events to
   establish ground-truth `ms/step`, `tok/s`, `TFLOP/s`, `MFU %`, and exact profiler instrumentation
   overhead (`instrumentation_overhead_pct`).
3. **13-Sub-Phase Hierarchical Timing (`profile_steps`)**:
   - On CUDA: brackets every phase and optimizer sub-phase with pre-allocated
     `torch.cuda.Event(enable_timing=True)` pairs and synchronizes **only once** at the end of the
     entire `profile_steps` window so asynchronous stream pipelining is never distorted, alongside
     host `time.perf_counter()` CPU dispatch timings.
   - On CPU: falls back cleanly to `time.perf_counter()`.
   - Instruments `Muon.step` non-invasively via an instance-scoped context manager that leaves zero
     side effects on `Muon`, `HybridMuonAdamW`, `CausalTransformer`, or global PyTorch determinism
     flags upon exit.
4. **`torch.profiler` Kernel, Launch-Count & Host-Device Sync Audit (`trace_steps`)**:
   - Captures Top-20 GPU/CPU kernels, total & per-sub-phase kernel launch counts per step, GPU busy %
     vs. CPU launch/sync bubble %, host-device synchronizations (`.item()` / `_local_scalar_dense`,
     `cudaStreamSynchronize`, `cudaEventSynchronize`, `DtoH` copies), and optional Chrome/Perfetto
     traces (`--chrome-trace`).
5. **Multi-Variant A/B Ablation Sweep (`--ablate` / `--variant`)**:
   - Benchmarks targeted config perturbations (`synthetic_data`, `non_deterministic`, `no_torch`,
     `no_equimuon`, `ns5`, `no_ema_homeo`, or custom `label:section.key=val,...`) side-by-side.

Static Architectural Audit Summary (`polyglot` vs. `nanochat` / `trio/optim.py`):
---------------------------------------------------------------------------------
Ranked hypotheses to validate on RTX 4090 / RTX 5090 (full details in `docs/OPTIMIZER_PROFILING_PREP.md`):
  H1. **Persistent 3D Muon State + Full-Step `@torch.compile` (`muon_step_fused` with 0-D Tensors)**:
      `polyglot` compiles *only* `_run_orthogonalizer`, storing `momentum_buffer`,
      `second_momentum_buffer`, and FP32 `torch_drift_buf` as 96 separate 2D per-param tensors and
      re-running `torch.stack` + `unbind` + `_foreach_copy_` every step (~3.1 GB redundant HBM copy
      at 235M). `trio/optim.py` keeps persistent 3D `[K, M, N]` group buffers and 0-D CPU scalar
      tensors (`lr_t`, `wd_t`, `momentum_t`, `beta2_t`).
  H2. **Single-Pass Fused Post-Step Substrate Epilogue (`Law-12 Homeo WD + Belay Pull + EMA Update`)**:
      `LLMTrainer._apply_post_step_substrate_hooks` executes up to 3 separate multi-tensor HBM sweeps
      over `(W_live, W_EMA)` (`_foreach_mul_` + 2x `_foreach_lerp_` = ~7.45 GB/step at 235M). All 3
      elementwise recurrences act on the same `(W_live, W_EMA)` pair and fuse into 1 RMW pass (3x
      lower post-step memory traffic).
  H3. **`training.deterministic: true` Backward Kernel Tax**:
      `torch.use_deterministic_algorithms(True)` forces deterministic split-K accumulation in SDPA
      backward and deterministic `nll_loss` / `embedding_dense_backward` reductions across `grad_accum`
      micro-steps.
  H4. **FP32 Master Weights Under BF16 Autocast vs. BF16 Momentum/Readout & `loss_chunk_tokens=2048`**:
      `CausalTransformer` holds FP32 master parameters (casting weights FP32->BF16 on every micro-step
      and loop pass) and slices `[B*T, D]` into `2048`-token Python chunks (`4-8` sequential `lm_head`
      + FP32 `cross_entropy` chunks per micro-batch).
  H5. **Dataloader Overlap Placement & Duplicate Frobenius Norm Reads**:
      `LLMTrainer` fetches `_next_microbatch` *before* forward (vs. `trio` prefetching *after* queuing
      `loss.backward()`) and `EquiMuon` computes `_foreach_norm(muon_params)` every step independently
      of `Law-12` `_refresh_homeostatic_norms`.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
import datetime as dt
import gc
import json
import math
from pathlib import Path
import statistics
import tempfile
import time
import types
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from rich.table import Table
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile as torch_profile, record_function

from polyglot.checkpoint import get_git_provenance
from polyglot.hardware import get_autocast_context
from polyglot.llm.config import PolyglotLLMConfig
from polyglot.llm.trainer import LLMTrainer
from polyglot.model.causal import CausalTransformer
from polyglot.optim.muon import (
    _PE_DEFAULT_L0,
    Muon,
    _run_orthogonalizer,
    apply_subspace_torch_batched,
    compute_muon_lr_scale,
)
from polyglot.training.focus_sampling import (
    compute_focus_blend_rho,
    forward_split_readout_loss,
)

# Fused C++ ATen multi-tensor helpers used by `Muon.step`
_foreach_mul_ = torch._foreach_mul_  # pyright: ignore[reportPrivateImportUsage]
_foreach_add_ = torch._foreach_add_  # pyright: ignore[reportPrivateImportUsage]
_foreach_add = torch._foreach_add  # pyright: ignore[reportPrivateImportUsage]
_foreach_copy_ = torch._foreach_copy_  # pyright: ignore[reportPrivateImportUsage]

# Canonical 13 sub-phase keys in execution order
SUBPHASE_KEYS: tuple[str, ...] = (
    "data_h2d",
    "forward_backbone",
    "forward_loss",
    "backward",
    "grad_norm",
    "muon_stack_momentum",
    "muon_polar_express",
    "muon_subspace_torch",
    "muon_normuon_equi_scatter",
    "adamw_step",
    "homeostatic_audit",
    "ema_belay",
    "bookkeeping",
)

MUON_SUBPHASE_KEYS: tuple[str, ...] = (
    "muon_stack_momentum",
    "muon_polar_express",
    "muon_subspace_torch",
    "muon_normuon_equi_scatter",
)

SUBPHASE_METADATA: dict[str, tuple[str, str]] = {
    "data_h2d": ("1. Data & H2D", "1a. Dataloader Pack & H2D Transfer"),
    "forward_backbone": ("2. Forward Pass", "2a. Backbone (Embed + Looped Core x K + Coda)"),
    "forward_loss": ("2. Forward Pass", "2b. FinalNorm + Chunked FP32 LM-Head & CE"),
    "backward": ("3. Backward Pass", "3a. Backward Pass (loss.backward x accum)"),
    "grad_norm": ("4. Gradient Norm", "4a. Gradient Norm / Clipping"),
    "muon_stack_momentum": ("5. Optimizer (HybridMuonAdamW)", "5a. Muon Momentum/Nesterov & 3D Stack"),
    "muon_polar_express": ("5. Optimizer (HybridMuonAdamW)", "5b. Muon Polar-Express / NS Orthogonalizer"),
    "muon_subspace_torch": ("5. Optimizer (HybridMuonAdamW)", "5c. Muon Subspace-Torch (Gram + Blend + RMS)"),
    "muon_normuon_equi_scatter": (
        "5. Optimizer (HybridMuonAdamW)",
        "5d. Muon NorMuon + EquiMuon ||W||_F + WD/Scatter",
    ),
    "adamw_step": ("5. Optimizer (HybridMuonAdamW)", "5e. AdamW Step (Embeds, Head & 1D Norms)"),
    "homeostatic_audit": ("6. Post-Step & Bookkeeping", "6a. Law-12 Homeostatic Sphere-Cap Audit & WD"),
    "ema_belay": ("6. Post-Step & Bookkeeping", "6b. Neocortex FP32 EMA Update + Elastic Belay"),
    "bookkeeping": ("6. Post-Step & Bookkeeping", "6c. Zero-Grad, LR Schedule & Telemetry Syncs"),
}

PARENT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("1. Data & H2D", ("data_h2d",)),
    ("2. Forward Pass", ("forward_backbone", "forward_loss")),
    ("3. Backward Pass", ("backward",)),
    ("4. Gradient Norm", ("grad_norm",)),
    (
        "5. Optimizer (HybridMuonAdamW)",
        (
            "muon_stack_momentum",
            "muon_polar_express",
            "muon_subspace_torch",
            "muon_normuon_equi_scatter",
            "adamw_step",
        ),
    ),
    ("6. Post-Step & Bookkeeping", ("homeostatic_audit", "ema_belay", "bookkeeping")),
)


@dataclass
class PhaseTimingStats:
    """Aggregated per-step timing and kernel-launch statistics for a single sub-phase."""

    key: str
    group: str
    label: str
    mean_ms: float
    median_ms: float
    p95_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    cpu_dispatch_mean_ms: float
    pct_of_step: float
    kernel_launches_per_step: float = 0.0


@dataclass
class KernelProfileEntry:
    """Single entry in the Top-20 GPU/CPU kernels table."""

    rank: int
    name: str
    device_type: str
    calls_per_step: float
    total_ms_per_step: float
    mean_us_per_call: float
    pct_of_kernel_time: float


@dataclass
class TraceDiagnostics:
    """`torch.profiler` kernel launch, GPU utilization, and host-device synchronization summary."""

    trace_steps: int
    trace_wall_ms_per_step: float
    total_kernel_time_ms_per_step: float
    total_kernel_launches_per_step: float
    compute_kernels_per_step: float
    memcpy_memset_per_step: float
    cuda_runtime_launch_calls_per_step: float
    gpu_busy_pct_trace_window: float | None
    gpu_busy_pct_steady_state_est: float | None
    cpu_bubble_pct_steady_state_est: float | None
    item_syncs_per_step: float
    cuda_stream_syncs_per_step: float
    cuda_event_syncs_per_step: float
    cuda_device_syncs_per_step: float
    dtoh_memcpys_per_step: float
    total_host_device_syncs_per_step: float
    phase_kernel_launches_per_step: dict[str, float] = field(default_factory=dict)
    top_kernels: list[KernelProfileEntry] = field(default_factory=list)
    chrome_trace_path: str | None = None


@dataclass
class ProfileRunResult:
    """Complete profiling digest for one `PolyglotLLMConfig` variant."""

    label: str
    overrides: list[str]
    device: str
    device_name: str
    precision: str
    use_compile: bool
    deterministic: bool
    synthetic_data: bool
    loss_chunk_tokens: int
    total_params: int
    muon_params: int
    muon_matrix_count: int
    adamw_params: int
    n_layers: int
    n_loops: int
    effective_layers: int
    d_model: int
    d_ff: int
    ffn_type: str
    vocab_size: int
    device_batch_size: int
    seq_len: int
    grad_accum_steps: int
    tokens_per_step: int
    flops_per_token: float
    peak_device_tflops: float | None
    warmup_steps: int
    baseline_steps: int
    profile_steps: int
    trace_steps: int
    compile_and_warmup_sec: float
    baseline_ms_per_step: float
    baseline_tok_per_sec: float
    baseline_tflops: float
    baseline_mfu_pct: float | None
    instrumented_ms_per_step: float
    instrumented_median_ms_per_step: float
    instrumented_p95_ms_per_step: float
    instrumented_tok_per_sec: float
    instrumented_mfu_pct: float | None
    instrumentation_overhead_pct: float
    subphases_sum_ms: float
    unaccounted_ms: float
    peak_vram_gib: float
    phases: dict[str, PhaseTimingStats]
    group_totals_ms: dict[str, float]
    muon_total_ms: float
    trace: TraceDiagnostics | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProfileSuiteReport:
    """Container for a base profile run plus optional multi-variant A/B ablations."""

    schema_version: str
    timestamp_utc: str
    git_provenance: dict[str, Any]
    config_path: str | None
    runs: list[ProfileRunResult]

    @property
    def base(self) -> ProfileRunResult:
        return self.runs[0]

    def to_dict(self) -> dict[str, Any]:
        base_ms = self.base.baseline_ms_per_step
        base_tok_s = self.base.baseline_tok_per_sec
        deltas: list[dict[str, Any]] = []
        for idx, run in enumerate(self.runs):
            d_ms = run.baseline_ms_per_step - base_ms
            d_pct = 100.0 * d_ms / max(1e-9, base_ms)
            speedup = run.baseline_tok_per_sec / max(1e-9, base_tok_s)
            phase_deltas_ms = {
                k: round(run.phases[k].mean_ms - self.base.phases[k].mean_ms, 4)
                for k in SUBPHASE_KEYS
            }
            deltas.append(
                {
                    "label": run.label,
                    "is_base": idx == 0,
                    "overrides": list(run.overrides),
                    "baseline_ms_per_step": round(run.baseline_ms_per_step, 4),
                    "delta_ms_vs_base": round(d_ms, 4),
                    "delta_pct_vs_base": round(d_pct, 2),
                    "baseline_tok_per_sec": round(run.baseline_tok_per_sec, 1),
                    "speedup_vs_base": round(speedup, 4),
                    "baseline_mfu_pct": (
                        round(run.baseline_mfu_pct, 2)
                        if run.baseline_mfu_pct is not None
                        else None
                    ),
                    "phase_deltas_ms": phase_deltas_ms,
                }
            )
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "git_provenance": self.git_provenance,
            "config_path": self.config_path,
            "base": self.base.to_dict(),
            "runs": [r.to_dict() for r in self.runs],
            "ablation_comparison": deltas,
        }


class _SyntheticProfileTokenizer:
    """Zero-disk synthetic tokenizer preserving exact `cfg.model.vocab_size` during `--synthetic-data`."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.bos_token_id = 0

    def encode(
        self,
        text: str | Sequence[str],
        *,
        prepend_bos: bool = False,
        num_threads: int = 1,
    ) -> list[int] | list[list[int]]:
        del num_threads

        def _enc_one(s: str) -> list[int]:
            base = [1 + (ord(ch) % (self.vocab_size - 1)) for ch in s[:64]] or [1]
            return ([self.bos_token_id] + base) if prepend_bos else base

        if isinstance(text, str):
            return _enc_one(text)
        return [_enc_one(item) for item in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(str(int(t)) for t in token_ids)

    def compute_token_bytes(self, device: str | torch.device = "cpu") -> torch.Tensor:
        tb = torch.full((self.vocab_size,), 4, dtype=torch.int32, device=device)
        tb[self.bos_token_id] = 0
        return tb

    def metadata(self) -> dict[str, Any]:
        return {
            "name": "synthetic_profile_tokenizer",
            "vocab_size": self.vocab_size,
            "bos_token_id": self.bos_token_id,
        }


class _SyntheticTokenStream(Iterator[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
    """Pre-staged random token ring buffer isolating pure H2D transfer without Parquet/BPE CPU cost."""

    def __init__(
        self,
        *,
        vocab_size: int,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        ring_size: int = 8,
        seed: int = 1337,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.device = device
        self.ring_size = max(2, int(ring_size))
        self._idx = 0
        self._use_pinned = device.type == "cuda" and torch.cuda.is_available()

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        self._cpu_ring: list[torch.Tensor] = []
        for _ in range(self.ring_size):
            pair = torch.randint(
                0,
                self.vocab_size,
                (2, self.batch_size, self.seq_len),
                dtype=torch.long,
                generator=gen,
            )
            if self._use_pinned:
                pair = pair.pin_memory()
            self._cpu_ring.append(pair)
        self._state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}

    def state_dict(self, *, include_buffer: bool = True) -> dict[str, Any]:
        del include_buffer
        return dict(self._state)

    def close(self) -> None:
        pass

    def __iter__(self) -> _SyntheticTokenStream:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        slot = self._idx
        self._idx = (slot + 1) % self.ring_size
        pair = self._cpu_ring[slot]
        if self._use_pinned:
            gpu_pair = pair.to(device=self.device, non_blocking=True)
            return gpu_pair[0], gpu_pair[1], self._state
        if self.device.type != "cpu":
            dev_pair = pair.to(device=self.device)
            return dev_pair[0], dev_pair[1], self._state
        return pair[0], pair[1], self._state


class _PhaseTimer:
    """Zero-sync asynchronous CUDA Event / CPU `perf_counter` hierarchical step timer."""

    def __init__(
        self,
        *,
        device: torch.device,
        num_steps: int,
        events_per_step_est: int = 80,
        emit_record_function: bool = False,
    ) -> None:
        self.device = device
        self.use_cuda_events = device.type == "cuda" and torch.cuda.is_available()
        self.num_steps = max(1, int(num_steps))
        self.emit_record_function = bool(emit_record_function)
        self._cur_step = 0

        self._cpu_step_totals_ms: list[dict[str, float]] = [
            {k: 0.0 for k in (*SUBPHASE_KEYS, "_step_total")}
            for _ in range(self.num_steps)
        ]
        self._cuda_records: list[tuple[int, str, torch.cuda.Event, torch.cuda.Event]] = []
        self._event_pool: list[torch.cuda.Event] = []
        self._pool_cursor = 0
        if self.use_cuda_events:
            pool_sz = max(256, self.num_steps * events_per_step_est * 2)
            self._event_pool = [
                torch.cuda.Event(enable_timing=True) for _ in range(pool_sz)
            ]

    def set_step(self, step_idx: int) -> None:
        self._cur_step = int(step_idx)

    def _alloc_cuda_event(self) -> torch.cuda.Event:
        if self._pool_cursor < len(self._event_pool):
            ev = self._event_pool[self._pool_cursor]
            self._pool_cursor += 1
            return ev
        ev = torch.cuda.Event(enable_timing=True)
        self._event_pool.append(ev)
        self._pool_cursor += 1
        return ev

    @contextmanager
    def span(self, key: str) -> Iterator[None]:
        step_idx = self._cur_step
        rf_ctx = (
            record_function(f"polyglot::{key}")
            if (self.emit_record_function and key != "_step_total")
            else nullcontext()
        )
        if self.use_cuda_events:
            stream = torch.cuda.current_stream(self.device)
            start_ev = self._alloc_cuda_event()
            end_ev = self._alloc_cuda_event()
            t0 = time.perf_counter()
            with rf_ctx:
                start_ev.record(stream)
                try:
                    yield
                finally:
                    end_ev.record(stream)
            dt_cpu_ms = (time.perf_counter() - t0) * 1000.0
            self._cpu_step_totals_ms[step_idx][key] += dt_cpu_ms
            self._cuda_records.append((step_idx, key, start_ev, end_ev))
        else:
            t0 = time.perf_counter()
            with rf_ctx:
                try:
                    yield
                finally:
                    dt_cpu_ms = (time.perf_counter() - t0) * 1000.0
                    self._cpu_step_totals_ms[step_idx][key] += dt_cpu_ms

    def finalize(self) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        """Synchronize once (if CUDA) and return `(primary_ms_per_step_list, cpu_dispatch_ms_list)`."""
        if not self.use_cuda_events:
            return self._cpu_step_totals_ms, self._cpu_step_totals_ms

        torch.cuda.synchronize(self.device)
        gpu_step_totals_ms: list[dict[str, float]] = [
            {k: 0.0 for k in (*SUBPHASE_KEYS, "_step_total")}
            for _ in range(self.num_steps)
        ]
        for step_idx, key, start_ev, end_ev in self._cuda_records:
            gpu_step_totals_ms[step_idx][key] += float(start_ev.elapsed_time(end_ev))
        return gpu_step_totals_ms, self._cpu_step_totals_ms


def _make_instrumented_muon_step(
    timer_getter: Callable[[], _PhaseTimer | None],
) -> Callable[..., float | None]:
    """Build an instance-bound `Muon.step` matching `Muon.step` bit-for-bit while timing 5a..5d."""

    def _profiled_step(
        self: Muon,
        closure: Callable[[], float] | None = None,
    ) -> float | None:
        timer = timer_getter()
        if timer is None:
            return Muon.step(self, closure)  # type: ignore[arg-type]

        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                with timer.span("muon_stack_momentum"):
                    lr: float = group["lr"]
                    wd: float = group["weight_decay"]
                    momentum: float = group["momentum"]
                    nesterov: bool = group["nesterov"]
                    ns_steps: int = group["ns_steps"]
                    pe_l0: str = str(group.get("pe_l0", _PE_DEFAULT_L0))
                    eps: float = group["eps"]
                    lr_scale_mode = group["lr_scale"]
                    ortho_method = group.get("ortho_method", "newton_schulz")
                    use_normuon: bool = group.get("normuon", False)
                    beta2: float = group.get("beta2", 0.9)
                    use_cautious: bool = group.get("cautious_wd", False)
                    use_fp64: bool = bool(group.get("fp64", False))
                    fp64_stages: int | None = group.get("fp64_stages", None)
                    fp64_square_only: bool = bool(group.get("fp64_square_only", True))
                    tikhonov_gate: float = float(group.get("tikhonov_gate", 0.0))
                    coherence_gamma: float = float(group.get("coherence_gamma", 0.0))
                    coherence_min_mult: float = float(group.get("coherence_min_mult", 0.08))
                    use_equipartition: bool = bool(group.get("equipartition", False))
                    use_subspace_torch: bool = bool(group.get("subspace_torch", False))
                    torch_beta: float = float(group.get("torch_beta", 0.99))
                    torch_simmer: float = float(group.get("torch_simmer", 0.55))
                    torch_gain: float = float(group.get("torch_gain", 2.50))
                    torch_normalize_rms: bool = bool(group.get("torch_normalize_rms", False))
                    torch_trace_norm: bool = bool(group.get("torch_trace_norm", False))
                    torch_alpha: float = float(group.get("torch_alpha", 0.65))
                    torch_carnot_coupled: bool = bool(group.get("torch_carnot_coupled", False))
                    torch_carnot_c: float = float(group.get("torch_carnot_c", 0.0))
                    compile_ns: bool = group.get("compile_ns", True)
                    ortho_dtype = torch.float64 if use_fp64 else torch.bfloat16
                    sec_dtype = torch.float64 if use_fp64 else torch.float32
                    eff_eps = min(eps, 1e-16) if use_fp64 else eps

                    buckets: dict[
                        tuple[torch.Size, torch.dtype, torch.device],
                        tuple[
                            list[torch.Tensor],
                            list[torch.Tensor],
                            list[torch.Tensor],
                            list[torch.Tensor],
                            list[bool],
                            list[torch.Tensor],
                            list[int],
                            list[torch.Tensor],
                            list[int],
                        ],
                    ] = {}

                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        state = self.state[p]
                        buf_dtype = torch.float64 if use_fp64 else p.dtype
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(p, dtype=buf_dtype)
                        elif state["momentum_buffer"].dtype != buf_dtype:
                            state["momentum_buffer"] = state["momentum_buffer"].to(dtype=buf_dtype)

                        if coherence_gamma > 0.0:
                            if "grad_sq_ema" not in state:
                                state["grad_sq_ema"] = torch.zeros(
                                    (), device=p.device, dtype=torch.float32
                                )
                            state["coherence_steps"] = int(state.get("coherence_steps", 0)) + 1

                        is_new_sec = False
                        if use_normuon:
                            if "second_momentum_buffer" not in state:
                                sec_shape = (
                                    (p.size(0), 1)
                                    if p.size(0) >= p.size(1)
                                    else (1, p.size(1))
                                )
                                state["second_momentum_buffer"] = torch.zeros(
                                    sec_shape, device=p.device, dtype=sec_dtype
                                )
                                is_new_sec = True
                            elif state["second_momentum_buffer"].dtype != sec_dtype:
                                state["second_momentum_buffer"] = state[
                                    "second_momentum_buffer"
                                ].to(dtype=sec_dtype)

                        pre_torch_steps = 0
                        if use_subspace_torch:
                            if "torch_drift_buf" not in state:
                                state["torch_drift_buf"] = torch.zeros_like(p, dtype=sec_dtype)
                            elif state["torch_drift_buf"].dtype != sec_dtype:
                                state["torch_drift_buf"] = state["torch_drift_buf"].to(
                                    dtype=sec_dtype
                                )
                            pre_torch_steps = int(state.get("torch_steps", 0))
                            state["torch_steps"] = pre_torch_steps + 1

                        key = (p.shape, p.dtype, p.device)
                        if key not in buckets:
                            buckets[key] = ([], [], [], [], [], [], [], [], [])
                        (
                            p_list,
                            g_list,
                            b_list,
                            s_list,
                            new_list,
                            v_list,
                            cstep_list,
                            t_list,
                            tstep_list,
                        ) = buckets[key]
                        p_list.append(p)
                        g_list.append(p.grad)
                        b_list.append(state["momentum_buffer"])
                        if use_normuon:
                            s_list.append(state["second_momentum_buffer"])
                            new_list.append(is_new_sec)
                        if coherence_gamma > 0.0:
                            v_list.append(state["grad_sq_ema"])
                            cstep_list.append(int(state["coherence_steps"]))
                        if use_subspace_torch:
                            t_list.append(state["torch_drift_buf"])
                            tstep_list.append(pre_torch_steps)

                equi_r_eff: torch.Tensor | None = None
                equi_scale_prefix: torch.Tensor | None = None
                bucket_slices: dict[
                    tuple[torch.Size, torch.dtype, torch.device], tuple[int, int]
                ] = {}
                if use_equipartition and buckets:
                    with timer.span("muon_normuon_equi_scatter"):
                        all_active_ps: list[torch.Tensor] = []
                        u0_sq_sum = 0.0
                        for b_key, b_tuple in buckets.items():
                            b_ps = b_tuple[0]
                            b_len = len(b_ps)
                            s_idx = len(all_active_ps)
                            all_active_ps.extend(b_ps)
                            bucket_slices[b_key] = (s_idx, s_idx + b_len)
                            b_shape = b_key[0]
                            b_dmin = min(int(b_shape[0]), int(b_shape[1]))
                            b_lr_scale = compute_muon_lr_scale(b_shape, lr_scale_mode)
                            u0_sq_sum += b_len * (b_lr_scale * b_lr_scale * b_dmin)
                        u0_total = math.sqrt(u0_sq_sum)
                        m_count = len(all_active_ps)
                        norm_dtype = torch.float64 if use_fp64 else torch.float32
                        raw_norms = torch._foreach_norm(all_active_ps)  # pyright: ignore[reportPrivateImportUsage]
                        if raw_norms[0].dtype == norm_dtype and all(
                            n.dtype == norm_dtype for n in raw_norms
                        ):
                            r_vec = torch.stack(raw_norms)
                        else:
                            r_vec = torch.stack([n.to(dtype=norm_dtype) for n in raw_norms])
                        r_raw = torch.linalg.vector_norm(r_vec)
                        floor_val = (1e-4 / math.sqrt(m_count)) * r_raw.clamp_min(1e-12)
                        equi_r_eff = torch.maximum(r_vec, floor_val)
                        r_tot_eff = torch.linalg.vector_norm(equi_r_eff).clamp_min(1e-12)
                        equi_scale_prefix = (lr * u0_total) / r_tot_eff

                for b_key, (
                    ps,
                    gs,
                    bufs,
                    sec_bufs,
                    sec_is_new,
                    v_bufs,
                    cstep_list,
                    t_bufs,
                    tstep_list,
                ) in buckets.items():
                    shape, dtype, _device = b_key
                    with timer.span("muon_stack_momentum"):
                        buf_dtype = torch.float64 if use_fp64 else dtype
                        gs_acc = [
                            g.to(dtype=buf_dtype) if g.dtype != buf_dtype else g for g in gs
                        ]
                        _foreach_mul_(bufs, momentum)
                        _foreach_add_(bufs, gs_acc)
                        update_inputs = (
                            _foreach_add(gs_acc, bufs, alpha=momentum) if nesterov else bufs
                        )
                        stacked = torch.stack(update_inputs, dim=0)

                    with timer.span("muon_polar_express"):
                        ortho_3d = _run_orthogonalizer(
                            stacked,
                            method=ortho_method,
                            steps=ns_steps,
                            pe_l0=pe_l0,
                            eps=eff_eps,
                            dtype=ortho_dtype,
                            fp64_stages=fp64_stages,
                            fp64_square_only=fp64_square_only,
                            tikhonov_gate=tikhonov_gate,
                            use_compile=compile_ns,
                        )

                    if use_normuon and sec_bufs:
                        with timer.span("muon_normuon_equi_scatter"):
                            red_dim = -1 if shape[0] >= shape[1] else -2
                            red_size = shape[red_dim]
                            clamp_floor = 1e-20 if use_fp64 else 1e-10
                            v_mean = (
                                ortho_3d.to(sec_dtype).square().mean(dim=red_dim, keepdim=True)
                            )
                            v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()

                            sec_stack = torch.stack(sec_bufs, dim=0)
                            if all(sec_is_new):
                                sec_stack.copy_(v_mean)
                            else:
                                sec_stack.lerp_(v_mean, 1.0 - beta2)
                            _foreach_copy_(sec_bufs, list(sec_stack.unbind(dim=0)))

                            step_size = sec_stack.clamp_min(clamp_floor).rsqrt()
                            scaled_sq = (v_mean * red_size) * step_size.square()
                            v_norm_new = scaled_sq.sum(dim=(-2, -1), keepdim=True).sqrt()
                            final_scale = step_size * (
                                v_norm / v_norm_new.clamp_min(clamp_floor)
                            )
                            ortho_3d = ortho_3d * final_scale.to(ortho_3d.dtype)

                    if use_subspace_torch and t_bufs:
                        with timer.span("muon_subspace_torch"):
                            o_bar_stack = torch.stack(t_bufs, dim=0)
                            ortho_3d = apply_subspace_torch_batched(
                                ortho_3d,
                                o_bar_stack,
                                steps=tstep_list,
                                beta=torch_beta,
                                simmer=torch_simmer,
                                gain=torch_gain,
                                normalize_rms=torch_normalize_rms,
                                norm_eps=1e-16 if use_fp64 else 1e-8,
                                trace_norm=torch_trace_norm,
                                alpha=torch_alpha,
                                carnot_coupled=torch_carnot_coupled,
                                carnot_c=torch_carnot_c,
                            )
                            _foreach_copy_(t_bufs, list(o_bar_stack.unbind(dim=0)))

                    with timer.span("muon_normuon_equi_scatter"):
                        alpha_coh: torch.Tensor | None = None
                        if coherence_gamma > 0.0 and v_bufs:
                            g_sq = torch.stack(
                                [g.float().pow(2).sum() for g in gs_acc], dim=0
                            )
                            b_sq = torch.stack([b.float().pow(2).sum() for b in bufs], dim=0)
                            v_stack = torch.stack(v_bufs, dim=0)
                            v_stack.mul_(momentum * momentum).add_(g_sq)
                            _foreach_copy_(v_bufs, list(v_stack.unbind(dim=0)))
                            snr = (b_sq / (v_stack + 1e-30) - 1.0).clamp_min(0.0)
                            raw_coh = (snr / (coherence_gamma + snr)).clamp(
                                min=coherence_min_mult, max=1.0
                            )
                            min_cstep = min(cstep_list) if cstep_list else 25
                            if min_cstep < 25:
                                boot_floor = torch.tensor(
                                    [max(0.0, 1.0 - s / 25.0) for s in cstep_list],
                                    device=raw_coh.device,
                                    dtype=raw_coh.dtype,
                                )
                                raw_coh = torch.maximum(raw_coh, boot_floor)
                            alpha_coh = raw_coh.view(-1, 1, 1)
                            ortho_3d = ortho_3d * alpha_coh.to(ortho_3d.dtype)

                        if not use_equipartition:
                            effective_lr = lr * compute_muon_lr_scale(shape, lr_scale_mode)
                            if use_fp64 and dtype != torch.float64:
                                p_stack = torch.stack(ps, dim=0).to(torch.float64)
                                g_cast = ortho_3d.to(torch.float64)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(torch.float64)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious and wd != 0.0:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(
                                        effective_lr * g_cast + wd_factor * p_stack * mask
                                    )
                                else:
                                    if wd != 0.0:
                                        p_stack.mul_(1.0 - wd_factor)
                                    p_stack.add_(g_cast, alpha=-effective_lr)
                                _foreach_copy_(ps, list(p_stack.to(dtype).unbind(dim=0)))
                            elif (use_cautious or alpha_coh is not None) and wd != 0.0:
                                p_stack = torch.stack(ps, dim=0)
                                g_cast = ortho_3d.to(dtype)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(p_stack.dtype)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(
                                        effective_lr * g_cast + wd_factor * p_stack * mask
                                    )
                                else:
                                    p_stack.mul_(1.0 - wd_factor)
                                    p_stack.add_(g_cast, alpha=-effective_lr)
                                _foreach_copy_(ps, list(p_stack.unbind(dim=0)))
                            else:
                                if wd != 0.0:
                                    _foreach_mul_(ps, 1.0 - lr * wd)
                                ortho_list = list(ortho_3d.to(dtype).unbind(dim=0))
                                _foreach_add_(ps, ortho_list, alpha=-effective_lr)
                        else:
                            assert equi_r_eff is not None and equi_scale_prefix is not None
                            s_idx, e_idx = bucket_slices[b_key]
                            r_eff_bucket = equi_r_eff[s_idx:e_idx]
                            d_min = min(int(shape[0]), int(shape[1]))
                            effective_lr_vec = (
                                equi_scale_prefix * (r_eff_bucket / math.sqrt(d_min))
                            ).view(-1, 1, 1)
                            step_dtype = (
                                torch.float64
                                if (use_fp64 or dtype == torch.float64)
                                else torch.float32
                            )
                            if use_fp64 and dtype != torch.float64:
                                p_stack = torch.stack(ps, dim=0).to(torch.float64)
                                g_cast = ortho_3d.to(torch.float64)
                                step_3d = g_cast * effective_lr_vec.to(torch.float64)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(torch.float64)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious and wd != 0.0:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(step_3d + wd_factor * p_stack * mask)
                                else:
                                    if wd != 0.0:
                                        p_stack.mul_(1.0 - wd_factor)
                                    p_stack.sub_(step_3d)
                                _foreach_copy_(ps, list(p_stack.to(dtype).unbind(dim=0)))
                            elif (use_cautious or alpha_coh is not None) and wd != 0.0:
                                p_stack = torch.stack(ps, dim=0)
                                g_cast = ortho_3d.to(dtype)
                                step_3d = (
                                    ortho_3d.to(step_dtype) * effective_lr_vec.to(step_dtype)
                                ).to(dtype)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(p_stack.dtype)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(step_3d + wd_factor * p_stack * mask)
                                else:
                                    p_stack.mul_(1.0 - wd_factor)
                                    p_stack.sub_(step_3d)
                                _foreach_copy_(ps, list(p_stack.unbind(dim=0)))
                            else:
                                if wd != 0.0:
                                    _foreach_mul_(ps, 1.0 - lr * wd)
                                step_3d = (
                                    ortho_3d.to(step_dtype) * effective_lr_vec.to(step_dtype)
                                ).to(dtype)
                                _foreach_add_(ps, list(step_3d.unbind(dim=0)), alpha=-1.0)

        return loss

    return _profiled_step


@contextmanager
def _instrument_muon_instance(
    muon_opt: torch.optim.Optimizer | None,
    timer_getter: Callable[[], _PhaseTimer | None],
) -> Iterator[None]:
    """Bind sub-phase timing onto a single `Muon` instance and strip cleanly on exit."""
    if not isinstance(muon_opt, Muon):
        yield
        return

    had_instance_step = "step" in muon_opt.__dict__
    prev_instance_step = muon_opt.__dict__.get("step")
    muon_opt.step = types.MethodType(_make_instrumented_muon_step(timer_getter), muon_opt)  # type: ignore[method-assign]
    try:
        yield
    finally:
        if had_instance_step:
            muon_opt.__dict__["step"] = prev_instance_step
        else:
            muon_opt.__dict__.pop("step", None)


@contextmanager
def _preserve_global_torch_flags() -> Iterator[None]:
    """Snapshot and restore global PyTorch determinism / TF32 flags across ablation runs."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_det_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_f32_prec = torch.get_float32_matmul_precision()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_det_warn)
        torch.set_float32_matmul_precision(prev_f32_prec)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


def _compute_chunked_loss_from_pre_norm(
    raw_model: CausalTransformer,
    pre_norm_hidden: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_chunk_tokens: int = 2048,
    ignore_index: int = -1,
) -> torch.Tensor:
    """Exact `final_norm + chunked FP32 lm_head + cross_entropy` half of `CausalTransformer.forward`."""
    hidden = raw_model.final_norm(pre_norm_hidden)
    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    flat_labels = labels.reshape(-1)
    num_tokens = flat_hidden.size(0)
    if num_tokens == 0:
        return (flat_hidden.sum() * 0.0 + raw_model.lm_head.weight.sum() * 0.0).float()

    chunk_size = (
        num_tokens
        if loss_chunk_tokens <= 0
        else min(num_tokens, int(loss_chunk_tokens))
    )
    total_loss: torch.Tensor | None = None
    for start in range(0, num_tokens, chunk_size):
        end = min(num_tokens, start + chunk_size)
        chunk_logits = raw_model.lm_head(flat_hidden[start:end]).float()
        chunk_loss = F.cross_entropy(
            chunk_logits,
            flat_labels[start:end],
            ignore_index=ignore_index,
            reduction="sum",
        )
        total_loss = chunk_loss if total_loss is None else (total_loss + chunk_loss)
    assert total_loss is not None
    valid_tokens = (flat_labels != ignore_index).sum().clamp_min(1)
    return total_loss / valid_tokens.to(dtype=total_loss.dtype)


def _apply_homeostatic_wd_only(trainer: LLMTrainer, lr_m: float, lr_a: float) -> None:
    """Execute only the Law-12 Homeostatic Sphere-Cap WD half (6a) of post-step substrate hooks."""
    if lr_m <= 0.0 and lr_a <= 0.0:
        return
    with torch.no_grad():
        if (
            trainer.homeo_muon_cap > 0.0
            and lr_m > 0.0
            and trainer.optimizer.routing.muon_params
        ):
            if (
                trainer.cfg.training.homeostatic_per_matrix
                and trainer._homeo_muon_wd_vec_t is not None
            ):
                muls_m = (
                    (1.0 - lr_m * trainer._homeo_muon_wd_vec_t)
                    .clamp_min(0.5)
                    .to(dtype=torch.float32)
                )
                torch._foreach_mul_(
                    trainer.optimizer.routing.muon_params, list(muls_m.unbind(0))
                )
            elif not trainer._homeo_scalars_dirty:
                if trainer._homeo_muon_wd_eff > 0.0:
                    torch._foreach_mul_(
                        trainer.optimizer.routing.muon_params,
                        max(0.5, 1.0 - lr_m * trainer._homeo_muon_wd_eff),
                    )
            else:
                mul_m = (
                    (1.0 - lr_m * trainer._homeo_muon_wd_t)
                    .clamp_min(0.5)
                    .to(dtype=torch.float32)
                )
                torch._foreach_mul_(trainer.optimizer.routing.muon_params, mul_m)

        if (
            trainer.homeo_adamw_cap > 0.0
            and lr_a > 0.0
            and trainer.optimizer.routing.adamw_decay_params
        ):
            if not trainer._homeo_scalars_dirty:
                if trainer._homeo_adamw_wd_eff > 0.0:
                    torch._foreach_mul_(
                        trainer.optimizer.routing.adamw_decay_params,
                        max(0.5, 1.0 - lr_a * trainer._homeo_adamw_wd_eff),
                    )
            else:
                mul_a = (
                    (1.0 - lr_a * trainer._homeo_adamw_wd_t)
                    .clamp_min(0.5)
                    .to(dtype=torch.float32)
                )
                torch._foreach_mul_(
                    trainer.optimizer.routing.adamw_decay_params, mul_a
                )


def _apply_ema_belay_only(
    trainer: LLMTrainer,
    *,
    step: int,
    done_step: int,
    lr_m: float,
    lr_a: float,
) -> None:
    """Execute only the Neocortex FP32 EMA Update + Elastic Belay Pull half (6b) of post-step hooks."""
    if (lr_m > 0.0 or lr_a > 0.0) and trainer._ema_live_params:
        with torch.no_grad():
            pull = float(trainer.cfg.training.ema_elastic_pull)
            if (
                trainer.cfg.optim.warmup_steps > 0
                and step < trainer.cfg.optim.warmup_steps
            ):
                pull *= float(step + 1) / float(trainer.cfg.optim.warmup_steps)
            if pull > 0.0:
                if trainer._ema_muon_live and lr_m > 0.0:
                    m_shad = (
                        trainer._ema_muon_shadow
                        if trainer._ema_muon_all_fp32
                        else [
                            s if p.dtype == torch.float32 else s.to(p.dtype)
                            for p, s in zip(
                                trainer._ema_muon_live, trainer._ema_muon_shadow
                            )
                        ]
                    )
                    torch._foreach_lerp_(
                        trainer._ema_muon_live, m_shad, min(1.0, lr_m * pull)
                    )
                if trainer._ema_adamw_live and lr_a > 0.0:
                    adamw_shad = (
                        trainer._ema_adamw_shadow
                        if trainer._ema_adamw_all_fp32
                        else [
                            s if p.dtype == torch.float32 else s.to(p.dtype)
                            for p, s in zip(
                                trainer._ema_adamw_live, trainer._ema_adamw_shadow
                            )
                        ]
                    )
                    torch._foreach_lerp_(
                        trainer._ema_adamw_live, adamw_shad, min(1.0, lr_a * pull)
                    )

            raw_beta = float(trainer.cfg.training.ema_shadow_decay)
            sync_pow = float(trainer.cfg.training.ema_action_sync_power)
            if (
                sync_pow > 0.0
                and step >= trainer.cfg.optim.warmup_steps
                and trainer.cfg.optim.muon_lr > 0.0
                and lr_m > 0.0
            ):
                m_ratio = min(
                    1.0, max(1e-6, lr_m / float(trainer.cfg.optim.muon_lr))
                )
                alpha_eff = (1.0 - raw_beta) * (m_ratio**sync_pow)
                raw_beta = min(
                    float(trainer.cfg.training.ema_max_decay),
                    max(raw_beta, 1.0 - alpha_eff),
                )
            beta = min(raw_beta, (1.0 + step) / (10.0 + step))
            trainer._last_ema_beta_eff = beta
            live_fp32 = (
                trainer._ema_live_params
                if trainer._ema_all_live_fp32
                else [
                    p if p.dtype == torch.float32 else p.detach().float()
                    for p in trainer._ema_live_params
                ]
            )
            torch._foreach_lerp_(trainer._ema_shadow_fp32, live_fp32, 1.0 - beta)

    trainer._apply_punctuated_belay_condensation(done_step)


def _run_uninstrumented_step(
    trainer: LLMTrainer,
    stream_iter: Iterator[Any],
    *,
    step: int,
    homeo_refresh_interval: int,
    window_loss_gpu: torch.Tensor,
    loss_chunk_tokens: int,
    suppress_periodic_log: bool = False,
) -> None:
    """Execute one completely un-instrumented `LLMTrainer` step for warmup & baseline timing."""
    tcfg = trainer.cfg.training
    accum_steps = max(1, int(tcfg.grad_accum_steps))
    micro_tokens = int(tcfg.device_batch_size) * int(trainer.cfg.data.seq_len)
    done_step = step + 1

    trainer.scheduler.step_optimizer(trainer.optimizer, step)
    if tcfg.carnot_control and step >= trainer.cfg.optim.warmup_steps:
        base_m = trainer.scheduler.multiplier(step)
        base_a = trainer.scheduler.adamw_multiplier(step)
        trainer.optimizer.set_lr_multiplier(
            base_m * trainer._carnot_muon_mult,
            adamw_multiplier=base_a * trainer._carnot_adamw_mult,
        )
    if trainer.optimizer.muon is not None:
        live_c = float(trainer._carnot_state_c) if tcfg.carnot_control else 0.0
        for mg in trainer.optimizer.muon.param_groups:
            mg["torch_carnot_c"] = live_c
    trainer.optimizer.zero_grad(set_to_none=True)

    inv_accum = 1.0 / float(accum_steps)
    if (
        trainer.epistemic_board is not None
        and trainer.epistemic_board.probation_capacity > 0
    ):
        trainer.epistemic_board.run_due_probation_classifications(
            trainer.raw_model,
            step=done_step,
            max_sequences=min(8, int(tcfg.device_batch_size)),
            autocast_ctx=get_autocast_context(trainer.device, trainer.precision),  # type: ignore[arg-type]
        )

    for _ in range(accum_steps):
        x_mb, y_mb = trainer._next_microbatch(stream_iter)
        with get_autocast_context(trainer.device, trainer.precision):  # type: ignore[arg-type]
            if trainer.epistemic_board is not None:
                out = trainer.model(x_mb, labels=y_mb, loss_reduction="none")
                assert out.loss is not None
                tok_w = trainer.epistemic_board.compute_weights(
                    x_mb, y_mb, out.logits, out.loss, step=done_step
                )
                valid_f = (y_mb != -1).to(tok_w.dtype)
                w_eff = tok_w * valid_f
                mb_loss = (out.loss * w_eff).sum() / w_eff.sum().clamp_min(1.0)
            elif tcfg.muon_focus_sampling:
                x_trunk = trainer.model(x_mb, return_pre_norm_hidden=True)
                assert isinstance(x_trunk, torch.Tensor)
                blend_rho = compute_focus_blend_rho(step, tcfg.muon_focus_warmup_steps)
                mb_loss, _, _, _ = forward_split_readout_loss(
                    x_trunk,
                    y_mb,
                    norm_module=trainer.raw_model.final_norm,
                    lm_head=trainer.raw_model.lm_head,
                    ignore_index=-1,
                    label_smoothing=0.0,
                    cast_logits_fp32=True,
                    easy_floor=tcfg.muon_focus_easy_floor,
                    boost=tcfg.muon_focus_boost,
                    margin_center=tcfg.muon_focus_margin_center,
                    margin_width=tcfg.muon_focus_margin_width,
                    outlier_floor=tcfg.muon_focus_outlier_floor,
                    blend_rho=blend_rho,
                )
            else:
                out = trainer.model(
                    x_mb,
                    labels=y_mb,
                    return_logits=False,
                    loss_chunk_tokens=loss_chunk_tokens,
                )
                assert out.loss is not None
                mb_loss = out.loss
            scaled_loss = mb_loss * inv_accum if accum_steps > 1 else mb_loss
        trainer.grad_scaler.scale(scaled_loss).backward()
        window_loss_gpu += scaled_loss.detach().float()

    if trainer.grad_scaler.is_enabled():
        for sub_opt in trainer.optimizer.optimizers:
            trainer.grad_scaler.unscale_(sub_opt)

    is_log_step = (not suppress_periodic_log) and (
        tcfg.log_every > 0 and done_step % tcfg.log_every == 0
    )
    if tcfg.max_grad_norm > 0.0:
        _ = torch.nn.utils.clip_grad_norm_(
            trainer.raw_model.parameters(),
            tcfg.max_grad_norm,
            foreach=(trainer.device.type == "cuda"),
        )
    elif is_log_step:
        _ = trainer._compute_current_grad_norm()

    if trainer.grad_scaler.is_enabled():
        for sub_opt in trainer.optimizer.optimizers:
            trainer.grad_scaler.step(sub_opt)
        trainer.grad_scaler.update()
    else:
        trainer.optimizer.step()

    if (trainer.homeo_muon_cap > 0.0 or trainer.homeo_adamw_cap > 0.0) and (
        done_step % homeo_refresh_interval == 0 or done_step == 1
    ):
        trainer._refresh_homeostatic_norms(sync=False)

    trainer._apply_post_step_substrate_hooks(step)
    trainer._apply_punctuated_belay_condensation(done_step)

    trainer.tokens_seen += micro_tokens * accum_steps
    trainer.flops_so_far = float(trainer.tokens_seen) * trainer.flops_per_token

    if is_log_step:
        _ = float(window_loss_gpu.item())
        trainer._sync_homeostatic_norms()
        window_loss_gpu.zero_()


def _run_instrumented_step(
    trainer: LLMTrainer,
    stream_iter: Iterator[Any],
    timer: _PhaseTimer,
    *,
    step: int,
    backbone_fn: Callable[[torch.Tensor], torch.Tensor],
    chunked_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    homeo_refresh_interval: int,
    window_loss_gpu: torch.Tensor,
) -> None:
    """Execute one training step bracketed across all 13 canonical sub-phases."""
    tcfg = trainer.cfg.training
    accum_steps = max(1, int(tcfg.grad_accum_steps))
    micro_tokens = int(tcfg.device_batch_size) * int(trainer.cfg.data.seq_len)
    done_step = step + 1
    inv_accum = 1.0 / float(accum_steps)

    with timer.span("_step_total"):
        with timer.span("bookkeeping"):
            trainer.scheduler.step_optimizer(trainer.optimizer, step)
            if tcfg.carnot_control and step >= trainer.cfg.optim.warmup_steps:
                base_m = trainer.scheduler.multiplier(step)
                base_a = trainer.scheduler.adamw_multiplier(step)
                trainer.optimizer.set_lr_multiplier(
                    base_m * trainer._carnot_muon_mult,
                    adamw_multiplier=base_a * trainer._carnot_adamw_mult,
                )
            if trainer.optimizer.muon is not None:
                live_c = float(trainer._carnot_state_c) if tcfg.carnot_control else 0.0
                for mg in trainer.optimizer.muon.param_groups:
                    mg["torch_carnot_c"] = live_c
            trainer.optimizer.zero_grad(set_to_none=True)
            if (
                trainer.epistemic_board is not None
                and trainer.epistemic_board.probation_capacity > 0
            ):
                trainer.epistemic_board.run_due_probation_classifications(
                    trainer.raw_model,
                    step=done_step,
                    max_sequences=min(8, int(tcfg.device_batch_size)),
                    autocast_ctx=get_autocast_context(
                        trainer.device, trainer.precision  # type: ignore[arg-type]
                    ),
                )

        for _ in range(accum_steps):
            with timer.span("data_h2d"):
                x_mb, y_mb = trainer._next_microbatch(stream_iter)

            with get_autocast_context(trainer.device, trainer.precision):  # type: ignore[arg-type]
                with timer.span("forward_backbone"):
                    x_pre = backbone_fn(x_mb)

                with timer.span("forward_loss"):
                    if trainer.epistemic_board is not None:
                        hidden = trainer.raw_model.final_norm(x_pre)
                        logits = trainer.raw_model.lm_head(hidden)
                        per_tok_loss = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)),
                            y_mb.reshape(-1),
                            ignore_index=-1,
                            reduction="none",
                        ).view_as(y_mb)
                        tok_w = trainer.epistemic_board.compute_weights(
                            x_mb, y_mb, logits, per_tok_loss, step=done_step
                        )
                        valid_f = (y_mb != -1).to(tok_w.dtype)
                        w_eff = tok_w * valid_f
                        mb_loss = (per_tok_loss * w_eff).sum() / w_eff.sum().clamp_min(
                            1.0
                        )
                    elif tcfg.muon_focus_sampling:
                        blend_rho = compute_focus_blend_rho(
                            step, tcfg.muon_focus_warmup_steps
                        )
                        mb_loss, _, _, _ = forward_split_readout_loss(
                            x_pre,
                            y_mb,
                            norm_module=trainer.raw_model.final_norm,
                            lm_head=trainer.raw_model.lm_head,
                            ignore_index=-1,
                            label_smoothing=0.0,
                            cast_logits_fp32=True,
                            easy_floor=tcfg.muon_focus_easy_floor,
                            boost=tcfg.muon_focus_boost,
                            margin_center=tcfg.muon_focus_margin_center,
                            margin_width=tcfg.muon_focus_margin_width,
                            outlier_floor=tcfg.muon_focus_outlier_floor,
                            blend_rho=blend_rho,
                        )
                    else:
                        mb_loss = chunked_loss_fn(x_pre, y_mb)
                    scaled_loss = mb_loss * inv_accum if accum_steps > 1 else mb_loss

            with timer.span("backward"):
                trainer.grad_scaler.scale(scaled_loss).backward()

            with timer.span("bookkeeping"):
                window_loss_gpu += scaled_loss.detach().float()

        if trainer.grad_scaler.is_enabled():
            with timer.span("backward"):
                for sub_opt in trainer.optimizer.optimizers:
                    trainer.grad_scaler.unscale_(sub_opt)

        is_log_step = tcfg.log_every > 0 and (done_step % tcfg.log_every == 0)
        last_gnorm_gpu: torch.Tensor | None = None
        with timer.span("grad_norm"):
            if tcfg.max_grad_norm > 0.0:
                last_gnorm_gpu = torch.nn.utils.clip_grad_norm_(
                    trainer.raw_model.parameters(),
                    tcfg.max_grad_norm,
                    foreach=(trainer.device.type == "cuda"),
                ).detach()
            elif is_log_step:
                _ = trainer._compute_current_grad_norm()

        muon_opt = trainer.optimizer.muon_opt
        adamw_opt = trainer.optimizer.adamw_opt
        if trainer.grad_scaler.is_enabled():
            if muon_opt is not None:
                if isinstance(muon_opt, Muon):
                    trainer.grad_scaler.step(muon_opt)
                else:
                    with timer.span("muon_polar_express"):
                        trainer.grad_scaler.step(muon_opt)
            with timer.span("adamw_step"):
                if adamw_opt is not None:
                    trainer.grad_scaler.step(adamw_opt)
                trainer.grad_scaler.update()
        else:
            if muon_opt is not None:
                if isinstance(muon_opt, Muon):
                    muon_opt.step()
                else:
                    with timer.span("muon_polar_express"):
                        muon_opt.step()
            with timer.span("adamw_step"):
                if adamw_opt is not None:
                    adamw_opt.step()

        lrs = trainer.optimizer.current_lrs()
        lr_m = lrs.get("muon", 0.0)
        lr_a = lrs.get("adamw", 0.0)

        with timer.span("homeostatic_audit"):
            if (trainer.homeo_muon_cap > 0.0 or trainer.homeo_adamw_cap > 0.0) and (
                done_step % homeo_refresh_interval == 0 or done_step == 1
            ):
                trainer._refresh_homeostatic_norms(sync=False)
            _apply_homeostatic_wd_only(trainer, lr_m, lr_a)

        with timer.span("ema_belay"):
            _apply_ema_belay_only(
                trainer,
                step=step,
                done_step=done_step,
                lr_m=lr_m,
                lr_a=lr_a,
            )

        with timer.span("bookkeeping"):
            trainer.tokens_seen += micro_tokens * accum_steps
            trainer.flops_so_far = float(trainer.tokens_seen) * trainer.flops_per_token
            if is_log_step:
                _ = float(window_loss_gpu.item())
                if last_gnorm_gpu is not None:
                    _ = float(last_gnorm_gpu.item())
                trainer._sync_homeostatic_norms()
                _ = trainer._compute_current_frob_norms()
                window_loss_gpu.zero_()


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * min(max(q, 0.0), 1.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_series(vals: Sequence[float]) -> tuple[float, float, float, float, float, float]:
    """Return `(mean, median, p95, std, min, max)` for `vals`."""
    if not vals:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    s = sorted(float(v) for v in vals)
    mean_v = sum(s) / len(s)
    med_v = float(statistics.median(s))
    p95_v = _percentile(s, 0.95)
    std_v = float(statistics.stdev(s)) if len(s) >= 2 else 0.0
    return mean_v, med_v, p95_v, std_v, s[0], s[-1]


def _extract_device_time_us(ev: Any) -> float:
    val = getattr(ev, "self_device_time_total", None)
    if val is None:
        val = getattr(ev, "self_cuda_time_total", 0.0)
    return float(val or 0.0)


def _analyze_kineto_trace(
    prof: Any,
    *,
    device: torch.device,
    trace_steps: int,
    trace_wall_ms_per_step: float,
    baseline_ms_per_step: float,
    observed_item_calls: int,
    chrome_trace_path: Path | None,
) -> TraceDiagnostics:
    """Extract Top-20 kernels, per-phase launch counts, GPU busy %, and sync counts from `torch.profiler`."""
    is_cuda = device.type == "cuda" and torch.cuda.is_available()
    cuda_dev_enum = getattr(torch.autograd.DeviceType, "CUDA", None)
    key_avgs = list(prof.key_averages())

    cuda_events = [
        ev
        for ev in key_avgs
        if cuda_dev_enum is not None and getattr(ev, "device_type", None) == cuda_dev_enum
    ]
    use_cuda_device_events = is_cuda and len(cuda_events) > 0

    compute_kernels = 0
    memcpy_memset = 0
    cuda_runtime_launches = 0
    kineto_item_calls = 0
    stream_syncs = 0
    event_syncs = 0
    device_syncs = 0
    dtoh_copies = 0

    for ev in key_avgs:
        k = str(getattr(ev, "key", ""))
        kl = k.lower()
        cnt = int(getattr(ev, "count", 0))
        is_dev_ev = cuda_dev_enum is not None and getattr(ev, "device_type", None) == cuda_dev_enum

        if is_dev_ev:
            if "memcpy" in kl or "memset" in kl:
                memcpy_memset += cnt
                if "dtoh" in kl or "device ->" in kl or "device to pageable" in kl or "device to pinned" in kl:
                    dtoh_copies += cnt
            else:
                compute_kernels += cnt
        else:
            if k in (
                "cudaLaunchKernel",
                "cudaLaunchKernelExC",
                "cuLaunchKernel",
                "cuLaunchKernelEx",
                "cudaLaunchCooperativeKernel",
            ):
                cuda_runtime_launches += cnt
            elif k == "aten::_local_scalar_dense":
                kineto_item_calls += cnt
            elif k in ("cudaStreamSynchronize", "cuStreamSynchronize"):
                stream_syncs += cnt
            elif k in ("cudaEventSynchronize", "cuEventSynchronize"):
                event_syncs += cnt
            elif k in ("cudaDeviceSynchronize", "cuCtxSynchronize"):
                device_syncs += cnt

    # Attribute launches / leaf ATen ops across our 13 `polyglot::<phase>` time spans
    phase_launches: dict[str, int] = {k: 0 for k in SUBPHASE_KEYS}
    try:
        raw_events = list(prof.events())
    except Exception:
        raw_events = []

    phase_spans: list[tuple[float, float, str]] = []
    for e in raw_events:
        ename = str(getattr(e, "name", ""))
        if ename.startswith("polyglot::"):
            pkey = ename[len("polyglot::") :]
            if pkey in phase_launches:
                tr = getattr(e, "time_range", None)
                if tr is not None:
                    phase_spans.append((float(tr.start), float(tr.end), pkey))

    phase_spans.sort(key=lambda item: item[0])
    span_starts = [item[0] for item in phase_spans]

    def _locate_phase(ts: float) -> str | None:
        if not phase_spans:
            return None
        idx = bisect.bisect_right(span_starts, ts) - 1
        if idx >= 0:
            s_t, e_t, pkey = phase_spans[idx]
            if s_t <= ts <= e_t:
                return pkey
        return None

    cpu_aten_launches = 0
    if is_cuda:
        launch_names = {
            "cudaLaunchKernel",
            "cudaLaunchKernelExC",
            "cuLaunchKernel",
            "cuLaunchKernelEx",
            "cudaLaunchCooperativeKernel",
        }
        for e in raw_events:
            if str(getattr(e, "name", "")) in launch_names:
                tr = getattr(e, "time_range", None)
                if tr is not None:
                    pk = _locate_phase(float(tr.start))
                    if pk is not None:
                        phase_launches[pk] += 1
    else:
        for e in raw_events:
            ename = str(getattr(e, "name", ""))
            if not ename.startswith("aten::"):
                continue
            cpu_tot = float(getattr(e, "cpu_time_total", 0.0) or 0.0)
            self_cpu = float(getattr(e, "self_cpu_time_total", 0.0) or 0.0)
            # Count leaf-dominant ATen kernels (>50% self CPU time) so wrapper aliases aren't double-counted
            if cpu_tot <= 0.0 or self_cpu >= 0.5 * cpu_tot:
                cpu_aten_launches += 1
                tr = getattr(e, "time_range", None)
                if tr is not None:
                    pk = _locate_phase(float(tr.start))
                    if pk is not None:
                        phase_launches[pk] += 1

    # Rank Top-20 GPU/CPU kernels
    ranked_candidates: list[tuple[float, Any]] = []
    skip_prefixes = ("polyglot::", "ProfilerStep", "Optimizer.step#", "Optimizer.zero_grad#")
    if use_cuda_device_events:
        for ev in cuda_events:
            k = str(getattr(ev, "key", ""))
            if k.startswith(skip_prefixes):
                continue
            t_us = _extract_device_time_us(ev)
            if t_us > 0.0:
                ranked_candidates.append((t_us, ev))
    else:
        for ev in key_avgs:
            k = str(getattr(ev, "key", ""))
            if k.startswith(skip_prefixes):
                continue
            t_us = (
                _extract_device_time_us(ev)
                if is_cuda
                else float(getattr(ev, "self_cpu_time_total", 0.0) or 0.0)
            )
            if t_us > 0.0:
                ranked_candidates.append((t_us, ev))

    ranked_candidates.sort(key=lambda pair: pair[0], reverse=True)
    total_kernel_time_us = sum(t for t, _ in ranked_candidates)
    total_kernel_time_ms_per_step = (total_kernel_time_us / 1000.0) / max(1, trace_steps)

    top_kernels: list[KernelProfileEntry] = []
    for rank_idx, (t_us, ev) in enumerate(ranked_candidates[:20], start=1):
        cnt = int(getattr(ev, "count", 0))
        dev_str = "CUDA" if (use_cuda_device_events or is_cuda) else "CPU"
        top_kernels.append(
            KernelProfileEntry(
                rank=rank_idx,
                name=str(getattr(ev, "key", "")),
                device_type=dev_str,
                calls_per_step=cnt / float(max(1, trace_steps)),
                total_ms_per_step=(t_us / 1000.0) / float(max(1, trace_steps)),
                mean_us_per_call=t_us / float(max(1, cnt)),
                pct_of_kernel_time=100.0 * t_us / max(1e-9, total_kernel_time_us),
            )
        )

    if is_cuda:
        eff_total_launches = (
            (compute_kernels + memcpy_memset)
            if (compute_kernels + memcpy_memset) > 0
            else cuda_runtime_launches
        )
        busy_trace = min(
            100.0,
            100.0 * total_kernel_time_ms_per_step / max(1e-9, trace_wall_ms_per_step),
        )
        ref_steady_ms = (
            baseline_ms_per_step if baseline_ms_per_step > 0.0 else trace_wall_ms_per_step
        )
        busy_steady = min(
            100.0,
            100.0 * total_kernel_time_ms_per_step / max(1e-9, ref_steady_ms),
        )
        bubble_steady: float | None = max(0.0, 100.0 - busy_steady)
    else:
        eff_total_launches = cpu_aten_launches
        busy_trace = None
        busy_steady = None
        bubble_steady = None

    eff_item_calls = max(observed_item_calls, kineto_item_calls)
    total_syncs = (
        eff_item_calls + stream_syncs + event_syncs + device_syncs
        if is_cuda
        else eff_item_calls
    )
    inv_trace = 1.0 / float(max(1, trace_steps))

    exported_path_str: str | None = None
    if chrome_trace_path is not None:
        chrome_trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(chrome_trace_path))
        exported_path_str = str(chrome_trace_path)

    return TraceDiagnostics(
        trace_steps=trace_steps,
        trace_wall_ms_per_step=trace_wall_ms_per_step,
        total_kernel_time_ms_per_step=total_kernel_time_ms_per_step,
        total_kernel_launches_per_step=eff_total_launches * inv_trace,
        compute_kernels_per_step=compute_kernels * inv_trace,
        memcpy_memset_per_step=memcpy_memset * inv_trace,
        cuda_runtime_launch_calls_per_step=cuda_runtime_launches * inv_trace,
        gpu_busy_pct_trace_window=busy_trace,
        gpu_busy_pct_steady_state_est=busy_steady,
        cpu_bubble_pct_steady_state_est=bubble_steady,
        item_syncs_per_step=eff_item_calls * inv_trace,
        cuda_stream_syncs_per_step=stream_syncs * inv_trace,
        cuda_event_syncs_per_step=event_syncs * inv_trace,
        cuda_device_syncs_per_step=device_syncs * inv_trace,
        dtoh_memcpys_per_step=dtoh_copies * inv_trace,
        total_host_device_syncs_per_step=total_syncs * inv_trace,
        phase_kernel_launches_per_step={
            k: v * inv_trace for k, v in phase_launches.items()
        },
        top_kernels=top_kernels,
        chrome_trace_path=exported_path_str,
    )


def profile_llm_training(
    cfg: PolyglotLLMConfig,
    *,
    label: str = "base",
    overrides: Sequence[str] | None = None,
    device: str | None = None,
    synthetic_data: bool = False,
    warmup_steps: int | None = None,
    baseline_steps: int = 10,
    profile_steps: int = 25,
    trace_steps: int = 5,
    loss_chunk_tokens: int = 2048,
    chrome_trace_path: str | Path | None = None,
    console: Console | None = None,
) -> ProfileRunResult:
    """Profile an isolated throwaway `LLMTrainer` session across all 13 pipeline & optimizer sub-phases."""
    if profile_steps < 1:
        raise ValueError(f"profile_steps must be >= 1, got {profile_steps}")
    if baseline_steps < 0:
        raise ValueError(f"baseline_steps must be >= 0, got {baseline_steps}")
    if trace_steps < 0:
        raise ValueError(f"trace_steps must be >= 0, got {trace_steps}")

    work_cfg = PolyglotLLMConfig.from_dict(cfg.to_dict())
    if device is not None:
        work_cfg.training.device = device

    quiet_console = Console(file=open("/dev/null", "w", encoding="utf-8"))  # noqa: SIM115
    ui_console = console or Console()

    with _preserve_global_torch_flags(), tempfile.TemporaryDirectory(
        prefix="polyglot_llm_profile_"
    ) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        work_cfg.training.output_dir = str(tmp_dir / "throwaway_run")
        work_cfg.training.archive_dir = None
        work_cfg.training.eval_every = 0
        work_cfg.training.save_every = 0
        work_cfg.training.core_every = 0
        work_cfg.training.sample_every = 0
        work_cfg.training.canary_prompts = []
        work_cfg.training.eval_tokens = int(work_cfg.data.seq_len)
        if not work_cfg.training.carnot_monitor_carveout:
            work_cfg.training.carnot_monitor_sequences = 0

        synth_tok: Any = None
        synth_train_shards: list[Path] | None = None
        synth_val_shard: Path | None = None
        if synthetic_data:
            work_cfg.training.carnot_monitor_carveout = False
            work_cfg.training.carnot_monitor_sequences = 0
            synth_tok = _SyntheticProfileTokenizer(work_cfg.model.vocab_size)
            shards_dir = tmp_dir / "synthetic_shards"
            shards_dir.mkdir(parents=True, exist_ok=True)
            dummy_docs = ["synthetic profile text " * 32 for _ in range(16)]
            s0 = shards_dir / "shard_00000.parquet"
            sv = shards_dir / "shard_06542.parquet"
            pq.write_table(pa.table({"text": dummy_docs}), s0)
            pq.write_table(pa.table({"text": dummy_docs}), sv)
            synth_train_shards = [s0]
            synth_val_shard = sv

        trainer: LLMTrainer | None = None
        try:
            trainer = LLMTrainer(
                work_cfg,
                tokenizer=synth_tok,
                train_shards=synth_train_shards,
                val_shard=synth_val_shard,
                console=quiet_console,
            )
            is_cuda = trainer.device.type == "cuda" and torch.cuda.is_available()
            eff_warmup = (
                (10 if is_cuda else 2) if warmup_steps is None else max(0, int(warmup_steps))
            )
            total_steps_needed = eff_warmup + baseline_steps + profile_steps + trace_steps
            if trainer.cfg.training.max_steps < total_steps_needed + 2:
                trainer.cfg.training.max_steps = total_steps_needed + 10
                trainer.scheduler.max_steps = trainer.cfg.training.max_steps

            if synthetic_data:
                trainer.train_stream.close()
                trainer.train_stream = _SyntheticTokenStream(  # type: ignore[assignment]
                    vocab_size=trainer.cfg.model.vocab_size,
                    batch_size=trainer.cfg.training.device_batch_size,
                    seq_len=trainer.cfg.data.seq_len,
                    device=trainer.device,
                    seed=trainer.cfg.training.seed + 99,
                )

            dev_name = (
                torch.cuda.get_device_name(trainer.device.index or 0)
                if is_cuda
                else "CPU"
            )
            ui_console.print(
                f"[cyan]• Profiling[/cyan] [bold]{label}[/bold] on [bold]{trainer.device}[/bold] ({dev_name}) | "
                f"data={'synthetic' if synthetic_data else 'BOSBestFitStream'} | "
                f"compile={trainer.use_compile} | det={trainer.cfg.training.deterministic} | "
                f"steps={eff_warmup}w+{baseline_steps}b+{profile_steps}p+{trace_steps}t"
            )

            # Build split forward callables (compiled on CUDA when `trainer.use_compile` is True)
            raw_model = trainer.raw_model

            def _eager_backbone(inp: torch.Tensor) -> torch.Tensor:
                out_h = raw_model(inp, return_pre_norm_hidden=True)
                assert isinstance(out_h, torch.Tensor)
                return out_h

            def _eager_chunked_loss(
                pre_h: torch.Tensor, lbl: torch.Tensor
            ) -> torch.Tensor:
                return _compute_chunked_loss_from_pre_norm(
                    raw_model,
                    pre_h,
                    lbl,
                    loss_chunk_tokens=loss_chunk_tokens,
                    ignore_index=-1,
                )

            backbone_fn: Callable[[torch.Tensor], torch.Tensor] = (
                torch.compile(_eager_backbone, dynamic=False)  # type: ignore[assignment]
                if trainer.use_compile
                else _eager_backbone
            )
            chunked_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
                torch.compile(_eager_chunked_loss, dynamic=False)  # type: ignore[assignment]
                if trainer.use_compile
                else _eager_chunked_loss
            )

            stream_iter = iter(trainer.train_stream)
            tcfg = trainer.cfg.training
            homeo_refresh_interval = max(
                1,
                min(
                    10,
                    int(tcfg.log_every) if tcfg.log_every > 0 else 10,
                    10,
                ),
            )
            window_loss_gpu = torch.zeros((), device=trainer.device, dtype=torch.float32)

            was_gc_enabled = gc.isenabled()
            gc.collect()
            gc.freeze()
            gc.disable()

            try:
                # -------------------------------------------------------------
                # Stage 1: Compile & Warmup (isolated from steady-state timing)
                # -------------------------------------------------------------
                if is_cuda:
                    torch.cuda.synchronize(trainer.device)
                t_warm0 = time.perf_counter()
                trainer._warmup_compiled_kernels()
                trainer.model.train()

                if trainer.use_compile:
                    bsz = tcfg.device_batch_size
                    seq_l = trainer.cfg.data.seq_len
                    vocab = trainer.cfg.model.vocab_size
                    w_x = torch.randint(0, vocab, (bsz, seq_l), device=trainer.device)
                    w_y = torch.randint(0, vocab, (bsz, seq_l), device=trainer.device)
                    with get_autocast_context(trainer.device, trainer.precision):  # type: ignore[arg-type]
                        w_pre = backbone_fn(w_x)
                        w_l = chunked_loss_fn(w_pre, w_y)
                    w_l.backward()
                    raw_model.zero_grad(set_to_none=True)
                    del w_x, w_y, w_pre, w_l

                step_cursor = 0
                for _ in range(eff_warmup):
                    _run_uninstrumented_step(
                        trainer,
                        stream_iter,
                        step=step_cursor,
                        homeo_refresh_interval=homeo_refresh_interval,
                        window_loss_gpu=window_loss_gpu,
                        loss_chunk_tokens=loss_chunk_tokens,
                        suppress_periodic_log=False,
                    )
                    step_cursor += 1

                if is_cuda:
                    torch.cuda.synchronize(trainer.device)
                    torch.cuda.reset_peak_memory_stats(trainer.device)
                compile_and_warmup_sec = time.perf_counter() - t_warm0

                # -------------------------------------------------------------
                # Stage 2: Un-Instrumented Wall-Clock Baseline
                # -------------------------------------------------------------
                baseline_ms_per_step = 0.0
                baseline_tok_per_sec = 0.0
                if baseline_steps > 0:
                    if is_cuda:
                        torch.cuda.synchronize(trainer.device)
                    t_base0 = time.perf_counter()
                    for _ in range(baseline_steps):
                        _run_uninstrumented_step(
                            trainer,
                            stream_iter,
                            step=step_cursor,
                            homeo_refresh_interval=homeo_refresh_interval,
                            window_loss_gpu=window_loss_gpu,
                            loss_chunk_tokens=loss_chunk_tokens,
                            suppress_periodic_log=True,
                        )
                        step_cursor += 1
                    if is_cuda:
                        torch.cuda.synchronize(trainer.device)
                    dt_base = max(1e-9, time.perf_counter() - t_base0)
                    baseline_ms_per_step = (dt_base * 1000.0) / float(baseline_steps)
                    baseline_tok_per_sec = (
                        float(baseline_steps * trainer.cfg.tokens_per_step) / dt_base
                    )

                # -------------------------------------------------------------
                # Stage 3: Hierarchical 13-Sub-Phase Instrumented Timing
                # -------------------------------------------------------------
                active_timer: _PhaseTimer | None = _PhaseTimer(
                    device=trainer.device,
                    num_steps=profile_steps,
                    events_per_step_est=32 + 12 * max(1, int(tcfg.grad_accum_steps)),
                    emit_record_function=False,
                )

                with _instrument_muon_instance(
                    trainer.optimizer.muon_opt, lambda: active_timer
                ):
                    assert active_timer is not None
                    if is_cuda:
                        torch.cuda.synchronize(trainer.device)
                    t_prof_wall0 = time.perf_counter()
                    for p_idx in range(profile_steps):
                        active_timer.set_step(p_idx)
                        _run_instrumented_step(
                            trainer,
                            stream_iter,
                            active_timer,
                            step=step_cursor,
                            backbone_fn=backbone_fn,
                            chunked_loss_fn=chunked_loss_fn,
                            homeo_refresh_interval=homeo_refresh_interval,
                            window_loss_gpu=window_loss_gpu,
                        )
                        step_cursor += 1
                    primary_steps_ms, cpu_steps_ms = active_timer.finalize()
                    dt_prof_wall = max(1e-9, time.perf_counter() - t_prof_wall0)

                    # ---------------------------------------------------------
                    # Stage 4: `torch.profiler` Kernels, Launches & Syncs
                    # ---------------------------------------------------------
                    trace_diag: TraceDiagnostics | None = None
                    if trace_steps > 0:
                        trace_timer = _PhaseTimer(
                            device=trainer.device,
                            num_steps=trace_steps,
                            events_per_step_est=32 + 12 * max(1, int(tcfg.grad_accum_steps)),
                            emit_record_function=True,
                        )
                        active_timer = trace_timer
                        activities = [ProfilerActivity.CPU]
                        if is_cuda:
                            activities.append(ProfilerActivity.CUDA)

                        item_call_count = 0
                        orig_tensor_item = torch.Tensor.item

                        def _counted_item(self_t: torch.Tensor) -> Any:
                            nonlocal item_call_count
                            item_call_count += 1
                            return orig_tensor_item(self_t)

                        if is_cuda:
                            torch.cuda.synchronize(trainer.device)

                        torch.Tensor.item = _counted_item  # type: ignore[method-assign,assignment]
                        try:
                            t_trace0 = time.perf_counter()
                            with torch_profile(
                                activities=activities,
                                record_shapes=False,
                                profile_memory=False,
                                with_stack=False,
                            ) as prof:
                                for t_idx in range(trace_steps):
                                    trace_timer.set_step(t_idx)
                                    _run_instrumented_step(
                                        trainer,
                                        stream_iter,
                                        trace_timer,
                                        step=step_cursor,
                                        backbone_fn=backbone_fn,
                                        chunked_loss_fn=chunked_loss_fn,
                                        homeo_refresh_interval=homeo_refresh_interval,
                                        window_loss_gpu=window_loss_gpu,
                                    )
                                    step_cursor += 1
                                if is_cuda:
                                    torch.cuda.synchronize(trainer.device)
                            dt_trace = max(1e-9, time.perf_counter() - t_trace0)
                        finally:
                            torch.Tensor.item = orig_tensor_item  # type: ignore[method-assign]
                            active_timer = None

                        trace_wall_ms = (dt_trace * 1000.0) / float(trace_steps)
                        eff_base_for_trace = (
                            baseline_ms_per_step
                            if baseline_ms_per_step > 0.0
                            else ((dt_prof_wall * 1000.0) / float(profile_steps))
                        )
                        trace_diag = _analyze_kineto_trace(
                            prof,
                            device=trainer.device,
                            trace_steps=trace_steps,
                            trace_wall_ms_per_step=trace_wall_ms,
                            baseline_ms_per_step=eff_base_for_trace,
                            observed_item_calls=item_call_count,
                            chrome_trace_path=(
                                Path(chrome_trace_path)
                                if chrome_trace_path is not None
                                else None
                            ),
                        )
                    else:
                        active_timer = None
            finally:
                if hasattr(gc, "unfreeze"):
                    gc.unfreeze()
                if was_gc_enabled:
                    gc.enable()
                gc.collect()

            step_totals_series = [row["_step_total"] for row in primary_steps_ms]
            inst_mean_ms, inst_med_ms, inst_p95_ms, _, _, _ = _summarize_series(
                step_totals_series
            )
            if inst_mean_ms <= 0.0:
                inst_mean_ms = (dt_prof_wall * 1000.0) / float(profile_steps)

            inst_tok_per_sec = float(trainer.cfg.tokens_per_step) / max(
                1e-9, inst_mean_ms / 1000.0
            )
            if baseline_steps <= 0:
                baseline_ms_per_step = inst_mean_ms
                baseline_tok_per_sec = inst_tok_per_sec
                overhead_pct = 0.0
            else:
                overhead_pct = (
                    100.0
                    * (inst_mean_ms - baseline_ms_per_step)
                    / max(1e-9, baseline_ms_per_step)
                )

            phase_launches_map = (
                trace_diag.phase_kernel_launches_per_step
                if trace_diag is not None
                else {}
            )
            phases_out: dict[str, PhaseTimingStats] = {}
            for key in SUBPHASE_KEYS:
                p_series = [max(0.0, float(row[key])) for row in primary_steps_ms]
                c_series = [max(0.0, float(row[key])) for row in cpu_steps_ms]
                mean_v, med_v, p95_v, std_v, min_v, max_v = _summarize_series(p_series)
                cpu_mean_v = sum(c_series) / max(1, len(c_series))
                grp_name, lbl_name = SUBPHASE_METADATA[key]
                phases_out[key] = PhaseTimingStats(
                    key=key,
                    group=grp_name,
                    label=lbl_name,
                    mean_ms=mean_v,
                    median_ms=med_v,
                    p95_ms=p95_v,
                    std_ms=std_v,
                    min_ms=min_v,
                    max_ms=max_v,
                    cpu_dispatch_mean_ms=cpu_mean_v,
                    pct_of_step=100.0 * mean_v / max(1e-9, inst_mean_ms),
                    kernel_launches_per_step=float(phase_launches_map.get(key, 0.0)),
                )

            subphases_sum_ms = sum(phases_out[k].mean_ms for k in SUBPHASE_KEYS)
            unaccounted_ms = inst_mean_ms - subphases_sum_ms
            group_totals = {
                g_name: sum(phases_out[k].mean_ms for k in g_keys)
                for g_name, g_keys in PARENT_GROUPS
            }
            muon_total_ms = sum(phases_out[k].mean_ms for k in MUON_SUBPHASE_KEYS)

            peak_flops = trainer.peak_device_flops
            peak_tflops = (peak_flops / 1e12) if peak_flops else None
            baseline_tflops = (baseline_tok_per_sec * trainer.flops_per_token) / 1e12
            baseline_mfu = (
                100.0 * (baseline_tok_per_sec * trainer.flops_per_token) / peak_flops
                if peak_flops
                else None
            )
            inst_mfu = (
                100.0 * (inst_tok_per_sec * trainer.flops_per_token) / peak_flops
                if peak_flops
                else None
            )
            peak_vram_gib = (
                torch.cuda.max_memory_allocated(trainer.device) / (1024**3)
                if is_cuda
                else 0.0
            )

            routing = trainer.optimizer.routing
            mcfg = trainer.cfg.model
            return ProfileRunResult(
                label=label,
                overrides=list(overrides or []),
                device=str(trainer.device),
                device_name=dev_name,
                precision=trainer.precision,
                use_compile=trainer.use_compile,
                deterministic=bool(trainer.cfg.training.deterministic),
                synthetic_data=bool(synthetic_data),
                loss_chunk_tokens=int(loss_chunk_tokens),
                total_params=int(routing.total_numel),
                muon_params=int(routing.muon_numel),
                muon_matrix_count=len(routing.muon_params),
                adamw_params=int(routing.adamw_numel),
                n_layers=int(mcfg.n_layers),
                n_loops=int(mcfg.n_loops),
                effective_layers=int(mcfg.effective_layers),
                d_model=int(mcfg.d_model),
                d_ff=int(mcfg.d_ff),
                ffn_type=str(mcfg.ffn_type),
                vocab_size=int(mcfg.vocab_size),
                device_batch_size=int(trainer.cfg.training.device_batch_size),
                seq_len=int(trainer.cfg.data.seq_len),
                grad_accum_steps=int(trainer.cfg.training.grad_accum_steps),
                tokens_per_step=int(trainer.cfg.tokens_per_step),
                flops_per_token=float(trainer.flops_per_token),
                peak_device_tflops=peak_tflops,
                warmup_steps=eff_warmup,
                baseline_steps=baseline_steps,
                profile_steps=profile_steps,
                trace_steps=trace_steps,
                compile_and_warmup_sec=compile_and_warmup_sec,
                baseline_ms_per_step=baseline_ms_per_step,
                baseline_tok_per_sec=baseline_tok_per_sec,
                baseline_tflops=baseline_tflops,
                baseline_mfu_pct=baseline_mfu,
                instrumented_ms_per_step=inst_mean_ms,
                instrumented_median_ms_per_step=inst_med_ms,
                instrumented_p95_ms_per_step=inst_p95_ms,
                instrumented_tok_per_sec=inst_tok_per_sec,
                instrumented_mfu_pct=inst_mfu,
                instrumentation_overhead_pct=overhead_pct,
                subphases_sum_ms=subphases_sum_ms,
                unaccounted_ms=unaccounted_ms,
                peak_vram_gib=peak_vram_gib,
                phases=phases_out,
                group_totals_ms=group_totals,
                muon_total_ms=muon_total_ms,
                trace=trace_diag,
            )
        finally:
            quiet_console.file.close()
            if trainer is not None:
                try:
                    trainer.train_stream.close()
                except Exception:
                    pass
                if trainer._archive_pool is not None:
                    trainer._archive_pool.shutdown(wait=True)
                was_cuda = trainer.device.type == "cuda" and torch.cuda.is_available()
                del trainer
                gc.collect()
                if was_cuda:
                    torch.cuda.empty_cache()


def _split_override_csv(raw_csv: str) -> list[str]:
    """Split comma-separated `key=val` pairs while respecting bracketed literals like `[0.9,0.95]`."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw_csv:
        if ch in "[(":
            depth += 1
            buf.append(ch)
        elif ch in "])":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                items.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def parse_variant_spec(spec: str) -> tuple[str, list[str]]:
    """Parse `'label:section.key=val,section2.key2=val2'` into `(label, overrides)`."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid --variant spec {spec!r}: expected 'label:section.key=val,section2.key2=val2'."
        )
    raw_label, raw_csv = spec.split(":", 1)
    label = raw_label.strip()
    if not label:
        raise ValueError(f"Variant label in {spec!r} must be non-empty.")
    overrides = _split_override_csv(raw_csv)
    if not overrides:
        raise ValueError(f"Variant {label!r} in {spec!r} must define at least one key=val override.")
    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"Invalid override {item!r} in variant {label!r}: expected 'section.key=value'."
            )
    return label, overrides


def build_default_ablation_variants(
    cfg: PolyglotLLMConfig,
    *,
    synthetic_data: bool = False,
) -> list[tuple[str, list[str]]]:
    """Construct targeted A/B perturbation variants tailored to `cfg`'s active physics."""
    variants: list[tuple[str, list[str]]] = []

    if not synthetic_data:
        variants.append(("synthetic_data", ["profiler.synthetic_data=true"]))

    if cfg.training.deterministic:
        variants.append(("non_deterministic", ["training.deterministic=false"]))
    else:
        variants.append(("deterministic", ["training.deterministic=true"]))

    if cfg.optim.muon_subspace_torch:
        variants.append(("no_torch", ["optim.muon_subspace_torch=false"]))
    else:
        variants.append(
            (
                "with_torch",
                [
                    "optim.muon_subspace_torch=true",
                    "optim.muon_torch_beta=0.997",
                    "optim.muon_torch_trace_norm=true",
                    "optim.muon_torch_alpha=0.55",
                    "optim.muon_torch_normalize_rms=true",
                ],
            )
        )

    if cfg.optim.muon_equipartition:
        variants.append(("no_equimuon", ["optim.muon_equipartition=false"]))
    else:
        variants.append(("with_equimuon", ["optim.muon_equipartition=true"]))

    if cfg.optim.muon_ns_steps != 5:
        variants.append(("ns5", ["optim.muon_ns_steps=5"]))
    else:
        variants.append(("ns8", ["optim.muon_ns_steps=8"]))

    has_ema_or_homeo = (
        cfg.training.ema_shadow_decay > 0.0
        or cfg.training.homeostatic_muon_norm != 0.0
        or cfg.training.homeostatic_adamw_norm != 0.0
    )
    if has_ema_or_homeo:
        variants.append(
            (
                "no_ema_homeo",
                [
                    "training.ema_shadow_decay=0.0",
                    "training.ema_elastic_pull=0.0",
                    "training.carnot_control=false",
                    "training.belay_snap_every=0",
                    "training.homeostatic_muon_norm=0.0",
                    "training.homeostatic_adamw_norm=0.0",
                ],
            )
        )

    return variants


def _apply_variant_overrides(
    base_cfg: PolyglotLLMConfig,
    overrides: Sequence[str],
    *,
    base_synthetic_data: bool,
    base_loss_chunk_tokens: int,
) -> tuple[PolyglotLLMConfig, bool, int]:
    """Apply both `PolyglotLLMConfig` overrides and special `profiler.*` overrides."""
    cfg_overrides: list[str] = []
    eff_synth = bool(base_synthetic_data)
    eff_chunk = int(base_loss_chunk_tokens)

    for ov in overrides:
        k, v = ov.split("=", 1)
        ks = k.strip()
        vs = v.strip()
        if ks in ("profiler.synthetic_data", "__profiler__.synthetic_data"):
            eff_synth = vs.lower() in ("1", "true", "yes", "on")
        elif ks in ("profiler.loss_chunk_tokens", "__profiler__.loss_chunk_tokens"):
            eff_chunk = int(vs)
        else:
            cfg_overrides.append(ov)

    next_cfg = PolyglotLLMConfig.from_dict(base_cfg.to_dict())
    if cfg_overrides:
        next_cfg = next_cfg.apply_overrides(cfg_overrides)
    return next_cfg, eff_synth, eff_chunk


def run_profile_suite(
    cfg: PolyglotLLMConfig,
    *,
    config_path: str | Path | None = None,
    device: str | None = None,
    synthetic_data: bool = False,
    warmup_steps: int | None = None,
    baseline_steps: int = 10,
    profile_steps: int = 25,
    trace_steps: int = 5,
    loss_chunk_tokens: int = 2048,
    ablate: bool = False,
    variant_specs: Sequence[str] | None = None,
    chrome_trace_path: str | Path | None = None,
    console: Console | None = None,
) -> ProfileSuiteReport:
    """Run base profile plus optional `--ablate` / `--variant` perturbations."""
    planned: list[tuple[str, list[str]]] = [("base", [])]
    seen_labels: set[str] = {"base"}

    if ablate:
        for lbl, ovs in build_default_ablation_variants(
            cfg, synthetic_data=synthetic_data
        ):
            if lbl not in seen_labels:
                planned.append((lbl, ovs))
                seen_labels.add(lbl)

    for raw_spec in variant_specs or ():
        lbl, ovs = parse_variant_spec(raw_spec)
        if lbl in seen_labels:
            raise ValueError(f"Duplicate profile variant label: {lbl!r}")
        planned.append((lbl, ovs))
        seen_labels.add(lbl)

    runs: list[ProfileRunResult] = []
    for idx, (lbl, ovs) in enumerate(planned):
        v_cfg, v_synth, v_chunk = _apply_variant_overrides(
            cfg,
            ovs,
            base_synthetic_data=synthetic_data,
            base_loss_chunk_tokens=loss_chunk_tokens,
        )
        v_chrome = chrome_trace_path if idx == 0 else None
        res = profile_llm_training(
            v_cfg,
            label=lbl,
            overrides=ovs,
            device=device,
            synthetic_data=v_synth,
            warmup_steps=warmup_steps,
            baseline_steps=baseline_steps,
            profile_steps=profile_steps,
            trace_steps=trace_steps,
            loss_chunk_tokens=v_chunk,
            chrome_trace_path=v_chrome,
            console=console,
        )
        runs.append(res)

    return ProfileSuiteReport(
        schema_version="1.0",
        timestamp_utc=dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        git_provenance=get_git_provenance(),
        config_path=str(config_path) if config_path is not None else None,
        runs=runs,
    )


def render_profile_tables(report: ProfileSuiteReport, console: Console | None = None) -> None:
    """Render Rich terminal tables for baseline throughput, 13-phase breakdown, Top-20 kernels, and A/B deltas."""
    raw_out = console or Console()
    out = (
        Console(
            file=raw_out.file,
            width=168,
            force_terminal=raw_out.is_terminal,
        )
        if raw_out.width < 168
        else raw_out
    )
    base = report.base

    # 1. Un-Instrumented Baseline Throughput & MFU Table
    base_tbl = Table(
        title=f"1. Un-Instrumented Baseline Throughput & MFU ({base.label} on {base.device_name})",
        border_style="cyan",
    )
    base_tbl.add_column("Metric", style="bold", no_wrap=True)
    base_tbl.add_column("Value", justify="right")
    base_tbl.add_row(
        "Architecture",
        f"{base.total_params / 1e6:.2f}M params ({base.muon_params / 1e6:.2f}M across {base.muon_matrix_count} Muon 2D + "
        f"{base.adamw_params / 1e6:.2f}M AdamW) | L={base.n_layers} x K={base.n_loops} -> {base.effective_layers} eff | "
        f"d={base.d_model}, d_ff={base.d_ff} ({base.ffn_type})",
    )
    base_tbl.add_row(
        "Batch Geometry",
        f"B={base.device_batch_size} x T={base.seq_len} x accum={base.grad_accum_steps} = {base.tokens_per_step:,} tok/step "
        f"(loss_chunk={base.loss_chunk_tokens})",
    )
    base_tbl.add_row(
        "Execution Mode",
        f"device={base.device} ({base.precision}) | compile={base.use_compile} | "
        f"deterministic={base.deterministic} | data={'synthetic' if base.synthetic_data else 'BOSBestFitStream'}",
    )
    base_tbl.add_row(
        "Compile & Warmup",
        f"{base.compile_and_warmup_sec:.2f} s ({base.warmup_steps} warmup steps)",
    )
    mfu_str = (
        f"{base.baseline_mfu_pct:.2f}% (of {base.peak_device_tflops:.1f} TFLOP/s BF16)"
        if base.baseline_mfu_pct is not None and base.peak_device_tflops is not None
        else "N/A (CPU / unknown peak)"
    )
    base_tbl.add_row(
        "Un-Instrumented Baseline",
        f"{base.baseline_ms_per_step:.2f} ms/step | {base.baseline_tok_per_sec:,.0f} tok/s | "
        f"{base.baseline_tflops:.2f} TFLOP/s | MFU={mfu_str}",
    )
    base_tbl.add_row(
        "Instrumented Step",
        f"{base.instrumented_ms_per_step:.2f} ms/step (median {base.instrumented_median_ms_per_step:.2f}, "
        f"p95 {base.instrumented_p95_ms_per_step:.2f}) | overhead={base.instrumentation_overhead_pct:+.2f}%",
    )
    if base.peak_vram_gib > 0.0:
        base_tbl.add_row("Peak Allocated VRAM", f"{base.peak_vram_gib:.2f} GiB")
    out.print(base_tbl)

    # 2. Hierarchical Phase & Optimizer Sub-Phase Breakdown Table
    phase_tbl = Table(
        title=f"2. Hierarchical Phase & Optimizer Sub-Phase Breakdown ({base.profile_steps} steady-state steps)",
        border_style="green",
    )
    phase_tbl.add_column("Phase / Sub-Phase", style="bold")
    phase_tbl.add_column("Key", style="dim", no_wrap=True)
    phase_tbl.add_column("Mean ms", justify="right", no_wrap=True)
    phase_tbl.add_column("Median ms", justify="right", no_wrap=True)
    phase_tbl.add_column("P95 ms", justify="right", no_wrap=True)
    phase_tbl.add_column("CPU Disp ms", justify="right", no_wrap=True)
    phase_tbl.add_column("% Step", justify="right", no_wrap=True)
    if base.trace is not None:
        phase_tbl.add_column("Launches/Step", justify="right", no_wrap=True)

    for grp_name, grp_keys in PARENT_GROUPS:
        grp_ms = base.group_totals_ms[grp_name]
        grp_pct = 100.0 * grp_ms / max(1e-9, base.instrumented_ms_per_step)
        grp_launches = sum(base.phases[k].kernel_launches_per_step for k in grp_keys)
        grp_row = [
            f"[bold cyan]{grp_name}[/bold cyan]",
            "",
            f"[bold cyan]{grp_ms:.3f}[/bold cyan]",
            "—",
            "—",
            "—",
            f"[bold cyan]{grp_pct:.1f}%[/bold cyan]",
        ]
        if base.trace is not None:
            grp_row.append(f"[bold cyan]{grp_launches:.1f}[/bold cyan]")
        phase_tbl.add_row(*grp_row)

        for k in grp_keys:
            st = base.phases[k]
            sub_row = [
                f"  {st.label}",
                st.key,
                f"{st.mean_ms:.3f}",
                f"{st.median_ms:.3f}",
                f"{st.p95_ms:.3f}",
                f"{st.cpu_dispatch_mean_ms:.3f}",
                f"{st.pct_of_step:.1f}%",
            ]
            if base.trace is not None:
                sub_row.append(f"{st.kernel_launches_per_step:.1f}")
            phase_tbl.add_row(*sub_row)

        if grp_name.startswith("5."):
            m_pct = 100.0 * base.muon_total_ms / max(1e-9, base.instrumented_ms_per_step)
            m_launches = sum(
                base.phases[k].kernel_launches_per_step for k in MUON_SUBPHASE_KEYS
            )
            m_row = [
                "  [italic]↳ Muon Subtotal (5a..5d)[/italic]",
                "muon_total",
                f"[italic]{base.muon_total_ms:.3f}[/italic]",
                "—",
                "—",
                "—",
                f"[italic]{m_pct:.1f}%[/italic]",
            ]
            if base.trace is not None:
                m_row.append(f"[italic]{m_launches:.1f}[/italic]")
            phase_tbl.add_row(*m_row)

    sum_pct = 100.0 * base.subphases_sum_ms / max(1e-9, base.instrumented_ms_per_step)
    tot_row = [
        "[bold]Sub-Phases Sum / Step Total[/bold]",
        "total",
        f"[bold]{base.subphases_sum_ms:.3f} / {base.instrumented_ms_per_step:.3f}[/bold]",
        f"{base.instrumented_median_ms_per_step:.3f}",
        f"{base.instrumented_p95_ms_per_step:.3f}",
        "—",
        f"[bold]{sum_pct:.1f}%[/bold]",
    ]
    if base.trace is not None:
        tot_row.append(f"[bold]{base.trace.total_kernel_launches_per_step:.1f}[/bold]")
    phase_tbl.add_row(*tot_row)
    out.print(phase_tbl)

    # 3. Top-20 Kernels & Launch/Sync Diagnostics
    if base.trace is not None:
        tr = base.trace
        busy_str = (
            f"GPU Busy (steady-state est): {tr.gpu_busy_pct_steady_state_est:.1f}% "
            f"(CPU/Sync Bubble: {tr.cpu_bubble_pct_steady_state_est:.1f}% | trace-win: {tr.gpu_busy_pct_trace_window:.1f}%)"
            if tr.gpu_busy_pct_steady_state_est is not None
            and tr.cpu_bubble_pct_steady_state_est is not None
            and tr.gpu_busy_pct_trace_window is not None
            else "CPU execution"
        )
        kern_tbl = Table(
            title=(
                f"3. Top-20 Kernels & Launch Overhead ({tr.trace_steps} trace steps | "
                f"Launches/step={tr.total_kernel_launches_per_step:.1f} | "
                f"Syncs/step={tr.total_host_device_syncs_per_step:.2f} [.item={tr.item_syncs_per_step:.2f}, "
                f"streamSync={tr.cuda_stream_syncs_per_step:.2f}, eventSync={tr.cuda_event_syncs_per_step:.2f}, "
                f"DtoH={tr.dtoh_memcpys_per_step:.2f}] | {busy_str})"
            ),
            border_style="magenta",
        )
        kern_tbl.add_column("#", justify="right", no_wrap=True)
        kern_tbl.add_column("Kernel / Operator", style="bold")
        kern_tbl.add_column("Dev", justify="center", no_wrap=True)
        kern_tbl.add_column("Calls/Step", justify="right", no_wrap=True)
        kern_tbl.add_column("ms/Step", justify="right", no_wrap=True)
        kern_tbl.add_column("Mean us/Call", justify="right", no_wrap=True)
        kern_tbl.add_column("% Kernel Time", justify="right", no_wrap=True)
        for entry in tr.top_kernels:
            short_name = (
                entry.name if len(entry.name) <= 88 else (entry.name[:85] + "...")
            )
            kern_tbl.add_row(
                str(entry.rank),
                short_name,
                entry.device_type,
                f"{entry.calls_per_step:.1f}",
                f"{entry.total_ms_per_step:.3f}",
                f"{entry.mean_us_per_call:.1f}",
                f"{entry.pct_of_kernel_time:.1f}%",
            )
        out.print(kern_tbl)

    # 4. Multi-Variant A/B Delta Table
    if len(report.runs) > 1:
        ab_tbl = Table(
            title="4. Multi-Variant A/B Ablation Delta Summary (vs. base)",
            border_style="yellow",
        )
        ab_tbl.add_column("Variant", style="bold", no_wrap=True)
        ab_tbl.add_column("Base ms/step", justify="right", no_wrap=True)
        ab_tbl.add_column("Δ ms (%)", justify="right", no_wrap=True)
        ab_tbl.add_column("tok/s (Speedup)", justify="right", no_wrap=True)
        ab_tbl.add_column("MFU %", justify="right", no_wrap=True)
        ab_tbl.add_column("Data ms", justify="right", no_wrap=True)
        ab_tbl.add_column("Fwd ms", justify="right", no_wrap=True)
        ab_tbl.add_column("Bwd ms", justify="right", no_wrap=True)
        ab_tbl.add_column("Muon ms", justify="right", no_wrap=True)
        ab_tbl.add_column("AdamW ms", justify="right", no_wrap=True)
        ab_tbl.add_column("PostStep ms", justify="right", no_wrap=True)
        ab_tbl.add_column("Launches", justify="right", no_wrap=True)

        b_ms = base.baseline_ms_per_step
        b_tok = base.baseline_tok_per_sec
        for idx, run in enumerate(report.runs):
            d_ms = run.baseline_ms_per_step - b_ms
            d_pct = 100.0 * d_ms / max(1e-9, b_ms)
            sp = run.baseline_tok_per_sec / max(1e-9, b_tok)
            if idx == 0:
                delta_str = "anchor"
                tok_str = f"{run.baseline_tok_per_sec:,.0f} (1.000x)"
            else:
                col = "green" if d_ms < 0.0 else ("red" if d_ms > 0.0 else "dim")
                delta_str = f"[{col}]{d_ms:+.2f} ({d_pct:+.1f}%)[/{col}]"
                tok_str = f"{run.baseline_tok_per_sec:,.0f} ([{col}]{sp:.3f}x[/{col}])"
            mfu_cell = (
                f"{run.baseline_mfu_pct:.1f}%"
                if run.baseline_mfu_pct is not None
                else "—"
            )
            fwd_ms = (
                run.phases["forward_backbone"].mean_ms
                + run.phases["forward_loss"].mean_ms
            )
            post_ms = (
                run.phases["homeostatic_audit"].mean_ms
                + run.phases["ema_belay"].mean_ms
                + run.phases["bookkeeping"].mean_ms
            )
            lnch_cell = (
                f"{run.trace.total_kernel_launches_per_step:.0f}"
                if run.trace is not None
                else "—"
            )
            ab_tbl.add_row(
                run.label,
                f"{run.baseline_ms_per_step:.2f}",
                delta_str,
                tok_str,
                mfu_cell,
                f"{run.phases['data_h2d'].mean_ms:.2f}",
                f"{fwd_ms:.2f}",
                f"{run.phases['backward'].mean_ms:.2f}",
                f"{run.muon_total_ms:.2f}",
                f"{run.phases['adamw_step'].mean_ms:.2f}",
                f"{post_ms:.2f}",
                lnch_cell,
            )
        out.print(ab_tbl)


def format_profile_markdown(report: ProfileSuiteReport) -> str:
    """Format `ProfileSuiteReport` as a standalone GitHub-Flavored Markdown digest."""
    base = report.base
    git_sha = str(report.git_provenance.get("git_sha", "unknown"))[:12]
    lines: list[str] = [
        f"# Polyglot-LLM Training Pipeline & Optimizer Sub-Phase Profile (`{base.label}`)",
        "",
        f"- **Timestamp (UTC)**: `{report.timestamp_utc}`",
        f"- **Git SHA**: `{git_sha}` (`dirty={bool(report.git_provenance.get('git_dirty', False))}`)",
        f"- **Config**: `{report.config_path or 'in-memory PolyglotLLMConfig'}`",
        f"- **Device**: `{base.device}` (`{base.device_name}`, `{base.precision}`, `compile={base.use_compile}`, `deterministic={base.deterministic}`)",
        f"- **Data Source**: `{'synthetic (--synthetic-data)' if base.synthetic_data else 'BOSBestFitStream (ClimbMix parquet)'}`",
        f"- **Architecture**: `{base.total_params:,}` params (`{base.muon_params:,}` across `{base.muon_matrix_count}` 2D Muon matrices + `{base.adamw_params:,}` AdamW) | `L={base.n_layers} x K={base.n_loops} -> {base.effective_layers}` eff layers | `d_model={base.d_model}, d_ff={base.d_ff} ({base.ffn_type}), V={base.vocab_size}`",
        f"- **Batching**: `B={base.device_batch_size} x T={base.seq_len} x accum={base.grad_accum_steps} = {base.tokens_per_step:,}` tok/step (`loss_chunk_tokens={base.loss_chunk_tokens}`)",
        "",
        "## 1. Un-Instrumented Baseline Throughput & MFU",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Compile & Warmup (`{base.warmup_steps}` steps) | `{base.compile_and_warmup_sec:.2f} s` |",
        f"| Un-Instrumented Baseline (`{base.baseline_steps}` steps) | **`{base.baseline_ms_per_step:.3f} ms/step`** (`{base.baseline_tok_per_sec:,.1f} tok/s`) |",
        f"| Achieved Compute | `{base.baseline_tflops:.2f} TFLOP/s` |",
        (
            f"| Model FLOPs Utilization (MFU) | **`{base.baseline_mfu_pct:.2f}%`** (of `{base.peak_device_tflops:.1f} TFLOP/s` BF16) |"
            if base.baseline_mfu_pct is not None and base.peak_device_tflops is not None
            else "| Model FLOPs Utilization (MFU) | `N/A` |"
        ),
        f"| Instrumented Step (`{base.profile_steps}` steps) | `{base.instrumented_ms_per_step:.3f} ms/step` (median `{base.instrumented_median_ms_per_step:.3f}`, p95 `{base.instrumented_p95_ms_per_step:.3f}`) |",
        f"| Instrumentation Overhead | `{base.instrumentation_overhead_pct:+.2f}%` |",
        f"| Peak Allocated VRAM | `{base.peak_vram_gib:.2f} GiB` |",
        "",
        "## 2. Hierarchical Phase & Optimizer Sub-Phase Breakdown",
        "",
        "| Phase / Sub-Phase | Key | Mean (ms) | Median (ms) | P95 (ms) | CPU Dispatch (ms) | % of Step | Launches/Step |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for grp_name, grp_keys in PARENT_GROUPS:
        grp_ms = base.group_totals_ms[grp_name]
        grp_pct = 100.0 * grp_ms / max(1e-9, base.instrumented_ms_per_step)
        grp_lnch = sum(base.phases[k].kernel_launches_per_step for k in grp_keys)
        lines.append(
            f"| **{grp_name}** | — | **{grp_ms:.3f}** | — | — | — | **{grp_pct:.1f}%** | **{grp_lnch:.1f}** |"
        )
        for k in grp_keys:
            st = base.phases[k]
            lines.append(
                f"| &nbsp;&nbsp;{st.label} | `{st.key}` | {st.mean_ms:.3f} | {st.median_ms:.3f} | "
                f"{st.p95_ms:.3f} | {st.cpu_dispatch_mean_ms:.3f} | {st.pct_of_step:.1f}% | "
                f"{st.kernel_launches_per_step:.1f} |"
            )
        if grp_name.startswith("5."):
            m_pct = 100.0 * base.muon_total_ms / max(1e-9, base.instrumented_ms_per_step)
            m_lnch = sum(
                base.phases[k].kernel_launches_per_step for k in MUON_SUBPHASE_KEYS
            )
            lines.append(
                f"| &nbsp;&nbsp;*↳ Muon Subtotal (5a..5d)* | `muon_total` | *{base.muon_total_ms:.3f}* | — | — | — | *{m_pct:.1f}%* | *{m_lnch:.1f}* |"
            )

    sum_pct = 100.0 * base.subphases_sum_ms / max(1e-9, base.instrumented_ms_per_step)
    tot_lnch = (
        base.trace.total_kernel_launches_per_step if base.trace is not None else 0.0
    )
    lines.extend(
        [
            f"| **Sub-Phases Sum / Step Total** | `total` | **{base.subphases_sum_ms:.3f} / {base.instrumented_ms_per_step:.3f}** | "
            f"{base.instrumented_median_ms_per_step:.3f} | {base.instrumented_p95_ms_per_step:.3f} | — | **{sum_pct:.1f}%** | **{tot_lnch:.1f}** |",
            "",
        ]
    )

    if base.trace is not None:
        tr = base.trace
        lines.extend(
            [
                f"## 3. Top-20 Kernels & Launch/Sync Diagnostics (`{tr.trace_steps}` trace steps)",
                "",
                f"- **Total Kernel Launches / Step**: `{tr.total_kernel_launches_per_step:.1f}` "
                f"(compute=`{tr.compute_kernels_per_step:.1f}`, memcpy/memset=`{tr.memcpy_memset_per_step:.1f}`, "
                f"CUDA launch API calls=`{tr.cuda_runtime_launch_calls_per_step:.1f}`)",
                (
                    f"- **GPU Busy % (Steady-State Est.)**: `{tr.gpu_busy_pct_steady_state_est:.1f}%` "
                    f"(`{tr.total_kernel_time_ms_per_step:.3f} ms` GPU kernel time / `{base.baseline_ms_per_step:.3f} ms` step; "
                    f"CPU/Sync Bubble est. `{tr.cpu_bubble_pct_steady_state_est:.1f}%`, trace-window busy `{tr.gpu_busy_pct_trace_window:.1f}%`)"
                    if tr.gpu_busy_pct_steady_state_est is not None
                    and tr.cpu_bubble_pct_steady_state_est is not None
                    and tr.gpu_busy_pct_trace_window is not None
                    else f"- **Total Self CPU Op Time / Step**: `{tr.total_kernel_time_ms_per_step:.3f} ms`"
                ),
                f"- **Host-Device Syncs / Step**: `{tr.total_host_device_syncs_per_step:.2f}` "
                f"(`.item()`=`{tr.item_syncs_per_step:.2f}`, `cudaStreamSync`=`{tr.cuda_stream_syncs_per_step:.2f}`, "
                f"`cudaEventSync`=`{tr.cuda_event_syncs_per_step:.2f}`, `cudaDeviceSync`=`{tr.cuda_device_syncs_per_step:.2f}`, "
                f"`DtoH`=`{tr.dtoh_memcpys_per_step:.2f}`)",
                "",
                "| # | Kernel / Operator | Device | Calls/Step | ms/Step | Mean us/Call | % Kernel Time |",
                "| --: | :--- | :---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for entry in tr.top_kernels:
            safe_name = entry.name.replace("|", "\\|")
            lines.append(
                f"| {entry.rank} | `{safe_name}` | {entry.device_type} | {entry.calls_per_step:.1f} | "
                f"{entry.total_ms_per_step:.3f} | {entry.mean_us_per_call:.1f} | {entry.pct_of_kernel_time:.1f}% |"
            )
        lines.append("")

    if len(report.runs) > 1:
        lines.extend(
            [
                "## 4. Multi-Variant A/B Ablation Comparison",
                "",
                "| Variant | Overrides | Baseline ms/step | Δ ms (%) | tok/s | Speedup | MFU % | Data (ms) | Fwd (ms) | Bwd (ms) | Muon (ms) | AdamW (ms) | PostStep (ms) | Launches/Step |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        b_ms = base.baseline_ms_per_step
        b_tok = base.baseline_tok_per_sec
        for idx, run in enumerate(report.runs):
            d_ms = run.baseline_ms_per_step - b_ms
            d_pct = 100.0 * d_ms / max(1e-9, b_ms)
            sp = run.baseline_tok_per_sec / max(1e-9, b_tok)
            ov_str = ", ".join(run.overrides) if run.overrides else "*(anchor)*"
            d_str = "anchor" if idx == 0 else f"{d_ms:+.2f} ({d_pct:+.1f}%)"
            mfu_s = (
                f"{run.baseline_mfu_pct:.2f}%"
                if run.baseline_mfu_pct is not None
                else "—"
            )
            fwd_ms = (
                run.phases["forward_backbone"].mean_ms
                + run.phases["forward_loss"].mean_ms
            )
            post_ms = (
                run.phases["homeostatic_audit"].mean_ms
                + run.phases["ema_belay"].mean_ms
                + run.phases["bookkeeping"].mean_ms
            )
            lnch_s = (
                f"{run.trace.total_kernel_launches_per_step:.1f}"
                if run.trace is not None
                else "—"
            )
            lines.append(
                f"| **`{run.label}`** | `{ov_str}` | {run.baseline_ms_per_step:.3f} | {d_str} | "
                f"{run.baseline_tok_per_sec:,.0f} | {sp:.3f}x | {mfu_s} | "
                f"{run.phases['data_h2d'].mean_ms:.3f} | {fwd_ms:.3f} | {run.phases['backward'].mean_ms:.3f} | "
                f"{run.muon_total_ms:.3f} | {run.phases['adamw_step'].mean_ms:.3f} | {post_ms:.3f} | {lnch_s} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def save_profile_outputs(
    report: ProfileSuiteReport,
    *,
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
) -> None:
    """Persist structured JSON and GitHub-Flavored Markdown profile digests."""
    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if markdown_path is not None:
        mp = Path(markdown_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(format_profile_markdown(report), encoding="utf-8")
