# Training Pipeline & Optimizer Sub-Phase Profiling Prep (`polyglot` vs. `nanochat`/`trio`)

This technical design note catalogs every structural execution difference discovered during static inspection of `polyglot` (`src/polyglot/optim/muon.py`, `src/polyglot/llm/trainer.py`, `src/polyglot/model/causal.py`, `src/polyglot/llm/data.py`) against `nanochat` / `trio` (`/home/th/m/trio/trio/optim.py`, `/home/th/m/trio/trio/trio.py`, `/home/th/m/trio/scripts/base_train.py`), ranks the expected GPU speedup hypotheses, and maps each hotspot onto exact sub-phase metrics in `polyglot-llm profile`.

---

## 1. Architectural & Kernel Comparison Matrix (`polyglot` vs. `nanochat`/`trio`)

| Subsystem | `polyglot` Current Implementation (`file:line`) | `nanochat` / `trio` Reference (`file:line`) | Concrete Runtime / HBM Consequence at `235M` (`96` 2D Muon matrices = `193M` params) |
| :--- | :--- | :--- | :--- |
| **Muon State Tensor Layout (`5a`, `5c`, `5d`)** | Per-parameter 2D dicts in `self.state[p]`: `96` separate 2D `momentum_buffer` (FP32), `96` `second_momentum_buffer` (FP32), and `96` `torch_drift_buf` (FP32). Rebuilds Python `buckets` dict every step (`muon.py:971-1054`) and allocates temporary 3D `torch.stack` + `unbind` + `_foreach_copy_` buffers every step (`muon.py:1111, 1133-1138, 1148-1163`). | Group-level **persistent 3D tensors** stored once: `momentum_buffer` `[K, M, N]` and `second_momentum_buffer` `[K, M, 1]` / `[K, 1, N]` (`trio/optim.py:289-297`). Zero per-step stacking or unstacking of optimizer states; only `grads` and `params` stack/copy (`trio/optim.py:305-308, 333`). | `o_bar_stack = torch.stack(t_bufs)` + `_foreach_copy_(t_bufs, unbind)` alone copies **`772 MB` in + `772 MB` out (`1.54 GB`)** of redundant FP32 HBM traffic every step, plus **`772 MB`** for `torch.stack(update_inputs)`! Persistent 3D state eliminates `>2.3 GB/step` of HBM copies and `~300` Python dict/list ops. |
| **Muon `@torch.compile` Scope (`5a..5d`)** | **Only** `_run_orthogonalizer` (`zeropower_via_polar_express` / `newtonschulz5`) is compiled via `_COMPILED_ORTHO_CACHE` (`muon.py:669`). Momentum (`5a`), NorMuon (`5d`), Subspace-Torch (`5c`), EquiMuon (`5d`), and WD/scatter (`5d`) all execute **eagerly** as dozens of separate ATen kernel launches. | `muon_step_fused` combines `Nesterov lerp_ -> BF16 Polar Express -> NorMuon variance -> Cautious WD + param sub_` into **one** graph-compilable function (`trio/optim.py:134-190`, `@torch.compile(dynamic=False, fullgraph=True)` in upstream `nanochat`; note `#@torch.compile` is commented out on `trio/optim.py:20,133` in the local `trio` sandbox). | Eager execution launches `~60-90` small elementwise/reduction kernels per step across 3 shape buckets (`(1024,1024)x64`, `(4096,1024)x16`, `(1024,4096)x16`), spilling intermediate 3D `[64, 1024, 1024]` FP32 tensors repeatedly to HBM instead of fusing into register/SMEM epilogues. |
| **Hyperparameter Scalar Passing (`5b..5e`)** | Mutates Python `float` entries `group["lr"]`, `group["weight_decay"]`, and `group["torch_carnot_c"]` every step (`muon.py:1510-1513`, `trainer.py:1948-1959`). | Pre-allocates persistent **`0-D CPU Tensor`s** (`_muon_lr_t`, `_muon_wd_t`, `_muon_momentum_t`, `_muon_beta2_t`, `_adamw_lr_t`, `_adamw_step_t`, etc.) mutated via `.fill_()` (`trio/optim.py:225-236, 258-264, 310-316`). | Passing Python `float`s (`lr`, `carnot_c`) into a full-step `@torch.compile` optimizer triggers Dynamo guard failures & recompilations whenever WSD warmup/decay or Carnot updates change scalars. `0-D CPU Tensor` inputs keep static Dynamo graphs compile-once across the entire run. |
| **Subspace-Torch Operator (`5c`)** | `apply_subspace_torch_batched` (`muon.py:690-810`) runs **eagerly in FP32**: casts `ortho_3d` (`BF16 -> FP32`), runs two FP32 `torch.bmm`s (`gram_small`, `gram_proj`), `diagonal().mean()`, convex blend, **two** full-3D FP32 `linalg.matrix_norm` calls (`pre_frob`, `post_frob`), rescaling, and `o_bar.lerp_`. | Not present in `nanochat`/`trio` (novel `polyglot` `PR-105b`/`PR-107` discovery delivering `-14.22` mnats at `235M @ 48k`). | Keeping `o_bar` accumulation in FP32 is numerically essential for `beta = 0.997` (`1 - beta = 3e-3`), **but** `gram_small` and `gram_proj` can use BF16 Tensor Core `bmm`s (`4x-8x` higher throughput than FP32/TF32 on Ada/Blackwell) inside a single `@torch.compile` graph over a persistent 3D `o_bar` tensor (eliminating `1.54 GB` stack/unbind copies + fusing norms & `lerp_`). |
| **AdamW Step (`5e`)** | Uses PyTorch C++ `torch.optim.AdamW(..., fused=all_cuda)` (`_fused_adamw_`, `muon.py:1469-1476`) across 2 groups (`adamw_decay` + `adamw_nodecay`) with Python `float` LR. | Custom per-parameter `adamw_step_fused` with `0-D CPU Tensor` hyperparams (`trio/optim.py:21-49, 238-271`). | `torch.optim.AdamW(fused=True)` is already fast multi-tensor C++/CUDA on `polyglot`! Only switching `lr` to a `0-D` tensor or folding post-step `Law-12` + `EMA Belay` into the update would improve it further. |
| **Post-Step Substrate Loops (`6a`, `6b`)** | `_apply_post_step_substrate_hooks` (`trainer.py:1246-1366`) executes **3 separate full-model FP32 multi-tensor passes** every step: (1) Law-12 Homeostatic `_foreach_mul_` (`1.81 GB` R+W), (2) Elastic Belay Pull `_foreach_lerp_` (`2.82 GB` R+W), and (3) Neocortex EMA Shadow `_foreach_lerp_` (`2.82 GB` R+W). | Not present in `nanochat`/`trio` (no EMA Moving-Belay or Law-12 Sphere-Cap WD). | **`~7.45 GB/step`** of pure memory-bandwidth-bound HBM traffic at `235M`! Because all 3 recurrences operate elementwise on the **exact same `(W_live, W_EMA)` tensor pair**, fusing `(Homeo WD + Belay Pull + EMA Update)` into a single Triton / Inductor multi-tensor kernel cuts HBM RMW traffic by **`2.6x` (`7.45 GB -> 2.82 GB`)**. |
| **Master Weight Dtype & Looped Forward (`2a`, `5a`)** | `CausalTransformer` parameters live in **`FP32`** (`trainer.py:272`), relying on `torch.amp.autocast("cuda", bf16)` (`trainer.py:1977`) and `torch.compile(raw_model, dynamic=False)` (`mode="default"`, `trainer.py:705`). | Casts `x_embedder` to `bfloat16` (`trio.py:182`), precomputes RoPE `cos, sin` in `bfloat16`, and compiles with `mode="max-autotune-no-cudagraphs"` (`base_train.py:441`). | FP32 master weights preserve 24-bit small-step accumulation (important at deep Carnot cooling `c -> 0.015`), so master weights must stay FP32 (or Kahan-compensated BF16), **but** `Muon`'s `momentum_buffer` & `torch.stack(update_inputs)` currently run in FP32 (`772 MB`) right before `zeropower_via_polar_express` downcasts `g.to(bf16)` (`muon.py:563`), and `mode="default"` skips Triton GEMM autotuning on `K`-looped repeated shapes. |
| **Readout & Cross-Entropy Loss (`2b`)** | `return_logits=False` slices `[B*T, D]` into **`loss_chunk_tokens = 2048`** chunks (`4` chunks/micro-batch at `B=8, T=1024`; `8` chunks at `B=16, T=1024`), materializing FP32 `[2048, 32768]` (`268 MB`) per chunk (`causal.py:373-410`). | Materializes full `[B, T, V]` logits in `bfloat16` -> casts `.float()` (`1.07 GB` at `8x1024`) -> `20 * tanh(logits / 20)` -> `F.cross_entropy` (`trio.py:604-619`). | `polyglot`'s chunked readout already saves `~800 MB - 1.9 GB` peak activation VRAM vs. `trio`! Increasing `loss_chunk_tokens` from `2048 -> 4096` or `8192` (tested by `--variant chunk8192:profiler.loss_chunk_tokens=8192`) tests whether larger GEMM M-tiles improve Tensor Core utilization on `[M, 1024] x [1024, 32768]`. |
| **Bit-Exact Determinism (`3a`)** | `training.deterministic: true` by default (`config.py:349`, `hardware.py:109-114`): forces `torch.use_deterministic_algorithms(True)` and `cudnn.benchmark = False` for `0-ULP` stop/resume parity. | Non-deterministic default CUDA/cuDNN/FA3 kernels (`base_train.py:138-168`). | Deterministic backward forces atomic-free workspace reductions in SDPA backward, `cross_entropy` backward, and `embedding_dense_backward` (`4` micro-batches/step). `--ablate` (`non_deterministic`) isolates the exact ms/step cost of strict `0-ULP` determinism. |
| **Dataloader Overlap & Sync Points (`1a`, `6a`, `6c`)** | Calls `_next_microbatch(stream_iter)` **at the start** of each micro-step (`trainer.py:1976`); 4-slot `_staging_events[slot].synchronize()` ring (`data.py:489, 737`); `EquiMuon` computes `_foreach_norm(muon_params)` every step (`muon.py:1076`) while `_refresh_homeostatic_norms` recomputes it every 10 steps (`trainer.py:1138, 1153`); `is_log_step` triggers **8 `.item()` syncs** including a duplicate `_compute_current_frob_norms()` right after `_sync_homeostatic_norms()` (`trainer.py:2086-2087`). | Prefetches `x, y = next(train_loader)` **immediately after** queuing `loss.backward()` while the GPU executes backward GEMMs (`base_train.py:818, 832`); 1 `.item()` sync per step (`base_train.py:918`). | Moving `_next_microbatch` prefetch right after `loss.backward()` overlaps CPU Best-Fit NumPy packing + BPE refill behind GPU backward GEMMs; sharing `EquiMuon`'s already-computed per-matrix `||W_i||_F` vector `r_vec` directly with `Law-12` homeostasis saves `906 MB` HBM reads every 10 steps; deduplicating `log_m_frob` cuts `is_log_step` syncs from `8 -> 3` (or `1` stacked D2H copy). |

---

## 2. Ranked Optimization Hypotheses to Test Against Live RTX 4090 / RTX 5090 Profiles

Once a GPU slot opens, execute:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./scripts/run_gpu_training_profile.sh
```

Use the resulting `reports/gpu_profile/profile_{47m_pr105b,110m_pr97,235m_pr107}.{json,md,trace.json.gz}` artifacts to score the following ranked hypotheses before writing custom Triton / `@torch.compile` kernels:

### Hypothesis H1 (Expected Highest Optimizer Win): Persistent 3D Muon Buffers + Full-Step `@torch.compile` with `0-D` Tensor Hyperparameters
- ** Profiler Signature**: Sum of `muon_stack_momentum` (`5a`) + `muon_subspace_torch` (`5c`) + `muon_normuon_equi_scatter` (`5d`) relative to `muon_polar_express` (`5b`), plus high kernel launch counts in `5a, 5c, 5d`.
- **Target Transformation**:
  1. Store `momentum_buffer`, `second_momentum_buffer`, and `torch_drift_buf` (`o_bar`) as **persistent 3D `[B_shape, R, C]` bucket tensors** (with transparent `state_dict()` / `load_state_dict()` unbinding/stacking so existing `.pt` checkpoints remain **100% bit-compatible**!).
  2. Replace Python `float` scalars (`lr`, `wd`, `momentum`, `beta2`, `torch_carnot_c`, `torch_step`) with `0-D` CPU tensors (`.fill_()`) and compile the entire bucket step (`momentum -> polar_express -> normuon -> BF16-Gram subspace_torch -> equimuon_scale`), leaving zero `torch.stack`/`unbind` copies on state buffers.

### Hypothesis H2 (Expected Highest Post-Step Win): Fused Single-Pass `(Law-12 Homeostatic WD + Elastic Belay Pull + Neocortex FP32 EMA)` Kernel
- **Profiler Signature**: `homeostatic_audit` (`6a`) + `ema_belay` (`6b`) ms/step and `--ablate` variant `no_ema_homeo` delta, especially at `235M` (`grad_accum_steps=4`, where optimizer + post-step runs once per `32,768` tokens) and `47M` (`grad_accum_steps=2`).
- **Target Transformation**:
  1. Reuse `EquiMuon`'s per-step `_foreach_norm` tensor directly inside `_refresh_homeostatic_norms(sync=False)` so `muon_params` norms are never scanned twice.
  2. Fuse `W_live` homeostatic decay, `W_live` elastic pull toward `W_EMA`, and `W_EMA` FP32 `lerp_` toward `W_live` into a single multi-tensor / Triton kernel (`1` HBM RMW pass over `(W_live, W_EMA)` instead of `3`).

### Hypothesis H3 (Backward Pass Ceiling Check): `training.deterministic: true` vs. `false`
- **Profiler Signature**: `--ablate` variant `non_deterministic` delta in `backward` (`3a`) and `Top-20 Kernels` (comparing deterministic SDPA backward / `nll_loss_backward` / `embedding_dense_backward` against default kernels).
- **Decision Gate**: Quantifies the exact throughput price paid for `polyglot`'s `0-ULP` bit-exact resume invariant (`AGENTS.md` §2). Note: production runs requiring `0-ULP` continuation parity keep `deterministic: true`, so any kernel optimization must preserve `deterministic: true` determinism!

### Hypothesis H4 (Readout Chunking & Looped Autotuning): `loss_chunk_tokens` (`2048` vs. `8192`) & `max-autotune-no-cudagraphs`
- **Profiler Signature**: `forward_loss` (`2b`) share of `2. Forward Pass` and `--variant chunk8192:profiler.loss_chunk_tokens=8192` delta.
- **Target Transformation**: Tune `loss_chunk_tokens` (or fuse chunked cross-entropy) if `2b` exceeds `15%` of forward+backward time, and test `torch.compile(..., mode="max-autotune-no-cudagraphs", dynamic=False)` on `K >= 2` looped backbones.

### Hypothesis H5 (CPU Pipeline Overlap & Log-Step Sync Deduplication): Post-Backward Prefetch & Single-D2H Telemetry
- **Profiler Signature**:
  1. Difference between `base` (`BOSBestFitStream`) and `--ablate` variant `synthetic_data` (`profiler.synthetic_data=true`) in `data_h2d` (`1a`) and `baseline_ms_per_step`.
  2. `trace.total_host_device_syncs_per_step` and `CPU Bubble %`.
- **Target Transformation**: Prefetch `next_x, next_y` immediately after queuing `grad_scaler.scale(scaled_loss).backward()`, increase `_staging_ring_size` from `4 -> max(8, 2 * grad_accum_steps)`, and deduplicate `is_log_step` `.item()` syncs into a single stacked D2H scalar vector transfer.


---

## 3. Empirical Multi-Scale RTX 4090 GPU Profile Results (`commits a8b6c27, f769f0e`)

Executed via `./scripts/run_gpu_training_profile.sh` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, `bf16`, `compile=True`, `deterministic=True`, `BOSBestFitStream`, instrumentation overhead `+0.16% .. +0.40%`):

### 3.1 Cross-Scale Un-Instrumented Baseline & Sub-Phase Roll-Up (`32,768 tok/step`)

| Scale (`Config`) | Baseline `ms/step` | `tok/s` | `MFU %` | Peak VRAM | Data `1a` | Forward `2a + 2b` | Backward `3a` | `Muon` `5a..5d` (`%`) | `AdamW` `5e` | Post-Step `6a..6c` | Launches / Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`47M` (`PR-105b`, `K=3`)** | **`211.59`** | **`154,868`** | **`63.99%`** | `8.48 GiB` | `0.48 ms` | `67.32 ms` (`58.15 + 9.17`) | `130.87 ms` | **`11.40 ms` (`5.4%`)** | `0.53 ms` | `1.77 ms` | `2,965` |
| **`110M` (`PR-97`, `K=3`, no Torch)** | **`562.50`** | **`58,254`** | **`63.89%`** | `9.31 GiB` | `0.09 ms` | `165.62 ms` (`153.07 + 12.55`) | `357.17 ms` | **`36.14 ms` (`6.4%`)** *(with Torch: **`46.92 ms` / `8.2%`**)* | `0.80 ms` | `4.00 ms` | `8,109` |
| **`235M` (`PR-107`, `K=2`, with Torch)** | **`863.17`** | **`37,962`** | **`65.35%`** | `13.90 GiB` | `0.08 ms` | `243.86 ms` (`227.34 + 16.52`) | `495.19 ms` | **`115.84 ms` (`13.4%`)** | `1.05 ms` | `8.46 ms` | `7,567` |

### 3.2 `235M` Flagship (`PR-107`) 13-Sub-Phase & `--ablate` Breakdown

- **Optimizer & Post-Step Breakdown (`125.35 ms/step` = `14.5%` of total step, `792` kernel launches/step)**:
  - `5a. muon_stack_momentum`: **`9.62 ms`** (`1.1%`, `144.6` launches, `13.69 ms` CPU dispatch)
  - `5b. muon_polar_express` (`ns = 8, l0 = 1e-4`): **`72.42 ms`** (`8.4%`, `230.2` launches; `ns = 5` is `47.50 ms`, `-24.92 ms`)
  - `5c. muon_subspace_torch`: **`22.54 ms`** (`2.6%`, `63.4` launches; `no_torch` saves `-20.24 ms/step` — Kineto trace confirmed `CatArrayBatchedCopy` `1.70 ms` + BF16→FP32 copy `1.35 ms` + TF32 `s1688gemm` instead of BF16 `s16816gemm` Tensor Cores!)
  - `5d. muon_normuon_equi_scatter`: **`11.26 ms`** (`1.3%`, `312.6` launches, `24.02 ms` CPU dispatch; `no_equimuon` is `-2.53 ms`)
  - `5e. adamw_step`: **`1.05 ms`** (`0.12%`, `4.0` launches — PyTorch C++ `AdamW(fused=True)` is already optimal; no custom `AdamW` kernel needed)
  - `6a. homeostatic_audit`: **`2.26 ms`** (`0.3%`, `23.4` launches — re-computes `_foreach_norm(muon_params)` already computed by `EquiMuon` in `5d`)
  - `6b. ema_belay`: **`6.18 ms`** (`0.7%`, `9.8` launches — `5` `multi_tensor_apply` passes moving `~7.45 GB/step` of FP32 HBM traffic)
- **Red Herrings Eliminated Empirically**:
  - `synthetic_data` (`BOSBestFitStream` vs. zero-cost synthetic tensors): `+0.1%` (`864.45` vs. `863.17 ms`) — zero dataloader bottleneck.
  - `loss_chunk_tokens = 8192` vs. `2048`: `-0.83 ms` (`-0.1%`) — `2048` is already near-optimal while saving `~0.8 GiB` peak VRAM.
  - `torch.compile(mode="max-autotune-no-cudagraphs")` vs. `mode="default"` on `235M` Forward+Backward: `726.47 ms` vs. `728.73 ms` (`-2.26 ms` = `-0.3%`, `0` ULP identical loss).
  - `training.deterministic: false` (`non_deterministic` ablation): `-3.85 ms` (`-1.8%`) at `47M`, `-27.26 ms` (`-4.8%`) at `110M`, and **`-11.34 ms` (`-1.3%`) at `235M`**. Because the `235M` determinism cost is only `1.3%`, `training.deterministic: true` remains the unconditional default (`0`-ULP continuation parity), with `deterministic: false` requiring an explicit YAML override.

### 3.3 Approved Deterministic Fused-Kernel Implementation Plan & Mandatory GPU Gates

1. **Persistent 3D Bucket State + `0-D` Tensor `@torch.compile(dynamic=False)` Fused `Muon / EquiMuon / BF16-Gram Subspace-Torch` (`5a + 5c + 5d`, currently `43.42 ms/step` & `521` launches at `235M`)**:
   - Store `momentum_buffer` (FP32), `second_momentum_buffer` (FP32), and `torch_drift_buf` (`o_bar`, FP32) as persistent 3D `[B_shape, R, C]` bucket tensors, transparently unbinding to 2D per-parameter dicts inside `state_dict()` and stacking inside `load_state_dict()` so all pre-existing and resumed `.pt` checkpoints remain **100% bit-compatible**.
   - Execute `Subspace-Torch` Gram projections (`o_bar_bf16 @ o_bar_bf16.mT` and `gram_hat_bf16 @ ortho_bf16`) on **BF16 Tensor Cores** while keeping `o_bar.lerp_` in FP32, pass `0-D` CPU tensor scalars (`lr_t, wd_t, momentum_t, beta2_t, carnot_c_t, step_t`) so WSD/Carnot schedules never trigger Dynamo recompiles, and use pre-allocated `baddbmm` inside `Polar Express` (`5b`).
2. **Fused Single-Pass `(Law-12 Homeostatic WD + Elastic Belay + Neocortex EMA)` + Shared `EquiMuon` `||W_i||_F` (`6a + 6b`, currently `8.43 ms/step` at `235M`)**:
   - Export `EquiMuon`'s already-computed total/per-matrix Frobenius norm directly to `LLMTrainer._refresh_homeostatic_norms` (zero duplicate norm scan) and fuse the three elementwise FP32 recurrences on `(W_live, W_EMA)` into a single compiled/multi-tensor pass (`7.45 GB -> 2.82 GB` HBM RMW traffic).
3. **Mandatory Live CUDA Acceptance Gates (`RTX 4090`, `bf16`, `compile=True`, `deterministic=True`)**:
   - **Gate 1 (`0`-ULP CUDA Stop/Resume Bit-Parity)**: Uninterrupted `0 -> 2N` vs. `0 -> N` + checkpoint save/load resume `N -> 2N` with `EquiMuon + (1-c) Trace-Norm Subspace-Torch + Homeostatic + EMA Belay + Carnot v4.3` active MUST satisfy `torch.equal` (`0` ULP) across `model_state_dict`, `live_model_state_dict`, `ema_shadow_fp32`, and `optimizer_state_dict`.
   - **Gate 2 (Matched-Seed A/B Throughput & Trajectory Equivalence)**: Re-run `polyglot-llm profile` across `47M / 110M / 235M` + matched-seed `A` (reference) vs. `B` (fused) step-by-step loss & tensor comparison.
