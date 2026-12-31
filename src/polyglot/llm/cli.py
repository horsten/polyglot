"""Rich + Typer CLI for Polyglot's Decoder-Only Causal LLM lane (`polyglot-llm`).

Subcommands:
    - `polyglot-llm train`         : Pretrain or resume a Causal LLM with `HybridMuonAdamW` + Carnot.
    - `polyglot-llm sft`           : Supervised Fine-Tuning (SFT) from a pretrained `.pt` checkpoint.
    - `polyglot-llm profile`       : Microsecond GPU/CPU pipeline & 13-sub-phase optimizer profiler.
    - `polyglot-llm evaluate`      : Head-to-head checkpoint evaluation (`val_bpb`, `CORE`, canaries, `T*`).
    - `polyglot-llm chat-eval`     : Head-to-head `ChatCORE` benchmark (`ARC`, `MMLU`, `GSM8K`, `SpellingBee`, `HumanEval`).
    - `polyglot-llm chat`          : Interactive Rich terminal chat or standalone HTTP/SSE `--web` UI.
    - `polyglot-llm report`        : Generate standalone interactive HTML/SVG & Markdown reports.
    - `polyglot-llm sample`        : Autoregressive KV-cached completion sampling from a checkpoint.
    - `polyglot-llm download-data` : Atomically download ClimbMix-400B parquet shards + `val` shard.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Annotated, Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import torch
import typer

from polyglot.hardware import (
    configure_cuda_performance,
    get_autocast_context,
    resolve_device,
)
from polyglot.llm.chat import (
    CHATCORE_ALL_TASKS,
    LLMChatEngine,
    evaluate_chatcore,
    format_model_arch_summary,
)
from polyglot.llm.chat_train import ChatOnlineTrainer
from polyglot.llm.chat_web import serve_chat_web
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import default_llm_canaries, load_llm_config, parse_token_count
from polyglot.llm.data import (
    build_fixed_eval_batches,
    discover_climbmix_shards,
    download_climbmix_shards,
)
from polyglot.llm.eval import (
    evaluate_canary_completions,
    evaluate_core_benchmark,
    evaluate_nll_and_bpb,
)
from polyglot.llm.profiler import (
    render_profile_tables,
    run_profile_suite,
    save_profile_outputs,
)
from polyglot.llm.reporting import generate_llm_reports, score_canary_completion
from polyglot.llm.sft_trainer import LLMSFTTrainer, load_llm_sft_config
from polyglot.llm.trainer import LLMTrainer, resolve_llm_tokenizer
from polyglot.storage import default_climbmix_cache_dir

app = typer.Typer(
    name="polyglot-llm",
    help="Polyglot Decoder-Only Causal LLM training, evaluation, and reporting CLI.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _require_checkpoint(path: Path) -> Path:
    if not path.is_file():
        console.print(f"[bold red]Checkpoint not found:[/bold red] {path}")
        raise typer.Exit(code=1)
    return path


@app.command("train")
def train_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to Polyglot-LLM YAML config file."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Output directory for checkpoints & metrics.jsonl."),
    ] = None,
    resume: Annotated[
        Path | None,
        typer.Option("--resume", "-r", help="Checkpoint (.pt) to resume training from."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Target device ('auto', '5090', '4090', 'cuda:0', 'cpu')."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Explicit training step horizon override."),
    ] = None,
    max_tokens: Annotated[
        str | None,
        typer.Option(
            "--max-tokens",
            help="Token-denominated horizon override (e.g. '200M', '2B', '196608000') -> auto-computes max_steps.",
        ),
    ] = None,
    total_batch_size: Annotated[
        str | None,
        typer.Option(
            "--total-batch-size",
            "-B",
            help="Superbatch tokens per optimizer step (e.g. '512k', '524288', '128k') -> auto-computes grad_accum_steps.",
        ),
    ] = None,
    device_batch_size: Annotated[
        int | None,
        typer.Option("--device-batch-size", "-b", help="Per-GPU micro-batch size in sequences."),
    ] = None,
    grad_accum_steps: Annotated[
        int | None,
        typer.Option("--grad-accum-steps", help="Explicit gradient accumulation micro-steps."),
    ] = None,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Repeatable 'section.key=value' config overrides."),
    ] = None,
    no_compile: Annotated[
        bool,
        typer.Option("--no-compile", help="Disable torch.compile."),
    ] = False,
    compile_mode: Annotated[
        str | None,
        typer.Option(
            "--compile-mode",
            help="torch.compile mode ('default', 'max-autotune-no-cudagraphs', 'max-autotune', 'reduce-overhead').",
        ),
    ] = None,
    bf16_weights: Annotated[
        bool | None,
        typer.Option(
            "--bf16-weights/--no-bf16-weights",
            help="Store all live model parameters in BF16 (no autocast) while keeping FP32 optimizer master weights & states.",
        ),
    ] = None,
    explicit_dtype: Annotated[
        bool | None,
        typer.Option(
            "--explicit-dtype/--no-explicit-dtype",
            help="Disable torch.amp.autocast and cast FP32 Linear/RMSNorm weights explicitly to BF16 in forward.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Wipe and overwrite output_dir if an existing run is present."),
    ] = False,
) -> None:
    """Train (or resume) a Decoder-Only Causal LLM with `HybridMuonAdamW`, EMA Belay & Carnot."""
    cfg = load_llm_config(config, overrides=set_overrides)
    if output_dir is not None:
        cfg.training.output_dir = str(output_dir)
    if device is not None:
        cfg.training.device = device
    if device_batch_size is not None:
        cfg.training.device_batch_size = int(device_batch_size)
    if grad_accum_steps is not None:
        cfg.training.grad_accum_steps = int(grad_accum_steps)
        if total_batch_size is None:
            cfg.training.total_batch_size = 0
    if total_batch_size is not None:
        cfg.training.total_batch_size = parse_token_count(
            total_batch_size, field_name="--total-batch-size", binary=True
        )
    if max_tokens is not None:
        cfg.training.max_tokens = parse_token_count(
            max_tokens, field_name="--max-tokens", binary=False
        )
    if max_steps is not None:
        cfg.training.max_steps = int(max_steps)
        if max_tokens is None:
            cfg.training.max_tokens = 0
    if no_compile:
        cfg.training.compile = False
    if compile_mode is not None:
        cfg.training.compile_mode = compile_mode
    if bf16_weights is not None:
        cfg.training.bf16_weights = bool(bf16_weights)
    if explicit_dtype is not None:
        cfg.training.explicit_dtype = bool(explicit_dtype)

    try:
        cfg.sync_batch_geometry()
        trainer = LLMTrainer(
            cfg,
            resume_from=resume,
            overwrite=overwrite,
            console=console,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    trainer.train()


@app.command("profile")
def profile_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to Polyglot-LLM YAML config file."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Target device ('auto', '5090', '4090', 'cuda:0', 'cpu')."),
    ] = None,
    total_batch_size: Annotated[
        str | None,
        typer.Option(
            "--total-batch-size",
            "-B",
            help="Superbatch tokens per optimizer step (e.g. '512k', '524288', '128k') -> auto-computes grad_accum_steps.",
        ),
    ] = None,
    device_batch_size: Annotated[
        int | None,
        typer.Option("--device-batch-size", "-b", help="Per-GPU micro-batch size in sequences."),
    ] = None,
    grad_accum_steps: Annotated[
        int | None,
        typer.Option("--grad-accum-steps", help="Explicit gradient accumulation micro-steps."),
    ] = None,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Repeatable 'section.key=value' config overrides."),
    ] = None,
    no_compile: Annotated[
        bool,
        typer.Option("--no-compile", help="Disable torch.compile."),
    ] = False,
    compile_mode: Annotated[
        str | None,
        typer.Option(
            "--compile-mode",
            help="torch.compile mode ('default', 'max-autotune-no-cudagraphs', 'max-autotune', 'reduce-overhead').",
        ),
    ] = None,
    bf16_weights: Annotated[
        bool | None,
        typer.Option(
            "--bf16-weights/--no-bf16-weights",
            help="Store all live model parameters in BF16 (no autocast) while keeping FP32 optimizer master weights & states.",
        ),
    ] = None,
    explicit_dtype: Annotated[
        bool | None,
        typer.Option(
            "--explicit-dtype/--no-explicit-dtype",
            help="Disable torch.amp.autocast and cast FP32 Linear/RMSNorm weights explicitly to BF16 in forward.",
        ),
    ] = None,
    synthetic_data: Annotated[
        bool,
        typer.Option(
            "--synthetic-data/--real-data",
            help="Use pre-staged synthetic random token batches instead of real BOSBestFitStream.",
        ),
    ] = False,
    warmup_steps: Annotated[
        int | None,
        typer.Option(
            "--warmup-steps",
            help="Compile & warmup steps before timing (default: 10 on CUDA, 2 on CPU).",
        ),
    ] = None,
    baseline_steps: Annotated[
        int,
        typer.Option(
            "--baseline-steps",
            help="Un-instrumented wall-clock baseline steps (0 skips baseline block).",
        ),
    ] = 10,
    profile_steps: Annotated[
        int,
        typer.Option(
            "--profile-steps",
            help="Steady-state steps for 13-sub-phase hierarchical timing.",
        ),
    ] = 25,
    trace_steps: Annotated[
        int,
        typer.Option(
            "--trace-steps",
            help="Steps for torch.profiler Top-20 kernel & launch-count capture (0 disables).",
        ),
    ] = 5,
    loss_chunk_tokens: Annotated[
        int,
        typer.Option(
            "--loss-chunk-tokens",
            help="Token chunk size for CausalTransformer chunked FP32 LM-head & CE loss.",
        ),
    ] = 2048,
    ablate: Annotated[
        bool,
        typer.Option(
            "--ablate",
            help="Run multi-variant A/B ablation sweep alongside base config.",
        ),
    ] = False,
    variants: Annotated[
        list[str] | None,
        typer.Option(
            "--variant",
            "-v",
            help="Repeatable custom A/B variant 'label:section.key=val,section2.key2=val2'.",
        ),
    ] = None,
    chrome_trace: Annotated[
        Path | None,
        typer.Option(
            "--chrome-trace",
            help="Export Chrome/Perfetto trace (.json or .json.gz) for the base run.",
        ),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Write full structured JSON profile report to path."),
    ] = None,
    markdown_out: Annotated[
        Path | None,
        typer.Option("--markdown-out", help="Write GitHub-Flavored Markdown profile report to path."),
    ] = None,
) -> None:
    """Profile isolated Causal LLM training throughput, 13 optimizer/pipeline sub-phases, and Top-20 kernels."""
    cfg = load_llm_config(config, overrides=set_overrides)
    if device is not None:
        cfg.training.device = device
    if device_batch_size is not None:
        cfg.training.device_batch_size = int(device_batch_size)
    if grad_accum_steps is not None:
        cfg.training.grad_accum_steps = int(grad_accum_steps)
        if total_batch_size is None:
            cfg.training.total_batch_size = 0
    if total_batch_size is not None:
        cfg.training.total_batch_size = parse_token_count(
            total_batch_size, field_name="--total-batch-size", binary=True
        )
    if no_compile:
        cfg.training.compile = False
    if compile_mode is not None:
        cfg.training.compile_mode = compile_mode
    if bf16_weights is not None:
        cfg.training.bf16_weights = bool(bf16_weights)
    if explicit_dtype is not None:
        cfg.training.explicit_dtype = bool(explicit_dtype)

    try:
        cfg.sync_batch_geometry()
        report = run_profile_suite(
            cfg,
            config_path=config,
            device=device,
            synthetic_data=synthetic_data,
            warmup_steps=warmup_steps,
            baseline_steps=baseline_steps,
            profile_steps=profile_steps,
            trace_steps=trace_steps,
            loss_chunk_tokens=loss_chunk_tokens,
            ablate=ablate,
            variant_specs=variants,
            chrome_trace_path=chrome_trace,
            console=console,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        console.print(f"[bold red]Profile error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    render_profile_tables(report, console=console)
    save_profile_outputs(
        report,
        json_path=json_out,
        markdown_path=markdown_out,
    )
    if json_out is not None:
        console.print(f"[green]✓ JSON Profile Report:[/green] {json_out}")
    if markdown_out is not None:
        console.print(f"[green]✓ Markdown Profile Report:[/green] {markdown_out}")
    if chrome_trace is not None and report.base.trace is not None:
        console.print(f"[green]✓ Chrome Trace:[/green] {chrome_trace}")


@app.command("evaluate")
def evaluate_cmd(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", "-k", help="Primary Causal LLM .pt checkpoint to evaluate."),
    ],
    compare: Annotated[
        list[Path] | None,
        typer.Option("--compare", help="Repeatable comparison .pt checkpoint(s) for head-to-head tables."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Evaluation device ('auto', '5090', '4090', 'cpu')."),
    ] = "auto",
    eval_modes: Annotated[
        str,
        typer.Option("--eval", help="Comma-separated evaluation suite: 'bpb,core,sample'."),
    ] = "bpb,core,sample",
    split_tokens: Annotated[
        int,
        typer.Option("--split-tokens", help="Number of deterministic VAL tokens for BPB/NLL evaluation."),
    ] = 2_097_152,
    core_max_per_task: Annotated[
        int,
        typer.Option("--core-max-per-task", help="Max examples per DCLM CORE task (-1 = full dataset)."),
    ] = -1,
    fit_temperature: Annotated[
        bool,
        typer.Option(
            "--fit-temperature/--no-fit-temperature",
            help="Fit post-hoc optimal logit temperature T* on VAL (Law 8b calibration check).",
        ),
    ] = True,
) -> None:
    """Evaluate one or more Causal LLM checkpoints head-to-head on `val_bpb`, `CORE`, and canaries."""
    ckpt_paths = [_require_checkpoint(checkpoint)]
    for cmp_p in compare or []:
        ckpt_paths.append(_require_checkpoint(cmp_p))

    requested = {part.strip().lower() for part in eval_modes.split(",") if part.strip()}
    unknown = requested - {"bpb", "core", "sample"}
    if unknown:
        console.print(
            f"[bold red]Unsupported --eval mode(s):[/bold red] {', '.join(sorted(unknown))} "
            "(expected subset of 'bpb,core,sample')."
        )
        raise typer.Exit(code=2)

    resolved_dev = resolve_device(device)
    records: list[dict[str, Any]] = []
    cached_val_batches: dict[tuple[str, int, int], Any] = {}

    for ckpt_p in ckpt_paths:
        model, cfg, meta = load_llm_checkpoint(
            ckpt_p,
            device=resolved_dev,
            include_optimizer=False,
        )
        tokenizer = resolve_llm_tokenizer(cfg, meta)
        precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision
        label = f"{ckpt_p.parent.name}/{ckpt_p.name}"
        rec: dict[str, Any] = {
            "label": label,
            "step": int(meta.get("step", 0)),
            "tokens_seen": int(meta.get("tokens_seen", 0)),
            "bpb": None,
            "nll": None,
            "ppl": None,
            "t_star": None,
            "cal_nll": None,
            "core_metric": None,
            "core_centered": {},
            "canary_pct": None,
            "samples": [],
        }

        if "bpb" in requested:
            _, val_shard = discover_climbmix_shards(
                cfg.data.data_dir,
                cfg.data.extra_data_dirs,
            )
            num_seqs = max(1, int(split_tokens) // int(cfg.data.seq_len))
            bkey = (str(val_shard), num_seqs, int(cfg.data.seq_len))
            if bkey not in cached_val_batches:
                cached_val_batches[bkey] = build_fixed_eval_batches(
                    [val_shard],
                    tokenizer,
                    num_sequences=num_seqs,
                    seq_len=cfg.data.seq_len,
                    batch_size=cfg.training.device_batch_size,
                    seed=0,
                )
            token_bytes = tokenizer.compute_token_bytes(resolved_dev)
            bpb_res = evaluate_nll_and_bpb(
                model,
                cached_val_batches[bkey],
                token_bytes,
                device=resolved_dev,
                precision=precision,  # type: ignore[arg-type]
                fit_temperature=fit_temperature,
            )
            res_dict = (
                asdict(bpb_res)
                if is_dataclass(bpb_res)
                else (dict(bpb_res) if isinstance(bpb_res, dict) else vars(bpb_res))
            )
            rec["nll"] = res_dict.get("nll", res_dict.get("val_loss", res_dict.get("loss")))
            rec["bpb"] = res_dict.get("bpb", res_dict.get("val_bpb"))
            rec["ppl"] = res_dict.get("ppl", res_dict.get("perplexity", res_dict.get("val_ppl")))
            rec["t_star"] = res_dict.get(
                "optimal_temperature",
                res_dict.get("temp_star", res_dict.get("t_star", res_dict.get("temperature"))),
            )
            rec["cal_nll"] = res_dict.get(
                "calibrated_nll",
                res_dict.get("nll_at_t_star", res_dict.get("calibrated_loss")),
            )

        if "core" in requested:
            bundle_dir = Path(cfg.data.eval_bundle_dir)
            if bundle_dir.exists():
                core_res = evaluate_core_benchmark(
                    model,
                    tokenizer,
                    bundle_dir,
                    device=resolved_dev,
                    precision=precision,  # type: ignore[arg-type]
                    max_per_task=core_max_per_task,
                )
                c_dict = (
                    asdict(core_res)
                    if is_dataclass(core_res)
                    else (dict(core_res) if isinstance(core_res, dict) else vars(core_res))
                )
                rec["core_metric"] = c_dict.get(
                    "core_metric", c_dict.get("centered_mean", c_dict.get("score"))
                )
                rec["core_v2_metric"] = c_dict.get("core_v2_metric")
                rec["core_nc_metric"] = c_dict.get("core_nc_metric", rec["core_metric"])
                rec["core_centered"] = dict(
                    c_dict.get(
                        "centered_results",
                        c_dict.get("core_centered", c_dict.get("centered", {})),
                    )
                )
            else:
                console.print(
                    f"[yellow]⚠ CORE eval_bundle_dir not found at {bundle_dir}; skipping CORE.[/yellow]"
                )

        if "sample" in requested:
            prompts = cfg.training.canary_prompts or default_llm_canaries()
            can_res = evaluate_canary_completions(
                model,
                tokenizer,
                prompts,
                max_new_tokens=cfg.training.sample_max_new_tokens,
                device=resolved_dev,
                precision=precision,  # type: ignore[arg-type]
            )
            rec["canary_pct"] = can_res.get(
                "canary_mastery_pct", can_res.get("mastery_pct")
            )
            rec["samples"] = can_res.get(
                "samples", can_res.get("results", can_res.get("completions", []))
            )

        records.append(rec)
        del model

    # 1. Summary Leaderboard Table
    summary = Table(
        title=f"Polyglot-LLM Evaluation Summary (device={resolved_dev})",
        border_style="cyan",
    )
    summary.add_column("Checkpoint", style="bold", no_wrap=True)
    summary.add_column("Step", justify="right")
    summary.add_column("Tokens", justify="right")
    if "bpb" in requested:
        summary.add_column("val_bpb", justify="right")
        if len(records) > 1:
            summary.add_column("Δ bpb vs #1", justify="right")
        summary.add_column("val_loss (PPL)", justify="right")
        if fit_temperature:
            summary.add_column("T* (Cal NLL)", justify="right")
    if "core" in requested:
        summary.add_column("COREv2", justify="right")
        summary.add_column("COREnc", justify="right")
    if "sample" in requested:
        summary.add_column("Canary %", justify="right")

    anchor_bpb = records[0]["bpb"]
    for idx, r in enumerate(records):
        row = [
            r["label"],
            f"{r['step']:,}",
            f"{r['tokens_seen'] / 1e6:,.1f}M" if r["tokens_seen"] else "—",
        ]
        if "bpb" in requested:
            row.append(f"{r['bpb']:.5f}" if r["bpb"] is not None else "—")
            if len(records) > 1:
                if idx == 0 or r["bpb"] is None or anchor_bpb is None:
                    row.append("anchor" if idx == 0 else "—")
                else:
                    d = float(r["bpb"]) - float(anchor_bpb)
                    col = "green" if d < -1e-4 else ("red" if d > 1e-4 else "dim")
                    row.append(f"[{col}]{d:+.5f}[/{col}]")
            if r["nll"] is not None:
                ppl_s = f" ({r['ppl']:.2f})" if r["ppl"] is not None else ""
                row.append(f"{r['nll']:.5f}{ppl_s}")
            else:
                row.append("—")
            if fit_temperature:
                if r["t_star"] is not None:
                    cal_s = f" ({r['cal_nll']:.5f})" if r["cal_nll"] is not None else ""
                    row.append(f"{r['t_star']:.3f}{cal_s}")
                else:
                    row.append("—")
        if "core" in requested:
            v2_val = r.get("core_v2_metric")
            nc_val = r.get("core_nc_metric", r.get("core_metric"))
            row.append(f"{v2_val:.4f}" if v2_val is not None else "—")
            row.append(f"{nc_val:.4f}" if nc_val is not None else "—")
        if "sample" in requested:
            row.append(
                f"{r['canary_pct']:.1f}%" if r["canary_pct"] is not None else "—"
            )
        summary.add_row(*row)
    console.print(summary)

    # 2. DCLM CORE Task Breakdown Table
    all_core_tasks = sorted({k for r in records for k in r["core_centered"].keys()})
    if all_core_tasks:
        core_tbl = Table(
            title="DCLM 22-Task CORE Centered Accuracy Head-to-Head",
            border_style="magenta",
        )
        core_tbl.add_column("Task", style="bold", no_wrap=True)
        for r in records:
            core_tbl.add_column(r["label"], justify="right")
        for tname in all_core_tasks:
            vals = [r["core_centered"].get(tname) for r in records]
            finite = [float(v) for v in vals if v is not None]
            best_v = max(finite) if len(finite) > 1 else None
            cells = []
            for v in vals:
                if v is None:
                    cells.append("—")
                elif best_v is not None and abs(float(v) - best_v) < 1e-9:
                    cells.append(f"[bold green]{float(v):.4f}[/bold green]")
                else:
                    cells.append(f"{float(v):.4f}")
            core_tbl.add_row(tname, *cells)
        console.print(core_tbl)

    # 3. Side-by-Side Canary Completions Table
    if "sample" in requested and any(r["samples"] for r in records):
        can_tbl = Table(
            title="Raw Base-Model Canary Completions",
            border_style="green",
        )
        can_tbl.add_column("ID", style="bold", no_wrap=True)
        can_tbl.add_column("Prompt")
        for r in records:
            can_tbl.add_column(r["label"])
        base_samples = next((r["samples"] for r in records if r["samples"]), [])
        if isinstance(base_samples, list):
            for idx, item in enumerate(base_samples):
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("id", f"p_{idx:02d}"))
                ptxt = str(item.get("prompt", ""))
                cells = []
                for r in records:
                    r_list = r["samples"] if isinstance(r["samples"], list) else []
                    match_item = (
                        r_list[idx]
                        if idx < len(r_list) and isinstance(r_list[idx], dict)
                        else {}
                    )
                    comp = str(
                        match_item.get(
                            "completion", match_item.get("output", "")
                        )
                    )
                    passed = match_item.get("passed")
                    if passed is None:
                        passed = score_canary_completion(
                            comp, item.get("expected", [])
                        )
                    mark = "[green]✓[/green]" if passed else "[yellow]✗[/yellow]"
                    cells.append(f"{mark} {comp}")
                can_tbl.add_row(pid, ptxt, *cells)
            console.print(can_tbl)


@app.command("report")
def report_cmd(
    run_dirs: Annotated[
        list[Path] | None,
        typer.Argument(help="Optional explicit LLM run directories (defaults to scanning --root)."),
    ] = None,
    root: Annotated[
        Path,
        typer.Option("--root", help="Root directory containing LLM run subfolders."),
    ] = Path("checkpoints_llm"),
    html: Annotated[
        Path,
        typer.Option("--html", help="Output path for standalone interactive HTML dashboard."),
    ] = Path("reports/llm_comparison.html"),
    markdown: Annotated[
        Path,
        typer.Option("--markdown", help="Output path for GitHub-Flavored Markdown report."),
    ] = Path("reports/llm_comparison.md"),
    backfill_core: Annotated[
        bool,
        typer.Option(
            "--backfill-core/--no-backfill-core",
            help="Evaluate & cache missing COREv2 + COREnc scores on saved best.pt / latest.pt checkpoints.",
        ),
    ] = False,
    backfill_archived_steps: Annotated[
        bool,
        typer.Option(
            "--backfill-archived-steps/--no-backfill-archived-steps",
            help="When --backfill-core is set, also backfill local & archived step_XXXXXX.pt checkpoints.",
        ),
    ] = False,
    include_sft_backfill: Annotated[
        bool,
        typer.Option(
            "--include-sft-backfill/--no-include-sft-backfill",
            help="When --backfill-core is set, also evaluate Base COREv2/COREnc on sft_* checkpoints.",
        ),
    ] = False,
    device: Annotated[
        str,
        typer.Option(
            "--device",
            "-d",
            help="Device for --backfill-core checkpoint evaluations ('cpu', '4090', '5090', 'cuda:0', etc.).",
        ),
    ] = "cpu",
    core_max_per_task: Annotated[
        int,
        typer.Option("--core-max-per-task", help="Max items per DCLM CORE task during --backfill-core."),
    ] = 250,
    archive_dir: Annotated[
        Path | None,
        typer.Option(
            "--archive-dir",
            help="Override external archived step_XXXXXX.pt root (defaults to storage.library_dir/checkpoints_llm).",
        ),
    ] = None,
    eval_bundle_dir: Annotated[
        Path | None,
        typer.Option(
            "--eval-bundle-dir",
            help="Override DCLM 22-task eval_bundle directory (defaults to storage.eval_bundle_dir).",
        ),
    ] = None,
) -> None:
    """Generate standalone interactive HTML/SVG and Markdown comparison reports across LLM runs."""
    bundle = generate_llm_reports(
        run_dirs if run_dirs else None,
        root=root,
        html_path=html,
        markdown_path=markdown,
        backfill_core=backfill_core,
        backfill_archived_steps=backfill_archived_steps,
        device=device,
        core_max_per_task=core_max_per_task,
        archive_dir=archive_dir,
        eval_bundle_dir=eval_bundle_dir,
        include_sft_backfill=include_sft_backfill,
        progress_log=(lambda msg: console.print(msg)) if backfill_core else None,
    )
    tbl = Table(
        title=f"Polyglot-LLM Report Summary ({len(bundle.runs)} run(s), {len(bundle.prompts)} canaries)",
        border_style="green",
    )
    tbl.add_column("Run", style="bold", no_wrap=True)
    tbl.add_column("Progress", justify="right")
    tbl.add_column("Best val_bpb", justify="right")
    tbl.add_column("Best val_loss", justify="right")
    tbl.add_column("Best COREv2", justify="right")
    tbl.add_column("Best COREnc", justify="right")
    tbl.add_column("Best Canary %", justify="right")
    for r in bundle.runs:
        tbl.add_row(
            r.name,
            f"{r.latest_step:,}/{r.max_steps:,}",
            f"{r.best_val_bpb:.4f}" if r.best_val_bpb is not None else "—",
            f"{r.best_val_loss:.4f}" if r.best_val_loss is not None else "—",
            f"{r.best_core_v2_metric:.4f}" if r.best_core_v2_metric is not None else "—",
            f"{r.best_core_metric:.4f}" if r.best_core_metric is not None else "—",
            f"{r.best_canary_pct:.1f}%" if r.best_canary_pct is not None else "—",
        )
    console.print(tbl)
    console.print(
        f"[green]✓ HTML Dashboard:[/green] {html}\n"
        f"[green]✓ Markdown Report:[/green] {markdown}"
    )


@app.command("sample")
def sample_cmd(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", "-k", help="Trained Causal LLM .pt checkpoint."),
    ],
    prompt: Annotated[
        list[str] | None,
        typer.Option(
            "--prompt",
            "-p",
            help="Repeatable prompt string(s); defaults to configs/llm_canaries.yaml.",
        ),
    ] = None,
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", help="Maximum tokens to generate per prompt."),
    ] = 48,
    temperature: Annotated[
        float,
        typer.Option("--temperature", help="Sampling temperature (0.0 = greedy argmax)."),
    ] = 0.0,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-k sampling cutoff when temperature > 0."),
    ] = 40,
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Inference device ('auto', '5090', '4090', 'cpu')."),
    ] = "auto",
) -> None:
    """Autoregressively sample completions from a trained Causal LLM checkpoint."""
    ckpt_path = _require_checkpoint(checkpoint)
    resolved_dev = resolve_device(device)
    model, cfg, meta = load_llm_checkpoint(
        ckpt_path,
        device=resolved_dev,
        include_optimizer=False,
    )
    tokenizer = resolve_llm_tokenizer(cfg, meta)
    precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision

    if prompt:
        prompts_list = [{"id": f"prompt_{i:02d}", "prompt": p} for i, p in enumerate(prompt)]
    else:
        prompts_list = default_llm_canaries()

    encoded_prompts = [
        tokenizer.encode(str(item["prompt"]), prepend_bos=True)
        for item in prompts_list
    ]
    eff_top_k = top_k if top_k > 0 else None
    with get_autocast_context(resolved_dev, precision):  # type: ignore[arg-type]
        generated_seqs = model.generate_batch(
            encoded_prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=eff_top_k,
            eos_id=tokenizer.bos_token_id,
        )

    for item, prompt_ids, full_ids in zip(
        prompts_list, encoded_prompts, generated_seqs, strict=True
    ):
        new_ids = full_ids[len(prompt_ids) :]
        completion = tokenizer.decode(new_ids)
        console.print(
            Panel(
                f"[bold cyan]{item['prompt']}[/bold cyan][yellow]{completion}[/yellow]",
                title=f"{ckpt_path.parent.name}/{ckpt_path.name} (step={meta.get('step', 0):,} | T={temperature:g})",
                subtitle=f"id={item['id']} | +{len(new_ids)} tokens",
                border_style="green",
            )
        )


@app.command("download-data")
def download_data_cmd(
    num_shards: Annotated[
        int,
        typer.Option("--num-shards", "-n", help="Number of ClimbMix training shards to ensure present."),
    ] = 20,
    target_dir: Annotated[
        Path | None,
        typer.Option(
            "--target-dir",
            help="Target directory for downloaded ClimbMix parquet shards (defaults to storage library/cache).",
        ),
    ] = None,
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", help="Number of parallel HTTP download workers."),
    ] = 4,
) -> None:
    """Download ClimbMix-400B training parquet shards (`0..N-1`) plus pinned `VAL` shard (`06542`)."""
    resolved_target = target_dir if target_dir is not None else Path(default_climbmix_cache_dir())
    console.print(
        f"[cyan]Ensuring {num_shards} ClimbMix train shard(s) + pinned VAL shard in[/cyan] [bold]{resolved_target}[/bold]..."
    )
    paths = download_climbmix_shards(
        num_shards,
        resolved_target,
        include_val_shard=True,
        num_workers=workers,
    )
    console.print(
        f"[bold green]✓ Ready:[/bold green] {len(paths)} ClimbMix parquet shard(s) available in {resolved_target}."
    )


def _default_chat_device_spec() -> str:
    """Default interactive chat to secondary RTX 4090 when visible, keeping RTX 5090 free."""
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            if "4090" in torch.cuda.get_device_name(idx).lower():
                return "4090"
    return "auto"


@app.command("sft")
def sft_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to SFT YAML preset (e.g. configs/sft_chat_quick.yaml)."),
    ] = None,
    base: Annotated[
        Path | None,
        typer.Option("--base", "-b", help="Pretrained base Causal LLM .pt checkpoint to fine-tune."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Output directory for SFT checkpoints & metrics.jsonl."),
    ] = None,
    resume: Annotated[
        Path | None,
        typer.Option("--resume", "-r", help="SFT checkpoint (.pt) to resume fine-tuning from."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Target device ('auto', '5090', '4090', 'cuda:0', 'cpu')."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Explicit SFT step budget (-1 = 1 full epoch over mixture)."),
    ] = None,
    total_batch_size: Annotated[
        str | None,
        typer.Option(
            "--total-batch-size",
            "-B",
            help="Superbatch packed tokens per optimizer step (e.g. '512k', '128k') -> auto-computes grad_accum_steps.",
        ),
    ] = None,
    device_batch_size: Annotated[
        int | None,
        typer.Option("--device-batch-size", "-b", help="Per-GPU micro-batch size in sequences."),
    ] = None,
    grad_accum_steps: Annotated[
        int | None,
        typer.Option("--grad-accum-steps", help="Explicit gradient accumulation micro-steps."),
    ] = None,
    lr_frac: Annotated[
        float | None,
        typer.Option("--lr-frac", help="Initial LR fraction multiplying base pretrained Muon/AdamW LRs."),
    ] = None,
    warmstart_optim: Annotated[
        bool | None,
        typer.Option(
            "--warmstart-optim/--no-warmstart-optim",
            help="Warm-start optimizer momentum buffers from base checkpoint while resetting LRs.",
        ),
    ] = None,
    seamless: Annotated[
        bool | None,
        typer.Option(
            "--seamless/--no-seamless",
            help="Horizon-free continuous seamless SFT (restores W_live, W_EMA, optimizer state, Law-12 caps & Carnot).",
        ),
    ] = None,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Repeatable 'section.key=value' or 'key=value' SFT overrides."),
    ] = None,
    no_compile: Annotated[
        bool,
        typer.Option("--no-compile", help="Disable torch.compile."),
    ] = False,
    compile_mode: Annotated[
        str | None,
        typer.Option(
            "--compile-mode",
            help="torch.compile mode ('default', 'max-autotune-no-cudagraphs', 'max-autotune', 'reduce-overhead').",
        ),
    ] = None,
    bf16_weights: Annotated[
        bool | None,
        typer.Option(
            "--bf16-weights/--no-bf16-weights",
            help="Store all live model parameters in BF16 (no autocast) while keeping FP32 optimizer master weights & states.",
        ),
    ] = None,
    explicit_dtype: Annotated[
        bool | None,
        typer.Option(
            "--explicit-dtype/--no-explicit-dtype",
            help="Disable torch.amp.autocast and cast FP32 Linear/RMSNorm weights explicitly to BF16 in forward.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Wipe and overwrite output_dir if an existing run is present."),
    ] = False,
) -> None:
    """Supervised Fine-Tuning (SFT) of a pretrained Causal LLM on conversational & tool-use mixtures."""
    sft_cfg = load_llm_sft_config(config, overrides=set_overrides)
    if base is not None:
        sft_cfg.training.base_checkpoint = str(base)
    if output_dir is not None:
        sft_cfg.training.output_dir = str(output_dir)
    if device is not None:
        sft_cfg.training.device = device
    if device_batch_size is not None:
        sft_cfg.training.device_batch_size = int(device_batch_size)
    if grad_accum_steps is not None:
        sft_cfg.training.grad_accum_steps = int(grad_accum_steps)
        if total_batch_size is None:
            sft_cfg.training.total_batch_size = 0
    if total_batch_size is not None:
        sft_cfg.training.total_batch_size = parse_token_count(
            total_batch_size, field_name="--total-batch-size", binary=True
        )
    if max_steps is not None:
        sft_cfg.training.max_steps = int(max_steps)
    if lr_frac is not None:
        sft_cfg.optim.init_lr_frac = float(lr_frac)
    if warmstart_optim is not None:
        sft_cfg.optim.warmstart_optimizer = bool(warmstart_optim)
    if seamless is not None:
        was_seamless = bool(sft_cfg.training.seamless)
        sft_cfg.training.seamless = bool(seamless)
        if seamless and not was_seamless:
            raw_ov_keys = {
                item.split("=", 1)[0].strip().split(".")[-1]
                for item in (set_overrides or [])
                if "=" in item
            }
            if (
                "muon_subspace_torch" not in raw_ov_keys
                and sft_cfg.optim.muon_subspace_torch is False
            ):
                sft_cfg.optim.muon_subspace_torch = None
            if (
                "ema_shadow_decay" not in raw_ov_keys
                and sft_cfg.training.ema_shadow_decay == 0.995
            ):
                sft_cfg.training.ema_shadow_decay = None
    if no_compile:
        sft_cfg.training.compile = False

    try:
        trainer = LLMSFTTrainer(
            sft_cfg,
            resume_from=resume,
            overwrite=overwrite,
            console=console,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    trainer.train()


@app.command("chat-eval")
def chat_eval_cmd(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", "-k", help="Primary SFT/Chat Causal LLM .pt checkpoint to evaluate."),
    ],
    compare: Annotated[
        list[Path] | None,
        typer.Option("--compare", help="Repeatable comparison .pt checkpoint(s) for head-to-head tables."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Evaluation device ('auto', '5090', '4090', 'cpu')."),
    ] = "auto",
    tasks: Annotated[
        str,
        typer.Option(
            "--tasks",
            help="Comma-separated ChatCORE tasks ('ARC-Easy,ARC-Challenge,MMLU,GSM8K,SpellingBee,HumanEval').",
        ),
    ] = ",".join(CHATCORE_ALL_TASKS),
    max_cat: Annotated[
        int,
        typer.Option("--max-cat", help="Max problems per categorical task (-1 = full test split)."),
    ] = -1,
    max_gen: Annotated[
        int,
        typer.Option("--max-gen", help="Max problems per generative task (64 default; -1 = full)."),
    ] = 64,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Batch size for categorical logit evaluation."),
    ] = 16,
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", help="Max generated tokens per generative benchmark problem."),
    ] = 512,
    temperature: Annotated[
        float,
        typer.Option("--temperature", help="Sampling temperature for generative benchmarks (0.0 = greedy)."),
    ] = 0.0,
) -> None:
    """Evaluate one or more Chat/SFT checkpoints head-to-head on `ChatCORE`."""
    ckpt_paths = [_require_checkpoint(checkpoint)]
    for cmp_p in compare or []:
        ckpt_paths.append(_require_checkpoint(cmp_p))

    selected_tasks = [t.strip() for t in tasks.split(",") if t.strip()]
    if not selected_tasks:
        console.print("[bold red]Error:[/bold red] --tasks must specify at least one task.")
        raise typer.Exit(code=2)

    resolved_dev = resolve_device(device)
    records: list[dict[str, Any]] = []

    for ckpt_p in ckpt_paths:
        model, cfg, meta = load_llm_checkpoint(
            ckpt_p,
            device=resolved_dev,
            include_optimizer=False,
        )
        tokenizer = resolve_llm_tokenizer(cfg, meta)
        precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision
        label = f"{ckpt_p.parent.name}/{ckpt_p.name}"
        console.print(f"[cyan]Evaluating ChatCORE on[/cyan] [bold]{label}[/bold] ({resolved_dev})...")

        def _on_task_done(t_name: str, acc: float, n_pass: int, n_tot: int) -> None:
            console.print(f"  [dim]•[/dim] {t_name:<14s}: {100.0 * acc:6.2f}% ({n_pass}/{n_tot})")

        cc_res = evaluate_chatcore(
            model,
            tokenizer,
            tasks=selected_tasks,
            device=resolved_dev,
            precision=precision,  # type: ignore[arg-type]
            batch_size=batch_size,
            max_cat=max_cat,
            max_gen=max_gen,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            sft_cache_dir=cfg.data.sft_cache_dir,
            progress_callback=_on_task_done,
        )
        records.append(
            {
                "label": label,
                "step": int(meta.get("step", 0)),
                "res": cc_res,
            }
        )
        del model

    summary = Table(
        title=f"Polyglot-LLM ChatCORE Summary (device={resolved_dev}, max_cat={max_cat}, max_gen={max_gen})",
        border_style="cyan",
    )
    summary.add_column("Checkpoint", style="bold", no_wrap=True)
    summary.add_column("Step", justify="right")
    summary.add_column("ChatCORE", justify="right")
    if len(records) > 1:
        summary.add_column("Δ vs #1", justify="right")
    summary.add_column("ChatCORE_cat", justify="right")
    summary.add_column("Time", justify="right")

    anchor_cc = float(records[0]["res"].chatcore)
    for idx, rec in enumerate(records):
        res = rec["res"]
        row = [
            rec["label"],
            f"{rec['step']:,}",
            f"{res.chatcore:.4f}",
        ]
        if len(records) > 1:
            if idx == 0:
                row.append("anchor")
            else:
                delta = float(res.chatcore) - anchor_cc
                col = "green" if delta > 1e-4 else ("red" if delta < -1e-4 else "dim")
                row.append(f"[{col}]{delta:+.4f}[/{col}]")
        row.append(f"{res.chatcore_cat:.4f}" if res.chatcore_cat is not None else "—")
        row.append(f"{res.elapsed_sec:.1f}s")
        summary.add_row(*row)
    console.print(summary)

    breakdown = Table(
        title="ChatCORE Per-Task Accuracy (Raw % / Centered)",
        border_style="magenta",
    )
    breakdown.add_column("Task", style="bold", no_wrap=True)
    breakdown.add_column("Baseline", justify="right")
    for rec in records:
        breakdown.add_column(rec["label"], justify="right")

    for t_name in selected_tasks:
        base_acc = records[0]["res"].baselines.get(t_name, 0.0)
        vals = [rec["res"].centered_results.get(t_name) for rec in records]
        finite = [float(v) for v in vals if v is not None]
        best_v = max(finite) if len(finite) > 1 else None
        cells: list[str] = []
        for rec in records:
            raw_v = rec["res"].results.get(t_name)
            cent_v = rec["res"].centered_results.get(t_name)
            n_p, n_t = rec["res"].counts.get(t_name, (0, 0))
            if raw_v is None or cent_v is None:
                cells.append("—")
                continue
            txt = f"{100.0 * raw_v:5.1f}% ({cent_v:+.3f}) [{n_p}/{n_t}]"
            if best_v is not None and abs(float(cent_v) - best_v) < 1e-9:
                cells.append(f"[bold green]{txt}[/bold green]")
            else:
                cells.append(txt)
        breakdown.add_row(t_name, f"{100.0 * base_acc:.0f}%", *cells)
    console.print(breakdown)


def _stream_terminal_turn(
    engine: LLMChatEngine,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    top_k: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Stream one assistant turn to the Rich console with inline calculator badges."""
    console.print("[bold green]Polyglot:[/bold green] ", end="")
    done_evt: dict[str, Any] = {}
    pending_expr = ""
    for evt in engine.stream_reply(
        messages,
        temperature=temperature,
        top_k=(top_k if top_k > 0 else None),
        max_new_tokens=max_new_tokens,
    ):
        kind = evt["kind"]
        if kind == "text":
            console.print(evt["text"], end="", markup=False, highlight=False)
        elif kind == "python_expr":
            pending_expr = str(evt["text"])
        elif kind == "python_output":
            console.print(
                f" [bold emerald3][calc: {pending_expr} = {evt['text']}][/bold emerald3] ",
                end="",
            )
            pending_expr = ""
        elif kind == "done":
            done_evt = evt
            if pending_expr:
                console.print(
                    f" [yellow][calc: {pending_expr} (rejected)][/yellow] ",
                    end="",
                )
    console.print()
    toks = int(done_evt.get("tokens", 0))
    tps = float(done_evt.get("tok_per_sec", 0.0))
    ctx_toks = int(done_evt.get("context_tokens", 0))
    console.print(
        f"[dim]  ↳ {toks} tok | {tps:.1f} tok/s | ctx {ctx_toks}/{engine.max_seq_len}[/dim]"
    )
    return done_evt


@app.command("chat")
def chat_cmd(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", "-k", help="Trained SFT/Chat Causal LLM .pt checkpoint."),
    ],
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            help="Optional frozen baseline .pt checkpoint for Dual-Stream A/B comparison (auto-discovered when -k is inside <run>_interactive/).",
        ),
    ] = None,
    hot_snapshot: Annotated[
        Path | None,
        typer.Option(
            "--hot-snapshot",
            help="Optional hot interactive .pt snapshot to load in-place on top of -k at startup (freezing -k as Original Baseline).",
        ),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            "-d",
            help="Inference device (defaults to '4090' when RTX 4090 is visible, else 'auto').",
        ),
    ] = None,
    temperature: Annotated[
        float,
        typer.Option("--temperature", "-t", help="Sampling temperature (0.0 = greedy)."),
    ] = 0.6,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-k sampling cutoff (0 = full vocabulary)."),
    ] = 50,
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", help="Maximum new tokens per assistant turn."),
    ] = 512,
    system: Annotated[
        str | None,
        typer.Option("--system", help="Optional system prompt prepended to conversation."),
    ] = None,
    prompt: Annotated[
        str | None,
        typer.Option("--prompt", "-p", help="Run a single-turn prompt, stream the reply, and exit."),
    ] = None,
    web: Annotated[
        bool,
        typer.Option("--web", help="Launch standalone dark-mode HTTP + SSE web chat app."),
    ] = False,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for --web server."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="Bind port for --web server."),
    ] = 8000,
    train_log: Annotated[
        Path | None,
        typer.Option(
            "--train-log",
            help="Optional path to append-only online training JSONL ledger (defaults to <run>_interactive/online_train_log.jsonl).",
        ),
    ] = None,
) -> None:
    """Interactive terminal chat (or `--web` HTTP/SSE chat app) with live Python calculator tool."""
    ckpt_path = _require_checkpoint(checkpoint)
    baseline_path = _require_checkpoint(baseline) if baseline is not None else None
    hot_path = _require_checkpoint(hot_snapshot) if hot_snapshot is not None else None
    dev_spec = device if device is not None else _default_chat_device_spec()
    resolved_dev = resolve_device(dev_spec)
    configure_cuda_performance(resolved_dev)

    model, cfg, meta = load_llm_checkpoint(
        ckpt_path,
        device=resolved_dev,
        include_optimizer=False,
    )
    tokenizer = resolve_llm_tokenizer(cfg, meta)
    precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision
    engine = LLMChatEngine(
        model,
        tokenizer,
        device=resolved_dev,
        precision=precision,  # type: ignore[arg-type]
    )

    total_params = model.count_parameters()
    arch_summary = format_model_arch_summary(cfg.model, total_params=total_params)
    ckpt_label = f"{ckpt_path.parent.name}/{ckpt_path.name}"
    ckpt_step = int(meta.get("step", 0))

    if web:
        url = f"http://{host}:{port}"
        eff_log_hint = (
            str(train_log)
            if train_log is not None
            else str(
                ckpt_path.parent.parent
                / (
                    ckpt_path.parent.name
                    if ckpt_path.parent.name.endswith("_interactive")
                    else f"{ckpt_path.parent.name}_interactive"
                )
                / "online_train_log.jsonl"
            )
        )
        extra_lines = ""
        if baseline_path is not None:
            extra_lines += f"[bold cyan]Baseline:[/bold cyan] {baseline_path.parent.name}/{baseline_path.name}\n"
        if hot_path is not None:
            extra_lines += f"[bold cyan]Hot Snapshot:[/bold cyan] {hot_path.parent.name}/{hot_path.name}\n"
        console.print(
            Panel(
                f"[bold cyan]Model:[/bold cyan] {ckpt_label} ({arch_summary}, step={ckpt_step:,})\n"
                f"{extra_lines}"
                f"[bold cyan]Device:[/bold cyan] {resolved_dev} ({precision}) | max_seq_len={engine.max_seq_len}\n"
                f"[bold cyan]Train Log:[/bold cyan] {eff_log_hint}\n"
                f"[bold green]Web UI:[/bold green] {url}  (Press Ctrl+C to stop)",
                title="Polyglot-LLM Web Chat Server",
                border_style="cyan",
            )
        )
        serve_chat_web(
            engine,
            host=host,
            port=port,
            checkpoint_path=ckpt_path,
            baseline_checkpoint_path=baseline_path,
            hot_snapshot_path=hot_path,
            train_log_path=train_log,
            model_info={
                "checkpoint": ckpt_label,
                "arch_summary": arch_summary,
                "max_seq_len": engine.max_seq_len,
                "step": ckpt_step,
                "device": str(resolved_dev),
                "precision": precision,
                "default_temperature": temperature,
                "default_top_k": top_k,
                "default_max_new_tokens": max_new_tokens,
                "default_system": system or "",
            },
        )
        return

    if hot_path is not None:
        cli_trainer = ChatOnlineTrainer(
            engine,
            checkpoint_path=ckpt_path,
            baseline_checkpoint_path=baseline_path,
            train_log_path=train_log,
            initial_step=ckpt_step,
        )
        cli_trainer.load_hot_snapshot(hot_path, allow_external_path=True)
        ckpt_label = cli_trainer.active_checkpoint_label or ckpt_label
        ckpt_step = int(cli_trainer.checkpoint_step)

    cur_temp = float(temperature)
    cur_top_k = int(top_k)
    cur_max_new = int(max_new_tokens)
    cur_system = (system or "").strip()

    def _build_messages(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if cur_system:
            return [{"role": "system", "content": cur_system}, *history]
        return list(history)

    if prompt is not None:
        single_history: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        _stream_terminal_turn(
            engine,
            _build_messages(single_history),
            temperature=cur_temp,
            top_k=cur_top_k,
            max_new_tokens=cur_max_new,
        )
        return

    console.print(
        Panel(
            f"[bold]{ckpt_label}[/bold] · {arch_summary} · step={ckpt_step:,} · {resolved_dev} ({precision})\n"
            f"[dim]Settings: T={cur_temp:g}, top_k={cur_top_k}, max_new_tokens={cur_max_new} | "
            f"Commands: /clear /system /temp /topk /max /retry /help /quit[/dim]",
            title="Polyglot-LLM Interactive Chat",
            border_style="cyan",
        )
    )

    history: list[dict[str, Any]] = []
    while True:
        try:
            user_in = console.input("[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session closed.[/dim]")
            break

        if not user_in:
            continue

        if user_in.startswith("/"):
            cmd_parts = user_in.split(maxsplit=1)
            cmd = cmd_parts[0].lower()
            arg = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""

            if cmd in ("/quit", "/exit", "/q"):
                console.print("[dim]Goodbye![/dim]")
                break
            if cmd == "/clear":
                history.clear()
                console.print("[green]✓ Cleared conversation history.[/green]")
                continue
            if cmd == "/help":
                console.print(
                    "[cyan]/clear[/cyan] reset chat · [cyan]/system <txt|clear>[/cyan] set system prompt · "
                    "[cyan]/temp <float>[/cyan] temperature · [cyan]/topk <int>[/cyan] top-k · "
                    "[cyan]/max <int>[/cyan] max tokens · [cyan]/retry[/cyan] regenerate · [cyan]/quit[/cyan] exit\n"
                    f"[dim]Current: T={cur_temp:g}, top_k={cur_top_k}, max={cur_max_new}, system={cur_system!r}[/dim]"
                )
                continue
            if cmd == "/system":
                if not arg:
                    console.print(f"[dim]Current system prompt:[/dim] {cur_system!r}")
                elif arg.lower() == "clear":
                    cur_system = ""
                    console.print("[green]✓ Cleared system prompt.[/green]")
                else:
                    cur_system = arg
                    console.print(f"[green]✓ Updated system prompt:[/green] {cur_system!r}")
                continue
            if cmd == "/temp":
                try:
                    cur_temp = max(0.0, float(arg))
                    console.print(f"[green]✓ Temperature = {cur_temp:g}[/green]")
                except ValueError:
                    console.print("[yellow]Usage: /temp <float >= 0>[/yellow]")
                continue
            if cmd == "/topk":
                try:
                    cur_top_k = max(0, int(arg))
                    console.print(f"[green]✓ Top-K = {cur_top_k}[/green]")
                except ValueError:
                    console.print("[yellow]Usage: /topk <int >= 0>[/yellow]")
                continue
            if cmd == "/max":
                try:
                    cur_max_new = max(1, min(engine.max_seq_len, int(arg)))
                    console.print(f"[green]✓ Max new tokens = {cur_max_new}[/green]")
                except ValueError:
                    console.print("[yellow]Usage: /max <int >= 1>[/yellow]")
                continue
            if cmd == "/retry":
                if len(history) >= 2 and history[-1]["role"] == "assistant":
                    history.pop()
                    done_evt = _stream_terminal_turn(
                        engine,
                        _build_messages(history),
                        temperature=cur_temp,
                        top_k=cur_top_k,
                        max_new_tokens=cur_max_new,
                    )
                    parts = done_evt.get("parts") or []
                    has_tool = any(p.get("type") != "text" for p in parts)
                    history.append(
                        {
                            "role": "assistant",
                            "content": parts if has_tool else str(done_evt.get("text", "")),
                        }
                    )
                else:
                    console.print("[yellow]Nothing to retry yet.[/yellow]")
                continue

            console.print(f"[yellow]Unknown command {cmd!r}; type /help for commands.[/yellow]")
            continue

        history.append({"role": "user", "content": user_in})
        try:
            done_evt = _stream_terminal_turn(
                engine,
                _build_messages(history),
                temperature=cur_temp,
                top_k=cur_top_k,
                max_new_tokens=cur_max_new,
            )
            parts = done_evt.get("parts") or []
            has_tool = any(p.get("type") != "text" for p in parts)
            history.append(
                {
                    "role": "assistant",
                    "content": parts if has_tool else str(done_evt.get("text", "")),
                }
            )
        except KeyboardInterrupt:
            console.print("\n[yellow](generation interrupted)[/yellow]")
            history.pop()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
