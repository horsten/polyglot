"""Rich + Typer CLI for Polyglot's Decoder-Only Causal LLM lane (`polyglot-llm`).

Subcommands:
    - `polyglot-llm train`         : Pretrain or resume a Causal LLM with `HybridMuonAdamW` + Carnot.
    - `polyglot-llm evaluate`      : Head-to-head checkpoint evaluation (`val_bpb`, `CORE`, canaries, `T*`).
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
import typer

from polyglot.hardware import get_autocast_context, resolve_device
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import default_llm_canaries, load_llm_config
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
from polyglot.llm.reporting import generate_llm_reports, score_canary_completion
from polyglot.llm.trainer import LLMTrainer, resolve_llm_tokenizer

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
    resume: Annotated[
        Path | None,
        typer.Option("--resume", "-r", help="Checkpoint (.pt) to resume training from."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Target device ('auto', '5090', '4090', 'cuda:0', 'cpu')."),
    ] = None,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Repeatable 'section.key=value' config overrides."),
    ] = None,
    no_compile: Annotated[
        bool,
        typer.Option("--no-compile", help="Disable torch.compile."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Wipe and overwrite output_dir if an existing run is present."),
    ] = False,
) -> None:
    """Train (or resume) a Decoder-Only Causal LLM with `HybridMuonAdamW`, EMA Belay & Carnot."""
    cfg = load_llm_config(config, overrides=set_overrides)
    if device is not None:
        cfg.training.device = device
    if no_compile:
        cfg.training.compile = False

    try:
        trainer = LLMTrainer(
            cfg,
            resume_from=resume,
            overwrite=overwrite,
            console=console,
        )
    except FileExistsError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    trainer.train()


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
        summary.add_column("DCLM CORE", justify="right")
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
            row.append(
                f"{r['core_metric']:.4f}" if r["core_metric"] is not None else "—"
            )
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
) -> None:
    """Generate standalone interactive HTML/SVG and Markdown comparison reports across LLM runs."""
    bundle = generate_llm_reports(
        run_dirs if run_dirs else None,
        root=root,
        html_path=html,
        markdown_path=markdown,
    )
    tbl = Table(
        title=f"Polyglot-LLM Report Summary ({len(bundle.runs)} run(s), {len(bundle.prompts)} canaries)",
        border_style="green",
    )
    tbl.add_column("Run", style="bold", no_wrap=True)
    tbl.add_column("Progress", justify="right")
    tbl.add_column("Best val_bpb", justify="right")
    tbl.add_column("Best val_loss", justify="right")
    tbl.add_column("Best CORE", justify="right")
    tbl.add_column("Best Canary %", justify="right")
    for r in bundle.runs:
        tbl.add_row(
            r.name,
            f"{r.latest_step:,}/{r.max_steps:,}",
            f"{r.best_val_bpb:.4f}" if r.best_val_bpb is not None else "—",
            f"{r.best_val_loss:.4f}" if r.best_val_loss is not None else "—",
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
        Path,
        typer.Option("--target-dir", help="Target directory for downloaded ClimbMix parquet shards."),
    ] = Path("/run/media/th/Library/scratch/polyglot/llm_data/base_data_climbmix"),
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", help="Number of parallel HTTP download workers."),
    ] = 4,
) -> None:
    """Download ClimbMix-400B training parquet shards (`0..N-1`) plus pinned `VAL` shard (`06542`)."""
    console.print(
        f"[cyan]Ensuring {num_shards} ClimbMix train shard(s) + pinned VAL shard in[/cyan] [bold]{target_dir}[/bold]..."
    )
    paths = download_climbmix_shards(
        num_shards,
        target_dir,
        include_val_shard=True,
        num_workers=workers,
    )
    console.print(
        f"[bold green]✓ Ready:[/bold green] {len(paths)} ClimbMix parquet shard(s) available in {target_dir}."
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
