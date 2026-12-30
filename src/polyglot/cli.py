"""Rich + Typer Command-Line Interface for Polyglot (`da <-> en` NMT).

Subcommands:
    - `polyglot inspect`   : Hardware audit, ~60M parameter breakdown, and Muon vs. AdamW routing.
    - `polyglot prepare`   : Download/clean Da-En corpus, train BPE tokenizer, build CSR cache.
    - `polyglot train`     : Train (or resume) with BF16 AMP, `torch.compile`, and Muon + AdamW.
    - `polyglot translate` : Translate single strings, files, or stdin (`da->en` / `en->da` / auto).
    - `polyglot chat`      : Interactive translation REPL keeping the model resident on GPU.
    - `polyglot evaluate`  : Compute corpus SacreBLEU & chrF2++ on validation or test splits.
    - `polyglot report`    : Export side-by-side per-checkpoint canary & metric HTML/Markdown reports.
    - `polyglot coverage`  : Audit training-set word/idiom frequency to separate OOV guessing from reasoning.
    - `polyglot quantize`  : Export compact standalone INT8/INT4 edge `.pt` checkpoints with CPU benchmark.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Literal, cast

import torch
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from polyglot.checkpoint import load_checkpoint
from polyglot.config import InferenceConfig, PolyglotConfig, load_config
from polyglot.data import (
    DEFAULT_DIAGNOSTIC_TERMS,
    CorpusCoverageIndex,
    TokenizedCorpus,
    extract_sentence_probe_terms,
    load_jsonl_pairs,
    prepare_data,
)
from polyglot.hardware import describe_devices, resolve_device
from polyglot.inference import Translator, infer_target_language
from polyglot.llm.cli import app as llm_app
from polyglot.model import Seq2SeqTransformer
from polyglot.optim import partition_parameters
from polyglot.quantize import (
    QuantizeMode,
    export_quantized_checkpoint,
    parse_quantize_mode,
    quantize_seq2seq_model,
)
from polyglot.reporting import (
    discover_run_dirs,
    resolve_default_seq2seq_archive_dir,
    write_comparison_reports,
)
from polyglot.tokenizer import PolyglotTokenizer
from polyglot.training import Trainer, compute_corpus_metrics, compute_paired_significance

app = typer.Typer(
    name="polyglot",
    help="Polyglot: Modular Encoder-Decoder Translator & Decoder-Only Causal LLM in PyTorch with Muon + AdamW.",
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(llm_app, name="llm", help="Decoder-Only Causal LLM pretraining, CORE/BPB eval, and reporting.")
console = Console()

DEFAULT_CHECKPOINT_CANDIDATES: tuple[str, ...] = (
    "checkpoints/default_60m/best.pt",
    "checkpoints/default_60m/latest.pt",
    "checkpoints/small_15m/best.pt",
)


def _resolve_checkpoint_path(checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        if not checkpoint.exists():
            console.print(f"[bold red]Checkpoint not found:[/bold red] {checkpoint}")
            raise typer.Exit(code=1)
        return checkpoint

    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        p = Path(candidate)
        if p.exists():
            return p

    console.print(
        "[bold red]No checkpoint specified and no default checkpoint found.[/bold red]\n"
        "Train a model first with [cyan]polyglot train --config configs/default_60m.yaml[/cyan] "
        "or pass [cyan]--checkpoint path/to/best.pt[/cyan]."
    )
    raise typer.Exit(code=1)


def _resolve_quantize_option(raw: str) -> QuantizeMode:
    try:
        return parse_quantize_mode(raw)
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=2) from exc


def _load_cli_checkpoint(
    path: Path,
    *,
    device: torch.device,
    quantize: QuantizeMode,
) -> tuple[Seq2SeqTransformer, PolyglotTokenizer, PolyglotConfig, dict[str, object]]:
    if quantize == "none":
        return load_checkpoint(path, device=device, include_optimizer=False)
    model, tok, cfg, meta = load_checkpoint(path, device="cpu", include_optimizer=False)
    raw_gs = meta.get("group_size")
    group_size = int(raw_gs) if isinstance(raw_gs, int) else 64
    model = quantize_seq2seq_model(
        model,
        quantize,
        device=device,
        group_size=group_size,
        inplace=True,
    )
    return model, tok, cfg, meta


@app.command("inspect")
def inspect_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", "-k", help="Inspect an existing .pt checkpoint."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Target device spec ('auto', '5090', 'cuda:0', 'cpu')."),
    ] = "auto",
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Override config values, e.g. --set model.ffn_type=gelu"),
    ] = None,
) -> None:
    """Display GPU hardware selection, parameter breakdown, and Muon vs. AdamW routing."""
    ckpt_meta: dict[str, object] | None = None
    if checkpoint is not None:
        model, tokenizer, cfg, ckpt_meta = load_checkpoint(
            checkpoint, device="cpu", include_optimizer=False
        )
        if set_overrides:
            cfg = cfg.apply_overrides(set_overrides)
            model = Seq2SeqTransformer(cfg.model, pad_id=tokenizer.pad_id)
        elif ckpt_meta.get("quantized_format"):
            model = Seq2SeqTransformer(cfg.model, pad_id=tokenizer.pad_id, _skip_init=True)
    else:
        cfg = load_config(config, overrides=set_overrides)
        model = Seq2SeqTransformer(cfg.model)

    selected_dev = resolve_device(device if device != "auto" else cfg.training.device)

    # 1. Hardware Table
    hw_table = Table(title="Hardware Discovery", border_style="cyan")
    hw_table.add_column("Device", style="bold")
    hw_table.add_column("Name")
    hw_table.add_column("Compute Capability")
    hw_table.add_column("VRAM (GiB)", justify="right")
    hw_table.add_column("BF16", justify="center")
    hw_table.add_column("Active", justify="center")
    for row in describe_devices(selected_dev):
        hw_table.add_row(
            str(row["device"]),
            str(row["name"]),
            str(row["capability"]),
            f"{row['memory_gib']:.1f}",
            "yes" if row["bf16"] else "no",
            "[bold green]✓[/bold green]" if row["selected"] else "",
        )
    console.print(hw_table)

    # 2. Architecture Breakdown Table
    breakdown = model.parameter_breakdown()
    total = max(1, breakdown["total"])
    m = cfg.model
    ffn_summary = (
        f"E:{m.effective_encoder_ffn_type}({m.effective_encoder_d_ff})+"
        f"D:{m.effective_decoder_ffn_type}({m.effective_decoder_d_ff})"
        if (
            m.effective_encoder_ffn_type != m.effective_decoder_ffn_type
            or m.effective_encoder_d_ff != m.effective_decoder_d_ff
        )
        else f"d_ff={m.effective_encoder_d_ff}, {m.effective_encoder_ffn_type}"
    )
    arch_table = Table(
        title=(
            f"Transformer Architecture ({m.n_encoder_layers}+{m.n_decoder_layers} layers, "
            f"d_model={m.d_model}, {ffn_summary}/{m.norm_type}/{m.pos_encoding})"
        ),
        border_style="blue",
    )
    arch_table.add_column("Component")
    arch_table.add_column("Parameters", justify="right")
    arch_table.add_column("Share", justify="right")

    labels = [
        ("Shared Embeddings / LM Head" if cfg.model.tie_embeddings else "Embeddings & LM Head", "embeddings_and_head"),
        ("Encoder Self-Attention", "encoder_attention"),
        ("Encoder Feed-Forward", "encoder_ffn"),
        ("Decoder Causal Self-Attention", "decoder_self_attention"),
        ("Decoder Cross-Attention", "decoder_cross_attention"),
        ("Decoder Feed-Forward", "decoder_ffn"),
        ("Normalization Layers", "norms"),
    ]
    for title, key in labels:
        count = breakdown[key]
        arch_table.add_row(title, f"{count:,}", f"{100.0 * count / total:.1f}%")
    arch_table.add_section()
    arch_table.add_row(
        "[bold]Total Unique Parameters[/bold]",
        f"[bold]{breakdown['total']:,}[/bold] ({breakdown['total'] / 1e6:.2f}M)",
        "[bold]100.0%[/bold]",
    )
    console.print(arch_table)

    # 3. Hybrid Muon + AdamW Parameter Routing Table
    routing = partition_parameters(model)
    opt_table = Table(title="Hybrid Optimizer Routing (Muon + AdamW)", border_style="magenta")
    opt_table.add_column("Optimizer Group")
    opt_table.add_column("Tensors", justify="right")
    opt_table.add_column("Parameters", justify="right")
    opt_table.add_column("Share", justify="right")
    opt_table.add_column("Hyperparameters")

    muon_desc = (
        f"lr={cfg.optim.muon_lr}, mom={cfg.optim.muon_momentum}, wd={cfg.optim.muon_weight_decay}, "
        f"{cfg.optim.muon_ortho}({cfg.optim.muon_ns_steps})"
    )
    if cfg.optim.muon_normuon:
        muon_desc += f", normuon(b2={cfg.optim.muon_beta2})"
    if cfg.optim.muon_cautious_wd:
        muon_desc += ", cautious_wd"
    opt_table.add_row(
        "[bold magenta]Muon[/bold magenta] (2D Hidden Matrices)",
        str(len(routing.muon_params)),
        f"{routing.muon_numel:,}",
        f"{routing.muon_percentage:.1f}%",
        muon_desc,
    )
    opt_table.add_row(
        "[bold cyan]AdamW[/bold cyan] (Embeddings / Readout)",
        str(len(routing.adamw_decay_params)),
        f"{routing.adamw_decay_numel:,}",
        f"{100.0 * routing.adamw_decay_numel / total:.1f}%",
        f"lr={cfg.optim.adamw_lr}, betas={cfg.optim.adamw_betas}, wd={cfg.optim.adamw_weight_decay}",
    )
    opt_table.add_row(
        "[bold cyan]AdamW[/bold cyan] (1D Norms & Biases)",
        str(len(routing.adamw_nodecay_params)),
        f"{routing.adamw_nodecay_numel:,}",
        f"{100.0 * routing.adamw_nodecay_numel / total:.2f}%",
        f"lr={cfg.optim.adamw_lr}, betas={cfg.optim.adamw_betas}, wd=0.0",
    )
    console.print(opt_table)

    if ckpt_meta is not None:
        edge_info = ""
        if ckpt_meta.get("quantized_format"):
            q_bits = ckpt_meta.get("bits")
            q_gs = ckpt_meta.get("group_size")
            gs_str = f" g{q_gs}" if q_bits == 4 and q_gs else ""
            edge_info = f" | format={ckpt_meta['quantized_format']} (int{q_bits}{gs_str})"
        console.print(
            f"[green]Checkpoint info:[/green] step={ckpt_meta['step']} | "
            f"epoch={ckpt_meta['epoch']} | best_val_loss={ckpt_meta['best_val_loss']:.4f}{edge_info}"
        )


@app.command("prepare")
def prepare_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Rebuild tokenizer and CSR caches even if already present."),
    ] = False,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Override config values, e.g. --set data.dataset_name=europarl"),
    ] = None,
) -> None:
    """Download & clean the Da-En dataset, fit the shared BPE tokenizer, and cache CSR tensors."""
    cfg = load_config(config, overrides=set_overrides)
    console.print(
        f"[cyan]Preparing dataset[/cyan] [bold]{cfg.data.dataset_name}[/bold] "
        f"(vocab_size={cfg.model.vocab_size:,}, max_seq_len={cfg.model.max_seq_len})..."
    )
    artifacts = prepare_data(cfg, force=force)
    m = artifacts.manifest

    summary = Table(title="Prepared Dataset & Shared BPE Tokenizer", border_style="green")
    summary.add_column("Property", style="bold")
    summary.add_column("Value")
    summary.add_row("Source Dataset", f"{m['dataset_name']} ({m['dataset_config']})")
    summary.add_row("Cache Directory", str(Path(cfg.data.data_dir) / f"v{cfg.model.vocab_size}_len{cfg.model.max_seq_len}"))
    summary.add_row("Shared BPE Vocab Size", f"{artifacts.tokenizer.vocab_size:,}")
    summary.add_row("Train / Val / Test Pairs", f"{m['train_pairs']:,} / {m['val_pairs']:,} / {m['test_pairs']:,}")
    avg_da = m["train_da_tokens"] / max(1, m["train_pairs"])
    avg_en = m["train_en_tokens"] / max(1, m["train_pairs"])
    summary.add_row(
        "Train Subword Tokens",
        f"DA: {m['train_da_tokens']:,} ({avg_da:.1f} tok/sent) | EN: {m['train_en_tokens']:,} ({avg_en:.1f} tok/sent)",
    )
    sources = m.get("filter_report", {}).get("sources", [])
    if len(sources) > 1:
        src_lines = [
            f"{s['source']}: {s['kept']:,} kept (of {s['raw']:,})" for s in sources
        ]
        summary.add_row("Source Breakdown", "\n".join(src_lines))
    console.print(summary)


@app.command("train")
def train_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file (defaults to 60M config)."),
    ] = None,
    resume: Annotated[
        Path | None,
        typer.Option("--resume", "-r", help="Checkpoint (.pt) to resume training from."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override training device ('auto', '5090', 'cuda:0', 'cpu')."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Override total optimizer steps."),
    ] = None,
    no_compile: Annotated[
        bool,
        typer.Option("--no-compile", help="Disable torch.compile."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Wipe and overwrite output_dir if an existing run is already present."),
    ] = False,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Override any config key, e.g. --set optim.muon_lr=0.015"),
    ] = None,
) -> None:
    """Train (or resume) the Danish <-> English Transformer with Muon + AdamW."""
    cfg = load_config(config, overrides=set_overrides)
    if device is not None:
        cfg.training.device = device
    if max_steps is not None:
        cfg.training.max_steps = max_steps
    if no_compile:
        cfg.training.compile = False

    try:
        trainer = Trainer(cfg, resume_from=resume, overwrite=overwrite, console=console)
    except FileExistsError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None
    trainer.train()


@app.command("translate")
def translate_cmd(
    text: Annotated[
        str | None,
        typer.Argument(help="Text to translate (omit if using --input or piping via stdin)."),
    ] = None,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", "-k", help="Path to trained .pt checkpoint."),
    ] = None,
    to: Annotated[
        str,
        typer.Option("--to", "-t", help="Target language: 'en', 'da', or 'auto'."),
    ] = "auto",
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Optional text file to translate line-by-line."),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output file for batch translation."),
    ] = None,
    beams: Annotated[
        int | None,
        typer.Option("--beams", "-b", help="Beam width (1 = greedy, >1 = length-penalized beam search)."),
    ] = None,
    sample: Annotated[
        bool,
        typer.Option("--sample", help="Use nucleus (top-p) sampling instead of deterministic decoding."),
    ] = False,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", help="Sampling temperature when --sample is enabled."),
    ] = None,
    top_p: Annotated[
        float | None,
        typer.Option("--top-p", help="Nucleus top-p cutoff when --sample is enabled."),
    ] = None,
    max_new_tokens: Annotated[
        int | None,
        typer.Option("--max-new-tokens", help="Maximum generated target subword tokens."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Inference device ('auto', '5090', 'cuda:0', 'cpu')."),
    ] = "auto",
    quantize: Annotated[
        str,
        typer.Option(
            "--quantize",
            "-q",
            help="Quantization mode: 'none', 'int8', 'int8-raw', 'int8-weight-only', or 'int4'.",
        ),
    ] = "none",
    raw: Annotated[
        bool,
        typer.Option("--raw", help="Print only translated text lines without Rich formatting."),
    ] = False,
) -> None:
    """Translate text or files between Danish and English using a trained checkpoint."""
    q_mode = _resolve_quantize_option(quantize)
    ckpt_path = _resolve_checkpoint_path(checkpoint)
    resolved_dev = resolve_device(device)
    model, tokenizer, cfg, meta = _load_cli_checkpoint(
        ckpt_path,
        device=resolved_dev,
        quantize=q_mode,
    )

    icfg = InferenceConfig(
        max_new_tokens=max_new_tokens or cfg.inference.max_new_tokens,
        num_beams=beams if beams is not None else cfg.inference.num_beams,
        length_penalty=cfg.inference.length_penalty,
        do_sample=sample or cfg.inference.do_sample,
        temperature=temperature if temperature is not None else cfg.inference.temperature,
        top_p=top_p if top_p is not None else cfg.inference.top_p,
        batch_size=cfg.inference.batch_size,
    )
    precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision
    translator = Translator(model, tokenizer, device=resolved_dev, precision=precision)

    # Collect input lines from argument, --input file, or piped stdin
    if input_file is not None:
        lines = [ln.strip() for ln in input_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    elif text is not None:
        lines = [text.strip()]
    elif not sys.stdin.isatty():
        lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    else:
        console.print("[red]Provide a sentence argument, --input FILE, or pipe stdin.[/red]")
        raise typer.Exit(code=1)

    if not lines:
        return

    target_lang = infer_target_language(lines[0], None if to == "auto" else to)
    result = translator.translate_batch(lines, target_lang=target_lang, cfg=icfg)

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("\n".join(result.translations) + "\n", encoding="utf-8")

    if raw:
        for out_line in result.translations:
            sys.stdout.write(out_line + "\n")
        return

    src_lang = "da" if target_lang == "en" else "en"
    q_suffix = ""
    if q_mode != "none":
        q_suffix = f" | quantize={q_mode}"
    elif meta.get("quantized_format"):
        q_suffix = f" | int{meta.get('bits')}"
    for src_line, hyp_line in zip(lines, result.translations, strict=True):
        console.print(
            Panel(
                f"[dim]{src_lang.upper()}:[/dim] {src_line}\n"
                f"[bold green]{target_lang.upper()}:[/bold green] {hyp_line}",
                title=(
                    f"Polyglot ({src_lang} -> {target_lang} | "
                    f"beams={1 if icfg.do_sample else icfg.num_beams}{q_suffix})"
                ),
                subtitle=f"{result.elapsed_sec * 1000:.1f} ms | {result.tokens_per_sec:.1f} tok/s",
                border_style="green",
            )
        )


@app.command("chat")
def chat_cmd(
    checkpoint: Annotated[
        list[Path] | None,
        typer.Option(
            "--checkpoint",
            "-k",
            help="Path or run name of trained .pt checkpoint (repeat -k for multi-checkpoint comparison).",
        ),
    ] = None,
    to: Annotated[
        str,
        typer.Option("--to", "-t", help="Initial target language: 'auto', 'en', or 'da'."),
    ] = "auto",
    beams: Annotated[
        int,
        typer.Option("--beams", "-b", help="Initial beam search width."),
    ] = 4,
    device: Annotated[
        str,
        typer.Option("--device", help="Inference device ('auto', '5090', 'cuda:0', 'cpu')."),
    ] = "auto",
    quantize: Annotated[
        str,
        typer.Option(
            "--quantize",
            "-q",
            help="Quantization mode: 'none', 'int8', 'int8-raw', 'int8-weight-only', or 'int4'.",
        ),
    ] = "none",
    max_vram: Annotated[
        float | None,
        typer.Option("--max-vram", help="Max GPU VRAM (MiB) for simultaneously loaded checkpoints."),
    ] = None,
    max_ram: Annotated[
        float | None,
        typer.Option(
            "--max-ram",
            help="Max system RAM (MiB) for CPU checkpoints or CUDA swap cache (0 disables CUDA RAM cache).",
        ),
    ] = None,
    max_loaded: Annotated[
        int | None,
        typer.Option("--max-loaded", help="Max number of checkpoints loaded simultaneously on device."),
    ] = None,
    history_file: Annotated[
        Path | None,
        typer.Option(
            "--history-file",
            help="Path to persistent readline history file (default: ~/.polyglot_chat_history).",
        ),
    ] = None,
) -> None:
    """Interactive Danish <-> English REPL keeping one or more models warm on GPU."""
    from polyglot.chat import (
        DEFAULT_HISTORY_PATH,
        ChatState,
        CheckpointPool,
        LoadedCheckpoint,
        estimate_model_bytes,
        resolve_checkpoint_arg,
        run_chat_repl,
        validate_target_mode,
    )

    q_mode = _resolve_quantize_option(quantize)
    try:
        initial_mode = validate_target_mode(to)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    if max_loaded is not None and max_loaded < 1:
        console.print("[red]--max-loaded must be >= 1[/red]")
        raise typer.Exit(code=2)
    if max_vram is not None and max_vram <= 0:
        console.print("[red]--max-vram must be > 0 MiB[/red]")
        raise typer.Exit(code=2)
    if max_ram is not None and max_ram < 0:
        console.print("[red]--max-ram must be >= 0 MiB[/red]")
        raise typer.Exit(code=2)

    ckpt_paths: list[Path] = []
    if not checkpoint:
        ckpt_paths = [_resolve_checkpoint_path(None)]
    else:
        seen: set[Path] = set()
        for raw_ckpt in checkpoint:
            try:
                resolved = resolve_checkpoint_arg(str(raw_ckpt))
            except FileNotFoundError as exc:
                console.print(f"[bold red]{exc}[/bold red]")
                raise typer.Exit(code=1) from exc
            key = resolved.resolve()
            if key not in seen:
                seen.add(key)
                ckpt_paths.append(resolved)

    resolved_dev = resolve_device(device)
    if resolved_dev.type != "cuda" and max_vram is not None and max_ram is None:
        console.print(
            "[dim]Note: --max-vram applies to CUDA devices; use --max-ram or --max-loaded to cap CPU memory.[/dim]"
        )

    def _load_one(path: Path) -> LoadedCheckpoint:
        model, tokenizer, cfg, meta = _load_cli_checkpoint(
            path,
            device=resolved_dev,
            quantize=q_mode,
        )
        precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision
        tr = Translator(model, tokenizer, device=resolved_dev, precision=precision)
        inf_defaults = InferenceConfig(
            max_new_tokens=cfg.inference.max_new_tokens,
            num_beams=beams,
            length_penalty=cfg.inference.length_penalty,
            do_sample=False,
            temperature=cfg.inference.temperature,
            top_p=cfg.inference.top_p,
        )
        return LoadedCheckpoint(
            translator=tr,
            step=int(meta["step"]),
            size_bytes=estimate_model_bytes(model),
            location="device",
            inference_defaults=inf_defaults,
        )

    pool = CheckpointPool(
        device=resolved_dev,
        loader=_load_one,
        max_vram_mb=max_vram,
        max_ram_mb=max_ram,
        max_loaded=max_loaded,
    )
    pool.set_checkpoints(ckpt_paths)

    first_loaded = pool.slots[0].loaded
    base_defaults = (
        first_loaded.inference_defaults
        if first_loaded is not None and first_loaded.inference_defaults is not None
        else InferenceConfig(num_beams=beams, do_sample=False)
    )
    icfg = InferenceConfig(
        max_new_tokens=base_defaults.max_new_tokens,
        num_beams=beams,
        length_penalty=base_defaults.length_penalty,
        do_sample=False,
        temperature=base_defaults.temperature,
        top_p=base_defaults.top_p,
    )
    state = ChatState(mode_to=initial_mode, icfg=icfg, num_checkpoints=len(pool.slots))
    run_chat_repl(
        None,
        state,
        console,
        device=resolved_dev,
        history_path=DEFAULT_HISTORY_PATH if history_file is None else history_file,
        pool=pool,
    )


@app.command("evaluate")
def evaluate_cmd(
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", "-k", help="Path to primary trained .pt checkpoint."),
    ] = None,
    compare: Annotated[
        Path | None,
        typer.Option("--compare", help="Optional second .pt checkpoint for head-to-head comparison."),
    ] = None,
    split: Annotated[
        str,
        typer.Option("--split", help="Evaluation split: 'val' or 'test'."),
    ] = "test",
    max_samples: Annotated[
        int | None,
        typer.Option("--max-samples", "-n", help="Cap number of sentence pairs evaluated."),
    ] = None,
    beams: Annotated[
        int | None,
        typer.Option("--beams", "-b", help="Beam width (defaults to checkpoint's inference.num_beams)."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override prepared data directory."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Evaluation device ('auto', '5090', 'cuda:0', 'cpu')."),
    ] = "auto",
    quantize: Annotated[
        str,
        typer.Option(
            "--quantize",
            "-q",
            help="Quantization mode for primary checkpoint: 'none', 'int8', 'int8-raw', 'int8-weight-only', or 'int4'.",
        ),
    ] = "none",
    compare_quantize: Annotated[
        str | None,
        typer.Option(
            "--compare-quantize",
            help="Quantization mode for --compare checkpoint B (defaults to 'none'; if set without --compare, compares primary checkpoint against itself).",
        ),
    ] = None,
    save_hyps: Annotated[
        Path | None,
        typer.Option(
            "--save-hyps",
            help="Optional JSON output path saving decoded hypotheses, references, and paired significance.",
        ),
    ] = None,
    bootstrap_samples: Annotated[
        int,
        typer.Option(
            "--bootstrap-samples",
            help="Paired bootstrap resamples (Koehn 2004) in --compare mode (default: 1000; 0 skips significance).",
        ),
    ] = 1000,
) -> None:
    """Evaluate one (or `--compare` two) checkpoints on SacreBLEU, chrF2++, and canary prompts."""
    if split not in ("val", "test"):
        console.print("[red]--split must be either 'val' or 'test'.[/red]")
        raise typer.Exit(code=1)

    q_mode_a = _resolve_quantize_option(quantize)
    q_mode_b: QuantizeMode = (
        _resolve_quantize_option(compare_quantize) if compare_quantize is not None else "none"
    )

    ckpt_path = _resolve_checkpoint_path(checkpoint)
    if compare is None and compare_quantize is not None:
        compare = ckpt_path
    if compare is not None and not compare.exists():
        console.print(f"[bold red]Comparison checkpoint not found:[/bold red] {compare}")
        raise typer.Exit(code=1)

    resolved_dev = resolve_device(device)
    model_a, tok_a, cfg_a, meta_a = _load_cli_checkpoint(
        ckpt_path,
        device=resolved_dev,
        quantize=q_mode_a,
    )

    if data_dir is not None:
        cfg_a.data.data_dir = str(data_dir)

    cache_dir = Path(cfg_a.data.data_dir) / f"v{cfg_a.model.vocab_size}_len{cfg_a.model.max_seq_len}"
    pairs_file = cache_dir / f"{split}_pairs.jsonl"
    if pairs_file.exists():
        pairs = load_jsonl_pairs(pairs_file)
    else:
        artifacts = prepare_data(cfg_a)
        pairs = artifacts.val_pairs if split == "val" else artifacts.test_pairs

    if max_samples is not None:
        pairs = pairs[:max_samples]
    if not pairs:
        console.print(f"[red]No evaluation pairs found for split {split!r}.[/red]")
        raise typer.Exit(code=1)

    icfg = InferenceConfig(
        max_new_tokens=cfg_a.inference.max_new_tokens,
        num_beams=beams if beams is not None else cfg_a.inference.num_beams,
        length_penalty=cfg_a.inference.length_penalty,
        batch_size=cfg_a.inference.batch_size,
    )
    precision = "fp32" if resolved_dev.type == "cpu" else cfg_a.training.precision
    trans_a = Translator(model_a, tok_a, device=resolved_dev, precision=precision)

    if compare is None:
        q_title = f" | quantize={q_mode_a}" if q_mode_a != "none" else ""
        score_table = Table(
            title=(
                f"Evaluation on {split.upper()} ({len(pairs):,} pairs | "
                f"step={meta_a['step']:,} | beams={icfg.num_beams}{q_title})"
            ),
            border_style="green",
        )
        score_table.add_column("Direction", style="bold")
        score_table.add_column("SacreBLEU", justify="right")
        score_table.add_column("chrF2++", justify="right")
        score_table.add_column("Speed (tok/s)", justify="right")

        examples: list[tuple[str, str, str, str]] = []
        saved_single: dict[str, object] = {
            "mode": "single",
            "split": split,
            "num_pairs": len(pairs),
            "beams": icfg.num_beams,
            "checkpoint": str(ckpt_path),
            "quantize": q_mode_a,
            "step": int(meta_a["step"]),
            "directions": {},
        }

        if cfg_a.data.direction in ("both", "da-en"):
            da_srcs = [p[0] for p in pairs]
            en_refs = [p[1] for p in pairs]
            res_en = trans_a.translate_batch(da_srcs, target_lang="en", cfg=icfg)
            m_en = compute_corpus_metrics(res_en.translations, en_refs)
            score_table.add_row(
                "Danish -> English (da->en)",
                f"{m_en['bleu']:.2f}",
                f"{m_en['chrf2pp']:.2f}",
                f"{res_en.tokens_per_sec:,.1f}",
            )
            saved_single["directions"]["da->en"] = {  # type: ignore[index]
                "metrics": m_en,
                "srcs": da_srcs,
                "refs": en_refs,
                "hyps": res_en.translations,
            }
            for s, r, h in zip(da_srcs[:2], en_refs[:2], res_en.translations[:2], strict=True):
                examples.append(("da->en", s, r, h))

        if cfg_a.data.direction in ("both", "en-da"):
            en_srcs = [p[1] for p in pairs]
            da_refs = [p[0] for p in pairs]
            res_da = trans_a.translate_batch(en_srcs, target_lang="da", cfg=icfg)
            m_da = compute_corpus_metrics(res_da.translations, da_refs)
            score_table.add_row(
                "English -> Danish (en->da)",
                f"{m_da['bleu']:.2f}",
                f"{m_da['chrf2pp']:.2f}",
                f"{res_da.tokens_per_sec:,.1f}",
            )
            saved_single["directions"]["en->da"] = {  # type: ignore[index]
                "metrics": m_da,
                "srcs": en_srcs,
                "refs": da_refs,
                "hyps": res_da.translations,
            }
            for s, r, h in zip(en_srcs[:2], da_refs[:2], res_da.translations[:2], strict=True):
                examples.append(("en->da", s, r, h))

        console.print(score_table)
        if save_hyps is not None:
            import json as _json

            save_hyps.parent.mkdir(parents=True, exist_ok=True)
            save_hyps.write_text(_json.dumps(saved_single, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            console.print(f"[green]✓ Saved hypotheses bundle ->[/green] {save_hyps}")
        for direction_tag, src_s, ref_s, hyp_s in examples:
            console.print(
                f"[cyan][{direction_tag}][/cyan] [dim]SRC:[/dim] {src_s}\n"
                f"         [dim]REF:[/dim] {ref_s}\n"
                f"         [dim]HYP:[/dim] [yellow]{hyp_s}[/yellow]"
            )
        return

    # Head-to-head comparison mode (`--compare`)
    model_b, tok_b, cfg_b, meta_b = _load_cli_checkpoint(
        compare,
        device=resolved_dev,
        quantize=q_mode_b,
    )
    trans_b = Translator(model_b, tok_b, device=resolved_dev, precision=precision)
    qa_part = f"q={q_mode_a}, " if q_mode_a != "none" else ""
    qb_part = f"q={q_mode_b}, " if q_mode_b != "none" else ""
    label_a = f"A: {ckpt_path.parent.name}/{ckpt_path.name} ({qa_part}s={meta_a['step']:,})"
    label_b = f"B: {compare.parent.name}/{compare.name} ({qb_part}s={meta_b['step']:,})"

    cmp_table = Table(
        title=f"Head-to-Head Evaluation on {split.upper()} ({len(pairs):,} pairs | beams={icfg.num_beams})",
        border_style="magenta",
    )
    cmp_table.add_column("Direction & Metric", style="bold")
    cmp_table.add_column(label_a, justify="right")
    cmp_table.add_column(label_b, justify="right")
    cmp_table.add_column("Delta (B - A)", justify="right")

    run_sig = bootstrap_samples > 0 and len(pairs) >= 2
    sig_table = Table(
        title=(
            f"Paired Statistical Significance (B - A | n={len(pairs):,} pairs | "
            f"bootstrap={bootstrap_samples:,}, approx_rand=10,000)"
        ),
        border_style="cyan",
    )
    sig_table.add_column("Direction & Metric", style="bold")
    sig_table.add_column("Delta (B - A)", justify="right")
    sig_table.add_column("95% Paired Bootstrap CI", justify="right")
    sig_table.add_column("p (Bootstrap)", justify="right")
    sig_table.add_column("p (Approx. Rand.)", justify="right")

    saved_cmp: dict[str, object] = {
        "mode": "compare",
        "split": split,
        "num_pairs": len(pairs),
        "beams": icfg.num_beams,
        "checkpoint_a": str(ckpt_path),
        "quantize_a": q_mode_a,
        "step_a": int(meta_a["step"]),
        "checkpoint_b": str(compare),
        "quantize_b": q_mode_b,
        "step_b": int(meta_b["step"]),
        "directions": {},
    }

    da_srcs = [p[0] for p in pairs]
    en_refs = [p[1] for p in pairs]
    for dir_title, srcs, refs, tgt_lang in (
        ("da->en", da_srcs, en_refs, "en"),
        ("en->da", en_refs, da_srcs, "da"),
    ):
        hyps_a = trans_a.translate_batch(srcs, target_lang=tgt_lang, cfg=icfg).translations  # type: ignore[arg-type]
        hyps_b = trans_b.translate_batch(srcs, target_lang=tgt_lang, cfg=icfg).translations  # type: ignore[arg-type]
        ma = compute_corpus_metrics(hyps_a, refs)
        mb = compute_corpus_metrics(hyps_b, refs)
        sig_res = (
            compute_paired_significance(hyps_a, hyps_b, refs, n_bootstrap=bootstrap_samples)
            if run_sig
            else {}
        )
        saved_cmp["directions"][dir_title] = {  # type: ignore[index]
            "metrics_a": ma,
            "metrics_b": mb,
            "significance": sig_res,
            "srcs": srcs,
            "refs": refs,
            "hyps_a": hyps_a,
            "hyps_b": hyps_b,
        }
        for mkey, mlabel in (("bleu", "SacreBLEU"), ("chrf2pp", "chrF2++")):
            diff = mb[mkey] - ma[mkey]
            color = "green" if diff > 0.05 else ("red" if diff < -0.05 else "dim")
            cmp_table.add_row(
                f"{dir_title} {mlabel}",
                f"{ma[mkey]:.2f}",
                f"{mb[mkey]:.2f}",
                f"[{color}]{diff:+.2f}[/{color}]",
            )
            if run_sig:
                msig = sig_res.get(mkey, {})
                lo = msig.get("delta_ci95_low")
                hi = msig.get("delta_ci95_high")
                pbs = msig.get("p_bootstrap")
                par = msig.get("p_approx_rand")
                ci_str = f"[{lo:+.2f}, {hi:+.2f}]" if lo is not None and hi is not None else "—"
                pbs_str = f"{pbs:.4f}" if pbs is not None else "—"
                par_str = f"{par:.4f}" if par is not None else "—"
                if pbs is not None and pbs < 0.05:
                    pbs_str = f"[bold green]{pbs_str}*[/bold green]"
                if par is not None and par < 0.05:
                    par_str = f"[bold green]{par_str}*[/bold green]"
                sig_table.add_row(
                    f"{dir_title} {mlabel}",
                    f"[{color}]{diff:+.2f}[/{color}]",
                    ci_str,
                    pbs_str,
                    par_str,
                )
    console.print(cmp_table)
    if run_sig:
        console.print(sig_table)
    if save_hyps is not None:
        import json as _json

        save_hyps.parent.mkdir(parents=True, exist_ok=True)
        save_hyps.write_text(_json.dumps(saved_cmp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        console.print(f"[green]✓ Saved paired hypotheses & significance bundle ->[/green] {save_hyps}")

    # Side-by-side translations on val/test pair 0 + curated canary prompts
    canary_items: list[tuple[str, str]] = []
    if pairs:
        canary_items.append(("da", pairs[0][1]))
        canary_items.append(("en", pairs[0][0]))
    for item in cfg_a.training.canary_prompts or cfg_b.training.canary_prompts:
        if item.get("to") in ("da", "en") and item.get("text"):
            canary_items.append((item["to"], item["text"]))

    for tgt_lang, prompt_text in canary_items:
        dir_str = "en->da" if tgt_lang == "da" else "da->en"
        ha = trans_a.translate_batch([prompt_text], target_lang=tgt_lang, cfg=icfg).translations[0]  # type: ignore[arg-type]
        hb = trans_b.translate_batch([prompt_text], target_lang=tgt_lang, cfg=icfg).translations[0]  # type: ignore[arg-type]
        console.print(
            f"[cyan][{dir_str}][/cyan] [dim]SRC:[/dim] {prompt_text}\n"
            f"         [dim]A  :[/dim] [yellow]{ha}[/yellow]\n"
            f"         [dim]B  :[/dim] [bold green]{hb}[/bold green]"
        )


@app.command("report")
def report_cmd(
    runs: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Run directories containing metrics.jsonl (auto-discovers checkpoints/* if omitted)."
        ),
    ] = None,
    html_out: Annotated[
        Path,
        typer.Option("--html", help="Output path for standalone interactive HTML report."),
    ] = Path("reports/canary_comparison.html"),
    markdown_out: Annotated[
        Path,
        typer.Option("--markdown", "--md", help="Output path for Markdown comparison report."),
    ] = Path("reports/canary_comparison.md"),
    eval_saved: Annotated[
        bool,
        typer.Option(
            "--eval-saved/--no-eval-saved",
            help="Decode canary prompts on saved best.pt/latest.pt checkpoints with beam search (cached in backfill_cache.json).",
        ),
    ] = True,
    backfill: Annotated[
        bool,
        typer.Option(
            "--backfill/--no-backfill",
            help="Scan local and archived step_XXXXXX.pt checkpoints to backfill missing historical canary prompts (off by default).",
        ),
    ] = False,
    beams: Annotated[
        int,
        typer.Option("--beams", "-b", help="Beam width when evaluating saved .pt checkpoints."),
    ] = 4,
    device: Annotated[
        str,
        typer.Option(
            "--device",
            help="Device for evaluating saved .pt checkpoints (defaults to 'cpu' to avoid disturbing live GPU runs).",
        ),
    ] = "cpu",
    archive_dir: Annotated[
        Path | None,
        typer.Option(
            "--archive-dir",
            help="External directory containing archived step_XXXXXX.pt checkpoints for backfilling (defaults to storage.library_dir/checkpoints).",
        ),
    ] = None,
    active_only: Annotated[
        bool,
        typer.Option(
            "--active-only",
            help="Omit superseded exploratory runs (e.g. polar_express_60m*) from the exported bundle.",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Show per-run data sources (metrics.jsonl vs backfill_cache.json), saved checkpoint cache hits/decodes, and archive backfill status.",
        ),
    ] = False,
) -> None:
    """Export side-by-side per-checkpoint canary translations & metrics to HTML and Markdown."""
    run_dirs = list(runs) if runs else discover_run_dirs(Path("checkpoints"), include_all=not active_only)
    if not run_dirs:
        console.print(
            "[bold red]No training run directories with metrics.jsonl found.[/bold red]\n"
            "Pass explicit run folders, e.g. [cyan]polyglot report checkpoints/default_60m checkpoints/polar_express_60m[/cyan]."
        )
        raise typer.Exit(code=1)

    for rdir in run_dirs:
        if not rdir.exists():
            console.print(f"[bold red]Run directory not found:[/bold red] {rdir}")
            raise typer.Exit(code=1)

    bundle = write_comparison_reports(
        run_dirs,
        html_out=html_out,
        markdown_out=markdown_out,
        eval_saved=eval_saved,
        backfill=backfill,
        beams=beams,
        device=device,
        archive_dir=archive_dir if archive_dir is not None else resolve_default_seq2seq_archive_dir(),
        verbose_log=(lambda msg: console.print(msg)) if verbose else None,
    )

    if verbose:
        n_prompts = len(bundle.prompts)
        audit_table = Table(
            title=f"Data Sources, Cache & Backfill Audit ({n_prompts} canonical prompts)",
            border_style="yellow",
        )
        audit_table.add_column("Run", style="bold")
        audit_table.add_column("Online Logs (metrics.jsonl)")
        audit_table.add_column("Greedy Cache (backfill_cache.json)")
        audit_table.add_column(f"Saved .pt (beams={beams})")
        audit_table.add_column("Step Archive & Backfill Status")

        total_pending_ckpts = 0
        total_pending_prompts = 0
        runs_with_pending = 0

        for r in bundle.runs:
            da = r.data_audit
            n_ev = len(r.evals)
            if da.online_min_prompts == da.online_max_prompts:
                p_span = f"{da.online_max_prompts}/{n_prompts}"
            else:
                p_span = f"{da.online_min_prompts}–{da.online_max_prompts}/{n_prompts}"
            online_col = f"{n_ev} evals ({p_span} prompts)"

            if da.cached_greedy_pairs > 0:
                gcache_col = (
                    f"[green]+{da.cached_greedy_pairs:,}[/green] across {da.cached_greedy_steps} steps "
                    f"({da.full_eval_steps}/{n_ev} full)"
                )
            elif da.has_cache_file:
                gcache_col = f"[dim]0 extra ({da.full_eval_steps}/{n_ev} full)[/dim]"
            else:
                gcache_col = "[dim]no cache file[/dim]"

            if not eval_saved:
                saved_col = "[dim]--no-eval-saved[/dim]"
            elif da.saved_beam_status:
                saved_col = "\n".join(da.saved_beam_status)
            else:
                saved_col = "[dim]no best/latest.pt[/dim]"

            ckpt_inv = (
                f"{da.total_step_ckpts} step_*.pt"
                if da.local_step_ckpts == 0 or da.archive_step_ckpts == 0
                else f"{da.archive_step_ckpts} arch + {da.local_step_ckpts} local"
            )
            status_parts: list[str] = []
            if da.backfilled_ckpts > 0:
                status_parts.append(
                    f"[green]↻ Backfilled {da.backfilled_ckpts} ckpt(s) (+{da.backfilled_prompt_pairs:,})[/green]"
                )
            if da.pending_backfill_ckpts > 0:
                total_pending_ckpts += da.pending_backfill_ckpts
                total_pending_prompts += da.pending_backfill_prompts
                runs_with_pending += 1
                status_parts.append(
                    f"[bold yellow]⚡ Needs --backfill: {da.pending_backfill_ckpts} ckpt(s) "
                    f"({da.pending_backfill_prompts:,} prompts)[/bold yellow] [dim]\\[{ckpt_inv}][/dim]"
                )
            elif da.full_eval_steps == n_ev and n_ev > 0:
                status_parts.append(
                    f"[green]✓ Complete ({n_prompts}/{n_prompts} × {n_ev} steps)[/green] [dim]\\[{ckpt_inv}][/dim]"
                )
            else:
                status_parts.append(f"[cyan]✓ Disk ckpts synced[/cyan] [dim]\\[{ckpt_inv}][/dim]")

            if da.unarchived_incomplete_steps > 0:
                status_parts.append(f"[dim]({da.unarchived_incomplete_steps} unarchived partial steps)[/dim]")

            audit_table.add_row(
                r.name,
                online_col,
                gcache_col,
                saved_col,
                " ".join(status_parts),
            )

        console.print(audit_table)
        if not backfill and total_pending_ckpts > 0:
            console.print(
                f"[yellow]⚡ Backfill available:[/yellow] [bold]{total_pending_ckpts}[/bold] checkpoint(s) across "
                f"[bold]{runs_with_pending}[/bold] run(s) have [bold]{total_pending_prompts:,}[/bold] uncached "
                f"historical prompt evaluations on disk — run with [cyan]--backfill[/cyan] to populate them."
            )

    summary = Table(
        title=(
            f"Polyglot Canary & Checkpoint Report ({len(bundle.prompts)} prompts | "
            f"{len(bundle.all_steps)} unique eval steps | {len(bundle.shared_steps)} shared)"
        ),
        border_style="cyan",
    )
    summary.add_column("Run", style="bold")
    summary.add_column("Muon Config")
    summary.add_column("Latest Step", justify="right")
    summary.add_column("Logged Evals", justify="right")
    summary.add_column("Best Val NLL", justify="right")
    summary.add_column("Best BLEU (da->en / en->da)", justify="right")

    for r in bundle.runs:
        best_nll = (
            f"{r.best_val_loss:.4f} (s={r.best_eval_step:,})"
            if r.best_val_loss is not None and r.best_eval_step is not None
            else "—"
        )
        b_da = f"{r.best_da_en_bleu:.1f}" if r.best_da_en_bleu is not None else "—"
        b_en = f"{r.best_en_da_bleu:.1f}" if r.best_en_da_bleu is not None else "—"
        summary.add_row(
            r.name,
            r.optimizer_desc,
            f"{r.latest_step:,} / {r.max_steps:,}",
            str(len(r.evals)),
            best_nll,
            f"{b_da} / {b_en}",
        )

    console.print(summary)
    console.print(
        f"[bold green]✓ HTML report:[/bold green]     {html_out.resolve()}\n"
        f"[bold green]✓ Markdown report:[/bold green] {markdown_out.resolve()}"
    )


def _load_prepared_index(cfg: PolyglotConfig) -> tuple[str, CorpusCoverageIndex]:
    cache_dir = Path(cfg.data.data_dir) / f"v{cfg.model.vocab_size}_len{cfg.model.max_seq_len}"
    tok_path = cache_dir / "tokenizer.json"
    train_pt = cache_dir / "train.pt"
    if not tok_path.exists() or not train_pt.exists():
        console.print(
            f"[bold red]Prepared cache not found at {cache_dir}.[/bold red] "
            f"Run [cyan]polyglot prepare --config ...[/cyan] first."
        )
        raise typer.Exit(code=1)
    tok = PolyglotTokenizer.load(tok_path)
    corp = TokenizedCorpus.load(train_pt)
    label = f"{Path(cfg.data.data_dir).name} ({len(corp):,} pairs)"
    return label, CorpusCoverageIndex(corp, tok)


@app.command("coverage")
def coverage_cmd(
    query: Annotated[
        str | None,
        typer.Argument(
            help="Word, phrase, or full sentence to audit (omit to run the diagnostic canary vocabulary audit)."
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Primary dataset YAML config (defaults to default_60m.yaml)."),
    ] = Path("configs/default_60m.yaml"),
    compare: Annotated[
        Path | None,
        typer.Option("--compare", help="Optional second dataset YAML config (e.g. configs/augmented_60m.yaml)."),
    ] = None,
    lang: Annotated[
        str,
        typer.Option("--lang", "-l", help="Language side to search: 'da', 'en', or 'auto'."),
    ] = "auto",
    substring: Annotated[
        bool,
        typer.Option("--substring", help="Match substrings inside compound words instead of whole words."),
    ] = False,
    examples: Annotated[
        int,
        typer.Option("--examples", "-e", help="Number of matching parallel training pairs to display."),
    ] = 2,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Override config values, e.g. --set data.data_dir=..."),
    ] = None,
) -> None:
    """Audit training-corpus word & phrase frequencies to separate OOV guessing from reasoning."""
    cfg_path = config if (config is not None and config.exists()) else None
    cfg_a = load_config(cfg_path, overrides=set_overrides)
    label_a, idx_a = _load_prepared_index(cfg_a)

    idx_b: CorpusCoverageIndex | None = None
    label_b = ""
    if compare is not None:
        if not compare.exists():
            console.print(f"[bold red]Comparison config not found:[/bold red] {compare}")
            raise typer.Exit(code=1)
        cfg_b = load_config(compare)
        label_b, idx_b = _load_prepared_index(cfg_b)
    elif config == Path("configs/default_60m.yaml"):
        aug_cfg_path = Path("configs/augmented_60m.yaml")
        if aug_cfg_path.exists():
            cfg_b_cand = load_config(aug_cfg_path)
            cand_dir = (
                Path(cfg_b_cand.data.data_dir)
                / f"v{cfg_b_cand.model.vocab_size}_len{cfg_b_cand.model.max_seq_len}"
            )
            if (cand_dir / "train.pt").exists():
                label_b, idx_b = _load_prepared_index(cfg_b_cand)

    whole_word = not substring
    probes: list[tuple[str, str, str]] = []
    if query is None:
        probes = list(DEFAULT_DIAGNOSTIC_TERMS)
    else:
        detected_target = infer_target_language(query, None)
        query_lang = ("da" if detected_target == "en" else "en") if lang == "auto" else lang
        if query_lang not in ("da", "en"):
            console.print("[red]--lang must be 'da', 'en', or 'auto'.[/red]")
            raise typer.Exit(code=1)
        terms = extract_sentence_probe_terms(query)
        if not terms:
            terms = [query.strip()]
        probes = [(query_lang, t, "") for t in terms]

    table = Table(
        title="Training Corpus Coverage Audit (OOV Guessing vs. Compositional Reasoning)",
        border_style="cyan",
    )
    table.add_column("Term / Expression", style="bold")
    table.add_column("Lang", justify="center")
    table.add_column("BPE Subwords", style="dim")
    table.add_column(label_a, justify="right")
    if idx_b is not None:
        table.add_column(label_b, justify="right")
    table.add_column("Diagnosis")
    if query is None:
        table.add_column("Diagnostic Role", style="dim")

    sample_blocks: list[tuple[str, str, list[tuple[str, str]]]] = []

    for p_lang, p_term, p_note in probes:
        res_a = idx_a.lookup(p_term, lang=p_lang, whole_word=whole_word, max_examples=examples)
        res_b = (
            idx_b.lookup(p_term, lang=p_lang, whole_word=whole_word, max_examples=examples)
            if idx_b is not None
            else None
        )
        active = res_b if res_b is not None else res_a
        diag = active.regime
        if active.count == 0:
            diag_fmt = f"[bold red]{diag}[/bold red]"
        elif active.count < 10:
            diag_fmt = f"[yellow]{diag}[/yellow]"
        elif active.count < 100:
            diag_fmt = f"[cyan]{diag}[/cyan]"
        else:
            diag_fmt = f"[green]{diag}[/green]"

        row = [
            p_term,
            p_lang,
            " ".join(active.subwords),
            f"{res_a.count:,}",
        ]
        if res_b is not None:
            row.append(f"[bold]{res_b.count:,}[/bold]")
        row.append(diag_fmt)
        if query is None:
            row.append(p_note)
        table.add_row(*row)

        chosen_examples = (
            res_b.examples
            if (res_b is not None and res_b.examples)
            else res_a.examples
        )
        if examples > 0 and chosen_examples and (query is not None or active.count < 50):
            src_label = label_b if (res_b is not None and res_b.examples) else label_a
            sample_blocks.append((p_term, src_label, chosen_examples))

    console.print(table)
    for term_str, src_lbl, pairs_list in sample_blocks[:6]:
        console.print(f"[bold cyan]Sample training pairs for {term_str!r}[/bold cyan] [dim]({src_lbl})[/dim]:")
        for da_txt, en_txt in pairs_list:
            console.print(f"  [dim]DA:[/dim] {da_txt}\n  [dim]EN:[/dim] [green]{en_txt}[/green]")


_BENCHMARK_SMOKE_PROMPTS: tuple[tuple[Literal["en", "da"], str], ...] = (
    ("en", "I morgen tager vi toget til Aarhus, hvis vejret ellers tillader det."),
    ("da", "We need to get over to the station before the last train leaves."),
)


@app.command("quantize")
def quantize_cmd(
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", "-k", help="Path to trained .pt checkpoint to export."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Destination path for standalone edge .pt (defaults to <ckpt_dir>/model_int8.pt or model_int4.pt).",
        ),
    ] = None,
    bits: Annotated[
        int,
        typer.Option("--bits", help="Quantized weight bit-width: 8 (INT8) or 4 (W4g64 INT4)."),
    ] = 8,
    group_size: Annotated[
        int,
        typer.Option("--group-size", help="Group size for 4-bit symmetric quantization (default: 64)."),
    ] = 64,
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark/--no-benchmark",
            help="Run a quick CPU Greedy + Beam-4 smoke translation comparing FP32 vs. quantized output.",
        ),
    ] = True,
) -> None:
    """Export a compact standalone INT8 or INT4 edge `.pt` checkpoint (`polyglot_edge_v1`)."""
    if bits not in (8, 4):
        console.print(f"[bold red]--bits must be 8 or 4, got {bits}.[/bold red]")
        raise typer.Exit(code=2)
    if group_size < 2:
        console.print(f"[bold red]--group-size must be >= 2, got {group_size}.[/bold red]")
        raise typer.Exit(code=2)

    ckpt_path = _resolve_checkpoint_path(checkpoint)
    out_path = output if output is not None else (ckpt_path.parent / f"model_int{bits}.pt")
    if out_path.resolve() == ckpt_path.resolve():
        console.print(
            "[bold red]Refusing to overwrite source checkpoint in-place; specify a distinct --output path.[/bold red]"
        )
        raise typer.Exit(code=2)

    lit_bits = cast(Literal[8, 4], bits)
    telemetry = export_quantized_checkpoint(
        ckpt_path,
        out_path,
        bits=lit_bits,
        group_size=group_size,
    )

    saved_vs_fp32_pct = 100.0 * (1.0 - float(telemetry["size_ratio_vs_fp32"]))
    saved_vs_ckpt_pct = 100.0 * (
        1.0 - float(telemetry["exported_bytes"]) / max(1, int(telemetry["raw_checkpoint_bytes"]))
    )
    fmt_desc = f"INT8 per-row" if bits == 8 else f"INT4 packed (group_size={group_size})"

    size_table = Table(
        title=f"Edge Checkpoint Export ({telemetry['quantized_format']} | {fmt_desc})",
        border_style="green",
    )
    size_table.add_column("Metric", style="bold")
    size_table.add_column("Value", justify="right")
    size_table.add_row("Source Checkpoint", f"{ckpt_path} ({telemetry['raw_checkpoint_mib']:.2f} MiB)")
    size_table.add_row("Unique FP32 Weights", f"{telemetry['fp32_weights_mib']:.2f} MiB")
    size_table.add_row(
        "Exported Edge File",
        f"[bold green]{out_path}[/bold green] ([bold green]{telemetry['exported_mib']:.2f} MiB[/bold green])",
    )
    size_table.add_row(
        "Compression vs. FP32",
        f"{telemetry['compression_vs_fp32']:.2f}x ({saved_vs_fp32_pct:.1f}% saved)",
    )
    size_table.add_row(
        "Compression vs. Source .pt",
        f"{telemetry['compression_vs_ckpt']:.2f}x ({saved_vs_ckpt_pct:.1f}% saved)",
    )
    console.print(size_table)

    if not benchmark:
        return

    cpu_dev = torch.device("cpu")
    fp32_model, fp32_tok, fp32_cfg, _ = load_checkpoint(
        ckpt_path, device=cpu_dev, include_optimizer=False
    )
    q_load_mode: QuantizeMode = "int8" if bits == 8 else "none"
    edge_model, edge_tok, _, _ = _load_cli_checkpoint(
        out_path,
        device=cpu_dev,
        quantize=q_load_mode,
    )
    tr_fp32 = Translator(fp32_model, fp32_tok, device=cpu_dev, precision="fp32")
    tr_edge = Translator(edge_model, edge_tok, device=cpu_dev, precision="fp32")

    smoke_max_tok = min(48, fp32_cfg.inference.max_new_tokens)
    bench_table = Table(
        title=f"CPU Smoke Benchmark (FP32 vs. Edge INT{bits})",
        border_style="cyan",
    )
    bench_table.add_column("Decode & Direction", style="bold")
    bench_table.add_column("FP32 Output")
    bench_table.add_column(f"INT{bits} Output")
    bench_table.add_column("FP32 / INT" + str(bits) + " (tok/s)", justify="right")

    for num_beams, mode_name in ((1, "Greedy (b=1)"), (4, "Beam-4 (b=4)")):
        icfg = InferenceConfig(
            max_new_tokens=smoke_max_tok,
            num_beams=num_beams,
            length_penalty=fp32_cfg.inference.length_penalty,
            do_sample=False,
        )
        for tgt_lang, src_text in _BENCHMARK_SMOKE_PROMPTS:
            dir_label = "da->en" if tgt_lang == "en" else "en->da"
            res_ref = tr_fp32.translate_batch([src_text], target_lang=tgt_lang, cfg=icfg)
            res_q = tr_edge.translate_batch([src_text], target_lang=tgt_lang, cfg=icfg)
            bench_table.add_row(
                f"{mode_name} {dir_label}",
                res_ref.translations[0],
                res_q.translations[0],
                f"{res_ref.tokens_per_sec:.1f} / {res_q.tokens_per_sec:.1f}",
            )
    console.print(bench_table)


if __name__ == "__main__":
    app()
