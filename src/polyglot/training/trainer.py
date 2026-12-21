"""RTX 5090 BF16 AMP Trainer with Hybrid Muon + AdamW, `torch.compile`, and Live BLEU/chrF++."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader

from polyglot.checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from polyglot.config import InferenceConfig, PolyglotConfig
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    ParallelPair,
    PreparedDataArtifacts,
    Seq2SeqBatch,
    Seq2SeqCollator,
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
from polyglot.training.metrics import compute_corpus_metrics, loss_to_perplexity


class Trainer:
    """Clean, modular single-GPU PyTorch trainer for bidirectional Danish-English NMT."""

    def __init__(
        self,
        cfg: PolyglotConfig,
        *,
        artifacts: PreparedDataArtifacts | None = None,
        resume_from: str | Path | None = None,
        console: Console | None = None,
    ) -> None:
        self.cfg = cfg
        self.console = console or Console()
        seed_everything(cfg.training.seed)

        self.device = resolve_device(cfg.training.device)
        configure_cuda_performance(self.device)

        # Fall back cleanly from bf16/fp16 to fp32 when running on CPU
        self.precision = (
            "fp32" if self.device.type == "cpu" else cfg.training.precision
        )

        self.artifacts = artifacts or prepare_data(cfg)
        self.tokenizer = self.artifacts.tokenizer

        # Ensure vocab_size matches the trained tokenizer exactly
        if self.cfg.model.vocab_size != self.tokenizer.vocab_size:
            self.cfg.model.vocab_size = self.tokenizer.vocab_size

        self.raw_model = Seq2SeqTransformer(
            self.cfg.model, pad_id=self.tokenizer.pad_id
        ).to(self.device)

        self.start_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        resume_opt_state: dict[str, Any] | None = None

        if resume_from is not None:
            loaded_model, _, _, meta = load_checkpoint(resume_from, device=self.device)
            self.raw_model.load_state_dict(loaded_model.state_dict(), strict=True)
            self.start_step = int(meta["step"])
            self.epoch = int(meta["epoch"])
            self.best_val_loss = float(meta["best_val_loss"])
            resume_opt_state = meta.get("optimizer_state_dict")

        self.optimizer = HybridMuonAdamW(self.raw_model, self.cfg.optim)
        if resume_opt_state is not None:
            self.optimizer.load_state_dict(resume_opt_state)

        self.scheduler = LRSchedule(self.cfg.optim, max_steps=self.cfg.training.max_steps)
        self.grad_scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.device.type == "cuda" and self.precision == "fp16")
        )

        self.model: nn.Module = self.raw_model
        if self.cfg.training.compile and self.device.type == "cuda":
            self.console.print("[cyan]Compiling Transformer with torch.compile...[/cyan]")
            self.model = torch.compile(self.raw_model)  # type: ignore[assignment]

        self.output_dir = Path(self.cfg.training.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.save_yaml(self.output_dir / "config.yaml")
        self.metrics_log_path = self.output_dir / "metrics.jsonl"

    def _build_dataloader(self, split: str, shuffle: bool) -> tuple[DataLoader[Seq2SeqBatch], LengthBucketBatchSampler]:
        corpus = self.artifacts.train if split == "train" else self.artifacts.val
        ds = BidirectionalSeq2SeqDataset(corpus, direction=self.cfg.data.direction)
        sampler = LengthBucketBatchSampler(
            ds.lengths,
            max_tokens_per_batch=self.cfg.training.max_tokens_per_batch,
            batch_size=self.cfg.training.batch_size,
            pool_multiplier=self.cfg.training.bucket_pool_multiplier,
            shuffle=shuffle,
            seed=self.cfg.training.seed,
        )
        collator = Seq2SeqCollator(
            pad_id=self.tokenizer.pad_id,
            max_seq_len=self.cfg.model.max_seq_len,
            pad_to_multiple_of=16 if (self.cfg.training.compile and self.device.type == "cuda") else 8,
        )
        num_workers = self.cfg.data.num_workers if self.device.type == "cuda" else 0
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        return loader, sampler

    def _infinite_train_batches(self) -> Iterator[Seq2SeqBatch]:
        loader, sampler = self._build_dataloader("train", shuffle=True)
        while True:
            sampler.set_epoch(self.epoch)
            for batch in loader:
                yield batch
            self.epoch += 1

    @torch.no_grad()
    def evaluate_validation(self) -> dict[str, Any]:
        """Compute token-weighted validation NLL loss, perplexity, and sample BLEU/chrF2++."""
        self.model.eval()
        val_loader, _ = self._build_dataloader("val", shuffle=False)

        total_nll = 0.0
        total_smoothed = 0.0
        total_tokens = 0

        for batch in val_loader:
            dev_batch = batch.to(self.device)
            with get_autocast_context(self.device, self.precision):
                out_nll = self.model(
                    dev_batch.src_ids,
                    dev_batch.tgt_ids,
                    src_mask=dev_batch.src_mask,
                    labels=dev_batch.labels,
                    label_smoothing=0.0,
                )
                out_smooth = self.model(
                    dev_batch.src_ids,
                    dev_batch.tgt_ids,
                    src_mask=dev_batch.src_mask,
                    labels=dev_batch.labels,
                    label_smoothing=self.cfg.training.label_smoothing,
                )
            assert out_nll.loss is not None and out_smooth.loss is not None
            total_nll += float(out_nll.loss.item()) * dev_batch.ntokens
            total_smoothed += float(out_smooth.loss.item()) * dev_batch.ntokens
            total_tokens += dev_batch.ntokens

        avg_nll = total_nll / max(1, total_tokens)
        avg_smooth = total_smoothed / max(1, total_tokens)
        metrics: dict[str, Any] = {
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
                num_beams=1,  # Fast greedy decoding during mid-training checkpoints
                batch_size=self.cfg.inference.batch_size,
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

        self.model.train()
        return metrics

    def _log_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _print_banner(self) -> None:
        routing = self.optimizer.routing
        table = Table(title="Polyglot Training Session", show_header=False, border_style="cyan")
        dev_label = str(self.device)
        if self.device.type == "cuda":
            idx = self.device.index or 0
            dev_label = f"{self.device} ({torch.cuda.get_device_name(idx)})"
        table.add_row("Device & Precision", f"{dev_label} | {self.precision} | compile={self.cfg.training.compile and self.device.type == 'cuda'}")
        table.add_row("Total Parameters", f"{routing.total_numel:,} ({routing.total_numel / 1e6:.2f}M)")
        table.add_row(
            "Muon (2D Matrices)",
            f"{routing.muon_numel:,} ({routing.muon_percentage:.1f}%) across {len(routing.muon_params)} tensors | lr={self.cfg.optim.muon_lr} ({self.cfg.optim.muon_backend})",
        )
        table.add_row(
            "AdamW (Embeds & Norms)",
            f"{routing.adamw_numel:,} ({100.0 - routing.muon_percentage:.1f}%) | lr={self.cfg.optim.adamw_lr}",
        )
        table.add_row(
            "Parallel Corpus",
            f"train={len(self.artifacts.train):,} pairs | val={len(self.artifacts.val):,} | test={len(self.artifacts.test):,} | direction={self.cfg.data.direction}",
        )
        table.add_row(
            "Schedule & Batching",
            f"{self.cfg.optim.scheduler.upper()} ({self.start_step} -> {self.cfg.training.max_steps:,} steps) | max_tokens={self.cfg.training.max_tokens_per_batch:,} x accum={self.cfg.training.grad_accum_steps}",
        )
        self.console.print(table)

    def train(self) -> dict[str, Any]:
        """Execute the training loop and return final evaluation metrics."""
        self._print_banner()
        self.model.train()

        batch_iter = self._infinite_train_batches()
        accum_steps = max(1, self.cfg.training.grad_accum_steps)
        max_steps = self.cfg.training.max_steps

        window_loss = 0.0
        window_steps = 0
        window_tokens = 0
        window_t0 = time.perf_counter()
        last_eval_metrics: dict[str, Any] = {}

        for step in range(self.start_step, max_steps):
            self.scheduler.step_optimizer(self.optimizer, step)
            self.optimizer.zero_grad(set_to_none=True)

            # Buffer microbatches so loss across accumulation is exact-token weighted
            microbatches = [next(batch_iter).to(self.device) for _ in range(accum_steps)]
            step_target_tokens = max(1, sum(mb.ntokens for mb in microbatches))
            step_loss_value = 0.0

            for mb in microbatches:
                weight = mb.ntokens / float(step_target_tokens)
                with get_autocast_context(self.device, self.precision):
                    out = self.model(
                        mb.src_ids,
                        mb.tgt_ids,
                        src_mask=mb.src_mask,
                        labels=mb.labels,
                        label_smoothing=self.cfg.training.label_smoothing,
                    )
                    assert out.loss is not None
                    scaled_loss = out.loss * weight

                self.grad_scaler.scale(scaled_loss).backward()
                step_loss_value += float(out.loss.item()) * weight

            if self.grad_scaler.is_enabled():
                for sub_opt in self.optimizer.optimizers:
                    self.grad_scaler.unscale_(sub_opt)

            if self.cfg.optim.max_grad_norm > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.raw_model.parameters(), self.cfg.optim.max_grad_norm
                    ).item()
                )
            else:
                grad_norm = 0.0

            if self.grad_scaler.is_enabled():
                for sub_opt in self.optimizer.optimizers:
                    self.grad_scaler.step(sub_opt)
                self.grad_scaler.update()
            else:
                self.optimizer.step()

            done_step = step + 1
            window_loss += step_loss_value
            window_steps += 1
            window_tokens += sum(
                int(mb.src_mask.sum().item()) + mb.ntokens for mb in microbatches
            )

            if done_step % self.cfg.training.log_every == 0 or done_step == 1:
                dt = max(1e-6, time.perf_counter() - window_t0)
                avg_loss = window_loss / max(1, window_steps)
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
                self._log_metrics(
                    {
                        "type": "train",
                        "step": done_step,
                        "epoch": self.epoch,
                        "loss": round(avg_loss, 4),
                        "grad_norm": round(grad_norm, 4),
                        "tok_per_sec": round(tok_s, 1),
                        **lrs,
                    }
                )
                window_loss = 0.0
                window_steps = 0
                window_tokens = 0
                window_t0 = time.perf_counter()

            is_last = done_step == max_steps
            if done_step % self.cfg.training.eval_every == 0 or is_last:
                last_eval_metrics = self.evaluate_validation()
                val_loss = float(last_eval_metrics["val_loss"])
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
                for key, label in (("sample_da_en", "da->en"), ("sample_en_da", "en->da")):
                    if key in last_eval_metrics:
                        s = last_eval_metrics[key]
                        self.console.print(
                            f"  [dim][{label}] src:[/dim] {s['src']}\n"
                            f"  [dim][{label}] hyp:[/dim] [yellow]{s['hyp']}[/yellow]"
                        )

                self._log_metrics({"type": "eval", "step": done_step, **last_eval_metrics})

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    save_checkpoint(
                        self.output_dir / "best.pt",
                        model=self.raw_model,
                        tokenizer=self.tokenizer,
                        cfg=self.cfg,
                        optimizer=self.optimizer,
                        step=done_step,
                        epoch=self.epoch,
                        best_val_loss=self.best_val_loss,
                        metrics=last_eval_metrics,
                    )
                    self.console.print(
                        f"  [bold green]Saved new best checkpoint[/bold green] -> {self.output_dir / 'best.pt'}"
                    )
                window_t0 = time.perf_counter()

            if done_step % self.cfg.training.save_every == 0 or is_last:
                save_checkpoint(
                    self.output_dir / "latest.pt",
                    model=self.raw_model,
                    tokenizer=self.tokenizer,
                    cfg=self.cfg,
                    optimizer=self.optimizer,
                    step=done_step,
                    epoch=self.epoch,
                    best_val_loss=self.best_val_loss,
                    metrics=last_eval_metrics,
                )

        return last_eval_metrics
