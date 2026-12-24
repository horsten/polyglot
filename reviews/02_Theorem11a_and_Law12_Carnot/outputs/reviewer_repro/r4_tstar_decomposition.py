"""Reviewer scratch probe (CPU-only, read-only): decompose PR-11's T*_val ~ 1.065 into
(a) domain shift (unseen train-distribution `carnot_monitor` pairs vs OPUS VAL),
(b) memorization / generalization gap (trained-on train pairs vs unseen monitor pairs),
(c) dropout train-mode vs eval-mode (MLE stationarity of gamma_dec holds in *train mode*).

Run: CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python <this file> [ckpt] [n_pairs]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from polyglot.checkpoint import load_checkpoint
from polyglot.data.collator import BidirectionalSeq2SeqDataset
from polyglot.data.datasets import TokenizedCorpus

torch.set_num_threads(12)
torch.manual_seed(0)
CKPT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/th/src/polyglot/checkpoints/flagship_evergreen_gold_v3/best.pt")
NPAIRS = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
CACHE = Path("/home/th/src/polyglot/data/augmented_da_en/v16384_len256")
TGRID = np.round(np.arange(0.85, 1.25001, 0.005), 4)

model, tok, cfg, meta = load_checkpoint(CKPT, device="cpu", include_optimizer=False)
model = model.float()
print(f"ckpt={CKPT} step={meta['step']} dropout={cfg.model.dropout} ls={cfg.training.label_smoothing}")


def load_corpus(name: str) -> TokenizedCorpus:
    p = torch.load(CACHE / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)
    return TokenizedCorpus(p["da_offsets"], p["da_tokens"], p["en_offsets"], p["en_tokens"])


train, val, test = load_corpus("train"), load_corpus("val"), load_corpus("test")
n_total = len(train)
seed = int(cfg.training.seed)
n_mon = min(int(cfg.training.carnot_monitor_pairs or 1024), max(1, n_total // 4))
mon_pairs = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed + 7919))[:n_mon].sort().values
is_mon = torch.zeros(n_total, dtype=torch.bool)
is_mon[mon_pairs] = True
g2 = torch.Generator().manual_seed(1234)
cand = torch.randint(0, n_total, (NPAIRS * 2,), generator=g2)
seen_pairs = cand[~is_mon[cand]][:NPAIRS].sort().values


def pair_to_examples(pairs: torch.Tensor) -> list[int]:
    return torch.stack((2 * pairs, 2 * pairs + 1), 1).reshape(-1).tolist()


@torch.no_grad()
def nll_grid(corpus: TokenizedCorpus, pair_idx: torch.Tensor, train_mode: bool, mc: int = 1) -> tuple[np.ndarray, int]:
    ds = BidirectionalSeq2SeqDataset(corpus, direction="both")
    ex = pair_to_examples(pair_idx)
    tot = np.zeros(len(TGRID))
    ntok = 0
    model.train(train_mode)
    for i in range(0, len(ex), 64):
        b = ds.collate_indices(ex[i : i + 64], pad_id=tok.pad_id, max_seq_len=cfg.model.max_seq_len, pad_to_multiple_of=8)
        for _ in range(mc):
            out = model(b.src_ids, b.tgt_ids, src_mask=b.src_mask, labels=b.labels, label_smoothing=0.0)
            lg = out.logits.reshape(-1, out.logits.size(-1)).float()
            lab = b.labels.reshape(-1)
            keep = lab != tok.pad_id
            lg, lab = lg[keep], lab[keep]
            for j, T in enumerate(TGRID):
                tot[j] += float(F.cross_entropy(lg / float(T), lab, reduction="sum"))
            ntok += int(keep.sum())
    model.eval()
    return tot / max(1, ntok), ntok


def summarize(tag: str, grid: np.ndarray, ntok: int) -> None:
    j = int(np.argmin(grid))
    j1 = int(np.where(np.isclose(TGRID, 1.0))[0][0])
    if 0 < j < len(TGRID) - 1:  # parabolic refinement
        y0, y1, y2 = grid[j - 1], grid[j], grid[j + 1]
        d = (y0 - y2) / (2 * (y0 - 2 * y1 + y2))
        tstar = TGRID[j] + d * (TGRID[1] - TGRID[0])
    else:
        tstar = TGRID[j]
    print(f"  {tag:46} tokens={ntok:7d}  NLL(T=1)={grid[j1]:.4f}  T*={tstar:.4f}  NLL(T*)={grid[j]:.4f}  gap={grid[j1]-grid[j]:.4f}")


t0 = time.perf_counter()
val_idx = torch.randperm(len(val), generator=torch.Generator().manual_seed(7))[:NPAIRS].sort().values
print(f"n_pairs per split = {NPAIRS} (x2 directions); monitor pairs reconstructed = {n_mon}")
summarize("VAL (OPUS-100, eval mode)", *nll_grid(val, val_idx, False))
summarize("carnot_monitor (unseen train-dist, eval mode)", *nll_grid(train, mon_pairs[:NPAIRS], False))
summarize("train-seen pairs (eval mode)", *nll_grid(train, seen_pairs, False))
summarize("train-seen pairs (TRAIN mode, dropout on, MC=2)", *nll_grid(train, seen_pairs, True, mc=2))
summarize("carnot_monitor (TRAIN mode, dropout on, MC=2)", *nll_grid(train, mon_pairs[:NPAIRS], True, mc=2))
print(f"[done in {time.perf_counter()-t0:.1f}s]")
