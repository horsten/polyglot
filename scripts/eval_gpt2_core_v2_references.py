#!/usr/bin/env python3
"""Reproducible OpenAI GPT-2 (`124M, 355M, 774M, 1.5B`) `COREnc` vs. `COREv2` Reference Evaluator.

Downloads official `openai-community/gpt2{,-medium,-large,-xl}` weights into the 8 TB external
scratch cache (`/run/media/th/Library/scratch/hf_cache`, zero local NVMe footprint), verifies
exact `COREnc` reproduction against upstream DCLM/`nanochat` `openai-community-gpt2*.csv` on the
3 flawed `['A', 'B', 'C', 'D']` tasks (`commonsense_qa`, `bigbench_language_identification`,
`agi_eval_lsat_ar`), and evaluates their exact `COREv2` semantic-option `25.0%`-baseline scores.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/eval_gpt2_core_v2_references.py
"""

from __future__ import annotations

import csv
import json
import mmap
import random
import re
import struct
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.llm.eval import (
    _autocast_context,
    _batch_sequences_mc,
    _crop_to_max_seq_len,
    _render_prompts_mc,
)

EVAL_BUNDLE_DIR = Path("/home/th/m/trio/triowork/eval_bundle")
HF_CACHE_DIR = Path("/run/media/th/Library/scratch/hf_cache")
OUT_PATH = Path("reports/core_v2_audit/gpt2_core_nc_vs_v2.json")

ABCD_TASKS: tuple[dict[str, Any], ...] = (
    {
        "label": "commonsense_qa",
        "uri": "commonsense_reasoning/commonsense_qa.jsonl",
        "shots": 10,
        "nc_delim": " ",
        "nc_base": 20.0,
        "pattern": re.compile(
            r"^(Question:\s*.*?)\nChoices:\nA\.\s*(.*?)\nB\.\s*(.*?)\nC\.\s*(.*?)\nD\.\s*(.*?)\nAnswer:\s*$",
            re.S,
        ),
    },
    {
        "label": "bigbench_language_identification",
        "uri": "language_understanding/bigbench_language_identification.jsonl",
        "shots": 10,
        "nc_delim": " ",
        "nc_base": 9.1,
        "pattern": re.compile(
            r"^(.*?)\nA\.\s*(.*?)\nB\.\s*(.*?)\nC\.\s*(.*?)\nD\.\s*(.*?)\nAnswer:\s*$",
            re.S,
        ),
    },
    {
        "label": "agi_eval_lsat_ar",
        "uri": "symbolic_problem_solving/agi_eval_lsat_ar.jsonl",
        "shots": 3,
        "nc_delim": " ",
        "nc_base": 20.0,
        "pattern": re.compile(
            r"^(.*?)\nChoices:\nA\.\)\s*(.*?)\nB\.\)\s*(.*?)\nC\.\)\s*(.*?)\nD\.\)\s*(.*?)\nAnswer:\s*$",
            re.S,
        ),
    },
)

GPT2_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "gpt2_124m",
        "repo": "openai-community/gpt2",
        "csv": "openai-community-gpt2.csv",
        "csv_max_per_task": -1,
    },
    {
        "id": "gpt2_355m",
        "repo": "openai-community/gpt2-medium",
        "csv": "openai-community-gpt2-medium.csv",
        "csv_max_per_task": 1000,
    },
    {
        "id": "gpt2_774m",
        "repo": "openai-community/gpt2-large",
        "csv": "openai-community-gpt2-large.csv",
        "csv_max_per_task": 1000,
    },
    {
        "id": "gpt2_1500m",
        "repo": "openai-community/gpt2-xl",
        "csv": "openai-community-gpt2-xl.csv",
        "csv_max_per_task": 1000,
    },
)


class TiktokenGPT2Wrapper:
    """Minimal `LLMTokenizer`-compatible wrapper around `tiktoken.get_encoding('gpt2')`."""

    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("gpt2")
        self.bos_token_id = 50256

    def encode(
        self, text: str | list[str], *, prepend_bos: bool = False
    ) -> list[int] | list[list[int]]:
        if isinstance(text, list):
            out = [self._enc.encode_ordinary(t) for t in text]
            if prepend_bos:
                out = [[self.bos_token_id, *ids] for ids in out]
            return out
        ids = self._enc.encode_ordinary(text)
        return [self.bos_token_id, *ids] if prepend_bos else ids


class _GPT2Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, eps: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        self.c_attn_w = nn.Parameter(torch.empty(n_embd, 3 * n_embd))
        self.c_attn_b = nn.Parameter(torch.empty(3 * n_embd))
        self.c_proj_w = nn.Parameter(torch.empty(n_embd, n_embd))
        self.c_proj_b = nn.Parameter(torch.empty(n_embd))
        self.ln_2 = nn.LayerNorm(n_embd, eps=eps)
        self.c_fc_w = nn.Parameter(torch.empty(n_embd, 4 * n_embd))
        self.c_fc_b = nn.Parameter(torch.empty(4 * n_embd))
        self.mlp_proj_w = nn.Parameter(torch.empty(4 * n_embd, n_embd))
        self.mlp_proj_b = nn.Parameter(torch.empty(n_embd))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.ln_1(x)
        qkv = torch.addmm(self.c_attn_b, h.reshape(-1, dim), self.c_attn_w).view(
            bsz, seq_len, 3, self.n_head, self.head_dim
        )
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz * seq_len, dim)
        x = x + torch.addmm(self.c_proj_b, attn, self.c_proj_w).view(bsz, seq_len, dim)
        m = self.ln_2(x).reshape(-1, dim)
        m = F.gelu(torch.addmm(self.c_fc_b, m, self.c_fc_w), approximate="tanh")
        x = x + torch.addmm(self.mlp_proj_b, m, self.mlp_proj_w).view(bsz, seq_len, dim)
        return x


class PureGPT2LM(nn.Module):
    """Exact pure-PyTorch OpenAI GPT-2 forward model loading official `pytorch_model.bin`."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        n_embd = int(cfg["n_embd"])
        n_head = int(cfg["n_head"])
        n_layer = int(cfg["n_layer"])
        n_ctx = int(cfg.get("n_positions", 1024))
        vocab = int(cfg.get("vocab_size", 50257))
        eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        self.max_seq_len = n_ctx
        self.wte = nn.Embedding(vocab, n_embd)
        self.wpe = nn.Embedding(n_ctx, n_embd)
        self.blocks = nn.ModuleList([_GPT2Block(n_embd, n_head, eps) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, eps=eps)

    def load_hf_bin(self, sd: dict[str, torch.Tensor]) -> None:
        def _k(suffix: str) -> torch.Tensor:
            return sd[f"transformer.{suffix}"] if f"transformer.{suffix}" in sd else sd[suffix]

        with torch.no_grad():
            self.wte.weight.copy_(_k("wte.weight"))
            self.wpe.weight.copy_(_k("wpe.weight"))
            self.ln_f.weight.copy_(_k("ln_f.weight"))
            self.ln_f.bias.copy_(_k("ln_f.bias"))
            for i, blk in enumerate(self.blocks):
                p = f"h.{i}."
                blk.ln_1.weight.copy_(_k(p + "ln_1.weight"))
                blk.ln_1.bias.copy_(_k(p + "ln_1.bias"))
                blk.c_attn_w.copy_(_k(p + "attn.c_attn.weight"))
                blk.c_attn_b.copy_(_k(p + "attn.c_attn.bias"))
                blk.c_proj_w.copy_(_k(p + "attn.c_proj.weight"))
                blk.c_proj_b.copy_(_k(p + "attn.c_proj.bias"))
                blk.ln_2.weight.copy_(_k(p + "ln_2.weight"))
                blk.ln_2.bias.copy_(_k(p + "ln_2.bias"))
                blk.c_fc_w.copy_(_k(p + "mlp.c_fc.weight"))
                blk.c_fc_b.copy_(_k(p + "mlp.c_fc.bias"))
                blk.mlp_proj_w.copy_(_k(p + "mlp.c_proj.weight"))
                blk.mlp_proj_b.copy_(_k(p + "mlp.c_proj.bias"))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return F.linear(x, self.wte.weight)


def _load_csv_ref(csv_path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for raw_row in csv.DictReader(fh):
            row = {str(k).strip(): str(v).strip() for k, v in raw_row.items() if k is not None}
            t = row["Task"]
            if t == "CORE":
                out["CORE"] = {"centered": float(row["Centered"])}
            else:
                out[t] = {"accuracy": float(row["Accuracy"]), "centered": float(row["Centered"])}
    return out


_ST_DTYPES: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
}


def load_safetensors_cpu(path: str | Path) -> dict[str, torch.Tensor]:
    """Zero-dependency, pickle-free `.safetensors` loader returning CPU `torch.Tensor`s."""
    with Path(path).open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            (hdr_len,) = struct.unpack("<Q", mm[:8])
            header = json.loads(bytes(mm[8 : 8 + hdr_len]).decode("utf-8"))
            base = 8 + hdr_len
            tensors: dict[str, torch.Tensor] = {}
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                dt = _ST_DTYPES[str(info["dtype"])]
                s0, s1 = info["data_offsets"]
                buf = bytearray(mm[base + int(s0) : base + int(s1)])
                tensors[name] = torch.frombuffer(buf, dtype=dt).reshape(list(info["shape"])).clone()
            return tensors
        finally:
            mm.close()


@torch.no_grad()
def _eval_slice(
    model: PureGPT2LM,
    tok: TiktokenGPT2Wrapper,
    full_rows: list[dict[str, Any]],
    *,
    max_per_task: int,
    shots: int,
    delim: str,
    dev: torch.device,
    batch_rows: int = 64,
) -> float:
    eval_data = full_rows[:max_per_task] if max_per_task > 0 else full_rows
    pool = eval_data if len(eval_data) > shots else full_rows
    n_items = len(eval_data)
    avail_base = list(range(len(pool)))

    # Pre-tokenize all candidate rows and sort by length for fast batched sparse-head scoring
    cands: list[tuple[int, int, list[int], int, int]] = []
    for idx, item in enumerate(eval_data):
        fewshot: list[dict[str, Any]] = []
        if shots > 0 and len(pool) > 1:
            rng = random.Random(1234 + idx)
            avail = [i for i in avail_base if i != idx]
            fewshot = [pool[i] for i in rng.sample(avail, min(shots, len(avail)))]
        prompts = _render_prompts_mc(item, delim, fewshot)
        tokens, s_idxs, e_idxs = _batch_sequences_mc(tok, prompts)  # type: ignore[arg-type]
        tokens, s_idxs, e_idxs = _crop_to_max_seq_len(
            tokens, s_idxs, e_idxs, 1024, bos_token_id=tok.bos_token_id
        )
        for c_i, (seq, si, ei) in enumerate(zip(tokens, s_idxs, e_idxs)):
            cands.append((idx, c_i, seq, si, ei))

    order = sorted(range(len(cands)), key=lambda k: len(cands[k][2]))
    scores: list[list[float]] = [[0.0] * len(eval_data[i]["choices"]) for i in range(n_items)]
    amp = _autocast_context(dev, "bf16")

    for b0 in range(0, len(order), batch_rows):
        b_idx = order[b0 : b0 + batch_rows]
        max_l = max(len(cands[k][2]) for k in b_idx)
        inp = torch.full((len(b_idx), max_l), tok.bos_token_id, dtype=torch.long)
        for r, k in enumerate(b_idx):
            s = cands[k][2]
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
        inp = inp.to(dev, non_blocking=True)
        with amp:
            pos = torch.arange(max_l, device=dev, dtype=torch.long).unsqueeze(0)
            x = model.wte(inp) + model.wpe(pos)
            for blk in model.blocks:
                x = blk(x)
            x = model.ln_f(x)
            # Sparse continuation-only LM head!
            h_slices = []
            t_slices = []
            lengths = []
            for r, k in enumerate(b_idx):
                _, _, _, si, ei = cands[k]
                h_slices.append(x[r, si - 1 : ei - 1])
                t_slices.append(inp[r, si:ei])
                lengths.append(ei - si)
            flat_h = torch.cat(h_slices, dim=0)
            flat_t = torch.cat(t_slices, dim=0)
            flat_logits = F.linear(flat_h, model.wte.weight).float()
            flat_ce = F.cross_entropy(flat_logits, flat_t, reduction="none")
        offset = 0
        for k, ln_c in zip(b_idx, lengths):
            item_i, cand_i, _, _, _ = cands[k]
            scores[item_i][cand_i] = float(flat_ce[offset : offset + ln_c].mean().item())
            offset += ln_c

    correct = sum(
        1 for i, sc in enumerate(scores) if sc.index(min(sc)) == int(eval_data[i]["gold"])
    )
    return correct / n_items


def main() -> None:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = TiktokenGPT2Wrapper()

    # Load and pre-convert the 3 ABCD tasks once
    prepared_tasks: dict[str, dict[str, Any]] = {}
    for spec in ABCD_TASKS:
        p = EVAL_BUNDLE_DIR / "eval_data" / spec["uri"]
        raw_rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        random.Random(1337).shuffle(raw_rows)
        sem_rows: list[dict[str, Any]] = []
        pat = spec["pattern"]
        for r in raw_rows:
            m = pat.match(r["query"])
            assert m is not None, f"Regex failed on {spec['label']}: {r['query'][:120]}"
            sem_rows.append(
                {
                    "query": m.group(1).strip(),
                    "choices": [m.group(2).strip(), m.group(3).strip(), m.group(4).strip(), m.group(5).strip()],
                    "gold": int(r["gold"]),
                }
            )
        prepared_tasks[spec["label"]] = {"spec": spec, "raw": raw_rows, "sem": sem_rows}

    report: dict[str, Any] = {}
    for mspec in GPT2_MODELS:
        repo = mspec["repo"]
        cfg_p = hf_hub_download(repo, "config.json", cache_dir=str(HF_CACHE_DIR))
        st_p = hf_hub_download(repo, "model.safetensors", cache_dir=str(HF_CACHE_DIR))
        cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
        sd = load_safetensors_cpu(st_p)
        model = PureGPT2LM(cfg)
        model.load_hf_bin(sd)
        del sd
        model.to(device=dev, dtype=torch.bfloat16).eval()

        csv_ref = _load_csv_ref(EVAL_BUNDLE_DIR / mspec["csv"])
        csv_lim = int(mspec["csv_max_per_task"])

        m_entry: dict[str, Any] = {
            "repo": repo,
            "core_nc_csv": csv_ref["CORE"]["centered"],
            "tasks_csv_limit": csv_lim,
            "abcd_tasks": {},
        }
        v2_centered_map = {k: v["centered"] for k, v in csv_ref.items() if k != "CORE"}
        v2_250_centered_map = dict(v2_centered_map)

        for lbl, tbundle in prepared_tasks.items():
            sp = tbundle["spec"]
            shots = int(sp["shots"])
            nc_base = float(sp["nc_base"]) / 100.0

            acc_nc_csv = _eval_slice(
                model, tok, tbundle["raw"], max_per_task=csv_lim, shots=shots, delim=sp["nc_delim"], dev=dev
            )
            cent_nc_csv = (acc_nc_csv - nc_base) / (1.0 - nc_base)

            acc_v2_csv = _eval_slice(
                model, tok, tbundle["sem"], max_per_task=csv_lim, shots=shots, delim="\nAnswer: ", dev=dev
            )
            cent_v2_csv = (acc_v2_csv - 0.25) / 0.75

            acc_v2_250 = _eval_slice(
                model, tok, tbundle["sem"], max_per_task=250, shots=shots, delim="\nAnswer: ", dev=dev
            )
            cent_v2_250 = (acc_v2_250 - 0.25) / 0.75

            v2_centered_map[lbl] = cent_v2_csv
            v2_250_centered_map[lbl] = cent_v2_250

            m_entry["abcd_tasks"][lbl] = {
                "csv_nc_acc": csv_ref[lbl]["accuracy"],
                "csv_nc_centered": csv_ref[lbl]["centered"],
                "repro_nc_acc": round(acc_nc_csv, 6),
                "repro_nc_centered": round(cent_nc_csv, 6),
                "v2_csv_lim_acc": round(acc_v2_csv, 6),
                "v2_csv_lim_centered": round(cent_v2_csv, 6),
                "v2_250_acc": round(acc_v2_250, 6),
                "v2_250_centered": round(cent_v2_250, 6),
            }
            print(
                f"[{mspec['id']:10s} | {lbl:32s}] "
                f"CSV_nc={csv_ref[lbl]['centered']:+.4f} (repro={cent_nc_csv:+.4f}) -> "
                f"COREv2={cent_v2_csv:+.4f} (acc={acc_v2_csv:.4f}, @250={cent_v2_250:+.4f})",
                flush=True,
            )

        m_entry["core_v2_metric"] = round(sum(v2_centered_map.values()) / 22.0, 6)
        m_entry["core_v2_250_metric"] = round(sum(v2_250_centered_map.values()) / 22.0, 6)
        m_entry["v2_tasks_centered"] = {k: round(v, 6) for k, v in v2_centered_map.items()}
        print(
            f"==> [{mspec['id']:10s}] COREnc = {m_entry['core_nc_csv']:.6f} | "
            f"COREv2 = {m_entry['core_v2_metric']:.6f} (@250 = {m_entry['core_v2_250_metric']:.6f})",
            flush=True,
        )
        report[mspec["id"]] = m_entry
        del model
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
