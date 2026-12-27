"""Temporal Epistemic Truthiness Scoreboard & Classification-Only Probation Buffer.

Implements online world-model vs. training-corpus epistemic self-auditing for Causal LLMs:
  1. Direct-mapped vectorized tensor scoreboard (`2^table_bits` slots, zero Python per-token
     loops and zero per-step GPU->CPU `.item()` pipeline syncs) keyed by an unbroken 8-token
     intra-document prefix + target token hash (`pos_in_doc >= 8`, never crossing `<|bos|>`).
  2. Two-exposure temporal self-classification:
     - First exposure (`step >= warmup_steps`, `NLL >= record_nll`): records `(tag, anchor_nll,
       anchor_step, weight=1.0)` without penalizing unseen surprises.
     - Re-exposure (`step - anchor_step >= min_recheck_steps`): compares current `NLL_now`
       against `anchor_nll`:
         * Exoneration (`NLL_now - anchor_nll <= -exonerate_delta`): the maturing world model
           moved *toward* the token (e.g. coherent true exceptions like "Tour de Yorkshire");
           restores `weight = 1.0` and ratchets `anchor_nll` downward.
         * Confident Rejection (`NLL_now > suspect_nll`, `ΔNLL = NLL_now - anchor_nll > 0`, AND
           Shannon predictive entropy `H_now < entropy_max`): despite prior exposure, the
           sharper world model confidently predicts an alternative and rejects the corpus token
           more strongly (e.g. typos/malapropisms like "chick morality" or broken scrapes);
           smoothly tempers gradient weight to
             `w = max(min_weight, exp(-gamma * ΔNLL * (1 - H_now / entropy_max)))`
           while preserving `anchor_nll` so future world-model shifts can still re-exonerate it.
         * High-Entropy Uncertainty (`H_now >= entropy_max`): keeps `weight = 1.0`.
  3. Optional bounded FIFO Classification-Only Probation Queue (`probation_capacity > 0`):
     retains sequences containing newly recorded high-surprise tokens and re-evaluates them
     strictly in `torch.no_grad()` after `min_recheck_steps` so single-pass streams can also
     update token truthiness without taking memorization gradient steps.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import torch
import torch.nn.functional as F

# 9 distinct positive 62-bit odd mixing primes (< 2^63 for safe signed int64 arithmetic)
_HASH_PRIMES: tuple[int, ...] = (
    0x2545F4914F6CDD1D,
    0x1F83D9ABFB41BD6B,
    0x5BE0CD19137E2179,
    0x3C6EF372FE94F82B,
    0x14057B7EF767814F,
    0x27D4EB2F165667C5,
    0x369DEA0F31A53F85,
    0x2F6E2B154A7C15D3,
    0x165667B19E3779F9,
)

_CONTEXT_LEN = 8


class EpistemicScoreboard:
    """Vectorized direct-mapped token truthiness scoreboard with optional `no_grad` probation."""

    def __init__(
        self,
        *,
        bos_token_id: int,
        device: torch.device,
        table_bits: int = 23,
        warmup_steps: int = 400,
        min_recheck_steps: int = 800,
        record_nll: float = 3.8,
        suspect_nll: float = 4.5,
        entropy_max: float = 0.75,
        exonerate_delta: float = 0.20,
        penalty_gamma: float = 1.25,
        min_weight: float = 0.25,
        probation_capacity: int = 0,
        stale_evict_steps: int = 20_000,
    ) -> None:
        if not (8 <= table_bits <= 26):
            raise ValueError(f"table_bits must be in [8, 26], got {table_bits}")
        self.bos_token_id = int(bos_token_id)
        self.device = device
        self.table_bits = int(table_bits)
        self.num_slots = 1 << self.table_bits
        self.slot_mask = self.num_slots - 1

        self.warmup_steps = int(warmup_steps)
        self.min_recheck_steps = int(min_recheck_steps)
        self.record_nll = float(record_nll)
        self.suspect_nll = float(suspect_nll)
        self.entropy_max = float(entropy_max)
        self.exonerate_delta = float(exonerate_delta)
        self.penalty_gamma = float(penalty_gamma)
        self.min_weight = float(min_weight)
        self.probation_capacity = max(0, int(probation_capacity))
        self.stale_evict_steps = max(1, int(stale_evict_steps))

        # Direct-mapped table (`12` bytes/slot: `2^23` = 100.7 MiB)
        self.slot_tag = torch.zeros(self.num_slots, device=device, dtype=torch.int32)
        self.slot_nll = torch.zeros(self.num_slots, device=device, dtype=torch.float16)
        self.slot_step = torch.zeros(self.num_slots, device=device, dtype=torch.int32)
        self.slot_weight = torch.ones(self.num_slots, device=device, dtype=torch.float16)

        # Window telemetry accumulators kept on device to avoid per-step GPU->CPU syncs
        self._win_valid = torch.zeros((), device=device, dtype=torch.int64)
        self._win_recorded = torch.zeros((), device=device, dtype=torch.int64)
        self._win_hits = torch.zeros((), device=device, dtype=torch.int64)
        self._win_rejected = torch.zeros((), device=device, dtype=torch.int64)
        self._win_exonerated = torch.zeros((), device=device, dtype=torch.int64)
        self._win_damped_active = torch.zeros((), device=device, dtype=torch.int64)
        self._win_damped_w_sum = torch.zeros((), device=device, dtype=torch.float32)
        self._probation_rechecks = 0

        self._probation_queue: deque[tuple[int, torch.Tensor, torch.Tensor]] = deque(
            maxlen=self.probation_capacity if self.probation_capacity > 0 else None
        )

    @property
    def table_bytes(self) -> int:
        return self.num_slots * 12

    @torch.no_grad()
    def compute_context_keys(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(slot_idx, slot_tag, valid_mask)` for unbroken 8-token intra-doc prefixes."""
        bsz, seqlen = input_ids.shape
        if seqlen < _CONTEXT_LEN:
            zeros_l = torch.zeros_like(input_ids, dtype=torch.long)
            zeros_i = torch.zeros_like(input_ids, dtype=torch.int32)
            zeros_b = torch.zeros_like(input_ids, dtype=torch.bool)
            return zeros_l, zeros_i, zeros_b

        k = _CONTEXT_LEN
        t_valid_len = seqlen - (k - 1)
        # Valid intra-document target at t >= k-1:
        #   - labels[:, t] >= 0 and labels[:, t] != bos_id
        #   - none of input_ids[:, t-k+2 .. t] is bos_id (input_ids[:, t-k+1] MAY be bos_id)
        y_tail = labels[:, k - 1 :]
        valid_tail = (y_tail >= 0) & (y_tail != self.bos_token_id)

        h = y_tail.to(torch.int64) * _HASH_PRIMES[k]
        for j in range(k):
            tok_slice = input_ids[:, j : j + t_valid_len]
            if j >= 1:
                valid_tail = valid_tail & (tok_slice != self.bos_token_id)
            mixed = (tok_slice.to(torch.int64) + (j + 1) * 1315423911) * _HASH_PRIMES[j]
            h = (h ^ mixed) * 0x100000001B3

        # Final avalanche mix
        h = h ^ ((h >> 29) & 0x7FFFFFFFF)
        h = h * 0x165667B19E3779F9
        h = h ^ ((h >> 31) & 0x1FFFFFFFF)

        idx_tail = h & self.slot_mask
        tag_tail = (((h >> self.table_bits) & 0x3FFFFFFF) | 1).to(torch.int32)

        slot_idx = torch.zeros((bsz, seqlen), device=input_ids.device, dtype=torch.long)
        slot_tag = torch.zeros((bsz, seqlen), device=input_ids.device, dtype=torch.int32)
        valid_mask = torch.zeros((bsz, seqlen), device=input_ids.device, dtype=torch.bool)

        slot_idx[:, k - 1 :] = idx_tail
        slot_tag[:, k - 1 :] = tag_tail
        valid_mask[:, k - 1 :] = valid_tail
        return slot_idx, slot_tag, valid_mask

    @torch.no_grad()
    def _update_and_score(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        logits: torch.Tensor,
        per_tok_nll: torch.Tensor,
        *,
        step: int,
        allow_record: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update scoreboard entries and return `(weights_fp32, newly_recorded_mask)`."""
        weights = torch.ones_like(per_tok_nll, dtype=torch.float32)
        if step < self.warmup_steps:
            return weights, torch.zeros_like(per_tok_nll, dtype=torch.bool)

        idx, tag, valid = self.compute_context_keys(input_ids, labels)
        self._win_valid += valid.sum()

        flat_idx = idx.reshape(-1)
        flat_tag = tag.reshape(-1)
        flat_valid = valid.reshape(-1)
        flat_nll = per_tok_nll.detach().float().reshape(-1)

        cur_tag = self.slot_tag[flat_idx]
        cur_step = self.slot_step[flat_idx]
        cur_w = self.slot_weight[flat_idx].float()
        cur_anchor_nll = self.slot_nll[flat_idx].float()

        is_hit = flat_valid & (cur_tag == flat_tag)
        self._win_hits += is_hit.sum()

        # Start any matched token from its stored scoreboard weight
        flat_weights = torch.where(is_hit, cur_w, torch.ones_like(flat_nll))

        # Re-evaluate matched tokens once `min_recheck_steps` have elapsed since anchor
        due_hit = is_hit & ((int(step) - cur_step) >= self.min_recheck_steps)
        if bool(due_hit.any()):
            delta_nll = flat_nll - cur_anchor_nll

            # 1. Exoneration: world model moved toward the token (`delta_nll <= -exonerate_delta`)
            exon_mask = due_hit & (delta_nll <= -self.exonerate_delta)
            if bool(exon_mask.any()):
                exon_slots = flat_idx[exon_mask]
                self.slot_weight[exon_slots] = 1.0
                self.slot_nll[exon_slots] = flat_nll[exon_mask].clamp(0.0, 65000.0).to(
                    torch.float16
                )
                self.slot_step[exon_slots] = int(step)
                flat_weights = torch.where(exon_mask, torch.ones_like(flat_weights), flat_weights)
                self._win_exonerated += exon_mask.sum()

            # 2. Candidate flawed-token rejection (`NLL_now > suspect_nll` and `delta_nll > 0`)
            cand_mask = due_hit & (flat_nll > self.suspect_nll) & (delta_nll > 0.0)
            if bool(cand_mask.any()):
                flat_logits = logits.detach().reshape(-1, logits.size(-1))
                cand_logits = flat_logits[cand_mask].float()
                log_p = F.log_softmax(cand_logits, dim=-1)
                ent = -(log_p.exp() * log_p).sum(dim=-1)  # Shannon H in nats

                conf_sub = ent < self.entropy_max
                cand_positions = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)

                # High-entropy candidates (`H >= entropy_max`) reflect genuine uncertainty -> w = 1.0
                high_h_pos = cand_positions[~conf_sub]
                if high_h_pos.numel() > 0:
                    high_h_slots = flat_idx[high_h_pos]
                    self.slot_weight[high_h_slots] = 1.0
                    flat_weights[high_h_pos] = 1.0

                # Low-entropy rejected candidates (`H < entropy_max` & `ΔNLL > 0`) -> smooth temper
                if bool(conf_sub.any()):
                    rej_pos = cand_positions[conf_sub]
                    rej_ent = ent[conf_sub]
                    rej_delta = delta_nll[rej_pos]
                    conf_factor = (1.0 - rej_ent / max(1e-6, self.entropy_max)).clamp(0.0, 1.0)
                    new_w = torch.exp(-self.penalty_gamma * rej_delta * conf_factor).clamp(
                        min=self.min_weight, max=1.0
                    )
                    rej_slots = flat_idx[rej_pos]
                    self.slot_weight[rej_slots] = new_w.to(torch.float16)
                    flat_weights[rej_pos] = new_w
                    self._win_rejected += rej_pos.numel()

        # 3. Record newly encountered high-surprise tokens (`weight = 1.0` on first sight)
        rec_mask = torch.zeros_like(flat_valid)
        if allow_record:
            can_claim = (cur_tag == 0) | (
                (cur_tag != flat_tag)
                & (cur_w >= 0.99)
                & ((int(step) - cur_step) >= self.stale_evict_steps)
            )
            rec_mask = flat_valid & (~is_hit) & can_claim & (flat_nll >= self.record_nll)
            if bool(rec_mask.any()):
                rec_slots = flat_idx[rec_mask]
                self.slot_tag[rec_slots] = flat_tag[rec_mask]
                self.slot_nll[rec_slots] = flat_nll[rec_mask].clamp(0.0, 65000.0).to(torch.float16)
                self.slot_step[rec_slots] = int(step)
                self.slot_weight[rec_slots] = 1.0
                self._win_recorded += rec_mask.sum()

        damped_now = flat_weights < 0.999
        self._win_damped_active += damped_now.sum()
        if bool(damped_now.any()):
            self._win_damped_w_sum += flat_weights[damped_now].sum()

        return flat_weights.view_as(per_tok_nll), rec_mask.view_as(valid)

    @torch.no_grad()
    def compute_weights(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        logits: torch.Tensor,
        per_tok_nll: torch.Tensor,
        *,
        step: int,
    ) -> torch.Tensor:
        """Score microbatch tokens, update scoreboard, and enqueue optional probation rows."""
        weights, rec_mask_2d = self._update_and_score(
            input_ids,
            labels,
            logits,
            per_tok_nll,
            step=step,
            allow_record=True,
        )
        if self.probation_capacity > 0 and step >= self.warmup_steps:
            # Enqueue rows containing newly recorded high-surprise (`> suspect_nll`) tokens
            high_new = rec_mask_2d & (per_tok_nll.detach() > self.suspect_nll)
            if bool(high_new.any()):
                row_flags = high_new.any(dim=1)
                row_indices = torch.nonzero(row_flags, as_tuple=False).squeeze(-1)
                # Cap enqueues per microbatch to keep classification overhead tiny
                for r_idx in row_indices[:2].tolist():
                    if len(self._probation_queue) < self.probation_capacity:
                        self._probation_queue.append(
                            (
                                int(step),
                                input_ids[r_idx].detach().cpu(),
                                labels[r_idx].detach().cpu(),
                            )
                        )
        return weights

    @torch.no_grad()
    def run_due_probation_classifications(
        self,
        raw_model: torch.nn.Module,
        *,
        step: int,
        max_sequences: int = 8,
        autocast_ctx: Any | None = None,
    ) -> int:
        """Re-evaluate due probation sequences strictly in `no_grad` (`classification-only`)."""
        if self.probation_capacity <= 0 or not self._probation_queue:
            return 0
        due_xs: list[torch.Tensor] = []
        due_ys: list[torch.Tensor] = []
        while (
            self._probation_queue
            and len(due_xs) < max_sequences
            and (int(step) - self._probation_queue[0][0]) >= self.min_recheck_steps
        ):
            _, x_cpu, y_cpu = self._probation_queue.popleft()
            due_xs.append(x_cpu)
            due_ys.append(y_cpu)

        if not due_xs:
            return 0

        was_training = raw_model.training
        raw_model.eval()
        try:
            x_batch = torch.stack(due_xs, dim=0).to(self.device, non_blocking=True)
            y_batch = torch.stack(due_ys, dim=0).to(self.device, non_blocking=True)
            if autocast_ctx is not None:
                with autocast_ctx:
                    out = raw_model(x_batch, labels=y_batch, loss_reduction="none")
            else:
                out = raw_model(x_batch, labels=y_batch, loss_reduction="none")
            assert out.loss is not None
            self._update_and_score(
                x_batch,
                y_batch,
                out.logits,
                out.loss,
                step=step,
                allow_record=False,
            )
            self._probation_rechecks += len(due_xs)
            return len(due_xs)
        finally:
            if was_training:
                raw_model.train()

    @torch.no_grad()
    def pop_window_stats(self) -> dict[str, float | int]:
        """Read and reset accumulated window telemetry (called only on `log_every` steps)."""
        valid = max(1, int(self._win_valid.item()))
        recorded = int(self._win_recorded.item())
        hits = int(self._win_hits.item())
        rejected = int(self._win_rejected.item())
        exonerated = int(self._win_exonerated.item())
        damped = int(self._win_damped_active.item())
        mean_damped_w = (
            float(self._win_damped_w_sum.item()) / damped if damped > 0 else 1.0
        )
        prob_done = self._probation_rechecks

        self._win_valid.zero_()
        self._win_recorded.zero_()
        self._win_hits.zero_()
        self._win_rejected.zero_()
        self._win_exonerated.zero_()
        self._win_damped_active.zero_()
        self._win_damped_w_sum.zero_()
        self._probation_rechecks = 0

        return {
            "epistemic_hit_pct": round(100.0 * hits / valid, 3),
            "epistemic_recorded": recorded,
            "epistemic_rejected": rejected,
            "epistemic_exonerated": exonerated,
            "epistemic_damped_pct": round(100.0 * damped / valid, 4),
            "epistemic_mean_damped_w": round(mean_damped_w, 4),
            "epistemic_probation_checked": prob_done,
        }

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """Serialize full scoreboard tables, window counters, and probation queue for resume."""
        return {
            "table_bits": self.table_bits,
            "slot_tag": self.slot_tag.detach().cpu().clone(),
            "slot_nll": self.slot_nll.detach().cpu().clone(),
            "slot_step": self.slot_step.detach().cpu().clone(),
            "slot_weight": self.slot_weight.detach().cpu().clone(),
            "win_valid": int(self._win_valid.item()),
            "win_recorded": int(self._win_recorded.item()),
            "win_hits": int(self._win_hits.item()),
            "win_rejected": int(self._win_rejected.item()),
            "win_exonerated": int(self._win_exonerated.item()),
            "win_damped_active": int(self._win_damped_active.item()),
            "win_damped_w_sum": float(self._win_damped_w_sum.item()),
            "probation_rechecks": int(self._probation_rechecks),
            "probation_queue": [
                (int(s), x.detach().cpu().clone(), y.detach().cpu().clone())
                for s, x, y in self._probation_queue
            ],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scoreboard tables, window counters, and probation queue in-place."""
        if int(state.get("table_bits", -1)) != self.table_bits:
            return
        self.slot_tag.copy_(state["slot_tag"].to(device=self.device, dtype=torch.int32))
        self.slot_nll.copy_(state["slot_nll"].to(device=self.device, dtype=torch.float16))
        self.slot_step.copy_(state["slot_step"].to(device=self.device, dtype=torch.int32))
        self.slot_weight.copy_(state["slot_weight"].to(device=self.device, dtype=torch.float16))
        self._win_valid.fill_(int(state.get("win_valid", 0)))
        self._win_recorded.fill_(int(state.get("win_recorded", 0)))
        self._win_hits.fill_(int(state.get("win_hits", 0)))
        self._win_rejected.fill_(int(state.get("win_rejected", 0)))
        self._win_exonerated.fill_(int(state.get("win_exonerated", 0)))
        self._win_damped_active.fill_(int(state.get("win_damped_active", 0)))
        self._win_damped_w_sum.fill_(float(state.get("win_damped_w_sum", 0.0)))
        self._probation_rechecks = int(state.get("probation_rechecks", 0))
        self._probation_queue.clear()
        for item in state.get("probation_queue", []) or []:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                self._probation_queue.append(
                    (int(item[0]), item[1].detach().cpu().clone(), item[2].detach().cpu().clone())
                )
