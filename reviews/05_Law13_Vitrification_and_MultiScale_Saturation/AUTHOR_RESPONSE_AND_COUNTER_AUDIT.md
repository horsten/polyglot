# AUTHOR_RESPONSE_AND_COUNTER_AUDIT.md — Symmetric Counter-Audit of `REVIEW_NOTES.md` (`Review 05`)

- **Reviewed Package**: `reviews/05_Law13_Vitrification_and_MultiScale_Saturation` (`HEAD = b58827e`)
- **External Reviewer Session**: `2e27a44e-579d-4918-8e33-68f6a7ebeada` (`claude-opus-5-5-high`, `124` transcript entries, `83,742` output tokens)
- **Governance Protocol**: [`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`](../../docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md) §3 (`AGENTS.md` §6.5.5)

---

## 1. Gate-1 CoT-Redaction & Classifier-Hardening Verification (`0 / 124` Hits)

Scanning all `124` transcript lines (`83,742` output tokens) of `2e27a44e-579d-4918-8e33-68f6a7ebeada` confirmed:
- **`0` CoT-summarizer redaction events** (down from `1` in `Review 06`) and **`0` Turn-1 `FileNotFoundError` detours** (`01_audit_law13_vitrification_and_3scale_cpu.py` reproduced bit-identically in `8.2s` on Turn 1).
- All `6` low summary-to-token ratio turns (`steps 51, 54, 108, 112, 118, 123`) were pure script/report generation turns (`write_file` / `send_message` / final response).
- **Governance Validation**: Explicitly specifying sanctioned `BypassSandbox: true` for symlinked archive reads plus plaintext `metrics.jsonl` / `outputs/*.txt` scalar inspection eliminated out-of-sandbox `trainer_state` unpickling and prevented any CoT-classifier false positives, empirically corroborating Trigger `H-A` in [`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`](../../docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md) §1.2.

---

## 2. High-Signal Reviewer Corrections Adopted for Camera-Ready Paper A / C & Monograph

The reviewer executed three independent CPU verification suites (`outputs/reviewer_repro/{r05_varpro_reanalysis,r05_shared_linf,tb_analyze}.py`) and surfaced six major methodological/algebraic improvements that we adopt in full:

1. **Shared-$L_\infty$ Constraint Refutes "+36.1% $\alpha$ Steepening" (`r05_shared_linf.txt`)**:
   - Because Baseline (`PR-13/11/14`) and Unified (`PR-41/25/35`) share the identical `da↔en` corpus and `16,384`-vocab tokenizer, physical consistency requires a shared infinite-capacity corpus floor $L_\infty^* = 0.940$. Under shared $L_\infty^*$, **`alpha_base = 0.3873` and `alpha_unif = 0.3824` coincide**, while Unified lowers the capacity prefactor $A$ by **`-14.6%` (`0.3524 → 0.3008`)**.
   - Model-free at `s = 80,000`, Unified gains shrink in absolute mnats with scale (`-70.3 / -57.2 / -43.9` mnats across `25.8M / 60.3M / 118.7M`), and unconstrained free-$L_\infty$ fits would unphysically cross near `N_circ ≈ 0.30B`. We retire the "+36.1% $\alpha$ steepening" claim and report the shared-$L_\infty$ prefactor reduction + model-free mnat offsets (`t_2 = -46.33, p = 0.00046`).
2. **`Law 13` Re-Scoped to `Tier-2` Within-Lineage Empirical Regularity & Moving-Belay Nucleation Replaced (`§2.1–2.2`)**:
   - Including `evergreen_carnot_v3_solidified @ 270k` (`S_M = 190.3`, Reasoning `36.5%`) removes "zero inversions" ($\rho = +0.916, n = 8$), `4/7` founding checkpoints overlapped the 6-checkpoint probe screening set (`b8be73a` $\to$ `609364e`), and cross-regime looped `PR-25/34` prove architecture/dropout dominate raw $S_{\text{Muon}}$.
   - Quantitatively, Moving-Belay pullback $\gamma_{\text{tether}} = \eta_m \kappa \approx 1.27 \times 10^{-5}\text{/step}$ relaxes only `1.3%–5%` over `1,000–4,000` steps—refuting exponential shadow-pullback wipeout. We replace the nucleation metaphor with **late-phase cumulative angular travel along low-frequency gradient directions** (`Li, Wei & Ma 2019`; `Wen et al. 2024`).
3. **`PR-15` Strict Binary Erratum & Phase-1 `k` Confound (`§2.3`)**:
   - `carnot_muon_knee_mult` (`k`) scaled Phase-1 LR as well as Phase-2 (`+28.9` Epoch-1 `S_Muon` = `39%` of total `+78.7` action gain), and `PR-15`'s historical `[OUTCOME]` block (`2026-12-24`, written prior to codifying strict no-`"PARTIAL"` scoring) used `"PARTIAL"` on two missed thresholds. We will append an `[OUTCOME-ERRATUM]` to `docs/RESEARCH_LOG.md` recording **`2/6 CONFIRMED, 4/6 FALSIFIED` (kill rule not triggered)** alongside exact CPU-reproduced McNemar / bootstrap CIs (`Reasoning +10.8 pp, 95% CI [-4.1, +27.0], p = 0.344`).
4. **`Law 13b / 13d` Consolidated as `Observation 13b` (`§2.5`)**:
   - At `d ≥ 512`, Wave-2 champions (`PR-25/34/35/39`) achieve `Subword/Rare = 36.8%–44.7%` at `S_AdamW = 25–29` while `PR-48` raised `S_AdamW` `+74%` (`41.7`) and lowered `Rare` (`18.4%`), leaving only suggestive small-width (`25.8M`, `d = 384`) support (`PR-47 vs. PR-42`, `11/3`, `p = 0.057`).
5. **Autocorrelation-Robust Block-Bootstrap SEs & Window-Conditional `L_sat` Framing (`§3.2–3.4`)**:
   - Adopt moving-block bootstrap SEs (`2.1×–2.8×` i.i.d. Gauss-Newton SEs, e.g. `α ± 0.028`, `L_sat(60.3M) ± 0.0021`), report matched-horizon `15k..80k` `L_sat(60.3M) = 1.2664` alongside `15k..250k` `1.2901`, remove `"hard container wall / IMPOSSIBLE"` phrasing (`PR-19` reached `1.2908` still descending `-2.0` mnats/`10k`), and drop the Polyak-Ruppert $\mathcal{O}(1/t)$ & Hoffmann `0.34` comparisons (`0` residual DOF across `3` scales).
6. **Like-for-Like `PR-16` `ReLU²` Calibration & Tiebreaker Regex Audit (`§4.3, §5`)**:
   - Correct `PR-16`'s `"-0.0004 nats at T*"` mixed-calibration comparison to the like-for-like **`+5.5` mnat** calibrated gap (`dropout = 0.10`, matching `PR-18`), note the two regex false-negatives caught on `tb_cult_06` (`"henvendte sig til"`) and `tb_prag_03` (`"docks"`) for a future v2 held-out probe freeze (keeping `configs/tiebreaker_probes.yaml` v1 immutable for historical comparability), and add the 6 missing prior-art references (`Li, Wei & Ma 2019`, `Kandpal et al. 2023`, `van Laarhoven 2017`, `Hoffer et al. 2018`, `Zhang et al. 2019`, `Bjorck et al. 2024`).

---

## 3. Symmetric Counter-Audit Nuances Preserved (Gate 3)

1. **`Law 13c` Intermediate Truncation Point (`k = 448` in `outputs/05_*` Lines 20 vs. 38)**:
   - While we agree that at `k = 384` `Neo_350k`'s `+104.4`-mnat bulk NLL hit (`VAL512 = 1.3556` vs. `PR-11`'s `1.3430`) confounds a strict `"100% localized in 385..480"` claim (justifying downgrade to **`Tier 3 / exploratory`** pending band-stop and out-of-sample probes), pure `"convergence-under-damage to a common floor"` does **not** explain the **`k = 448`** step: at `k = 448`, `Neo_350k`'s bulk `VAL512_NLL` (`1.2764`) is still **`-14.2` mnats BETTER (less damaged)** than undamaged `PR-11 @ k = 512` (`1.2906`), yet `Neo_350k` drops `-11.6 pp` (`68.8% → 57.1%`) while `PR-11 @ k = 448` (`VAL512 = 1.3048`) moves `+5.4 pp` (`38.4% → 43.8%`). We preserve this exact `k = 448` vs. `k = 384` distinction in the monograph.
2. **Cross-Regime Reconciliation of `ReLU²` (`dropout = 0.10` `PR-16/18` vs. `dropout = 0.0` `PR-43/44` & Causal LLM `PR-54`)**:
   - In `ARCHITECTURE.md` §7.4, we report **both** regimes side-by-side: under `dropout = 0.10` (`PR-16/18`), post-activation dropout on heavy-tailed `max(0, z)^2` costs `+5.5` mnats iso-param (`+25` mnats at `60k` iso-wall-clock for `49.3M` vs. `60.3M`); under `dropout = 0.0`, that kurtosis penalty vanishes (`PR-43` matches `60.3M` `SwiGLU` `TEST` NLL at `+14.2%` faster Beam-4 decode, and Causal LLM `PR-54` beats iso-param `SwiGLU` by `-14.0` mnats at `+6.7%` MFU).


---

## 4. Second-Pass Resolution & Complete Closure (`REVIEW_NOTES.md` §11)

- **Gate-1 Pass-2 Audit**: `167` total transcript lines, **`0` CoT redactions**.
- **Major Pass-2 Outcome — `Law 13c` Upgraded to `CONFIRMED WITH REFINEMENT` (`Tier 2` Necessity / Double-Dissociation, `r05_bandstop_law13c.{py,txt,json}`)**:
  - Zeroing **only** singular modes `385..480` across all 108 2D matrices (`keeping 1..384 and 481..512`) removes **`-25.9 pp` (`~85%` of the `+30.4 pp` edge; `68.8% → 42.9%`, sign `p = 0.001`)** on `Neo_350k` (`+76.2` mnats `VAL512`, `4.36%` energy) while leaving `PR-11 @ 249k` **completely unchanged (`38.4% → 37.5%`, `-0.9 pp`, `p = 1.000`)** despite `+41.8` mnats `VAL512` damage (`15×` higher sensitivity per mnat of NLL damage on `Neo_350k`), whereas control band-stop `289..384` degrades **both** (`Neo_350k` `-34.9 pp, p < 0.001`; `PR-11` `-16.1 pp, p = 0.031`). We adopt the exact §11.2 `Tier-2` necessity/dissociation wording (dropping `"100%"` and `LASER/LLM-KICK` reconciliation pending gauge-aligned transplant and v2 out-of-sample probes).
- **Full Adoption of §11.1 Precision Notes, 8 Remaining §6/§8 Items, & §11.3 `ReLU²` Caption Standards**:
  - We adopt all four §11.1 precision notes (constrained shared-intercept $L_\infty^* = 0.940$ led by model-free `-70/-57/-44` mnat offsets; `PR-15` underpowered `+6 pp` kill-rule note; retiring `[6:1, 15:1]` corridor & `Theorem 12c` exact-maximum wording; and v2 out-of-sample probe screening to eliminate regression-to-the-mean), all eight §11.1 table items (`Law 14/14b` monotone NLL to `K = 3`, incomplete-factorial caveat on `1.35×`, `Δ ± paired-bootstrap CI` + `1.7×` FLOP disclosure replacing `-Nσ`, `PR-42` raw `-84`-mnat / `+1.39` BLEU framing, Tiebreaker `11–24 pp` single-pair MDE rule, `Law 8c` non-increasing `~0.12`-nat gap & `GD_spikes` trend, `Law 12d` late-`Θ` spectral insensitivity corollary, and `outputs/05` / `Θ` / `solidified`-filter housekeeping), and all five §11.3 `ReLU²` caption disclosures (`PR-43` 3-factor `dropout + loop + v4.2` disclosure, `95% CI [-4.3, +7.1]` `"consistent with parity"`, reporting `PR-43` `en→da` Tiebreaker `21.4%` & `da→en` chrF `p = 0.027`, distinguishing `+14.2%` Beam-4 decode speedup from `49.3M`'s `+17%` training speedup, and citing `PR-54` as a single-seed causal-LM observation).
