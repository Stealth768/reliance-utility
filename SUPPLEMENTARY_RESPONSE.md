# Supplementary Material & Point-by-Point Response to Reviewers

**Paper Title:** Measuring Retained Visual Reliance and Utility Misalignment in Vision-Language Models  
**Authors:** Mohammed Farhan Siddiqui, Pallavi Joshi, Ankit Jain, and Uma Rani*  
**Companion LaTeX Source:** `paper_extended/supplementary.tex` (`comsia2026_supplementary_overleaf.zip`)

---

## 1. Overview Matrix of Revisions

| ID | Reviewer / Committee Request | Camera-Ready Location | Action & Supp. Ref. |
| :--- | :--- | :--- | :--- |
| **R1.1** | Counterfactual validation beyond raw JSD | Sec. 2.1, Sec. 3.2, Sec. 5–6, Lim. 8 | Behavioral controls (Tables S1–S2) |
| **R1.2** | Denominator instability in $\hat{R}(S)=R(S)/R(0)$ | Sec. 3.2, Sec. 7, Table 5, Lim. 3 | Raw & $\epsilon$-stabilized metrics (Table S3) |
| **R1.3** | Uniqueness & continuity of $S^*$ and $\text{MI}$ | Sec. 3.2, Eq. (2) | Formal infimum def. (Sec. 2) |
| **R1.4** | PSNR calibration of corruption operators | Sec. 3.1 | PSNR calibration (Table S4) |
| **R1.5** | Synthetic benchmark distribution/noise sweep | Sec. 4, Fig. 1 | $\sigma_A$ & $\gamma$ sweeps (Table S5) |
| **R1.6** | Visual-token conditioning vs. priors/attention | Sec. 5, Lim. 8 | Floor/null ablations (Tables S1–S2) |
| **R1.7** | AI2D replication statistics and CIs | Sec. 6.1, Table 2 | Full Main + Qwen Rep (Table S6) |
| **R1.8** | Teacher forcing vs. free-running generation | Sec. 6.2, Table 3 | Free-gen comparison (Table S7) |
| **R1.9** | $B=10{,}000$ bootstrap & paired dependencies | Sec. 3.4, Sec. 6.4, Table 4, Lim. 2 | $B=10{,}000$ Holm check (Table S8) |
| **R1.10** | Resolution of Table 5 dropout contradiction | Sec. 7, Table 5, Lim. 3 | $\text{MI}_{\text{raw}}$ analysis (Table S3) |
| **R1.11** | Donor derangement variance beyond 4 seeds | Sec. 6.3, Fig. 3(b), Lim. 6 | 4-seed ANOVA (Table S9) |
| **R1.12** | Full checkpoints, settings, hardware, scripts | Sec. 3.4 | Reproducibility specs (Table S10) |
| **R2.1** | Start with Intro, contributions, organization | Sec. 1 | Added structured Intro |
| **R2.2** | Extend literature review | Sec. 2 (2.1–2.3), 15 refs | Expanded Related Work |
| **R2.3** | Graphical comparative study | Figs. 1, 2, 3 | Added 3 multi-panel figs |
| **R2.4** | Improve language | Secs. 1–9, Supp. | Revised & proofread prose |
| **R2.5** | Limitations before Conclusion | Sec. 8 (Items 1–8) | Added 8 limitations |
| **R2.6** | Add more results and discussion | Sec. 6, Sec. 7, Sec. 8 | Added extension & Tables S1–S9 |
| **R2.7** | Cite all references in text | Secs. 1–7 (15/15 cited) | Verified all 15 citations |
| **R2.8** | Higher-resolution figures | Vector PDFs (Figs. 1–3) | Exported vector PDFs |
| **C1–C6** | Datasets, details, complete refs, editable math/tables | Sec. 3.4, Refs, Eq. (1)–(3), Tab. 1–5 | Verified (Sec. 4) |

---

## 2. Point-by-Point Response to Reviewer 1

- **R1.1:** Output divergence alone does not mechanically prove semantic reasoning, so we apply three behavioral controls (Sec. 3.2, Sec. 5–6, Tables S1–S2):  
  (a) *Matched-PSNR Swapblend vs. Gaussian Counterfactuals:* Incongruent donor scenes yield higher reliance than PSNR-matched Gaussian noise across all six directional tests (Tables 1–3; $\Delta\hat{R}(1) \in [+0.112, +0.513]$, Holm $p_{\text{adj}} \le 0.0006$ at $B=10{,}000$), ruling out pure pixel-destruction effects.  
  (b) *Floor-JSD Decomposition (Tables S1–S2):* On items retaining top-1 argmax agreement with $B_{\text{null}}$, floor JSD is $0.0047$ bits for Qwen2-VL-2B ($3.55\%$ floor fraction, $28.18\times$ swap-to-floor ratio against $R(1)=0.1337$) and stays $\le 43.24\%$ for SmolVLM ($2.31\times$) and LLaVA-1.5-7B ($2.36\times$).  
  (c) *Scope Boundary:* JSD remains a behavioral proxy (Sec. 3.2, Limitation 8); same-category object edits and internal attention probing are left for future work.
- **R1.2:** Sec. 3.2 (Eq. 1–2), Sec. 7, Table 5, and Limitation 3 add additive stabilized reliance $\hat{R}_{\epsilon}(S) = R(S)/(R(0) + 0.05)$ and raw $\text{MI}_{\text{raw}}$ alongside $\hat{R}(S)$. Table S3 confirms $\hat{R}_{0.05}(1)$ stays bounded in $[1.603, 4.272]$ while $R(0)$ collapses ($0.331 \to 0.024$).
- **R1.3:** Sec. 3.2 (Eq. 2) defines $S^* = \inf \{S \in [0, 1] \mid U_{\text{smooth}}(S) \le 0\}$ over a 3-point smoothed utility curve (defaulting to $S^* = 1$ if strictly positive), guaranteeing uniqueness despite local noise. Piecewise-linear interpolation over the discrete $S$ grid ensures integrability of $\text{MI}/\text{MI}_{\text{raw}}$, and bootstrap non-crossing fractions are logged in `results/derived/vlm_main_summary.csv`.
- **R1.4:** Per Sec. 3.1 and Table S4, variance-matched Gaussian noise $\mathcal{N}(128, \sigma_{\text{img}})$ gives quadratic MSE scaling ($\approx 2S^2\sigma_{\text{img}}^2$) matching Swapblend within $\le 0.1$ dB ($22.5\text{–}22.6$, $16.5\text{–}16.6$, and $10.5\text{–}10.6$ dB at $S=0.25, 0.50, 1.00$). Patch occlusion ($28\times 28$ gray-$128$ blocks) scales linearly ($19.5\text{–}19.6$, $16.5\text{–}16.6$, $13.5\text{–}13.6$ dB).
- **R1.5:** In Sec. 4 and Table S5, sweeping modality-A noise $\sigma_A \in \{0.3, 0.5, 0.8\}$ (5 seeds, $N=2000$/seed) preserves the exact ordering $\text{MI}(\text{Oracle}) < \text{MI}(\text{Gated}) < \text{MI}(\text{Partial}) < \text{MI}(\text{Fixed})$ across every noise level and null baseline (`synthetic_summary_v04.csv`). Gate sharpness $\gamma \ge 4.0$ tightens `SharpGatedModel` $\text{MI}$ into $[0.425, 0.470]$.
- **R1.6:** Three controls isolate output sources (Sec. 5, Tables S1–S2): $B_{\text{null}}$ removes text priors ($0.0047$-bit floor vs. $R(1)=0.1337$ on Qwen2-VL-2B); switching `removed` vs. `black` null shifts LLaVA pooled $\hat{R}(1)$ ($0.571 \to 0.501$) and Gaussian $U(1)$ ($-0.013 \to +0.001$) to isolate dummy visual tokens; and Gaussian noise flattens covariance ($\hat{R}(1) \in [0.168, 0.381]$) while Swapblend keeps patch statistics ($[0.470, 0.578]$). Internal cross-attention probing remains future work (Limitation 8).
- **R1.7:** Table 2 and Table S6 report clean, null, and $S=1$ accuracies with 95% CIs on AI2D Main ($N=500$, all 3 models) plus Qwen2-VL-2B AI2D Replication ($N=400$: $\hat{R}(1)=0.681$ $[0.586, 0.788]$ vs. Gaussian $0.233$ $[0.183, 0.289]$). Under pre-declared compute budgets, full 3-model replication ran on A-OKVQA MC ($N=445$, Table 1), leaving SmolVLM/LLaVA AI2D replication for future work.
- **R1.8:** Open-ended evaluation (Sec. 6.2, Table 3) runs both teacher-forced JSD along $A^*$ and free greedy decoding ($\le 8$ tokens). Table S7 shows Swapblend answer-change rates of $90.6\%$ (Qwen), $89.4\%$ (SmolVLM), and $84.0\%$ (LLaVA), dropping VQA soft accuracy from $0.572\text{–}0.588$ below null ($0.142\text{–}0.196$) to $0.097\text{–}0.135$ ($U_{\text{open}}(1) \in [-0.062, -0.045]$).
- **R1.9:** Paired tests resample matched question indices identically across Swapblend and Gaussian arms (Sec. 3.4, Table 4, Limitation 2). Re-running $\{H4a\text{–}c, H6a\text{–}c\}$ at $B=10{,}000$ resamples (seed 42) gives $k=0/10{,}000$ violations everywhere ($\hat{p}=1/10001 < 0.0001$, Holm $p_{\text{adj}} \le 0.0006$; Table S8) with FWER control at $\alpha=0.05$.
- **R1.10:** In Sec. 7, Table 5, and Table S3, increasing Fashion-MNIST dropout $p$ ($0.00 \to 0.50$) raises null accuracy ($0.562 \to 0.858$) and shrinks $R(0)$ $13.9\times$ ($0.331 \to 0.024$), inflating $\hat{R}(1) = R(1)/R(0)$. Tracking raw $R(1)$ ($0.611 \to 0.148$), $\text{MI}_{\text{raw}}$ ($0.548 \to 0.088$), and $\hat{R}_{0.05}(1) \in [1.603, 4.272]$ confirms dropout monotonically lowers raw misalignment.
- **R1.11:** Table S9 reports all 12 seed-by-model estimates across $\{0, 11, 12, 13\}$ ($N=500$; empirical ranges $0.048\text{–}0.064$, overlapping CIs; Sec. 6.3, Fig. 3(b)). One-way ANOVA attributes most variance to architecture rather than seed ($F=7.793, p=0.0109$, $63.4\%/36.6\%$, $\sqrt{\text{MSE}}=0.0247$; `rebuttal_quick_metrics.py` gives $F=7.751, p=0.0110, 66.0\%/34.0\%, \sigma_{\text{donor}}=0.0227$), with $>4$-seed sweeps left for future GPU runs (Limitation 6).
- **R1.12:** Sec. 3.4 and Table S10 specify all HuggingFace checkpoints, 4-bit NF4 quantization, deterministic decoding ($T=0.0$, top-$p=1.0$, batch 1), corruption settings, dataset links, fixed seeds (`0, 1, 42, {0,11,12,13}`), T4/A100 hardware, and repo scripts (`src/`, `scripts/`).

---

## 3. Point-by-Point Response to Reviewer 2

- **R2.1:** Sec. 1 starts with motivation, explicit Contributions, and Paper Organization (Secs. 2–9).
- **R2.2:** Sec. 2 expands Related Work into three subsections citing 15 references.
- **R2.3:** Figs. 1–3 present comparative multi-panel curves and 4-seed stability intervals.
- **R2.4:** Camera-ready additions, captions, and formulas were revised for clarity while retaining authorial prose; this supplement is proofread throughout.
- **R2.5:** Sec. 8 (`Discussion and Limitations`) immediately precedes Conclusion (Sec. 9) with eight explicit limitations.
- **R2.6:** Secs. 6–7 add AI2D, Open-Ended generation, 4-seed ANOVA, Holm tests, Fashion-MNIST dropout, and Tables S1–S9.
- **R2.7:** All 15 references in the bibliography are cited in Secs. 1–7 (`0` uncited, `0` missing).
- **R2.8:** Figs. 1–3 use lossless vector PDFs rather than raster bitmaps.

---

## 4. Compliance with Program Committee Checklist

- **C1–C6:** Public dataset links (A-OKVQA, AI2D, Fashion-MNIST) and full implementation details appear in Sec. 3.4 and Table S10; all 15 references follow Springer LNNS format with zero self-citations; all prose was manually checked; and Eq. (1)–(3) and Tables 1–5 are editable LaTeX.
