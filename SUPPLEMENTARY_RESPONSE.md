# Supplementary Material & Point-by-Point Response to Reviewers

**Paper Title:** Measuring Retained Visual Reliance and Utility Misalignment in Vision-Language Models  
**Authors:** Mohammed Farhan Siddiqui, Pallavi Joshi, Ankit Jain, and Uma Rani*  
**Companion LaTeX Source:** `paper_extended/supplementary.tex` (and standalone Overleaf bundle `comsia2026_supplementary_overleaf.zip`)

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

- **R1.1 (Counterfactual validation beyond raw JSD):**  
  Output-distribution divergence alone does not mechanically verify semantic visual reasoning. To separate meaningful conditioning shifts from baseline stochasticity or generic noise, our protocol uses three behavioral controls (Sec. 3.2, Sec. 5–6, Tables S1–S2):
  (a) Across matched-PSNR Swapblend vs. Gaussian perturbations, semantically incongruent donor images induce strictly larger reliance than Gaussian noise across A-OKVQA MC ($\Delta\hat{R}(1) \in [+0.112, +0.319]$, Table 1), AI2D ($\Delta\hat{R}(1) \in [+0.221, +0.413]$, Table 2), and Open-Ended generation ($\Delta\hat{R}_{\text{open}}(1) \in [+0.257, +0.513]$, Table 3; Holm $p_{\text{adj}} \le 0.0006$ at $B=10{,}000$).
  (b) Floor-JSD decomposition (Table S1) isolates pure null-agreement stochastic noise ($0.0047$ bits / $3.55\%$ floor fraction for Qwen2-VL-2B; $28.18\times$ swap-to-floor ratio; $2.31\times$–$2.36\times$ for SmolVLM and LLaVA-1.5-7B).
  (c) As noted in Sec. 3.2 and Limitation 8, JSD serves as a black-box behavioral proxy; isolating causal semantic grounding from visual-token conditioning via same-category object edits and intermediate-layer attention probing is left for future mechanistic work.

- **R1.2 & R1.10 (Denominator instability & Table 5 modality dropout contradiction):**  
  Sec. 3.2 (Eq. 1–2), Sec. 7, Table 5, Limitation 3, and Table S3 report unnormalized $R(1)$, additive Laplace-stabilized $\hat{R}_{0.05}(1) = R(1)/(R(0)+0.05) \in [1.603, 4.272]$, and unnormalized $\text{MI}_{\text{raw}}$. As Fashion-MNIST dropout $p$ increases $0.00 \to 0.10 \to 0.25 \to 0.50$, null accuracy improves ($0.562 \to 0.858$) while $R(0)$ shrinks $13.9\times$ ($0.331 \to 0.024$). Raw reliance $R(1)$ declines monotonically ($0.611 \to 0.452 \to 0.330 \to 0.148$) and $\text{MI}_{\text{raw}}$ declines strictly monotonically ($0.548 \to 0.256 \to 0.178 \to 0.088$), resolving the contradiction: dropout monotonically reduces raw misalignment, and normalized inflation is purely a small-denominator artifact.

- **R1.3 (Uniqueness & continuity of $S^*$ and MI):**  
  In Sec. 3.2 (Eq. 2), $S^* = \inf\{S \in [0,1] \mid U_{\text{smooth}}(S) \le 0\}$ is defined over the 3-point moving average $U_{\text{smooth}}(S)$ (with $S^* = 1$ if strictly positive). Taking the infimum on compact $[0,1]$ guarantees existence and uniqueness even with local empirical oscillations, and piecewise linear interpolation ensures well-defined integration of $\text{MI}$ and $\text{MI}_{\text{raw}}$ over $[S^*, 1]$. Bootstrap non-crossing rates are recorded in `results/derived/vlm_main_summary.csv`.

- **R1.4 (PSNR calibration across corruption operators):**  
  Sec. 3.1 and Table S4 calibrate image-space PSNR across operators. Matching Gaussian noise standard deviation to per-image $\sigma_{\text{img}}$ around mean 128 yields quadratic MSE scaling ($\approx 2S^2\sigma_{\text{img}}^2$) for both Swapblend ($22.59 \to 16.57 \to 10.55$\,dB) and Gaussian Blend ($22.66 \to 16.64 \to 10.62$\,dB), while $28\times 28$ Patch Occlusion scales linearly in $S$ ($19.59 \to 16.57 \to 13.56$\,dB).

- **R1.5 (Synthetic distribution & noise-level generalization):**  
  Sec. 4 and Table S5 report all four architectures across modality-A noise levels $\sigma_A \in \{0.3, 0.5, 0.8\}$ (5 seeds, $N=2000$/seed, `removed` null) alongside the `SharpGatedModel` gate-steepness sweep ($\gamma \in [0.5, 16.0]$) and alternate null baselines (`removed`, `zeros`, `mean`). Across all noise levels, the architectural ranking holds: $\text{MI}(\text{OracleGatedModel}) < \text{MI}(\text{GatedModel}) < \text{MI}(\text{PartialGatedModel}) < \text{MI}(\text{FixedModel})$.

- **R1.6 (Visual-token conditioning vs. language priors & attention):**  
  Explicit subtraction of $B_{\text{null}}$ removes text-only language priors (validated by the low floor JSD in Table S1). Switching between `removed` and `black` null baselines (Table S2) separates dummy visual-token presence (LLaVA pooled $\hat{R}(1): 0.571 \to 0.501$) from natural patch covariance retained in Swapblend versus flattened Gaussian noise. Distinguishing generic visual-token conditioning from semantic binding inside cross-attention layers is noted in Limitation 8 for internal probing work.

- **R1.7 (AI2D replication statistics & CIs):**  
  Table 2 and Table S6 provide clean/null/corrupted accuracies and 95% bootstrap CIs on AI2D Main ($N=500$, seed 0) across all three models, plus Qwen2-VL-2B AI2D Replication ($N=400$, seed 1: Swapblend $\hat{R}(1)=0.681$ $[0.586, 0.788]$ vs. Gaussian $0.233$ $[0.183, 0.289]$). Under our pre-declared compute budget, full 3-model replication was completed on A-OKVQA MC ($N=445$, Table 1), while AI2D replication covered Qwen2-VL-2B ($N=400$); SmolVLM and LLaVA AI2D replication shards remain left for future expansion.

- **R1.8 (Teacher forcing vs. free-running generation):**  
  Table S7 pairs teacher-forced sequence reliance $\hat{R}_{\text{open}}(1)$ with unconstrained free-running greedy decoding metrics from the saved shards (`results/raw/vlm_open/`). Under Swapblend ($S=1$), free-generation Answer-Change Rates reach $90.6\%$ (Qwen2-VL-2B), $89.4\%$ (SmolVLM), and $84.0\%$ (LLaVA-1.5-7B), dropping VQA soft accuracy strictly below unimodal null ($U_{\text{open}}(1) \in [-0.062, -0.045]$).

- **R1.9 ($B=10{,}000$ bootstrap & paired units/dependencies):**  
  Matched question indices are resampled identically across Swapblend and Gaussian arms (`item-level paired bootstrap`). Extending from $B=1{,}000$ to $B=10{,}000$ across all six tests $\{H4a,H4b,H4c,H6a,H6b,H6c\}$ produces $k = 0/10{,}000$ violations everywhere ($\hat{p} = 1/10001 < 0.0001$, Holm $p_{\text{adj}} \le 0.0006$; Table S8). Holm's step-down procedure enforces family-wise error control ($\alpha=0.05$) without assuming test independence.

- **R1.11 (Donor derangement beyond 4 seeds & variance components):**  
  Table S9 lists all 12 seed-by-model estimates across $\{0, 11, 12, 13\}$ ($N=500$). Exact one-way ANOVA yields $F = 7.793, p = 0.0109$ ($\eta^2 = 63.4\%$ between-model, $36.6\%$ within-model residual, $\sqrt{\text{MSE}} = 0.0247$; `rebuttal_quick_metrics.py` variance-of-means reports $F=7.751, p=0.0110, 66.0\%/34.0\%, \sigma_{\text{donor}}=0.0227$). Expanding permutation runs beyond four seeds on larger GPU budgets is noted as future work.

- **R1.12 (Reproducibility specifications):**  
  Sec. 3.4 and Table S10 list exact HuggingFace checkpoints, 4-bit NF4 quantization, deterministic decoding ($T=0.0$, top-$p=1.0$, batch size 1), corruption formulations, public dataset links, seeds, hardware (T4/A100), and verification scripts.

---

## 3. Point-by-Point Response to Reviewer 2

- **R2.1:** Section 1 opens directly with motivation, lists our contributions, and outlines Sections 2–9.
- **R2.2:** Section 2 was expanded into three parts covering 15 cited references.
- **R2.3:** Graphical comparative comparisons appear across three multi-panel vector figures (Figs. 1–3).
- **R2.4:** Newly added passages, technical definitions, captions, and table notes were revised for clarity and consistent terminology while keeping authentic authorial writing intact; this supplementary document has also been carefully proofread.
- **R2.5:** Section 8 (`Discussion and Limitations`) immediately precedes Section 9 (`Conclusion`), detailing eight concrete limitations.
- **R2.6:** Beyond A-OKVQA MC (Table 1), the paper adds AI2D, Open-Ended generation, 4-seed donor stability + ANOVA, Holm-Bonferroni tests, Fashion-MNIST modality dropout, and expanded synthetic sweeps (Secs. 6–7 & Tables S1–S9).
- **R2.7:** All 15 bibliography entries are explicitly cited in Sections 1–7 (`0` uncited, `0` missing).
- **R2.8:** All figures (Figs. 1–3) are lossless vector PDFs for sharp rendering at any zoom level.

---

## 4. Program Committee Camera-Ready Checklist (C1–C6)

- **C1 (Dataset Links):** URLs for A-OKVQA, AI2D, and Fashion-MNIST included in Sec. 3.4 and Table S10.
- **C2 (Implementation Details):** Full checkpoints, quantization, decoding, hardware, and seeds in Sec. 3.4 and Table S10.
- **C3 (Complete Reference Info):** Full LNNS-formatted metadata for all 15 references.
- **C4 (Validity & Zero Self-Citations):** All 15 entries verified; zero self-citations.
- **C5 (Proofreading & Originality):** Camera-ready text was written and manually checked in authentic authorial prose.
- **C6 (Editable Equations & Tables):** All equations (Eq. 1–3) and tables (Tables 1–5) typeset natively in LaTeX (`amsmath`/`booktabs`).
