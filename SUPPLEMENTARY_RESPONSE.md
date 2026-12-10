# Supplementary Material & Point-by-Point Response to Reviewers

**Paper Title:** Measuring Retained Visual Reliance and Utility Misalignment in Vision-Language Models  
**Authors:** Mohammed Farhan Siddiqui, Pallavi Joshi, Ankit Jain, and Uma Rani*  
**Companion LaTeX Source:** `paper_extended/supplementary.tex` (and standalone Overleaf bundle `comsia2026_supplementary_overleaf.zip`)

---

## 1. Overview Matrix of Revisions

| ID | Reviewer / Committee Request | Camera-Ready Location | Status & Supp. Ref. |
| :--- | :--- | :--- | :--- |
| **R1.1** | Counterfactual validation beyond raw JSD | Sec. 2.1, Sec. 3.2, Sec. 5–6 | **Partially Addressed** (Tables S1–S2) |
| **R1.2** | Denominator instability in $\hat{R}(S)=R(S)/R(0)$ | Sec. 3.2, Sec. 7, Table 5, Lim. 3 | **Addressed** (Table S3) |
| **R1.3** | Uniqueness & continuity of $S^*$ and $\text{MI}$ | Sec. 3.2, Eq. (2) | **Addressed** (Sec. 2) |
| **R1.4** | PSNR calibration of corruption operators | Sec. 3.1 | **Addressed** (Table S4) |
| **R1.5** | Synthetic benchmark distribution/noise sweep | Sec. 4, Fig. 1 | **Addressed** (Table S5) |
| **R1.6** | Visual-token conditioning vs. priors/attention | Sec. 5, Lim. 8 | **Partially Addressed** (Tables S1–S2) |
| **R1.7** | AI2D replication statistics and CIs | Sec. 6.1, Table 2 | **Partially Addressed** (Table S6) |
| **R1.8** | Teacher forcing vs. free-running generation | Sec. 6.2, Table 3 | **Addressed** (Table S7) |
| **R1.9** | $B=10{,}000$ bootstrap & paired dependencies | Sec. 3.4, Sec. 6.4, Table 4, Lim. 2 | **Addressed** (Table S8) |
| **R1.10** | Resolution of Table 5 dropout contradiction | Sec. 7, Table 5, Lim. 3 | **Addressed** (Table S3) |
| **R1.11** | Donor derangement variance beyond 4 seeds | Sec. 6.3, Fig. 3(b), Lim. 6 | **Partially Addressed** (Table S9) |
| **R1.12** | Full checkpoints, settings, hardware, scripts | Sec. 3.4 | **Addressed** (Table S10) |
| **R2.1** | Start with Intro, contributions, organization | Sec. 1 | **Addressed** |
| **R2.2** | Extend literature review | Sec. 2 (2.1–2.3), 15 refs | **Addressed** |
| **R2.3** | Graphical comparative study | Figs. 1, 2, 3 | **Addressed** |
| **R2.4** | Improve language | Proofread prose; Lim. 1–8 | **Addressed** (Sec. 3) |
| **R2.5** | Limitations before Conclusion | Sec. 8 (Items 1–8) | **Addressed** |
| **R2.6** | Add more results and discussion | Sec. 6, Sec. 7, Sec. 8 | **Addressed** (Tables S1–S9) |
| **R2.7** | Cite all references in text | Secs. 1–7 (15/15 cited) | **Addressed** |
| **R2.8** | Higher-resolution figures | Vector PDFs (Figs. 1–3) | **Addressed** |
| **C1–C6** | Datasets, details, complete refs, editable math/tables | Sec. 3.4, Refs, Eq. (1)–(3), Tab. 1–5 | **Addressed** (Sec. 4) |

---

## 2. Point-by-Point Response to Reviewer 1

- **R1.1 (Counterfactual validation beyond raw JSD) — Partially Addressed:**  
  Across matched-PSNR Swapblend vs. Gaussian perturbations, semantically incongruent donor images induce strictly higher divergence than Gaussian noise across A-OKVQA MC ($\Delta\hat{R}(1) \in [+0.112, +0.319]$, Table 1), AI2D ($\Delta\hat{R}(1) \in [+0.221, +0.413]$, Table 2), and Open-Ended generation ($\Delta\hat{R}_{\text{open}}(1) \in [+0.257, +0.513]$, Table 3). Floor-JSD decomposition (Table S1) isolates pure null-agreement stochastic noise ($0.0047$ bits / $3.55\%$ floor fraction for Qwen2-VL-2B; $28.18\times$ swap-to-floor ratio; $2.31\times$–$2.36\times$ for SmolVLM and LLaVA-1.5-7B). As stated in Sec. 3.2 and Limitation 8, causal attention probing and same-category object-swap counterfactuals remain future mechanistic work.

- **R1.2 & R1.10 (Denominator instability & Table 5 modality dropout contradiction) — Addressed:**  
  Sec. 3.2 (Eq. 1–2), Sec. 7, Table 5, Limitation 3, and Table S3 now report unnormalized $R(1)$, additive Laplace-stabilized $\hat{R}_{0.05}(1) = R(1)/(R(0)+0.05) \in [1.603, 4.272]$, and unnormalized $\text{MI}_{\text{raw}}$. As Fashion-MNIST dropout $p$ increases $0.00 \to 0.10 \to 0.25 \to 0.50$, null accuracy improves ($0.562 \to 0.858$) while $R(0)$ shrinks $13.9\times$ ($0.331 \to 0.024$). Raw reliance $R(1)$ declines strictly monotonically ($0.611 \to 0.452 \to 0.330 \to 0.148$) and $\text{MI}_{\text{raw}}$ declines strictly monotonically ($0.548 \to 0.256 \to 0.178 \to 0.088$), proving normalized inflation was purely a small-denominator artifact.

- **R1.3 (Uniqueness & continuity of $S^*$ and MI) — Addressed:**  
  Sec. 3.2 formally defines $S^* = \inf\{S \in [0,1] \mid U_{\text{smooth}}(S) \le 0\}$ over the 3-point moving average $U_{\text{smooth}}(S)$ (with $S^* = 1$ if strictly positive). The infimum guarantees existence and uniqueness even with local empirical oscillations, and piecewise linear interpolation ensures well-defined integration of $\text{MI}$ and $\text{MI}_{\text{raw}}$ over $[S^*, 1]$. Bootstrap non-crossing rates are tracked explicitly in `results/derived/vlm_main_summary.csv`.

- **R1.4 (PSNR calibration across corruption operators) — Addressed:**  
  Sec. 3.1 and Table S4 establish image-space PSNR across operators. Matching Gaussian noise standard deviation to per-image $\sigma_{\text{img}}$ around mean 128 yields quadratic MSE scaling ($\approx 2S^2\sigma^2$) for both Swapblend ($22.59 \to 16.57 \to 10.55$\,dB) and Gaussian Blend ($22.66 \to 16.64 \to 10.62$\,dB), while $28\times 28$ Patch Occlusion scales linearly in $S$ ($19.59 \to 16.57 \to 13.56$\,dB).

- **R1.5 (Synthetic distribution & noise-level generalization) — Addressed:**  
  Sec. 4 and Table S5 report our sweep over modality-A noise levels $\sigma_A \in \{0.3, 0.5, 0.8\}$ (5 seeds, $N=2000$/seed) alongside the `SharpGatedModel` gate-steepness sweep ($\gamma \in [0.5, 16.0]$) and alternate null baselines (`removed`, `zeros`, `mean`). Across all noise levels, the exact hierarchy holds: $\text{MI}(\text{OracleGatedModel}) < \text{MI}(\text{GatedModel}) < \text{MI}(\text{PartialGatedModel}) < \text{MI}(\text{FixedModel})$.

- **R1.6 (Visual-token conditioning vs. language priors & attention) — Partially Addressed:**  
  Explicit subtraction of $B_{\text{null}}$ removes pure language priors (validated by low floor JSD in Table S1). Switching between `removed` and `black` null baselines (Table S2) separates dummy visual-token presence (LLaVA pooled $\hat{R}(1): 0.571 \to 0.501$) from natural patch covariance retained in Swapblend versus flattened Gaussian noise. Layer-wise cross-attention attribution is designated future work (Limitation 8).

- **R1.7 (AI2D replication statistics & CIs) — Partially Addressed:**  
  Table 2 and Table S6 report complete accuracies and 95% bootstrap CIs on AI2D Main ($N=500$, seed 0) across all three models, plus Qwen2-VL-2B AI2D Replication ($N=400$, seed 1: Swapblend $\hat{R}(1)=0.681$ $[0.586, 0.788]$). Under pre-declared replication budgets, full 3-model replication was executed on A-OKVQA MC ($N=445$, Table 1); SmolVLM and LLaVA AI2D replication runs were not executed and remain open for future expansion.

- **R1.8 (Teacher forcing vs. free-running generation) — Addressed:**  
  Table S7 pairs teacher-forced sequence reliance $\hat{R}_{\text{open}}(1)$ with actual free-running greedy decoding metrics from the same raw shards (`results/raw/vlm_open/`). Under Swapblend ($S=1$), free-generation Answer-Change Rates reach $90.6\%$ (Qwen2-VL-2B), $89.4\%$ (SmolVLM), and $84.0\%$ (LLaVA-1.5-7B), collapsing VQA soft accuracy strictly below unimodal null ($U_{\text{open}}(1) \in [-0.062, -0.045]$).

- **R1.9 ($B=10{,}000$ bootstrap & paired units/dependencies) — Addressed:**  
  Matched question indices are resampled identically across Swapblend and Gaussian arms (`item-level paired bootstrap`). Extending from $B=1{,}000$ to $B=10{,}000$ across all six tests $\{H4a,H4b,H4c,H6a,H6b,H6c\}$ yields $k = 0/10{,}000$ violations everywhere ($\hat{p} = 1/10001 < 0.0001$, Holm $p_{\text{adj}} \le 0.0006$; Table S8). Holm-Bonferroni strictly controls FWER under shared benchmark item dependencies.

- **R1.11 (Donor derangement beyond 4 seeds & variance components) — Partially Addressed:**  
  Table S9 lists all 12 seed-by-model estimates across $\{0, 11, 12, 13\}$ ($N=500$). Exact one-way ANOVA yields $F = 7.793, p = 0.0109$ ($\eta^2 = 63.4\%$ between-model, $36.6\%$ within-model residual, $\sqrt{\text{MSE}} = 0.0247$; `rebuttal_quick_metrics.py` variance-of-means reports $F=7.751, p=0.0110, 66.0\%/34.0\%, \sigma_{\text{donor}}=0.0227$). Expanding beyond 4 seeds is noted as future work under GPU constraints.

- **R1.12 (Reproducibility specifications) — Addressed:**  
  Sec. 3.4 and Table S10 specify exact HuggingFace checkpoints, 4-bit NF4 quantization, deterministic decoding ($T=0.0$, top-$p=1.0$, batch size 1), corruption formulations, public dataset links, seeds, hardware (T4/A100), and verification scripts.

---

## 3. Point-by-Point Response to Reviewer 2

- **R2.1:** Introduction starts immediately with motivation, explicit Contributions, and Paper Organization (Sec. 1).
- **R2.2:** Related Work expanded into three thematic areas citing 15 references (Sec. 2).
- **R2.3:** Graphical comparative comparisons provided across three multi-panel vector figures (Figs. 1–3).
- **R2.4:** Newly added text, captions, and formulas were carefully revised in authentic authorial prose without automated paraphrasing artifacts; this supplementary response is fully copy-edited.
- **R2.5:** Explicit Discussion and 8-point Limitations section placed directly before Conclusion (Sec. 8).
- **R2.6:** Extended with AI2D, Open-Ended generation, 4-seed ANOVA, Holm tests, and Fashion-MNIST raw/stabilized dropout analysis (Secs. 6–7 & Tables S1–S9).
- **R2.7:** All 15 references in the bibliography are explicitly cited in Sections 1–7 (`0` unused, `0` missing).
- **R2.8:** All figures are lossless vector PDFs (300+ DPI equivalent geometry).

---

## 4. Program Committee Camera-Ready Checklist (C1–C6)

- **C1 (Dataset Links):** URLs for A-OKVQA, AI2D, and Fashion-MNIST included in Sec. 3.4 and Table S10.
- **C2 (Implementation Details):** Full checkpoints, quantization, decoding, hardware, and seeds in Sec. 3.4 and Table S10.
- **C3 (Complete Reference Info):** Full LNNS-formatted metadata for all 15 references.
- **C4 (Validity & Zero Self-Citations):** All 15 entries verified; zero self-citations.
- **C5 (Proofreading & Originality):** Author-written prose checked for originality.
- **C6 (Editable Equations & Tables):** All equations (Eq. 1–3) and tables (Tables 1–5) typeset cleanly in LaTeX (`amsmath`/`booktabs`).
