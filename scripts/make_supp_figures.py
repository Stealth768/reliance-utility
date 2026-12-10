#!/usr/bin/env python3
"""Generate clean publication vector figures for paper_extended/supplementary.tex.

Generates:
1. figures/fig_supp_dropout_diagnostics.pdf (R1.2 & R1.10: Fashion-MNIST raw vs normalized reliance/MI)
2. figures/fig_supp_psnr_and_floor.pdf (R1.4 & R1.1/R1.6: PSNR calibration & Floor-JSD comparison)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.corruptions.image import gaussian_blend, patch_mask, swap_blend


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-12))


def make_dropout_figure(out_dirs):
    df = pd.read_csv(REPO_ROOT / "results" / "derived" / "fusion_summary.csv").sort_values("dropout_p")
    p = df["dropout_p"].to_numpy()
    r0 = df["R_0"].to_numpy()
    r1 = df["R_1_raw"].to_numpy()
    rhat1 = df["R_hat_1"].to_numpy()
    rhat_eps = r1 / (r0 + 0.05)
    mi_norm = df["MI"].to_numpy()
    mi_raw = mi_norm * r0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55))

    # Left panel: Ratio inflation vs stabilized & raw reliance
    ax1.plot(p, rhat1, "o--", color="#D55E00", lw=1.6, ms=4.5, label=r"Unstabilized $\hat{R}(1)$")
    ax1.plot(p, rhat_eps, "s-", color="#0072B2", lw=1.6, ms=4.5, label=r"Stabilized $\hat{R}_{0.05}(1)$")
    ax1.plot(p, r1, "^-", color="#009E73", lw=1.6, ms=4.5, label=r"Raw $R(1)$")
    ax1.plot(p, r0, "d:", color="#CC79A7", lw=1.4, ms=4.0, label=r"Baseline $R(0)$")
    ax1.set_xlabel("Modality-A Dropout $p$", fontsize=8.5)
    ax1.set_ylabel("Reliance Value", fontsize=8.5)
    ax1.set_title("(a) Denominator Shrinkage vs. Raw Reliance", fontsize=9)
    ax1.set_xticks(p)
    ax1.tick_params(labelsize=7.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=6.8, loc="upper right", frameon=True, framealpha=0.9)

    # Right panel: Normalized MI vs Raw MI_raw
    ax2.plot(p, mi_norm, "o--", color="#D55E00", lw=1.6, ms=4.5, label=r"Normalized $\mathrm{MI}$")
    ax2.plot(p, mi_raw, "s-", color="#0072B2", lw=1.8, ms=4.8, label=r"Raw $\mathrm{MI}_{\mathrm{raw}}$")
    for xi, yi in zip(p, mi_raw):
        ax2.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=6.5, color="#0072B2")
    ax2.set_xlabel("Modality-A Dropout $p$", fontsize=8.5)
    ax2.set_ylabel("Misalignment Index", fontsize=8.5)
    ax2.set_title(r"(b) Normalized $\mathrm{MI}$ vs. Raw $\mathrm{MI}_{\mathrm{raw}}$", fontsize=9)
    ax2.set_xticks(p)
    ax2.set_ylim(0.0, 5.1)
    ax2.tick_params(labelsize=7.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.9)

    plt.tight_layout(pad=0.7)
    for d in out_dirs:
        fig.savefig(d / "fig_supp_dropout_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)


def make_psnr_and_floor_figure(out_dirs):
    rng = np.random.default_rng(7)
    img = np.clip(rng.normal(128, 54.5, (448, 448, 3)), 0, 255).astype(np.uint8)
    donor = np.clip(rng.normal(128, 54.5, (448, 448, 3)), 0, 255).astype(np.uint8)

    s_vals = np.array([0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.00])
    psnr_swap = [compute_psnr(img, swap_blend(img, donor, float(s))) for s in s_vals]
    psnr_gaus = [compute_psnr(img, gaussian_blend(img, float(s), 99)) for s in s_vals]
    psnr_ptch = [compute_psnr(img, patch_mask(img, float(s), 99)) for s in s_vals]

    df_floor = pd.read_csv(REPO_ROOT / "results" / "derived" / "floor_fraction.csv")
    models = ["Qwen2-VL-2B", "SmolVLM", "LLaVA-1.5-7B"]
    swap_r1 = df_floor["swapblend_R_1"].to_numpy()
    floor_jsd = df_floor["raw_floor_jsd"].to_numpy()
    ratios = df_floor["ratio_swap_over_floor"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55))

    # Left panel: PSNR trajectories
    ax1.plot(s_vals, psnr_swap, "o-", color="#0072B2", lw=1.7, ms=4.5, label="Swapblend")
    ax1.plot(s_vals, psnr_gaus, "s--", color="#D55E00", lw=1.5, ms=4.0, label="Gaussian Blend")
    ax1.plot(s_vals, psnr_ptch, "^:", color="#009E73", lw=1.7, ms=4.5, label="Patch Occlusion")
    ax1.axvline(0.50, color="gray", ls=":", lw=0.9)
    ax1.set_xlabel("Corruption Severity $S$", fontsize=8.5)
    ax1.set_ylabel("Image-Space PSNR (dB)", fontsize=8.5)
    ax1.set_title("(a) Operator PSNR Calibration Curves", fontsize=9)
    ax1.tick_params(labelsize=7.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.9)

    # Right panel: Swap R(1) vs Floor JSD
    x = np.arange(len(models))
    w = 0.34
    b1 = ax2.bar(x - w / 2, swap_r1, width=w, color="#0072B2", alpha=0.88, label=r"Swapblend $R(1)$")
    b2 = ax2.bar(x + w / 2, floor_jsd, width=w, color="#E69F00", alpha=0.88, label="Null-Agree Floor JSD")
    for xi, sr, ratio in zip(x, swap_r1, ratios):
        ax2.text(xi, sr + 0.008, f"{ratio:.2f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=7.5)
    ax2.set_ylabel("Raw JSD Divergence (bits)", fontsize=8.5)
    ax2.set_title("(b) Swap Signal vs. Floor JSD (A-OKVQA)", fontsize=9)
    ax2.set_ylim(0.0, 0.215)
    ax2.tick_params(labelsize=7.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=7.0, loc="upper right", frameon=True, framealpha=0.9)

    plt.tight_layout(pad=0.7)
    for d in out_dirs:
        fig.savefig(d / "fig_supp_psnr_and_floor.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out_dirs = [REPO_ROOT / "figures", REPO_ROOT / "paper_extended" / "figures"]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
    make_dropout_figure(out_dirs)
    make_psnr_and_floor_figure(out_dirs)
    print("Generated fig_supp_dropout_diagnostics.pdf and fig_supp_psnr_and_floor.pdf")
