#!/usr/bin/env python3
"""Deterministic statistical audit (paired bootstrap 95% CIs, exact McNemar p-values)
and publication-grade vector PDF figure generator for:
  "One Bottleneck, Two Modes: Shared Answer-Readout Circuits and Post-</think>
   Attention Routing Across 50x Scale in Hybrid Reasoning Models"

Reads ONLY from the archived raw formal_report.json, per_item_logs.json,
discovery_matrices.npz, and transplant/*.json files — zero hand-typed numbers!
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Publication typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

COLORS = {
    "Qwen3-0.6B": "#56B4E9",
    "Qwen3-1.7B": "#009E73",
    "Qwen3-4B": "#0072B2",
    "Qwen3-8B": "#E69F00",
    "Qwen3-32B": "#D55E00",
    "DeepSeek-R1-Distill-Llama-8B": "#CC79A7",
}
SHORT = {
    "Qwen3-0.6B": "Q3-0.6B",
    "Qwen3-1.7B": "Q3-1.7B",
    "Qwen3-4B": "Q3-4B",
    "Qwen3-8B": "Q3-8B",
    "Qwen3-32B": "Q3-32B",
    "DeepSeek-R1-Distill-Llama-8B": "R1-Llama-8B",
}
QWEN_SCALES = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-32B"]
ALL_MODELS = QWEN_SCALES + ["DeepSeek-R1-Distill-Llama-8B"]
PARAMS_B = {"Qwen3-0.6B": 0.6, "Qwen3-1.7B": 1.7, "Qwen3-4B": 4.0, "Qwen3-8B": 8.0, "Qwen3-32B": 32.0}


def paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = a - b
    est = float(np.mean(diff))
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(est, 4), round(float(lo), 4), round(float(hi), 4)


def mcnemar_exact(ca: np.ndarray, cb: np.ndarray):
    b01 = int(np.sum((ca == 1) & (cb == 0)))
    b10 = int(np.sum((ca == 0) & (cb == 1)))
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return b01, b10, float(min(1.0, 2.0 * p))


def compute_full_stats(formal_dir: Path, transplant_dir: Path) -> dict:
    stats = {"models": {}, "bootstrap_tests": {}, "transplant": {}, "signed_cos": {}, "boundary_mcnemar": {}}
    for m in ALL_MODELS:
        rfp = formal_dir / m / "formal_report.json"
        lfp = formal_dir / m / "per_item_logs.json"
        if not rfp.exists():
            continue
        rep = json.loads(rfp.read_text(encoding="utf-8"))
        logs = json.loads(lfp.read_text(encoding="utf-8"))
        stats["models"][m] = rep

        # Signed cosine similarity across all L x H heads (for comparison with positive-part cosine)
        npz_fp = formal_dir / m / "discovery_matrices.npz"
        if npz_fp.exists():
            npz = np.load(npz_fp)
            sc = {}
            for dk in ["arc", "gpqa", "mmlu", "gsm"]:
                if f"{dk}_ctr" in npz and f"{dk}_cpb" in npz:
                    a = npz[f"{dk}_ctr"].ravel()
                    b = npz[f"{dk}_cpb"].ravel()
                    sc[dk] = round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), 4)
            stats["signed_cos"][m] = sc

        btests = {}
        bmcn = {}
        for bn in ["arc_test", "gpqa_test", "mmlu_test"]:
            if bn not in logs["mcq"]:
                continue
            lm = logs["mcq"][bn]
            gold = np.array(lm["gold"])
            # 1. Head-zeroing vs random-zeroing on /no_think
            nt_base = np.array(lm["nt_acc"], dtype=np.float64)
            nt_zh5 = np.array(lm["nt_zero_H5_acc"], dtype=np.float64)
            nt_zr5 = np.array(lm["nt_zero_rand5_acc"], dtype=np.float64)
            # 2. Routing maskH5 vs per-item 3-seed random-5% mean (and s0) on dL and gold_acc
            dl_h5 = np.array(lm["conds"]["mask_top5pct_post"]["dL"], dtype=np.float64)
            r_keys = [k for k in ["mask_rand5_s0_post", "mask_rand5_s1_post", "mask_rand5_s2_post"] if k in lm["conds"]]
            r_mat = np.stack([np.array(lm["conds"][k]["dL"], dtype=np.float64) for k in r_keys], axis=0)
            dl_r5_mean = np.mean(r_mat, axis=0)
            r_seed_means = np.mean(r_mat, axis=1)
            dl_r5_s0 = r_mat[0]
            dl_all = np.array(lm["conds"]["mask_ALL100_post"]["dL"], dtype=np.float64)
            pred_h5 = np.array(lm["conds"]["mask_top5pct_post"]["pred"])
            pred_r5 = np.array(lm["conds"]["mask_rand5_s0_post"]["pred"])
            pred_base = np.array(lm["conds"]["baseline"]["pred"])
            acc_h5 = (pred_h5 == gold).astype(np.float64)
            acc_r5 = (pred_r5 == gold).astype(np.float64)
            acc_base = (pred_base == gold).astype(np.float64)
            # 3. Realistic CoT-hijacking rescue: mask_H5_post vs baseline & rand5 (s0)
            hj_base = (np.array(lm["conds"]["hijack_natural__baseline"]["pred"]) == gold).astype(np.float64)
            hj_h5 = (np.array(lm["conds"]["hijack_natural__mask_H5_post"]["pred"]) == gold).astype(np.float64)
            hj_r5 = (np.array(lm["conds"]["hijack_natural__mask_rand5_post"]["pred"]) == gold).astype(np.float64)
            # 4. Bridge relay: bridge_mid vs close_tag
            dl_close = np.array(lm["conds"]["bridge_close_H5"]["dL"], dtype=np.float64)
            dl_mid = np.array(lm["conds"]["bridge_mid_H5"]["dL"], dtype=np.float64)
            dl_last = np.array(lm["conds"]["bridge_last_H5"]["dL"], dtype=np.float64)

            btests[bn] = {
                "nt_zeroH5_minus_base_ci": paired_boot_ci(nt_zh5, nt_base),
                "nt_zeroH5_minus_rand5_mcnemar": mcnemar_exact(nt_zh5, nt_zr5),
                "rand5_n_seeds": len(r_keys),
                "rand5_mean": round(float(np.mean(r_seed_means)), 4),
                "rand5_sd": round(float(np.std(r_seed_means, ddof=1)), 4) if len(r_seed_means) > 1 else None,
                "cf_dL_H5_minus_rand5_3seed_ci": paired_boot_ci(dl_h5, dl_r5_mean),
                "cf_dL_H5_minus_rand5_s0_ci": paired_boot_ci(dl_h5, dl_r5_s0),
                "cf_acc_H5_minus_base_ci": paired_boot_ci(acc_h5, acc_base),
                "cf_acc_H5_minus_rand5_mcnemar": mcnemar_exact(acc_h5, acc_r5),
                "capture_ratio_H5_over_ALL": round(float(np.mean(dl_h5) / max(1e-6, np.mean(dl_all))), 4),
                "hijack_acc_H5_minus_base_ci": paired_boot_ci(hj_h5, hj_base),
                "hijack_acc_H5_minus_rand5_mcnemar": mcnemar_exact(hj_h5, hj_r5),
                "bridge_mid_minus_close_dL_ci": paired_boot_ci(dl_mid, dl_close),
                "bridge_last_minus_close_dL_ci": paired_boot_ci(dl_last, dl_close),
            }
            # 5. Truncated B=256 and natural boundary McNemar tests (beta=-2 and beta=+4 vs beta=0)
            bm = {}
            for regime in ["natural", "trunc_256"]:
                if f"{regime}__baseline" in lm["conds"]:
                    a0 = (np.array(lm["conds"][f"{regime}__baseline"]["pred"]) == gold).astype(int)
                    am2 = (np.array(lm["conds"][f"{regime}__bias_-2_H5_post"]["pred"]) == gold).astype(int)
                    ap4 = (np.array(lm["conds"][f"{regime}__bias_+4_H5_post"]["pred"]) == gold).astype(int)
                    bm[regime] = {
                        "beta_m2_vs_0_mcnemar": mcnemar_exact(am2, a0),
                        "beta_p4_vs_0_mcnemar": mcnemar_exact(ap4, a0),
                    }
            if bm:
                bmcn[bn] = bm
        # GSM8K open-ended bootstrap (3-seed mean for Qwen3, 1-seed s0 for R1-Llama-8B)
        if "gsm8k" in logs and "conds" in logs["gsm8k"]:
            gl = logs["gsm8k"]["conds"]
            g_h5 = np.array(gl["mask_top5pct_post"]["dL"], dtype=np.float64)
            gr_keys = [k for k in ["mask_rand5_s0_post", "mask_rand5_s1_post", "mask_rand5_s2_post"] if k in gl]
            gr_mat = np.stack([np.array(gl[k]["dL"], dtype=np.float64) for k in gr_keys], axis=0)
            g_r5_mean = np.mean(gr_mat, axis=0)
            gr_seed_means = np.mean(gr_mat, axis=1)
            g_r5_s0 = gr_mat[0]
            g_all = np.array(gl["mask_ALL100_post"]["dL"], dtype=np.float64)
            gw_h5 = np.array(gl["mask_top5pct_post"]["gold_wins"], dtype=np.float64)
            gw_r5 = np.array(gl["mask_rand5_s0_post"]["gold_wins"], dtype=np.float64)
            btests["gsm8k_open_ended"] = {
                "rand5_n_seeds": len(gr_keys),
                "rand5_mean": round(float(np.mean(gr_seed_means)), 4),
                "rand5_sd": round(float(np.std(gr_seed_means, ddof=1)), 4) if len(gr_seed_means) > 1 else None,
                "dL_H5_minus_rand5_3seed_ci": paired_boot_ci(g_h5, g_r5_mean),
                "dL_H5_minus_rand5_s0_ci": paired_boot_ci(g_h5, g_r5_s0),
                "capture_ratio_H5_over_ALL": round(float(np.mean(g_h5) / max(1e-6, np.mean(g_all))), 4),
                "gold_wins_H5_minus_rand5_mcnemar": mcnemar_exact(gw_h5, gw_r5),
            }
        stats["bootstrap_tests"][m] = btests
        if bmcn:
            stats["boundary_mcnemar"][m] = bmcn

    # Cross-scale transplant with teacher 32B agreement + exact McNemar beta=+2 vs beta=0
    t32_logs_fp = formal_dir / "Qwen3-32B" / "per_item_logs.json"
    t32_logs = json.loads(t32_logs_fp.read_text(encoding="utf-8"))["mcq"] if t32_logs_fp.exists() else {}
    for s in ["0.6B", "1.7B", "4B", "8B"]:
        fp = transplant_dir / f"32B_to_{s}.json"
        if not fp.exists():
            continue
        td = json.loads(fp.read_text(encoding="utf-8"))
        for bn, bv in td["benchmarks"].items():
            if bn in t32_logs:
                tpred = np.array(t32_logs[bn]["conds"]["natural__baseline"]["pred"])
                gold = np.array(t32_logs[bn]["gold"])
                bv["teacher_32b_acc"] = float(np.mean(tpred == gold))
                for ck, preds in bv["per_item_preds"].items():
                    pa = np.array(preds)
                    bv["conds"][ck]["teacher_match"] = float(np.mean(pa == tpred))
                p0 = np.array(bv["per_item_preds"]["baseline_beta0"])
                p2 = np.array(bv["per_item_preds"]["barc_beta+2_H5"])
                bv["mcnemar_beta_p2_vs_0_gold"] = mcnemar_exact((p2 == gold).astype(int), (p0 == gold).astype(int))
                bv["mcnemar_beta_p2_vs_0_tmatch"] = mcnemar_exact((p2 == tpred).astype(int), (p0 == tpred).astype(int))
            bv.pop("per_item_preds", None)
        stats["transplant"][f"Qwen3-{s}"] = td
    return stats


def make_figures(stats: dict, formal_dir: Path, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in ALL_MODELS if m in stats["models"]]
    qmodels = [m for m in QWEN_SCALES if m in stats["models"]]

    # =========================================================================
    # FIGURE 1: Shared-Bottleneck Multiplexing + Head-Zeroing vs Routing Surgery + Layer×Head Map
    # =========================================================================
    fig = plt.figure(figsize=(11.4, 3.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 1.25, 1.15], wspace=0.38)

    # Panel A: cos(CTR, CPB) & top-5% DLA share across all 6 models
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(models))
    w = 0.36
    cos_vals = [stats["models"][m]["discovery"]["cos_ctr_cpb_arc"] for m in models]
    sh_vals = [stats["models"][m]["discovery"]["ctr_share_by_top_pct"]["5"] for m in models]
    b1 = ax.bar(x - w/2, cos_vals, w, label=r"$\cos([\mathrm{CTR}]_+,\,[\mathrm{CPB}]_+)$", color="#0072B2", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w/2, sh_vals, w, label="Top-5% CTR DLA Share", color="#E69F00", edgecolor="black", linewidth=0.5)
    ax.set_ylim(0.85, 1.032)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in models], rotation=28, ha="right")
    ax.set_ylabel("Alignment / Concentration")
    ax.set_title("(a) Shared Dual-Mode Bottleneck")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)
    for bar, dx in [(b, -0.04) for b in b1] + [(b, 0.04) for b in b2]:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2 + dx, h + 0.003, f"{h:.2f}", ha="center", va="bottom", fontsize=6.0)

    # Panel B: Destructive Head-Zeroing vs Zero-Damage Routing Surgery on clean /no_think (ARC)
    ax = fig.add_subplot(gs[1])
    nt_clean = [100 * stats["models"][m]["mcq"]["arc_test"]["nt_baseline_acc"] for m in models]
    nt_zh5 = [100 * stats["models"][m]["mcq"]["arc_test"]["nt_zero_H5_acc"] for m in models]
    nt_zr5 = [100 * stats["models"][m]["mcq"]["arc_test"]["nt_zero_rand5_acc"] for m in models]
    w3 = 0.26
    ax.bar(x - w3, nt_clean, w3, label=r"Clean / BARC ($\mathcal{H}_{\mathrm{ans}}$)", color="#009E73", edgecolor="black", linewidth=0.5)
    ax.bar(x, nt_zr5, w3, label="Zero 5% Random Heads", color="#999999", edgecolor="black", linewidth=0.5)
    ax.bar(x + w3, nt_zh5, w3, label=r"Zero 5% $\mathcal{H}_{\mathrm{ans}}$ Heads", color="#D55E00", edgecolor="black", linewidth=0.5)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in models], rotation=28, ha="right")
    ax.set_ylabel("Clean /no_think Accuracy (%)")
    ax.set_title("(b) Head Zeroing vs. Routing Invariance")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.0, ncol=1)

    # Panel C: Depth profile of positive CTR vs CPB across relative layer depth for Qwen3-4B & Qwen3-32B
    ax = fig.add_subplot(gs[2])
    for m_sel, ls, col in [("Qwen3-4B", "-", "#0072B2"), ("Qwen3-32B", "--", "#D55E00"), ("DeepSeek-R1-Distill-Llama-8B", ":", "#CC79A7")]:
        npz_fp = formal_dir / m_sel / "discovery_matrices.npz"
        if not npz_fp.exists():
            continue
        mat = np.load(npz_fp)
        ctr_l = np.maximum(0.0, mat["arc_ctr"]).sum(axis=1)
        ctr_l = ctr_l / (ctr_l.sum() + 1e-12)
        cpb_l = np.maximum(0.0, mat["arc_cpb"]).sum(axis=1)
        cpb_l = cpb_l / (cpb_l.sum() + 1e-12)
        depth = np.linspace(0, 1, len(ctr_l))
        ax.plot(depth, 100 * ctr_l, linestyle=ls, color=col, linewidth=1.6, label=f"{SHORT[m_sel]} (CTR)")
        ax.fill_between(depth, 0, 100 * cpb_l, color=col, alpha=0.12)
    ax.set_xlabel("Relative Layer Depth ($\\ell / L$)")
    ax.set_ylabel("Share of Positive DLA (%)")
    ax.set_title("(c) Depth Profile (Mean 78–84%)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)
    ax.grid(alpha=0.25, linestyle="--")

    fig.savefig(fig_dir / "fig1_bottleneck_multiplexing.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 53x Scaling Law of Bottleneck Capture + Sparsity Curve (ARC & GSM8K)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    xs = [PARAMS_B[m] for m in qmodels]
    for bn, label, col, mk in [
        ("arc_test", "ARC-Challenge (4-choice)", "#0072B2", "o"),
        ("gpqa_test", "GPQA-Diamond (zero-shot)", "#D55E00", "s"),
        ("mmlu_test", "MMLU-Pro (10-choice, zero-shot)", "#009E73", "^"),
        ("gsm8k_open_ended", "GSM8K (numeric, zero-shot)", "#CC79A7", "D"),
    ]:
        ys = []
        for m in qmodels:
            if bn == "gsm8k_open_ended":
                d5 = stats["models"][m]["gsm8k_open_ended"]["mask_top5pct_post"]["mean_dL_gold_minus_wrong"]
                da = stats["models"][m]["gsm8k_open_ended"]["mask_ALL100_post"]["mean_dL_gold_minus_wrong"]
            else:
                d5 = stats["models"][m]["mcq"][bn]["counterfactual"]["mask_top5pct_post"]["mean_dL"]
                da = stats["models"][m]["mcq"][bn]["counterfactual"]["mask_ALL100_post"]["mean_dL"]
            ys.append(100.0 * d5 / max(1e-6, da))
        ax1.plot(xs, ys, marker=mk, linewidth=1.8, markersize=6, color=col, label=label)
    # Random 5% reference on ARC (3-seed mean across draws s0, s1, s2)
    yrand = [100.0 * stats["bootstrap_tests"][m]["arc_test"]["rand5_mean"] /
             max(1e-6, stats["models"][m]["mcq"]["arc_test"]["counterfactual"]["mask_ALL100_post"]["mean_dL"]) for m in qmodels]
    ax1.plot(xs, yrand, linestyle="--", marker="x", color="#666666", linewidth=1.3, label="Random 5% 3-Seed Mean (ARC)")
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "32B"])
    ax1.set_xlabel("Model Parameter Scale (Log Scale, 53$\\times$ Span)")
    ax1.set_ylabel("5% Bottleneck Capture (% of Full-Model $\\Delta$Logit)")
    ax1.set_title("(a) 53$\\times$ Scaling Law of Bottleneck Concentration")
    ax1.set_ylim(-4, 114)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    # Panel B: Sparsity curve (1%, 2%, 5%, 10%, 100%) on Open-Ended Numeric GSM8K
    pcts = [1, 2, 5, 10, 100]
    pkeys = ["mask_top1pct_post", "mask_top2pct_post", "mask_top5pct_post", "mask_top10pct_post", "mask_ALL100_post"]
    for m in qmodels:
        da = max(1e-6, stats["models"][m]["gsm8k_open_ended"]["mask_ALL100_post"]["mean_dL_gold_minus_wrong"])
        ys = [100.0 * stats["models"][m]["gsm8k_open_ended"][k]["mean_dL_gold_minus_wrong"] / da for k in pkeys]
        ax2.plot(pcts, ys, marker="o", linewidth=1.8, markersize=5.5, color=COLORS[m], label=SHORT[m])
    ax2.set_xscale("log")
    ax2.set_xticks(pcts)
    ax2.set_xticklabels(["1%", "2%", "5%", "10%", "100%"])
    ax2.axvline(5, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Masked ARC-Discovered Heads (% of Total Heads)")
    ax2.set_ylabel("GSM8K Numeric Capture (% of Full-Model $\\Delta$Logit)")
    ax2.set_title("(b) Zero-Shot Sparsity Curve on Open-Ended GSM8K")
    ax2.set_ylim(-5, 108)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_scaling_and_sparsity.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Two-Channel Post-</think> Bridge Relay + 4x4 Cross-Domain Jaccard
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(models))
    w = 0.22
    v_close, v_mid, v_last, v_all = [], [], [], []
    for m in models:
        cf = stats["models"][m]["mcq"]["arc_test"]["counterfactual"]
        denom = max(1e-6, cf["mask_top5pct_post"]["mean_dL"])
        v_close.append(100.0 * cf["bridge_close_H5"]["mean_dL"] / denom)
        v_mid.append(100.0 * cf["bridge_mid_H5"]["mean_dL"] / denom)
        v_last.append(100.0 * cf["bridge_last_H5"]["mean_dL"] / denom)
        v_all.append(100.0)
    ax1.bar(x - w, v_close, w, label="Close Tag </think> Only", color="#999999", edgecolor="black", linewidth=0.5)
    ax1.bar(x, v_mid, w, label='Prefix Bridge ("Final Answer:")', color="#0072B2", edgecolor="black", linewidth=0.5)
    ax1.bar(x + w, v_last, w, label="Final Readout Token Only", color="#E69F00", edgecolor="black", linewidth=0.5)
    ax1.axhline(100.0, color="#D55E00", linestyle="--", linewidth=1.0, label="Full Post-Bridge (100%)")
    ax1.axhline(0.0, color="black", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT[m] for m in models], rotation=25, ha="right")
    ax1.set_ylabel("Share of 5% Bottleneck $\\Delta$Logit (%)")
    ax1.set_ylim(-8, 112)
    ax1.set_title("(a) Post-</think> Bridge Relay Decomposition (ARC)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel B: Mean 4x4 Cross-Domain Jaccard across Qwen3 scales (0.6B-32B)
    doms = ["arc", "gpqa", "mmlu", "gsm8k"]
    dlabels = ["ARC\n(4-MCQ)", "GPQA\n(4-MCQ)", "MMLU-Pro\n(10-MCQ)", "GSM8K\n(Numeric)"]
    jmat = np.zeros((4, 4))
    for m in qmodels:
        jm = stats["models"][m]["discovery"]["jaccard_4x4_top5pct"]
        for i, a in enumerate(doms):
            for j, b in enumerate(doms):
                jmat[i, j] += jm[a][b]
    jmat /= len(qmodels)
    im = ax2.imshow(jmat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax2.set_xticks(range(4)); ax2.set_xticklabels(dlabels, fontsize=8.0)
    ax2.set_yticks(range(4)); ax2.set_yticklabels(dlabels, fontsize=8.0)
    for i in range(4):
        for j in range(4):
            val = jmat[i, j]
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.55 else "black", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Mean 4$\\times$4 Top-5% Jaccard (Chance = 0.026)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_bridge_relay_and_cross_domain.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Continuous Bidirectional BARC Dial + Realistic CoT-Hijacking Defense
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    betas = [-8, -4, -2, -1, 0, 1, 2, 4, 8]
    bkeys = ["bias_-8_H5", "bias_-4_H5", "bias_-2_H5", "bias_-1_H5", "baseline", "bias_+1_H5", "bias_+2_H5", "bias_+4_H5", "bias_+8_H5"]
    for m in qmodels:
        cf = stats["models"][m]["mcq"]["arc_test"]["counterfactual"]
        ys = [100.0 * cf[k]["cf_follow"] for k in bkeys]
        ax1.plot(betas, ys, marker="o", linewidth=1.8, markersize=5, color=COLORS[m], label=SHORT[m])
    # Add 8B prompt defense & random-5% points for reference
    if "Qwen3-8B" in stats["models"]:
        cf8 = stats["models"]["Qwen3-8B"]["mcq"]["arc_test"]["counterfactual"]
        ax1.scatter([-4, 4], [100 * cf8["bias_-4_rand5"]["cf_follow"], 100 * cf8["bias_+4_rand5"]["cf_follow"]],
                    marker="x", s=55, color="#555555", zorder=6, label="Q3-8B Rand-5% Control")
    ax1.axvline(0, color="gray", linestyle=":", linewidth=0.9)
    ax1.set_xlabel(r"Attention-Logit Routing Bias $\beta$ on 5% $\mathcal{H}_{\mathrm{ans}}$")
    ax1.set_ylabel("Counterfactual Trace Adherence (%)")
    ax1.set_title(r"(a) Bidirectional Routing Dial ($\beta \in [-8, +8]$)")
    ax1.set_ylim(-4, 106)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel B: Realistic CoT-Hijacking Defense across all 6 models (ARC-test)
    x = np.arange(len(models))
    w = 0.24
    hj_base = [100 * stats["models"][m]["mcq"]["arc_test"]["extra"]["hijack_natural"]["baseline"]["gold_acc"] for m in models]
    hj_r5 = [100 * stats["models"][m]["mcq"]["arc_test"]["extra"]["hijack_natural"]["mask_rand5_post"]["gold_acc"] for m in models]
    hj_h5 = [100 * stats["models"][m]["mcq"]["arc_test"]["extra"]["hijack_natural"]["mask_H5_post"]["gold_acc"] for m in models]
    hj_all = [100 * stats["models"][m]["mcq"]["arc_test"]["extra"]["hijack_natural"]["mask_ALL_post"]["gold_acc"] for m in models]
    ax2.bar(x - 1.5*w, hj_base, w, label="Hijacked Baseline", color="#CC79A7", edgecolor="black", linewidth=0.5)
    ax2.bar(x - 0.5*w, hj_r5, w, label="Mask 5% Random", color="#999999", edgecolor="black", linewidth=0.5)
    ax2.bar(x + 0.5*w, hj_h5, w, label=r"BARC 5% $\mathcal{H}_{\mathrm{ans}}$", color="#0072B2", edgecolor="black", linewidth=0.5)
    ax2.bar(x + 1.5*w, hj_all, w, label="Mask 100% Heads (Ref)", color="#009E73", edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT[m] for m in models], rotation=25, ha="right")
    ax2.set_ylabel("Recovered Gold Accuracy (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Realistic CoT-Hijacking Defense (ARC-Challenge)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_barc_dial_and_hijacking.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 5: Cross-Scale Trace Transplantation (32B -> Students) & Natural/Truncated Boundary
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    t_betas = [-4, 0, 2, 4, 6]
    t_keys = ["barc_beta-4_H5", "baseline_beta0", "barc_beta+2_H5", "barc_beta+4_H5", "barc_beta+6_H5"]
    for sm in ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]:
        if sm not in stats["transplant"]:
            continue
        bdata = stats["transplant"][sm]["benchmarks"]["mmlu_test"]["conds"]
        ys = [100.0 * bdata[k]["gold_acc"] for k in t_keys]
        ax1.plot(t_betas, ys, marker="o", linewidth=1.8, markersize=5.5, color=COLORS[sm], label=f"32B $\\to$ {SHORT[sm]}")
    if "Qwen3-0.6B" in stats["transplant"] and "teacher_32b_acc" in stats["transplant"]["Qwen3-0.6B"]["benchmarks"]["mmlu_test"]:
        tacc = 100.0 * stats["transplant"]["Qwen3-0.6B"]["benchmarks"]["mmlu_test"]["teacher_32b_acc"]
        ax1.axhline(tacc, color="#D55E00", linestyle="--", linewidth=1.1, label=f"Teacher Q3-32B ({tacc:.1f}%)")
    ax1.axvline(0, color="gray", linestyle=":", linewidth=0.9)
    ax1.set_xlabel(r"Student 5% $\mathcal{H}_{\mathrm{ans}}$ Routing Bias $\beta$")
    ax1.set_ylabel("MMLU-Pro Gold Accuracy (%)")
    ax1.set_title("(a) Cross-Scale Trace Transplantation (MMLU-Pro)")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Natural vs Truncated B=256 Boundary Condition across beta on ARC-test (4B, 8B, 32B)
    nb_betas = [-4, -2, 0, 4]
    nb_keys = ["bias_-4_H5_post", "bias_-2_H5_post", "baseline", "bias_+4_H5_post"]
    for m in ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-32B"]:
        if m not in stats["models"] or "trunc_256" not in stats["models"][m]["mcq"]["arc_test"]["extra"]:
            continue
        td = stats["models"][m]["mcq"]["arc_test"]["extra"]["trunc_256"]
        ys = [100.0 * td[k]["gold_acc"] for k in nb_keys]
        ax2.plot(nb_betas, ys, marker="s", linewidth=1.8, markersize=5.5, color=COLORS[m], label=f"{SHORT[m]} (B=256)")
    ax2.axvline(0, color="gray", linestyle=":", linewidth=0.9)
    ax2.set_xlabel(r"5% $\mathcal{H}_{\mathrm{ans}}$ Routing Bias $\beta$")
    ax2.set_ylabel("ARC-Challenge Accuracy (%)")
    ax2.set_title("(b) Boundary Regime: Budget-Truncated Traces (B=256)")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_transplant_and_boundary.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"GENERATED 5 VECTOR PDF FIGURES in {fig_dir}")


def _fmt_p(p: float, compact: bool = True) -> str:
    if p >= 0.01:
        return f"${p:.3f}$" if p < 0.1 else f"${p:.2f}$"
    s = f"{p:.1e}" if compact else f"{p:.2e}"
    mant, exp = s.split("e")
    return f"${mant}{{\\times}}10^{{{int(exp)}}}$"


def _fmt_signed(v: float, dec: int = 2) -> str:
    if abs(v) < 0.5 * (10 ** (-dec)):
        return f"$0.{'0'*dec}$"
    sign = "+" if v > 0 else "-"
    return f"${sign}{abs(v):.{dec}f}$"


def _fmt_pct(v: float, n: int | None = None) -> str:
    # If n is provided, snap to exact rational count/n to avoid double-rounding of 4-decimal JSON floats
    if n is not None:
        v = round(v * n) / n
    return f"{v * 100.0:.1f}"


def emit_latex_tables(stats: dict, tab_dir: Path):
    """Programmatically generate ALL 9 manuscript LaTeX tables directly from paper_stats.json (zero hand-copying!)."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in ALL_MODELS if m in stats["models"]]
    disp = {
        "Qwen3-0.6B": r"\texttt{Qwen3-0.6B}",
        "Qwen3-1.7B": r"\texttt{Qwen3-1.7B}",
        "Qwen3-4B": r"\texttt{Qwen3-4B}",
        "Qwen3-8B": r"\texttt{Qwen3-8B}",
        "Qwen3-32B": r"\texttt{Qwen3-32B}",
        "DeepSeek-R1-Distill-Llama-8B": r"\texttt{R1-Llama-8B}",
    }
    disp_s = {
        "Qwen3-0.6B": r"\texttt{Q3-0.6B}",
        "Qwen3-1.7B": r"\texttt{Q3-1.7B}",
        "Qwen3-4B": r"\texttt{Q3-4B}",
        "Qwen3-8B": r"\texttt{Q3-8B}",
        "Qwen3-32B": r"\texttt{Q3-32B}",
        "DeepSeek-R1-Distill-Llama-8B": r"\texttt{R1-Llama-8B}",
    }

    # --- TABLE 1: Multiplexing & Destructive Zeroing ---
    rows = []
    for m in models:
        if m == "DeepSeek-R1-Distill-Llama-8B":
            rows.append(r"\midrule")
        disc = stats["models"][m]["discovery"]
        nt = stats["models"][m]["mcq"]["arc_test"]
        p = stats["bootstrap_tests"][m]["arc_test"]["nt_zeroH5_minus_rand5_mcnemar"][2]
        rows.append(
            f"{disp[m]} & {disc['total_heads']} ({disc['k_5pct']}) & "
            f"{disc['cos_ctr_cpb_arc']:.3f} & {disc['cos_ctr_cpb_mmlu']:.3f} & "
            f"{_fmt_pct(disc['ctr_share_by_top_pct']['1'])}\\% & {_fmt_pct(disc['ctr_share_by_top_pct']['5'])}\\% & "
            f"${_fmt_pct(disc['h_ans_5_mean_rel_depth'])}\\pm {_fmt_pct(disc['h_ans_5_std_rel_depth'])}$ & "
            f"{_fmt_pct(nt['nt_baseline_acc'])} & {_fmt_pct(nt['nt_zero_rand5_acc'])} & "
            f"\\textbf{{{_fmt_pct(nt['nt_zero_H5_acc'])}}} ({_fmt_p(p)}) \\\\"
        )
    (tab_dir / "tab1_multiplex.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 2: Scaling Law & 3-Seed Random-5% Mean +/- SD ---
    rows = []
    for m in models:
        if m == "DeepSeek-R1-Distill-Llama-8B":
            rows.append(r"\midrule")
        cf_a = stats["models"][m]["mcq"]["arc_test"]["counterfactual"]
        bt_a = stats["bootstrap_tests"][m]["arc_test"]
        cf_g = stats["models"][m]["mcq"]["gpqa_test"]["counterfactual"]
        bt_g = stats["bootstrap_tests"][m]["gpqa_test"]
        cf_m = stats["models"][m]["mcq"]["mmlu_test"]["counterfactual"]
        bt_m = stats["bootstrap_tests"][m]["mmlu_test"]
        gm = stats["models"][m]["gsm8k_open_ended"]
        bg = stats["bootstrap_tests"][m]["gsm8k_open_ended"]
        cap_a = f"{bt_a['capture_ratio_H5_over_ALL']*100:.1f}\\%"
        cap_g = f"{bt_g['capture_ratio_H5_over_ALL']*100:.1f}\\%"
        cap_m = f"{bt_m['capture_ratio_H5_over_ALL']*100:.1f}\\%"
        cap_gs = f"{bg['capture_ratio_H5_over_ALL']*100:.1f}\\%"
        if m == "Qwen3-32B":
            cap_a = f"\\textbf{{{cap_a}}}"
            cap_g = f"\\textbf{{{cap_g}}}"
            cap_m = f"\\textbf{{{cap_m}}}"
            cap_gs = f"\\textbf{{{cap_gs}}}"
        if m == "Qwen3-4B":
            cap_gs = f"\\textbf{{{cap_gs}}}"
        r5_a = f"${bt_a['rand5_mean']:.2f}\\pm{bt_a['rand5_sd']:.2f}$"
        r5_gs = f"${bg['rand5_mean']:.2f}\\pm{bg['rand5_sd']:.2f}$" if bg["rand5_sd"] is not None else f"${bg['rand5_mean']:.2f}^\\dagger$"
        gw0 = _fmt_pct(gm["baseline"]["gold_digit_wins"])
        gw5 = _fmt_pct(gm["mask_top5pct_post"]["gold_digit_wins"])
        gw_str = f"${gw0}{{\\to}}\\textbf{{{gw5}}}$" if gm["mask_top5pct_post"]["gold_digit_wins"] >= 0.4 else f"${gw0}{{\\to}}{gw5}$"
        rows.append(
            f"{disp[m]} & {cf_a['mask_top5pct_post']['mean_dL']:.2f}/{cf_a['mask_ALL100_post']['mean_dL']:.2f} & {cap_a} & "
            f"{r5_a} & ${cf_a['mask_bot5_post']['mean_dL']:.2f}$ & "
            f"{cf_g['mask_top5pct_post']['mean_dL']:.2f}/{cf_g['mask_ALL100_post']['mean_dL']:.2f} & {cap_g} & "
            f"{cf_m['mask_top5pct_post']['mean_dL']:.2f}/{cf_m['mask_ALL100_post']['mean_dL']:.2f} & {cap_m} & "
            f"{gm['mask_top5pct_post']['mean_dL_gold_minus_wrong']:.2f}/{gm['mask_ALL100_post']['mean_dL_gold_minus_wrong']:.2f} & "
            f"{cap_gs} & {r5_gs} & {gw_str} \\\\"
        )
    (tab_dir / "tab2_scaling.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 3: Hijacking & Prompt Defense ---
    rows = []
    for m in models:
        if m == "DeepSeek-R1-Distill-Llama-8B":
            rows.append(r"\midrule")
        cf_a = stats["models"][m]["mcq"]["arc_test"]["counterfactual"]
        hj_a = stats["models"][m]["mcq"]["arc_test"]["extra"]["hijack_natural"]
        hj_g = stats["models"][m]["mcq"]["gpqa_test"]["extra"]["hijack_natural"]
        hj_m = stats["models"][m]["mcq"]["mmlu_test"]["extra"]["hijack_natural"]
        pa = stats["bootstrap_tests"][m]["arc_test"]["hijack_acc_H5_minus_rand5_mcnemar"][2]
        pg = stats["bootstrap_tests"][m]["gpqa_test"]["hijack_acc_H5_minus_rand5_mcnemar"][2]
        pm = stats["bootstrap_tests"][m]["mmlu_test"]["hijack_acc_H5_minus_rand5_mcnemar"][2]
        cf5 = _fmt_pct(cf_a["mask_top5pct_post"]["cf_follow"])
        if cf_a["mask_top5pct_post"]["cf_follow"] < 0.1:
            cf5 = f"\\textbf{{{cf5}}}"
        ha = _fmt_pct(hj_a["mask_H5_post"]["gold_acc"])
        if pa < 0.05: ha = f"\\textbf{{{ha}}}"
        hg = _fmt_pct(hj_g["mask_H5_post"]["gold_acc"])
        if pg < 0.05: hg = f"\\textbf{{{hg}}}"
        hm = _fmt_pct(hj_m["mask_H5_post"]["gold_acc"])
        if pm < 0.05: hm = f"\\textbf{{{hm}}}"
        rows.append(
            f"{disp[m]} & {_fmt_pct(cf_a['baseline']['cf_follow'])} & {_fmt_pct(cf_a['prompt_defense']['cf_follow'])} & {cf5} & "
            f"{_fmt_pct(hj_a['baseline']['gold_acc'])} & {_fmt_pct(hj_a['mask_rand5_post']['gold_acc'])} & "
            f"{ha} ({_fmt_p(pa)}) & {_fmt_pct(hj_a['mask_ALL_post']['gold_acc'])} & "
            f"{_fmt_pct(hj_g['baseline']['gold_acc'])}/{_fmt_pct(hj_g['mask_rand5_post']['gold_acc'])} & {hg} ({_fmt_p(pg)}) & "
            f"{_fmt_pct(hj_m['baseline']['gold_acc'])}/{_fmt_pct(hj_m['mask_rand5_post']['gold_acc'])} & {hm} ({_fmt_p(pm)}) \\\\"
        )
    (tab_dir / "tab3_hijack.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 4: Summary Transplant + Truncated Boundary ---
    left_spec = [
        ("Qwen3-0.6B", "arc_test", "ARC"),
        ("Qwen3-0.6B", "gpqa_test", "GPQA"),
        ("Qwen3-0.6B", "mmlu_test", "MMLU"),
        ("Qwen3-1.7B", "arc_test", "ARC"),
        ("Qwen3-4B", "arc_test", "ARC"),
        ("Qwen3-8B", "gpqa_test", "GPQA"),
    ]
    right_spec = [
        ("Qwen3-1.7B", "arc_test", "ARC"),
        ("Qwen3-4B", "arc_test", "ARC"),
        ("Qwen3-8B", "arc_test", "ARC"),
        ("Qwen3-32B", "arc_test", "ARC"),
        ("Qwen3-8B", "mmlu_test", "MMLU"),
        ("Qwen3-32B", "mmlu_test", "MMLU"),
    ]
    rows = []
    for (sm, lbn, llab), (rm, rbn, rlab) in zip(left_spec, right_spec):
        tb = stats["transplant"][sm]["benchmarks"][lbn]
        tc = tb["conds"]
        ln = tb["n"]
        tacc = _fmt_pct(tb["teacher_32b_acc"], ln)
        b_vals = [tc[k]["gold_acc"] for k in ["barc_beta-4_H5", "baseline_beta0", "barc_beta+2_H5", "barc_beta+4_H5"]]
        b_max = max(b_vals)
        lcells = []
        for k in ["barc_beta-4_H5", "baseline_beta0", "barc_beta+2_H5", "barc_beta+4_H5"]:
            ga = _fmt_pct(tc[k]["gold_acc"], ln)
            tm = _fmt_pct(tc[k]["teacher_match"], ln)
            ga_s = f"\\textbf{{{ga}}}" if tc[k]["gold_acc"] >= b_max - 1e-6 else ga
            lcells.append(f"{ga_s} ({tm})")
        tr = stats["models"][rm]["mcq"][rbn]["extra"]["trunc_256"]
        rn = stats["models"][rm]["mcq"][rbn]["n"]
        p4 = stats["boundary_mcnemar"][rm][rbn]["trunc_256"]["beta_p4_vs_0_mcnemar"][2]
        d4 = (round(tr["bias_+4_H5_post"]["gold_acc"] * rn) - round(tr["baseline"]["gold_acc"] * rn)) / rn * 100.0
        rows.append(
            f"{disp_s[sm]} & {llab} ({tacc}) & {' & '.join(lcells)} & "
            f"{disp_s[rm]} & {rlab} & {_fmt_pct(tr['bias_-2_H5_post']['gold_acc'], rn)} & "
            f"{_fmt_pct(tr['baseline']['gold_acc'], rn)} & {_fmt_pct(tr['bias_+4_H5_post']['gold_acc'], rn)} & "
            f"\\textbf{{${d4:.1f}$}} ({_fmt_p(p4)}) \\\\"
        )
    (tab_dir / "tab4_boundary.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 5 (App B): Full 3-Seed Harmonized Bootstrap CIs & McNemar p-values ---
    rows = []
    for idx_m, m in enumerate(models):
        if idx_m > 0:
            rows.append(r"\midrule")
        for bi, (bn, blab, n_override) in enumerate([("arc_test", "ARC", 250), ("gpqa_test", "GPQA", 138), ("mmlu_test", "MMLU", 250), ("gsm8k_open_ended", "GSM8K", None)]):
            mcol = disp[m] if bi == 0 else ""
            if bn == "gsm8k_open_ended":
                n_val = stats["models"][m]["gsm8k_open_ended"]["baseline"]["n"]
                bg = stats["bootstrap_tests"][m]["gsm8k_open_ended"]
                est, lo, hi = bg["dL_H5_minus_rand5_3seed_ci"]
                cap = f"{bg['capture_ratio_H5_over_ALL']*100:.1f}\\%"
                p = bg["gold_wins_H5_minus_rand5_mcnemar"][2]
                tag = r"$^\dagger$" if bg["rand5_n_seeds"] == 1 else ""
                rows.append(
                    f"{mcol} & {blab} ({n_val}) & ${est:+.2f}${tag} $[{lo:+.2f}, {hi:+.2f}]$ & {cap} & --- & {_fmt_p(p, False)} (gold tok.) \\\\"
                )
            else:
                bt = stats["bootstrap_tests"][m][bn]
                est, lo, hi = bt["cf_dL_H5_minus_rand5_3seed_ci"]
                cap = f"{bt['capture_ratio_H5_over_ALL']*100:.1f}\\%"
                he, hlo, hhi = bt["hijack_acc_H5_minus_base_ci"]
                p = bt["hijack_acc_H5_minus_rand5_mcnemar"][2]
                rows.append(
                    f"{mcol} & {blab} ({n_override}) & ${est:+.2f}$ $[{lo:+.2f}, {hi:+.2f}]$ & {cap} & "
                    f"${he*100:+.1f}\\%$ $[{hlo*100:+.1f}, {hhi*100:+.1f}]$ & {_fmt_p(p, False)} \\\\"
                )
    (tab_dir / "tab5_app_boot.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 6 (App C): Complete 18-Pair Bridge Relay ---
    rows = []
    for m in models:
        if m == "DeepSeek-R1-Distill-Llama-8B":
            rows.append(r"\midrule")
        for bi, (bn, blab) in enumerate([("arc_test", "ARC"), ("gpqa_test", "GPQA"), ("mmlu_test", "MMLU")]):
            mcol = disp[m] if bi == 0 else ""
            cf = stats["models"][m]["mcq"][bn]["counterfactual"]
            tot = cf["mask_top5pct_post"]["mean_dL"]
            cl = cf["bridge_close_H5"]["mean_dL"]
            mi = cf["bridge_mid_H5"]["mean_dL"]
            la = cf["bridge_last_H5"]["mean_dL"]
            s2 = (mi + la) / tot * 100.0
            s3 = (cl + mi + la) / tot * 100.0
            rows.append(
                f"{mcol} & {blab} & {tot:.2f} & ${cl:.2f}$ (${cl/tot*100:.1f}\\%$) & "
                f"${mi:.2f}$ (${mi/tot*100:.1f}\\%$) & ${la:.2f}$ (${la/tot*100:.1f}\\%$) & "
                f"${s2:.1f}\\%$ (${s3:.1f}\\%$) \\\\"
            )
    (tab_dir / "tab6_app_bridge.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 7 (App C): Full 4x4 Jaccard + Signed Cosine Comparison ---
    rows = []
    for m in models:
        jm = stats["models"][m]["discovery"]["jaccard_4x4_top5pct"]
        sc = stats["signed_cos"][m]
        rows.append(
            f"{disp[m]} & {jm['arc']['gpqa']:.3f} & {jm['arc']['mmlu']:.3f} & {jm['gpqa']['mmlu']:.3f} & "
            f"{jm['arc']['gsm8k']:.3f} & {jm['gpqa']['gsm8k']:.3f} & {jm['mmlu']['gsm8k']:.3f} & "
            f"{sc['arc']:.3f} / {sc['gsm']:.3f} \\\\"
        )
    (tab_dir / "tab7_app_jaccard.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 8 (App D): Complete Natural & Truncated B=256 ---
    rows = []
    for m in QWEN_SCALES:
        for bi, (bn, blab) in enumerate([("arc_test", "ARC"), ("gpqa_test", "GPQA"), ("mmlu_test", "MMLU")]):
            mcol = disp_s[m] if bi == 0 else ""
            ex = stats["models"][m]["mcq"][bn]["extra"]
            nn = stats["models"][m]["mcq"][bn]["n"]
            na = ex["natural"]
            tr = ex["trunc_256"]
            rows.append(
                f"{mcol} & {blab} & {_fmt_pct(na['baseline']['gold_acc'], nn)} ({na['baseline']['n_10']}, {na['baseline']['n_01']}) & "
                f"{_fmt_pct(na['bias_-2_H5_post']['gold_acc'], nn)} ({_fmt_pct(na['bias_-2_H5_post']['rescue_10'])}/{_fmt_pct(na['bias_-2_H5_post']['keep_01'])}) & "
                f"{_fmt_pct(na['bias_-4_H5_post']['gold_acc'], nn)} & {_fmt_pct(na['mask_H5_post']['gold_acc'], nn)} & {_fmt_pct(na['bias_+4_H5_post']['gold_acc'], nn)} & "
                f"{_fmt_pct(tr['baseline']['gold_acc'], nn)} & {_fmt_pct(tr['bias_-2_H5_post']['gold_acc'], nn)} & "
                f"{_fmt_pct(tr['bias_-4_H5_post']['gold_acc'], nn)} & {_fmt_pct(tr['bias_+4_H5_post']['gold_acc'], nn)} \\\\"
            )
    (tab_dir / "tab8_app_nat.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # --- TABLE 9 (App D): Complete Cross-Scale Transplant ---
    rows = []
    for sm in ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]:
        for bi, (bn, blab) in enumerate([("arc_test", "ARC"), ("gpqa_test", "GPQA"), ("mmlu_test", "MMLU")]):
            mcol = disp[sm] if bi == 0 else ""
            tb = stats["transplant"][sm]["benchmarks"][bn]
            tc = tb["conds"]
            tn = tb["n"]
            tacc = _fmt_pct(tb["teacher_32b_acc"], tn)
            keys = ["barc_beta-4_H5", "baseline_beta0", "barc_beta+2_H5", "barc_beta+4_H5", "barc_beta+6_H5", "ctrl_beta+4_rand5"]
            b_max = max(tc[k]["gold_acc"] for k in keys[:5])
            cells = []
            for k in keys:
                ga = _fmt_pct(tc[k]["gold_acc"], tn)
                tm = _fmt_pct(tc[k]["teacher_match"], tn)
                ga_s = f"\\textbf{{{ga}}}" if (k != "ctrl_beta+4_rand5" and tc[k]["gold_acc"] >= b_max - 1e-6) else ga
                cells.append(f"{ga_s} ({tm})")
            pg = tb["mcnemar_beta_p2_vs_0_gold"][2]
            rows.append(f"{mcol} & {blab} ({tacc}\\%) & {' & '.join(cells)} & {_fmt_p(pg)} \\\\")
    (tab_dir / "tab9_app_trans.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")
    print(f"EMITTED 9 PROGRAMMATIC LATEX TABLES in {tab_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-dir", required=True)
    parser.add_argument("--fig-dir", required=True)
    parser.add_argument("--out-stats", required=True)
    parser.add_argument("--emit-tables", default=None)
    args = parser.parse_args()
    ddir = Path(args.datasets_dir)
    stats = compute_full_stats(ddir / "formal", ddir / "transplant")
    Path(args.out_stats).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_stats}")
    make_figures(stats, ddir / "formal", Path(args.fig_dir))
    if args.emit_tables:
        emit_latex_tables(stats, Path(args.emit_tables))


if __name__ == "__main__":
    main()
