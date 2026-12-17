"""04_make_figures_tables.py — Final Deterministic Figure, LaTeX Table, Macro & Checksum Generator.

Reads ONLY frozen outputs in results/ (zero model loading, runs in ~2-3 seconds) and generates:
  1. Publication-grade vector figures with unified nomenclature & B/W-safe line styles (figures/):
       - fig1.pdf : Predictive degradation (10-seed XGBoost ensemble F1 Transient & Exact Match, 95% CI)
       - fig2.pdf : Mean absolute interventional TreeSHAP magnitudes (HF3 descriptors, clean headroom)
       - fig3.pdf : Signed intra-pair discrimination AUC_signed (HF3 vs Magnitude, operational SNR* marker)
  2. Ready-to-paste Springer Nature LaTeX table fragments (tables_latex/):
       - tab_shap_mass_transient.tex      (Relative % + Absolute log-odds total)
       - tab_directional_condensed.tex    (40, 15, 10 dB; Primary m=28 vs Secondary exploratory m=7)
       - tab_permutation_complete.tex     (2 vertical panels: 40 dB & 10 dB; 6 cols with inline SDs & t-CIs)
       - tab_appendix_a_metrics.tex       (Strict split=='test' 56 rows: 4 regimes x 2 models x 7 SNRs)
       - tab_appendix_b_shap_mass.tex     (All 4 labels x 7 SNRs + Total |SHAP|)
       - tab_appendix_c_directional35.tex (Full 35 rows; Primary vs Secondary, <5.0e-5, DeLong dagger)
       - tab_appendix_d_10features.tex    (10 individual XGBoost features with inline mean +/- SD)
       - numbers.tex                      (Auto-generated LaTeX macros for zero-typo prose citation)
  3. Post-hoc statistical summary with Holm (m=7) & exact Fisher OR 95% CIs:
       - results/error_profile_40db_holmed.json
       - results/error_profile_40db_stats_holmed.csv
  4. Trimmed pinned requirements.txt (core packages only) & complete SHA256SUMS.txt (including 03b).
"""
import hashlib
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats.contingency import odds_ratio

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "protocol_config.json"
DIR_RESULTS = ROOT / "results"
DIR_FIGURES = ROOT / "figures"
DIR_TABLES = ROOT / "tables_latex"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(p_vals):
    p_vals = np.asarray(p_vals, dtype=np.float64)
    m = len(p_vals)
    order = np.argsort(p_vals)
    p_adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, p_vals[idx] * (m - rank)))
        p_adj[idx] = running_max
    return p_adj


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.labelcolor": "#1F2328",
        "axes.edgecolor": "#2E3440",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": "#2E3440",
        "ytick.color": "#2E3440",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#E5E9F0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "grid.alpha": 1.0,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def generate_figures(df_fig, consolidated, df_mass_tr=None):
    DIR_FIGURES.mkdir(parents=True, exist_ok=True)
    df_fig = df_fig.sort_values("SNR_dB", ascending=False).reset_index(drop=True)
    snrs = df_fig["SNR_dB"].to_numpy()

    # Unified Okabe-Ito semantic palette (colorblind-safe & distinct grayscale luminance)
    C_BLUE   = "#0072B2"  # Primary signal: Transient F1 (fig1), HF_Impulsivity (fig2), HF3 (fig3)
    C_SLATE  = "#3B4252"  # Secondary neutral: Exact Match ratio (fig1)
    C_TEAL   = "#009E73"  # Mid-band wavelet: Ew_D3 (fig2)
    C_PURPLE = "#CC79A7"  # Low-band wavelet: Ew_D4 (fig2)
    C_VERM   = "#D55E00"  # Alternative comparator: Magnitude Family (fig3)
    C_REF    = "#4C566A"  # Reference lines (trivial floor, chance level)
    C_SEVERE = "#ECEFF4"  # Severe noise shading (SNR <= 15 dB)
    C_DIV    = "#94A3B8"  # Subtle vertical divider at 15 dB
    C_NULL   = "#D8DEE9"  # Empirical 95% null band (fig3)

    X_LEFT, X_RIGHT = 41.8, 6.2

    def style_common_xaxis(ax):
        ax.set_xlim(X_LEFT, X_RIGHT)
        ax.set_xticks(snrs)
        ax.set_xlabel("Signal-to-Noise Ratio, SNR (dB)", labelpad=4)
        ax.text(0.99, -0.175, "Increasing noise \u2192", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.8, color="#5C6370", style="italic")

    def add_severe_zone(ax, label_y_axes=0.965, label_text="Severe noise\n(SNR \u2264 15 dB)"):
        ax.axvspan(15.0, X_RIGHT, color=C_SEVERE, alpha=0.80, lw=0, zorder=0)
        ax.axvline(15.0, color=C_DIV, linestyle=":", linewidth=0.85, zorder=1)
        ax.text(0.5 * (15.0 + X_RIGHT), label_y_axes, label_text,
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6.7, color="#4C566A", linespacing=1.18)

    # ------------------------------------------------------------------
    # Figure 1 (Paper Fig. 2): Predictive Degradation (10-seed XGBoost Ensemble)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.15, 3.05))
    add_severe_zone(ax, label_y_axes=0.965)

    # Trivial all-positive baseline for Transient F1 (prevalence = 0.50 -> 2/3)
    f1_triv = 2.0 / 3.0
    ax.axhline(f1_triv, color=C_REF, linestyle=":", linewidth=1.0, zorder=2)
    ax.text(40.9, f1_triv + 0.007, "Trivial all-positive floor (Transient F1 = 0.6667)",
            ha="left", va="bottom", fontsize=6.8, color=C_REF)

    ax.fill_between(snrs, df_fig["F1_Transient_ci_lo"], df_fig["F1_Transient_ci_hi"],
                    color=C_BLUE, alpha=0.16, edgecolor="none", zorder=2)
    ax.plot(snrs, df_fig["F1_Transient_ens"], marker="o", markersize=4.6,
            markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.6,
            linewidth=1.75, linestyle="-", color=C_BLUE, label="F1-score (Transient)", zorder=4)

    ax.plot(snrs, df_fig["Exact_Match_ci_lo"], color=C_SLATE, linestyle=":", linewidth=0.55, alpha=0.45, zorder=2)
    ax.plot(snrs, df_fig["Exact_Match_ci_hi"], color=C_SLATE, linestyle=":", linewidth=0.55, alpha=0.45, zorder=2)
    ax.plot(snrs, df_fig["Exact_Match_ens"], marker="s", markersize=4.5,
            markerfacecolor="white", markeredgecolor=C_SLATE, markeredgewidth=1.1,
            linewidth=1.35, linestyle="--", color=C_SLATE, label="Exact Match ratio", zorder=5)

    f1_40 = float(df_fig.loc[df_fig["SNR_dB"] == 40, "F1_Transient_ens"].iloc[0])
    em_40 = float(df_fig.loc[df_fig["SNR_dB"] == 40, "Exact_Match_ens"].iloc[0])
    f1_10 = float(df_fig.loc[df_fig["SNR_dB"] == 10, "F1_Transient_ens"].iloc[0])
    em_10 = float(df_fig.loc[df_fig["SNR_dB"] == 10, "Exact_Match_ens"].iloc[0])

    ax.text(40.3, f1_40 + 0.026, f"F1: {f1_40:.3f} | EM: {em_40:.3f}",
            ha="left", va="bottom", fontsize=6.7, color="#2E3440")
    ax.text(9.35, em_10 + 0.012, f"EM {em_10:.3f}", ha="left", va="bottom", fontsize=6.7, color=C_SLATE)
    ax.text(9.35, f1_10 - 0.012, f"F1 {f1_10:.3f}", ha="left", va="top", fontsize=6.7, color=C_BLUE)

    style_common_xaxis(ax)
    ax.set_ylim(0.60, 1.02)
    ax.set_yticks(np.arange(0.60, 1.01, 0.05))
    ax.set_ylabel("Score", labelpad=5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              handlelength=2.4, columnspacing=1.6)
    fig.tight_layout(pad=0.35)
    fig.savefig(DIR_FIGURES / "fig1.pdf", format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(DIR_FIGURES / "fig1_preview.png", format="png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2 (Paper Fig. 3): Mean Absolute Interventional TreeSHAP (HF3)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.15, 3.05))
    add_severe_zone(ax, label_y_axes=0.965)

    series_f2 = [
        ("HF_Impulsivity", C_BLUE, "^", "-", 5.0, "HF_Impulsivity"),
        ("Ew_D3", C_TEAL, "o", "--", 4.5, "Ew_D3 (480\u2013960 Hz)"),
        ("Ew_D4", C_PURPLE, "s", "-.", 4.3, "Ew_D4 (240\u2013480 Hz)"),
    ]
    for col, col_hex, mk, ls, ms, lbl in series_f2:
        ax.fill_between(snrs, df_fig[f"{col}_ci_lo"], df_fig[f"{col}_ci_hi"],
                        color=col_hex, alpha=0.16, edgecolor="none", zorder=2)
        ax.plot(snrs, df_fig[f"{col}_mean"], marker=mk, markersize=ms,
                markerfacecolor=col_hex, markeredgecolor="white", markeredgewidth=0.6,
                linewidth=1.65, linestyle=ls, color=col_hex, label=lbl, zorder=4)

    v40 = {c: float(df_fig.loc[df_fig["SNR_dB"] == 40, f"{c}_mean"].iloc[0]) for c in ["HF_Impulsivity", "Ew_D3", "Ew_D4"]}
    v10 = {c: float(df_fig.loc[df_fig["SNR_dB"] == 10, f"{c}_mean"].iloc[0]) for c in ["HF_Impulsivity", "Ew_D3", "Ew_D4"]}

    ax.text(40.0, v40["HF_Impulsivity"] + 0.16, f"{v40['HF_Impulsivity']:.2f}", ha="center", va="bottom", fontsize=6.7, color=C_BLUE)
    ax.text(40.0, v40["Ew_D3"] + 0.14, f"{v40['Ew_D3']:.2f}", ha="center", va="bottom", fontsize=6.7, color=C_TEAL)
    ax.text(40.0, v40["Ew_D4"] + 0.12, f"{v40['Ew_D4']:.2f}", ha="center", va="bottom", fontsize=6.7, color=C_PURPLE)

    ax.text(9.3, v10["HF_Impulsivity"], f"{v10['HF_Impulsivity']:.2f}", ha="left", va="center", fontsize=6.7, color=C_BLUE)
    ax.text(9.3, v10["Ew_D3"] + 0.11, f"{v10['Ew_D3']:.2f}", ha="left", va="bottom", fontsize=6.7, color=C_TEAL)
    ax.text(9.3, v10["Ew_D4"] - 0.11, f"{v10['Ew_D4']:.2f}", ha="left", va="top", fontsize=6.7, color=C_PURPLE)

    if df_mass_tr is not None and "Total_MeanAbsSHAP" in df_mass_tr.columns:
        tot40 = float(df_mass_tr.loc[df_mass_tr["SNR_dB"] == 40, "Total_MeanAbsSHAP"].iloc[0])
        tot10 = float(df_mass_tr.loc[df_mass_tr["SNR_dB"] == 10, "Total_MeanAbsSHAP"].iloc[0])
        drop_pct = 100.0 * (1.0 - tot10 / tot40)
        ax.text(40.9, 0.15, f"Total 10-feature mass: {tot40:.2f} \u2192 {tot10:.2f} (\u2212{drop_pct:.1f}%)",
                ha="left", va="bottom", fontsize=6.7, color="#4C566A")

    style_common_xaxis(ax)
    ax.set_ylim(0.0, 3.65)
    ax.set_yticks(np.arange(0.0, 3.51, 0.5))
    ax.set_ylabel(r"Mean absolute SHAP, $\mathbb{E}[|\phi_j|]$ (log-odds)", labelpad=5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
              handlelength=2.1, columnspacing=1.0)
    fig.tight_layout(pad=0.35)
    fig.savefig(DIR_FIGURES / "fig2.pdf", format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(DIR_FIGURES / "fig2_preview.png", format="png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3 (Paper Fig. 4): Signed Intra-Pair Discrimination (AUC_signed) + SNR*
    # ------------------------------------------------------------------
    snr_dist = consolidated["SNR_Star_Rule"]["first_trigger_distribution_pct"]
    pct_10 = snr_dist.get("10dB", 0.0)

    # Dynamically extract empirical 95% null band if available, else frozen +/-0.045
    null_lo, null_hi = 0.455, 0.545
    null_list = consolidated.get("Null_Control_All_SNRs", [])
    if null_list:
        ndf = pd.DataFrame(null_list)
        for lo_k, hi_k in [
            ("HF3_null_ci95_lo", "HF3_null_ci95_hi"),
            ("HF3_null_p025", "HF3_null_p975"),
            ("HF3_null_q025", "HF3_null_q975"),
        ]:
            if lo_k in ndf.columns and hi_k in ndf.columns:
                null_lo = float(ndf[lo_k].mean())
                null_hi = float(ndf[hi_k].mean())
                break
    half_w = 0.5 * (null_hi - null_lo)

    fig, ax = plt.subplots(figsize=(5.15, 3.05))
    add_severe_zone(ax, label_y_axes=0.975,
                    label_text=f"Operational SNR*\n({pct_10:.1f}% at 10 dB)")

    ax.axhspan(null_lo, null_hi, color=C_NULL, alpha=0.52, lw=0, zorder=0)
    ax.axhline(0.50, color=C_REF, linestyle=":", linewidth=1.05, zorder=2)
    ax.text(40.9, null_hi + 0.011, f"Chance level (0.50) & 95% null band (\u00b1{half_w:.3f})",
            ha="left", va="bottom", fontsize=6.7, color=C_REF)

    ax.fill_between(snrs, df_fig["AUC_HF3_ci_lo"], df_fig["AUC_HF3_ci_hi"],
                    color=C_BLUE, alpha=0.16, edgecolor="none", zorder=2)
    ax.plot(snrs, df_fig["AUC_HF3"], marker="o", markersize=4.6,
            markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.6,
            linewidth=1.75, linestyle="-", color=C_BLUE, label="HF3 Family", zorder=4)

    ax.fill_between(snrs, df_fig["AUC_Mag_ci_lo"], df_fig["AUC_Mag_ci_hi"],
                    color=C_VERM, alpha=0.16, edgecolor="none", zorder=2)
    ax.plot(snrs, df_fig["AUC_Mag"], marker="s", markersize=4.5,
            markerfacecolor=C_VERM, markeredgecolor="white", markeredgewidth=0.6,
            linewidth=1.60, linestyle="--", color=C_VERM, label="Magnitude Family", zorder=4)

    hf_40 = float(df_fig.loc[df_fig["SNR_dB"] == 40, "AUC_HF3"].iloc[0])
    hf_15 = float(df_fig.loc[df_fig["SNR_dB"] == 15, "AUC_HF3"].iloc[0])
    hf_10 = float(df_fig.loc[df_fig["SNR_dB"] == 10, "AUC_HF3"].iloc[0])
    mg_40 = float(df_fig.loc[df_fig["SNR_dB"] == 40, "AUC_Mag"].iloc[0])
    mg_10 = float(df_fig.loc[df_fig["SNR_dB"] == 10, "AUC_Mag"].iloc[0])

    ax.text(40.0, hf_40 + 0.018, f"{hf_40:.3f}", ha="center", va="bottom", fontsize=6.7, color=C_BLUE)
    ax.text(15.6, hf_15 - 0.025, f"{hf_15:.3f}", ha="right", va="top", fontsize=6.7, color=C_BLUE)
    ax.text(9.2, hf_10, f"{hf_10:.3f}", ha="left", va="center", fontsize=6.7, color=C_BLUE)

    ax.text(40.0, mg_40 + 0.064, f"{mg_40:.3f}", ha="center", va="bottom", fontsize=6.7, color=C_VERM)
    ax.text(9.2, mg_10, f"{mg_10:.3f}", ha="left", va="center", fontsize=6.7, color=C_VERM)

    # Vertical drop callout at 10 dB relative to 40 dB baseline (stays inside shaded box)
    ax.plot([10.35, 9.55], [hf_40, hf_40], color=C_BLUE, linestyle=":", linewidth=0.75, alpha=0.65, zorder=2)
    ax.annotate("", xy=(9.95, hf_10 + 0.014), xytext=(9.95, hf_40 - 0.005),
                arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=0.80, alpha=0.80))
    ax.text(9.55, 0.5 * (hf_40 + hf_10) + 0.005, f"\u2212{hf_40 - hf_10:.3f}",
            ha="left", va="center", fontsize=6.5, color=C_BLUE)

    style_common_xaxis(ax)
    ax.set_ylim(0.42, 1.09)
    ax.set_yticks(np.arange(0.50, 1.01, 0.10))
    ax.set_ylabel(r"Signed Intra-Pair Discrimination ($\mathrm{AUC}_{\mathrm{signed}}$)", labelpad=5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              handlelength=2.4, columnspacing=1.8)
    fig.tight_layout(pad=0.35)
    fig.savefig(DIR_FIGURES / "fig3.pdf", format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(DIR_FIGURES / "fig3_preview.png", format="png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

def tex_esc(s):
    return str(s).replace("_", r"\_")


def fmt_sci_latex(p, floor_lt=1e-10):
    if p < floor_lt:
        exp_floor = int(round(np.log10(floor_lt)))
        return rf"$<10^{{{exp_floor}}}$"
    if p >= 0.01:
        return f"{p:.4f}"
    mant, exp = f"{p:.2e}".split("e")
    return rf"${mant} \times 10^{{{int(exp)}}}$"


def fmt_p_perm(p, floor=1.0 / 20001.0):
    if p <= floor + 1e-12:
        return r"$<5.0 \times 10^{-5}$"
    return fmt_sci_latex(p, floor_lt=1e-6)


def compute_error_profile_holmed(df_mw, addendum):
    df_h = df_mw.copy()
    df_h["p_Holm_m7"] = holm_bonferroni(df_h["p_value_2s"].to_numpy())
    df_h["survives_Holm_005"] = df_h["p_Holm_m7"] < 0.05
    df_h.to_csv(DIR_RESULTS / "error_profile_40db_stats_holmed.csv", index=False)

    f_info = addendum["Error_Profile_40dB_Cooccurrence_Fisher"]
    fn_i = f_info["FN_Harmonics_and_SagSwell"]
    fp_i = f_info["FP_Harmonics_and_SagSwell"]

    or_fn_obj = odds_ratio(
        [[fn_i["count"], fn_i["total_FN"] - fn_i["count"]],
         [fn_i["TP_count"], fn_i["total_TP"] - fn_i["TP_count"]]],
        kind="conditional",
    )
    ci_fn = or_fn_obj.confidence_interval(confidence_level=0.95)

    or_fp_obj = odds_ratio(
        [[fp_i["count"], fp_i["total_FP"] - fp_i["count"]],
         [fp_i["TN_count"], fp_i["total_TN"] - fp_i["TN_count"]]],
        kind="conditional",
    )
    ci_fp = or_fp_obj.confidence_interval(confidence_level=0.95)

    out = {
        "note": "Post-hoc diagnostic error characterisation at 40 dB (consistent FN/FP defined as misclassified in >= 5/10 seeds).",
        "MannWhitney_Holm_m7": df_h.to_dict(orient="records"),
        "Fisher_Exact_OR_95CI": {
            "FN_Harmonics_and_SagSwell": {
                "FN_count": f"{fn_i['count']}/{fn_i['total_FN']}",
                "TP_count": f"{fn_i['TP_count']}/{fn_i['total_TP']}",
                "sample_OR": float(fn_i["odds_ratio"]),
                "conditional_MLE_OR": float(or_fn_obj.statistic),
                "OR_CI95": [float(ci_fn.low), float(ci_fn.high)],
                "p_fisher_2s": float(fn_i["p_fisher_2s"]),
            },
            "FP_Harmonics_and_SagSwell": {
                "FP_count": f"{fp_i['count']}/{fp_i['total_FP']}",
                "TN_count": f"{fp_i['TN_count']}/{fp_i['total_TN']}",
                "sample_OR": float(fp_i["odds_ratio"]),
                "conditional_MLE_OR": float(or_fp_obj.statistic),
                "OR_CI95": [float(ci_fp.low), float(ci_fp.high)],
                "p_fisher_2s": float(fp_i["p_fisher_2s"]),
            },
        },
    }
    (DIR_RESULTS / "error_profile_40db_holmed.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return df_h, out


def generate_latex_tables(df_mass_tr, df_mass_all, df_dir, df_perm, df_perm10, df_met, df_fig):
    DIR_TABLES.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. SHAP Mass Transient (Relative % + Absolute Total log-odds)
    # ------------------------------------------------------------------
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Relative (\%) and total mean absolute interventional TreeSHAP attribution mass (log-odds) across feature families for oscillatory transient detection from 40~dB to 10~dB}\label{tab1}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"\makecell{SNR\\(dB)} & \makecell{HF3\\Family\\(\%)} & \makecell{Magnitude\\Family\\(\%)} & \makecell{THD\\(\%)} & \makecell{Crest\\Factor\\(\%)} & \makecell{Ew\_D1\\(\%)} & \makecell{Ew\_D2\\(\%)} & \makecell{Contextual\\Subtotal\\(\%)} & \makecell{Total\\$\sum\mathbb{E}[|\phi_j|]$} \\",
        r"\midrule",
    ]
    for _, r in df_mass_tr.sort_values("SNR_dB", ascending=False).iterrows():
        lines.append(
            f"{int(r['SNR_dB'])} & {r['HF3_Family_pct']:.2f} & {r['Magnitude_Family_pct']:.2f} & "
            f"{r['THD_pct']:.2f} & {r['Crest_Factor_pct']:.2f} & {r['Ew_D1_pct']:.2f} & "
            f"{r['Ew_D2_pct']:.2f} & {r['Contextual_Subtotal_pct']:.2f} & {r['Total_MeanAbsSHAP']:.2f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\parbox{\textwidth}{\footnotesize Note: Values correspond to the 10-seed mixed-SNR XGBoost mean-SHAP ensemble ($\bar{\phi}$). HF3 Family comprises HF\_Impulsivity, Ew\_D3, and Ew\_D4; Magnitude Family comprises RMS\_min, RMS\_max, and Fundamental\_Amplitude; Contextual Subtotal sums THD, Crest\_Factor, Ew\_D1, and Ew\_D2 (rows sum to 100\% within $\pm 0.01\%$ rounding). Total $\sum\mathbb{E}[|\phi_j|]$ is reported in log-odds units.}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_shap_mass_transient.tex").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Condensed Directional Audit (40, 15, 10 dB; Primary m=28 vs Secondary m=7)
    # ------------------------------------------------------------------
    contrast_display = {
        "Transient": ("Transient", "Transient vs Normal"),
        "Sag": ("Sag", "Sag vs Normal"),
        "Swell": ("Swell", "Swell vs Normal"),
        "Harmonics_Reg": ("Harmonics", r"\shortstack[l]{Harmonics\_Reg\\(THD vs HF3)}"),
        "Harmonics_Exp": ("Harmonics", r"\shortstack[l]{Harmonics\_Exp\\(THD vs RMS)}"),
    }
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Condensed directional audit matrix across primary ($m = 28$) and secondary exploratory ($m = 7$) disturbance contrasts at key SNR benchmarks}\label{tab:directional_summary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccc@{}}",
        r"\toprule",
        r"Target Label & Contrast Type & \shortstack{SNR\\(dB)} & \shortstack{Physical Signature\\($\text{AUC}_{\text{Phys}}$)} & \shortstack{Alternative Signature\\($\text{AUC}_{\text{Alt}}$)} & $\Delta\text{AUC}$ & $p_{\text{Holm}}$ \\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Primary contrasts (frozen protocol v2.0.0, $m = 28$ tests)}} \\",
        r"\midrule",
    ]
    sub_dir = df_dir[df_dir["SNR_dB"].isin([40, 15, 10])].copy()
    order_c = ["Transient", "Sag", "Swell", "Harmonics_Reg", "Harmonics_Exp"]
    for ci, cname in enumerate(order_c):
        if cname == "Harmonics_Exp":
            lines += [
                r"\midrule",
                r"\multicolumn{7}{@{}l}{\textit{Secondary exploratory contrast (post-pilot block, $m = 7$ tests)}} \\",
                r"\midrule",
            ]
        elif ci > 0:
            lines.append(r"\midrule")
        sub_c = sub_dir[sub_dir["Contrast"] == cname].sort_values("SNR_dB", ascending=False)
        lbl_disp, c_disp = contrast_display[cname]
        for idx_r, (_, r) in enumerate(sub_c.iterrows()):
            prefix = f"\\multirow{{3}}{{*}}{{{lbl_disp}}} & \\multirow{{3}}{{*}}{{{c_disp}}}" if idx_r == 0 else " & "
            p_sig = f"{tex_esc(r['Phys_Sig'])} ({r['AUC_Phys']:.4f})"
            a_sig = f"{tex_esc(r['Alt_Sig'])} ({r['AUC_Alt']:.4f})"
            lines.append(
                f"{prefix} & {int(r['SNR_dB'])} & {p_sig} & {a_sig} & {r['Delta_AUC']:.4f} & {r['p_Holm_family_1s']:.5f} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\parbox{\textwidth}{\footnotesize Note: $\Delta\text{AUC} = \text{AUC}_{\text{Phys}} - \text{AUC}_{\text{Alt}}$ is evaluated on the 10-seed mixed-SNR XGBoost mean-SHAP ensemble ($\Delta\text{AUC} > 0$ holds in 10/10 individual seeds across all 35 tests). Sag, Swell, and Harmonics\_Reg ($\text{AUC}_{\text{Phys}} \approx 1.0000$) serve as positive controls. $p_{\text{Holm}}$ adjusts one-sided within-pair rank-swap permutation $p$-values ($B = 20{,}000$, Monte Carlo floor $< 5.0 \times 10^{-5}$) separately within the primary ($m = 28$, floor $0.00140$) and secondary ($m = 7$, floor $0.00035$) families. Full 35-row statistics and DeLong checks appear in Table~\ref{tab:appendix_c1}.}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_directional_condensed.tex").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. REDESIGNED Table 14: 2 Vertical Panels (40 dB & 10 dB), 6 Columns with Inline SDs & Seed t-CIs
    # ------------------------------------------------------------------
    grp_order = ["HF3", "Magnitude", "THD", "Ew_D1+D2", "Crest_Factor"]
    grp_disp = {
        "HF3": "HF3", "Magnitude": "Magnitude", "THD": "THD",
        "Ew_D1+D2": r"Ew\_D1+D2", "Crest_Factor": r"Crest\_Factor",
    }
    mod_disp = {"xgboost": "XGBoost", "random_forest": "RF"}
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Single-model directional discrimination ($\text{AUC}_{\text{signed}}$) and permutation sensitivity ($\Delta\text{F1}_{\text{loss}}$, $\Delta\text{LogLoss}$, and $\Delta\text{ROC-AUC}$) across feature groups and learners for oscillatory transient detection}\label{tab:permutation_comparison}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc@{}}",
        r"\toprule",
        r"Learner & Feature Group & \shortstack{$\text{AUC}_{\text{signed}}$\\mean (SD)} & \shortstack{$\Delta\text{F1}_{\text{loss}}$\\mean [95\% seed $t$-CI]} & \shortstack{$\Delta\text{LogLoss}$\\mean [95\% seed $t$-CI]} & \shortstack{$\Delta\text{ROC-AUC}$\\mean} \\",
        r"\midrule",
    ]
    for pi, snr in enumerate([40, 10]):
        if pi > 0:
            lines.append(r"\midrule")
        panel_lbl = "Panel A: Clean regime (40~dB)" if snr == 40 else "Panel B: Severe noise regime (10~dB)"
        lines += [
            rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{panel_lbl}}}}} \\",
            r"\midrule",
        ]
        for mi, mod in enumerate(["xgboost", "random_forest"]):
            if mi > 0:
                lines.append(r"\cmidrule{2-6}")
            for gi, g in enumerate(grp_order):
                r = df_perm[(df_perm["model"] == mod) & (df_perm["SNR_dB"] == snr) & (df_perm["Feature_Group"] == g)].iloc[0]
                col_m = f"\\multirow{{5}}{{*}}{{{mod_disp[mod]}}}" if gi == 0 else ""
                auc_s = f"{r['AUC_signed_seed_mean']:.4f} ({r['AUC_signed_seed_sd']:.4f})"
                df1_s = f"{r['Delta_F1_loss_mean']:+.4f} [{r['Delta_F1_loss_seed_tCI95_lo']:+.4f}, {r['Delta_F1_loss_seed_tCI95_hi']:+.4f}]"
                dll_s = f"{r['Delta_LogLoss_mean']:+.4f} [{r['Delta_LogLoss_seed_tCI95_lo']:+.4f}, {r['Delta_LogLoss_seed_tCI95_hi']:+.4f}]"
                dauc_s = f"{r['Delta_ROCAUC_mean']:+.4f}"
                lines.append(f"{col_m} & {grp_disp[g]} & {auc_s} & {df1_s} & {dll_s} & {dauc_s} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\parbox{\textwidth}{\footnotesize Note: $\text{AUC}_{\text{signed}}$ reports the 10-seed single-model mean (SD); ensemble-SHAP AUCs appear in Tables~\ref{tab:directional_summary} and \ref{tab:appendix_c1}. $\Delta\text{F1}_{\text{loss}}$ ($\text{F1}_{\text{base}} - \text{F1}_{\text{perm}}$), $\Delta\text{LogLoss}$ ($\text{LogLoss}_{\text{perm}} - \text{LogLoss}_{\text{base}}$, probabilities clipped at $\varepsilon = 10^{-15}$), and $\Delta\text{ROC-AUC}$ report means over 50 joint group permutations $\times$ 10 seeds (500 evaluations per cell; positive values indicate degradation). Brackets show 95\% Student-$t$ intervals across the 10 seeds ($df = 9$), capturing between-seed training variability on the fixed 720-waveform test split rather than test-set sampling uncertainty. Because XGBoost and RF operate on distinct probability calibration scales, $\Delta\text{LogLoss}$ should be compared strictly within each learner. Full empirical 95\% permutation intervals (2.5--97.5 pct.) are archived in \texttt{permutation\_sensitivity\_complete.csv}.}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_permutation_complete.tex").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Appendix A: Strict split=='test' (56 rows of 112 in CSV)
    # ------------------------------------------------------------------
    reg_order = [
        ("mixed_snr", "Mixed-SNR"),
        ("snr40_only", "40~dB-only"),
        ("matched_snr", "Matched-SNR"),
        ("mixed_snr_matched_n", r"\shortstack[l]{Mixed-SNR\\(Matched-$N$)}"),
    ]
    mod_order = [("xgboost", "XGBoost"), ("random_forest", "RF")]
    df_test_m = df_met[df_met["split"] == "test"].copy()
    assert len(df_test_m) == 56, f"Expected 56 test rows in Appendix A, found {len(df_test_m)}"

    f40_ens = df_fig[df_fig["SNR_dB"] == 40].iloc[0]
    f10_ens = df_fig[df_fig["SNR_dB"] == 10].iloc[0]

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Multi-label Exact Match ratio and label-wise F1-scores (10-seed single-model mean $\pm$ SD) across four training regimes, two classifiers, and seven SNR levels on the test split}\label{tab:appendix_metrics}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{0.82}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccccc@{}}",
        r"\toprule",
        r"Regime & Classifier & \shortstack{SNR\\(dB)} & \shortstack{Exact Match\\(mean $\pm$ SD)} & \shortstack{F1 Transient\\(mean $\pm$ SD)} & \shortstack{F1\\Sag} & \shortstack{F1\\Swell} & \shortstack{F1\\Harm.} \\",
        r"\midrule",
    ]
    for ri, (rk, rlbl) in enumerate(reg_order):
        if ri > 0:
            lines.append(r"\midrule")
        for mi, (mk, mlbl) in enumerate(mod_order):
            if mi > 0:
                lines.append(r"\cmidrule{2-8}")
            sub = df_test_m[(df_test_m["regime"] == rk) & (df_test_m["model"] == mk)].sort_values("snr_db", ascending=False)
            for si, (_, r) in enumerate(sub.iterrows()):
                col_r = rlbl if (mi == 0 and si == 0) else ""
                col_m = mlbl if si == 0 else ""
                lines.append(
                    f"{col_r} & {col_m} & {int(r['snr_db'])} & "
                    f"{r['Exact_Match_mean']:.4f} $\\pm$ {r['Exact_Match_sd']:.4f} & "
                    f"{r['F1_Transient_mean']:.4f} $\\pm$ {r['F1_Transient_sd']:.4f} & "
                    f"{r['F1_Sag_mean']:.4f} & {r['F1_Swell_mean']:.4f} & {r['F1_Harmonics_mean']:.4f} \\\\"
                )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        rf"\parbox{{\textwidth}}{{\footnotesize Note: Displays the 56 test rows from \texttt{{metrics\_summary\_mean\_sd.csv}} (112 rows total including the 56 validation rows). Each SNR test slice contains 720 base waveforms (5,040 test scenarios total). Mixed-SNR trains on 15,120 scenarios (2,160 base waveforms $\times$ 7 SNRs); 40~dB-only, Matched-SNR, and Mixed-SNR (Matched-$N$) each train on 2,160 scenarios. Both classifiers use Binary Relevance with fixed threshold 0.5 across 10 seeds (101--110). Figure~\ref{{fig1}} plots the 10-seed probability-averaged XGBoost ensemble (40~dB: F1~{f40_ens['F1_Transient_ens']:.4f}, Exact Match~{f40_ens['Exact_Match_ens']:.4f}; 10~dB: F1~{f10_ens['F1_Transient_ens']:.4f}, Exact Match~{f10_ens['Exact_Match_ens']:.4f}), which aligns closely with the single-model means tabulated here.}}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_appendix_a_metrics.tex").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Appendix B: Complete SHAP attribution mass across all 4 labels + Total |SHAP|
    # ------------------------------------------------------------------
    lbl_map = {
        "Transient": "Oscillatory Transient",
        "Sag": "Voltage Sag",
        "Swell": "Voltage Swell",
        "Harmonics": "Harmonics",
    }
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Relative (\%) and total mean absolute SHAP attribution mass (log-odds) across all four disturbance labels and seven SNR levels}\label{tab:appendix_b1}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccccc@{}}",
        r"\toprule",
        r"Label & \shortstack{SNR\\(dB)} & \shortstack{HF3\\Family (\%)} & \shortstack{Magnitude\\Family (\%)} & \shortstack{THD\\(\%)} & \shortstack{Crest\_Factor\\(\%)} & \shortstack{Ew\_D1 + Ew\_D2\\(\%)} & \shortstack{Total\\$\sum\mathbb{E}[|\phi_j|]$} \\",
        r"\midrule",
    ]
    for li, lab in enumerate(["Transient", "Sag", "Swell", "Harmonics"]):
        if li > 0:
            lines.append(r"\midrule")
        sub = df_mass_all[df_mass_all["Label"] == lab].sort_values("SNR_dB", ascending=False)
        for si, (_, r) in enumerate(sub.iterrows()):
            col_l = f"\\multirow{{7}}{{*}}{{{lbl_map[lab]}}}" if si == 0 else ""
            lines.append(
                f"{col_l} & {int(r['SNR_dB'])} & {r['HF3_Family_pct']:.2f} & {r['Magnitude_Family_pct']:.2f} & "
                f"{r['THD_pct']:.2f} & {r['Crest_Factor_pct']:.2f} & {r['Ew_D1_D2_pct']:.2f} & "
                f"{r['Total_MeanAbsSHAP']:.2f} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_appendix_b_shap_mass.tex").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 6. Appendix C: Complete 35-row Directional Audit Matrix
    # ------------------------------------------------------------------
    c_app_disp = {
        "Transient": r"\shortstack[l]{Transient\\(Transient vs\\Normal)}",
        "Sag": r"\shortstack[l]{Sag\\(Sag vs\\Normal)}",
        "Swell": r"\shortstack[l]{Swell\\(Swell vs\\Normal)}",
        "Harmonics_Reg": r"\shortstack[l]{Harmonics\_Reg\\(THD vs\\HF3)}",
        "Harmonics_Exp": r"\shortstack[l]{Harmonics\_Exp\\(THD vs\\RMS)}",
    }
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Complete directional discrimination scores ($\text{AUC}_{\text{signed}}$) and Holm-adjusted statistical significance across all 35 disturbance contrasts and SNR levels}\label{tab:appendix_c1}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\renewcommand{\arraystretch}{0.80}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"\shortstack[l]{Target Label\\(Contrast)} & \shortstack{SNR\\(dB)} & \shortstack{Physical\\Signature\\($\text{AUC}_{\text{Phys}}$)} & \shortstack{Alternative\\Signature\\($\text{AUC}_{\text{Alt}}$)} & $\Delta\text{AUC}$ & \shortstack{95\% Boot CI\\for $\Delta\text{AUC}$} & \shortstack{$p_{\text{perm}}$\\(raw)} & \shortstack{$p_{\text{Holm}}$\\(family)} & \shortstack{$p_{\text{DeLong}}$\\(check)} \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{Primary contrasts (frozen protocol v2.0.0, $m = 28$ tests)}} \\",
        r"\midrule",
    ]
    for ci, cname in enumerate(order_c):
        if cname == "Harmonics_Exp":
            lines += [
                r"\midrule",
                r"\multicolumn{9}{@{}l}{\textit{Secondary exploratory contrast (post-pilot block, $m = 7$ tests)}} \\",
                r"\midrule",
            ]
        elif ci > 0:
            lines.append(r"\midrule")
        sub = df_dir[df_dir["Contrast"] == cname].sort_values("SNR_dB", ascending=False)
        for si, (_, r) in enumerate(sub.iterrows()):
            col_c = f"\\multirow{{7}}{{*}}{{{c_app_disp[cname]}}}" if si == 0 else ""
            a_lbl = "Mag." if r["Alt_Sig"] == "Magnitude" else tex_esc(r["Alt_Sig"])
            p_sig = f"{tex_esc(r['Phys_Sig'])} ({r['AUC_Phys']:.4f})"
            a_sig = f"{a_lbl} ({r['AUC_Alt']:.4f})"
            ci_str = f"[{r['Delta_CI95_lo']:.4f}, {r['Delta_CI95_hi']:.4f}]"
            p_dl_str = fmt_sci_latex(r["p_DeLong_1s"], floor_lt=1e-10)
            if r["AUC_Phys"] >= 1.0 - 1e-12:
                p_dl_str = p_dl_str + r"$^\dagger$"
            lines.append(
                f"{col_c} & {int(r['SNR_dB'])} & {p_sig} & {a_sig} & {r['Delta_AUC']:.4f} & "
                f"{ci_str} & {fmt_p_perm(r['p_raw_1s'])} & {r['p_Holm_family_1s']:.5f} & "
                f"{p_dl_str} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\parbox{\textwidth}{\footnotesize Note: Mag. denotes the Magnitude family (RMS\_min, RMS\_max, Fundamental\_Amplitude). $\Delta\text{AUC} = \text{AUC}_{\text{Phys}} - \text{AUC}_{\text{Alt}}$ is evaluated on the 10-seed mixed-SNR XGBoost mean-SHAP ensemble across pattern-matched waveform pairs ($N = 6, 4, 4, 6, 6$ pairs); $\Delta\text{AUC} > 0$ holds in 10/10 individual seeds for every row. $p_{\text{perm}}$ reports one-sided within-pair rank-swap permutation $p$-values ($B = 20{,}000$, Monte Carlo floor $< 5.0 \times 10^{-5}$); $p_{\text{Holm}}$ adjusts separately within the primary ($m = 28$, floor $0.00140$) and secondary ($m = 7$, floor $0.00035$) families (global $m = 35$ floor is $0.00175$). Analytical paired DeLong $p$-values ($p_{\text{DeLong}}$) provide a complementary asymptotic check; $^\dagger$ marks ceiling rows ($\text{AUC}_{\text{Phys}} = 1.0000$) where DeLong boundary variance degenerates, leaving $p_{\text{perm}}$ as the primary inference. At Sag 10~dB, HF3 exhibits a post-hoc statistically significant sign inversion below 0.50 ($\text{AUC}_{\text{Alt}} = 0.4028$, clustered bootstrap 95\% CI $[0.3508, 0.4575]$, DeLong $p_{\text{raw}} = 1.63 \times 10^{-4}$, conservative Bonferroni bound across 35 tests $p = 0.0057$), contributing $0.0972$ to $\Delta\text{AUC} = 0.5972$ (difference above 0.50 equals $0.5000$).}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_appendix_c_directional35.tex").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Appendix D: All 10 Individual XGBoost Features with Inline Mean +/- SD
    # ------------------------------------------------------------------
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Per-feature mean absolute TreeSHAP magnitudes and individual permutation losses (10-seed mean $\pm$ SD for $\Delta\text{F1}$, $\Delta\text{LogLoss}$, and $\Delta\text{ROC-AUC}$) for mixed-SNR XGBoost oscillatory transient detection at 40~dB and 10~dB}\label{tab:appendix_d1}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r"Feature & $\mathbb{E}[|\phi_j|]$ & Rel. Mass (\%) & $\Delta\text{F1}_{\text{loss}}$ (mean $\pm$ SD) & $\Delta\text{LogLoss}$ (mean $\pm$ SD) & $\Delta\text{ROC-AUC}$ (mean $\pm$ SD) \\",
        r"\midrule",
    ]
    feat_order = df_perm10[df_perm10["SNR_dB"] == 40].sort_values("MeanAbsSHAP_logodds", ascending=False)["Feature"].tolist()
    for pi, snr in enumerate([40, 10]):
        if pi > 0:
            lines.append(r"\midrule")
        panel_lbl = "Panel A: 40~dB" if snr == 40 else "Panel B: 10~dB"
        lines += [
            rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{panel_lbl}}}}} \\",
            r"\midrule",
        ]
        for feat in feat_order:
            r = df_perm10[(df_perm10["SNR_dB"] == snr) & (df_perm10["Feature"] == feat)].iloc[0]
            lines.append(
                f"{tex_esc(feat)} & {r['MeanAbsSHAP_logodds']:.4f} & {r['RelSHAP_pct']:.2f} & "
                f"{r['Delta_F1_loss_mean']:+.4f} $\\pm$ {r['Delta_F1_loss_seed_sd']:.4f} & "
                f"{r['Delta_LogLoss_mean']:+.4f} $\\pm$ {r['Delta_LogLoss_seed_sd']:.4f} & "
                f"{r['Delta_ROCAUC_mean']:+.4f} $\\pm$ {r['Delta_ROCAUC_seed_sd']:.4f} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\parbox{\textwidth}{\footnotesize Note: $\mathbb{E}[|\phi_j|]$ (log-odds) and Rel. Mass (\%) correspond to the 10-seed mixed-SNR XGBoost mean-SHAP ensemble. Permutation losses report means $\pm$ between-seed SD across 10 seeds (50 single-feature permutations per seed on the fixed 720-waveform test set).}",
        r"\end{table*}",
    ]
    (DIR_TABLES / "tab_appendix_d_10features.tex").write_text("\n".join(lines), encoding="utf-8")


def generate_numbers_tex(df_met, df_dir, df_mass_tr, df_mass_all, df_perm, consolidated, addendum, err_holmed, env_info):
    """Auto-generate strictly alphabetic LaTeX macros (tables_latex/numbers.tex) to prevent transcription errors."""
    def get_m(reg, mod, snr, col):
        return float(df_met[(df_met["split"] == "test") & (df_met["regime"] == reg) & (df_met["model"] == mod) & (df_met["snr_db"] == snr)][col].iloc[0])

    def get_d(con, snr, col):
        return float(df_dir[(df_dir["Contrast"] == con) & (df_dir["SNR_dB"] == snr)][col].iloc[0])

    def get_p(mod, snr, grp, col):
        return float(df_perm[(df_perm["model"] == mod) & (df_perm["SNR_dB"] == snr) & (df_perm["Feature_Group"] == grp)][col].iloc[0])

    def get_mt(snr, col):
        return float(df_mass_tr[df_mass_tr["SNR_dB"] == snr][col].iloc[0])

    null_df = pd.DataFrame(consolidated["Null_Control_All_SNRs"])
    snr_rule = consolidated["SNR_Star_Rule"]
    snr_sens = addendum["SNR_Star_Threshold_Sensitivity"]
    ldiv = consolidated["Learner_Divergence_RF_vs_XGB_Magnitude"]
    sp_m = addendum["Spearman_SHAP_vs_Margin_Metrics_XGB"]
    diss = addendum["Dissociation_Formal_Tests"]
    ewd1 = consolidated["Raw_Feature_vs_SNR_Spearman"]["Ew_D1"]
    sag_inv = addendum["Seed_Consistency_35_Contrasts"]["sign_inversions_alt_lt_05"][0]
    fish_fn = err_holmed["Fisher_Exact_OR_95CI"]["FN_Harmonics_and_SagSwell"]
    fish_fp = err_holmed["Fisher_Exact_OR_95CI"]["FP_Harmonics_and_SagSwell"]
    mw_map = {r["Variable"]: r for r in err_holmed["MannWhitney_Holm_m7"]}

    tot40 = get_mt(40, "Total_MeanAbsSHAP")
    tot10 = get_mt(10, "Total_MeanAbsSHAP")
    tot_drop_pct = 100.0 * (1.0 - tot10 / tot40)

    ll_hf3_10 = get_p("xgboost", 10, "HF3", "Delta_LogLoss_mean")
    ll_thd_10 = get_p("xgboost", 10, "THD", "Delta_LogLoss_mean")
    ll_mag_10 = get_p("xgboost", 10, "Magnitude", "Delta_LogLoss_mean")

    sag_m = df_mass_all[df_mass_all["Label"] == "Sag"]["Magnitude_Family_pct"]
    sw_m = df_mass_all[df_mass_all["Label"] == "Swell"]["Magnitude_Family_pct"]
    hm_40 = df_mass_all[(df_mass_all["Label"] == "Harmonics") & (df_mass_all["SNR_dB"] == 40)]["THD_pct"].iloc[0]
    hm_10 = df_mass_all[(df_mass_all["Label"] == "Harmonics") & (df_mass_all["SNR_dB"] == 10)]["THD_pct"].iloc[0]

    macros = {
        # Predictive performance (10-seed mean & SD)
        "xgbMixFOneForty": f"{get_m('mixed_snr', 'xgboost', 40, 'F1_Transient_mean'):.4f}",
        "xgbMixFOneFortySD": f"{get_m('mixed_snr', 'xgboost', 40, 'F1_Transient_sd'):.4f}",
        "xgbMixEMForty": f"{get_m('mixed_snr', 'xgboost', 40, 'Exact_Match_mean'):.4f}",
        "xgbMixEMFortySD": f"{get_m('mixed_snr', 'xgboost', 40, 'Exact_Match_sd'):.4f}",
        "xgbMixFOneTwenty": f"{get_m('mixed_snr', 'xgboost', 20, 'F1_Transient_mean'):.4f}",
        "xgbMixFOneFifteen": f"{get_m('mixed_snr', 'xgboost', 15, 'F1_Transient_mean'):.4f}",
        "xgbMixFOneTen": f"{get_m('mixed_snr', 'xgboost', 10, 'F1_Transient_mean'):.4f}",
        "xgbMixFOneTenSD": f"{get_m('mixed_snr', 'xgboost', 10, 'F1_Transient_sd'):.4f}",
        "xgbMixEMTen": f"{get_m('mixed_snr', 'xgboost', 10, 'Exact_Match_mean'):.4f}",
        "xgbMixEMTenSD": f"{get_m('mixed_snr', 'xgboost', 10, 'Exact_Match_sd'):.4f}",
        "rfMixFOneForty": f"{get_m('mixed_snr', 'random_forest', 40, 'F1_Transient_mean'):.4f}",
        "rfMixFOneTen": f"{get_m('mixed_snr', 'random_forest', 10, 'F1_Transient_mean'):.4f}",
        "rfMixEMTen": f"{get_m('mixed_snr', 'random_forest', 10, 'Exact_Match_mean'):.4f}",
        "xgbMatchedFOneTen": f"{get_m('matched_snr', 'xgboost', 10, 'F1_Transient_mean'):.4f}",
        "xgbMatchedNFOneTen": f"{get_m('mixed_snr_matched_n', 'xgboost', 10, 'F1_Transient_mean'):.4f}",
        "xgbMatchedNFOneForty": f"{get_m('mixed_snr_matched_n', 'xgboost', 40, 'F1_Transient_mean'):.4f}",
        "xgbCleanOnlyFOneTen": f"{get_m('snr40_only', 'xgboost', 10, 'F1_Transient_mean'):.4f}",
        "xgbCleanOnlyEMTen": f"{get_m('snr40_only', 'xgboost', 10, 'Exact_Match_mean'):.4f}",
        "xgbCleanOnlySagFifteen": f"{get_m('snr40_only', 'xgboost', 15, 'F1_Sag_mean'):.4f}",
        "xgbCleanOnlySagTen": f"{get_m('snr40_only', 'xgboost', 10, 'F1_Sag_mean'):.4f}",
        "xgbCleanOnlyHarmTen": f"{get_m('snr40_only', 'xgboost', 10, 'F1_Harmonics_mean'):.4f}",
        # SHAP mass (Relative % & Absolute log-odds)
        "massHFForty": f"{get_mt(40, 'HF3_Family_pct'):.2f}",
        "massHFTen": f"{get_mt(10, 'HF3_Family_pct'):.2f}",
        "massMagForty": f"{get_mt(40, 'Magnitude_Family_pct'):.2f}",
        "massMagTen": f"{get_mt(10, 'Magnitude_Family_pct'):.2f}",
        "massTHDForty": f"{get_mt(40, 'THD_pct'):.2f}",
        "massTHDTen": f"{get_mt(10, 'THD_pct'):.2f}",
        "massCtxForty": f"{get_mt(40, 'Contextual_Subtotal_pct'):.2f}",
        "massCtxTen": f"{get_mt(10, 'Contextual_Subtotal_pct'):.2f}",
        "massNonHFTen": f"{100.0 - get_mt(10, 'HF3_Family_pct'):.2f}",
        "absSHAPTotalForty": f"{tot40:.2f}",
        "absSHAPTotalTen": f"{tot10:.2f}",
        "absSHAPDropPct": f"{tot_drop_pct:.1f}",
        "absSHAPHFForty": f"{get_mt(40, 'HF3_MeanAbsSHAP'):.2f}",
        "absSHAPHFTen": f"{get_mt(10, 'HF3_MeanAbsSHAP'):.2f}",
        "absSHAPMagForty": f"{get_mt(40, 'Magnitude_MeanAbsSHAP'):.2f}",
        "absSHAPMagTen": f"{get_mt(10, 'Magnitude_MeanAbsSHAP'):.2f}",
        "absSHAPCtxForty": f"{get_mt(40, 'Contextual_MeanAbsSHAP'):.2f}",
        "absSHAPCtxTen": f"{get_mt(10, 'Contextual_MeanAbsSHAP'):.2f}",
        "massSagMagMin": f"{sag_m.min():.2f}",
        "massSagMagMax": f"{sag_m.max():.2f}",
        "massSwellMagMin": f"{sw_m.min():.2f}",
        "massSwellMagMax": f"{sw_m.max():.2f}",
        "massHarmTHDForty": f"{hm_40:.2f}",
        "massHarmTHDTen": f"{hm_10:.2f}",
        # Directional Audit (ensemble)
        "aucTrHFForty": f"{get_d('Transient', 40, 'AUC_Phys'):.4f}",
        "aucTrHFFifteen": f"{get_d('Transient', 15, 'AUC_Phys'):.4f}",
        "aucTrHFTen": f"{get_d('Transient', 10, 'AUC_Phys'):.4f}",
        "aucTrMagForty": f"{get_d('Transient', 40, 'AUC_Alt'):.4f}",
        "aucTrMagTen": f"{get_d('Transient', 10, 'AUC_Alt'):.4f}",
        "deltaTrForty": f"{get_d('Transient', 40, 'Delta_AUC'):.4f}",
        "deltaTrTen": f"{get_d('Transient', 10, 'Delta_AUC'):.4f}",
        "deltaHarmRegForty": f"{get_d('Harmonics_Reg', 40, 'Delta_AUC'):.4f}",
        "deltaHarmRegFifteen": f"{get_d('Harmonics_Reg', 15, 'Delta_AUC'):.4f}",
        "deltaHarmRegTen": f"{get_d('Harmonics_Reg', 10, 'Delta_AUC'):.4f}",
        "deltaHarmExpForty": f"{get_d('Harmonics_Exp', 40, 'Delta_AUC'):.4f}",
        "deltaHarmExpTen": f"{get_d('Harmonics_Exp', 10, 'Delta_AUC'):.4f}",
        "sagInvAUC": f"{sag_inv['AUC_Alt_ens']:.4f}",
        "sagInvBootLo": f"{sag_inv['Alt_Boot95_lo']:.4f}",
        "sagInvBootHi": f"{sag_inv['Alt_Boot95_hi']:.4f}",
        "sagInvZ": f"{sag_inv['Z_Alt_vs_05']:.2f}",
        # Permutation sensitivity (Three-plane numbers)
        "xgbHFFOneForty": f"{get_p('xgboost', 40, 'HF3', 'Delta_F1_loss_mean'):.4f}",
        "xgbHFFOneTen": f"{get_p('xgboost', 10, 'HF3', 'Delta_F1_loss_mean'):.4f}",
        "xgbHFLLTen": f"{ll_hf3_10:.4f}",
        "xgbMagLLTen": f"{ll_mag_10:.4f}",
        "xgbMagLLPctHF": f"{100.0 * ll_mag_10 / ll_hf3_10:.1f}",
        "xgbTHDFOneTen": f"{get_p('xgboost', 10, 'THD', 'Delta_F1_loss_mean'):.4f}",
        "xgbTHDLLTen": f"{ll_thd_10:.4f}",
        "xgbTHDLLPctHF": f"{100.0 * ll_thd_10 / ll_hf3_10:.1f}",
        "xgbTHDROCAUCTen": f"{get_p('xgboost', 10, 'THD', 'Delta_ROCAUC_mean'):.4f}",
        "xgbDOneTwoLLTen": f"{get_p('xgboost', 10, 'Ew_D1+D2', 'Delta_LogLoss_mean'):+.4f}",
        "rfDOneTwoLLTen": f"{get_p('random_forest', 10, 'Ew_D1+D2', 'Delta_LogLoss_mean'):+.4f}",
        # Learner multiplicity (RF vs XGBoost)
        "rfMagAUCForty": f"{get_p('random_forest', 40, 'Magnitude', 'AUC_signed_ens'):.4f}",
        "rfMagAUCTen": f"{get_p('random_forest', 10, 'Magnitude', 'AUC_signed_ens'):.4f}",
        "rfMinusXgbMagForty": f"{ldiv['40dB']['RF_minus_XGB_Mag_AUC_ens']:+.4f}",
        "rfMinusXgbMagFortyLo": f"{ldiv['40dB']['CI95_boot'][0]:.4f}",
        "rfMinusXgbMagFortyHi": f"{ldiv['40dB']['CI95_boot'][1]:.4f}",
        "rfMinusXgbMagTen": f"{ldiv['10dB']['RF_minus_XGB_Mag_AUC_ens']:+.4f}",
        "rfMinusXgbMagTenLo": f"{ldiv['10dB']['CI95_boot'][0]:+.4f}",
        "rfMinusXgbMagTenHi": f"{ldiv['10dB']['CI95_boot'][1]:+.4f}",
        "rfMinusXgbMagTenP": f"{ldiv['10dB']['p_DeLong_2s']:.4f}",
        # Spearman, Null control, SNR*, Dissociation
        "spearmanSHAPFOneForty": f"{sp_m['40dB']['SHAP_vs_f1']['rho']:.4f}",
        "spearmanSHAPLLForty": f"{sp_m['40dB']['SHAP_vs_logloss']['rho']:.4f}",
        "spearmanSHAPLLTen": f"{sp_m['10dB']['SHAP_vs_logloss']['rho']:.4f}",
        "spearmanSHAPFOneTen": f"{sp_m['10dB']['SHAP_vs_f1']['rho']:.4f}",
        "spearmanEwDOneSNR": f"{ewd1['spearman_rho_all']:.4f}",
        "nullHFMin": f"{null_df['HF3_null_mean'].min():.4f}",
        "nullHFMax": f"{null_df['HF3_null_mean'].max():.4f}",
        "nullDeltaMin": f"{null_df['Delta_null_mean'].min():+.4f}",
        "nullDeltaMax": f"{null_df['Delta_null_mean'].max():+.4f}",
        "snrStarTenPct": f"{snr_rule['first_trigger_distribution_pct'].get('10dB', 0.0):.1f}",
        "snrStarFifteenPct": f"{snr_rule['first_trigger_distribution_pct'].get('15dB', 0.0):.1f}",
        "snrStarDropFifteen": f"{snr_rule['per_snr_drop_vs_40dB']['15dB']['point_drop_vs_40dB']:.4f}",
        "snrStarDropTen": f"{snr_rule['per_snr_drop_vs_40dB']['10dB']['point_drop_vs_40dB']:.4f}",
        "snrStarSensZeroThreeFifteen": f"{snr_sens['delta_gt_0.03'].get('15dB', 0.0):.1f}",
        "snrStarSensZeroTenTen": f"{snr_sens['delta_gt_0.10'].get('10dB', 0.0):.1f}",
        "dissNonHFRho": f"{diss['non_HF3_4groups_x_7SNRs']['spearman_rho']:+.4f}",
        "dissNonHFBootLo": f"{diss['non_HF3_4groups_x_7SNRs']['boot95_ci'][0]:+.4f}",
        "dissNonHFBootHi": f"{diss['non_HF3_4groups_x_7SNRs']['boot95_ci'][1]:+.4f}",
        # 40 dB Error Profile (Holm m=7 + Fisher OR CIs)
        "errFNOR": f"{fish_fn['sample_OR']:.2f}",
        "errFNORLo": f"{fish_fn['OR_CI95'][0]:.2f}",
        "errFNORHi": f"{fish_fn['OR_CI95'][1]:.2f}",
        "errFPOR": f"{fish_fp['sample_OR']:.2f}",
        "errFPORLo": f"{fish_fp['OR_CI95'][0]:.2f}",
        "errFPORHi": f"{fish_fp['OR_CI95'][1]:.2f}",
        "errImpRrb": f"{mw_map['HF_Impulsivity']['rank_biserial_r']:+.4f}",
        "errAmpRrb": f"{mw_map['trans_amp_pu']['rank_biserial_r']:+.4f}",
        "errTHDRrb": f"{mw_map['THD']['rank_biserial_r']:+.4f}",
        "errTauRrb": f"{mw_map['trans_tau_s']['rank_biserial_r']:+.4f}",
        # Hardware & timings
        "ramTotalGB": f"{env_info.get('ram_total_gb', 15.84):.2f}",
        "timeStepOneSec": f"{env_info.get('step01_elapsed_seconds', 0.0):.2f}",
        "timeStepTwoSec": f"{env_info.get('step02_elapsed_seconds', 0.0):.2f}",
        "timeStepThreeSec": f"{env_info.get('step03_elapsed_seconds', 0.0):.2f}",
        "timeStepThreeBSec": f"{env_info.get('step03b_elapsed_seconds', 0.0):.2f}",
    }

    lines = [
        "% Auto-generated by 04_make_figures_tables.py from frozen protocol v2.0.0 results.",
        "% Do not edit manually; include via \\input{tables_latex/numbers.tex} in preamble.",
    ]
    for k, v in macros.items():
        assert re.fullmatch(r"[A-Za-z]+", k), f"Invalid LaTeX macro name: {k}"
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (DIR_TABLES / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(macros)


def write_trimmed_requirements(env_info):
    vers = env_info.get("library_versions", {})
    pkg_map = [
        ("numpy", vers.get("numpy")),
        ("pandas", vers.get("pandas")),
        ("scipy", vers.get("scipy")),
        ("PyWavelets", vers.get("pywt")),
        ("scikit-learn", vers.get("sklearn")),
        ("xgboost", vers.get("xgboost")),
        ("shap", vers.get("shap")),
        ("matplotlib", vers.get("matplotlib")),
        ("joblib", getattr(joblib, "__version__", None)),
    ]
    lines = [f"{name}=={ver}" for name, ver in pkg_map if ver and ver != "not_installed"]
    (ROOT / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_checksums():
    targets = []
    root_files = {
        "protocol_config.json",
        "01_generate_dataset.py",
        "02_train_evaluate.py",
        "03_treeshap_directional_audit.py",
        "03b_audit_addendum.py",
        "04_make_figures_tables.py",
        "requirements.txt",
        "requirements_freeze.txt",
    }
    for p in sorted(ROOT.iterdir()):
        if p.is_file() and p.name in root_files:
            targets.append(p)
    for folder in [DIR_RESULTS, DIR_FIGURES, DIR_TABLES]:
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix in {".csv", ".json", ".pdf", ".tex"}:
                    targets.append(p)

    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}" for p in targets]
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main():
    t0 = time.perf_counter()
    configure_matplotlib()

    df_fig = pd.read_csv(DIR_RESULTS / "figure_data_all.csv")
    df_mass_tr = pd.read_csv(DIR_RESULTS / "shap_mass_transient_detail.csv")
    df_mass_all = pd.read_csv(DIR_RESULTS / "shap_mass_all_labels.csv")
    df_dir = pd.read_csv(DIR_RESULTS / "directional_audit_35_contrasts.csv")
    df_perm = pd.read_csv(DIR_RESULTS / "permutation_sensitivity_complete.csv")
    df_perm10 = pd.read_csv(DIR_RESULTS / "permutation_10features_xgb.csv")
    df_met = pd.read_csv(DIR_RESULTS / "metrics_summary_mean_sd.csv")
    df_mw = pd.read_csv(DIR_RESULTS / "error_profile_40db_stats.csv")
    consolidated = json.loads((DIR_RESULTS / "replica_metricas_consolidadas.json").read_text(encoding="utf-8"))
    addendum = json.loads((DIR_RESULTS / "addendum_audit_summary.json").read_text(encoding="utf-8"))
    env_path = DIR_RESULTS / "environment_hardware.json"
    env_info = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}

    print("[Step 04] 1/4 Computing Holm (m=7) & Fisher OR 95% CIs for 40 dB error profile...")
    _, err_holmed = compute_error_profile_holmed(df_mw, addendum)

    print("[Step 04] 2/4 Generating publication figures (fig1.pdf, fig2.pdf, fig3.pdf)...")
    generate_figures(df_fig, consolidated, df_mass_tr)

    print("[Step 04] 3/4 Exporting 7 LaTeX tables & numbers.tex macro file...")
    generate_latex_tables(df_mass_tr, df_mass_all, df_dir, df_perm, df_perm10, df_met, df_fig)
    n_macros = generate_numbers_tex(
        df_met, df_dir, df_mass_tr, df_mass_all, df_perm, consolidated, addendum, err_holmed, env_info
    )

    print("[Step 04] 4/4 Writing trimmed requirements.txt & final SHA256SUMS.txt...")
    write_trimmed_requirements(env_info)
    elapsed = round(time.perf_counter() - t0, 3)
    env_info["step04_elapsed_seconds"] = elapsed
    env_path.write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    n_hashes = write_checksums()

    print(f"[Step 04] DONE in {elapsed:.2f} s | 3 PDFs + 7 tables + {n_macros} macros in numbers.tex + {n_hashes} SHA-256 entries")


if __name__ == "__main__":
    main()