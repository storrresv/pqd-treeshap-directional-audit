"""03b_audit_addendum.py — Targeted Statistical Addendum to Close Phase 1 (Zero Retraining).

Reads existing saved models (models/) and datasets (data/) from Steps 01-03 and resolves all
remaining Reviewer-1 audit items without retraining any model or recomputing RF TreeSHAP:
  1. Margin-sensitive permutation sensitivity (Delta Log-Loss & Delta ROC-AUC) alongside
     Delta F1-loss on the exact same 50 repeats x 10 seeds (4 scenarios, 5 groups + 10
     individual XGBoost features), replacing the mislabeled '95% CI' with:
       - 95% empirical permutation interval (2.5-97.5 pct.)
       - 95% Student-t CI across the 10 seeds (df=9)
  2. 10/10 per-seed directional consistency & formal per-signature tests against 0.50
     (DeLong two-sided Z-test & clustered bootstrap) across all 35 contrasts, including
     formal verification of the Sag/HF3 sign inversion at 10 dB (AUC = 0.4028).
  3. SNR* threshold sensitivity analysis for Delta in {0.03, 0.05, 0.10} using the exact
     coupled clustered bootstrap (B=1,000) from Step 03.
  4. Formal dissociation test between relative SHAP mass (%) and signed intra-pair AUC
     across feature groups x SNRs (with clustered bootstrap 95% CI).
  5. Two-sided Mann-Whitney U tests (+ rank-biserial effect size) and Fisher exact
     co-occurrence tests for the 40 dB Transient error profile (FN vs TP, FP vs TN).
  6. Verification that all 4 regimes exist for Random Forest in metrics_summary_mean_sd.csv
     and export of exact pinned library snapshot (requirements_freeze.txt).
"""
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import fisher_exact, mannwhitneyu, norm, rankdata, spearmanr
from scipy.stats import t as student_t
from sklearn.metrics import f1_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "protocol_config.json"
DIR_DATA = ROOT / "data"
DIR_MODELS = ROOT / "models"
DIR_RESULTS = ROOT / "results"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    canonical = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return cfg, hashlib.sha256(canonical).hexdigest()


def fast_auc_from_scores(pos_scores, neg_scores):
    n1, n0 = len(pos_scores), len(neg_scores)
    if n1 == 0 or n0 == 0:
        return np.nan
    all_s = np.concatenate([pos_scores, neg_scores])
    r = rankdata(all_s)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def single_auc_delong_pair(pos_s, neg_s):
    n1, n0 = len(pos_s), len(neg_s)
    all_s = np.concatenate([pos_s, neg_s])
    r_all = rankdata(all_s)
    v10 = (r_all[:n1] - rankdata(pos_s)) / n0
    v01 = 1.0 - (r_all[n1:] - rankdata(neg_s)) / n1
    auc = float(v10.mean())
    var = float(np.var(v10, ddof=1) / n1 + np.var(v01, ddof=1) / n0)
    return auc, var


def eval_intrapair_vs_05(scores, pair_indices):
    """Weighted intra-pair AUC and analytical two-sided DeLong Z-test against H0: AUC = 0.50."""
    total_w = sum(len(ip) * len(in_) for in_, ip in pair_indices)
    auc_tot, var_tot = 0.0, 0.0
    for idx_neg, idx_pos in pair_indices:
        w_norm = (len(idx_pos) * len(idx_neg)) / total_w
        a_p, v_p = single_auc_delong_pair(scores[idx_pos], scores[idx_neg])
        auc_tot += w_norm * a_p
        var_tot += (w_norm ** 2) * v_p
    se = float(np.sqrt(var_tot))
    if se > 0:
        z_val = float((auc_tot - 0.5) / se)
        p_2s = float(2.0 * norm.sf(abs(z_val)))
    else:
        z_val = float(np.sign(auc_tot - 0.5) * np.inf) if auc_tot != 0.5 else 0.0
        p_2s = 0.0 if auc_tot != 0.5 else 1.0
    return auc_tot, se, z_val, p_2s


def build_pair_index_maps(df_snr, pairs_list):
    pats = df_snr["pattern"].to_numpy()
    pair_indices = []
    for p_neg, p_pos in pairs_list:
        idx_neg = np.flatnonzero(pats == p_neg)
        idx_pos = np.flatnonzero(pats == p_pos)
        assert len(idx_neg) > 0 and len(idx_pos) > 0, f"Empty pair: {(p_neg, p_pos)}"
        pair_indices.append((idx_neg, idx_pos))
    return pair_indices


def eval_intrapair_signed_auc(scores, pair_indices):
    aucs, weights = [], []
    for idx_neg, idx_pos in pair_indices:
        aucs.append(fast_auc_from_scores(scores[idx_pos], scores[idx_neg]))
        weights.append(len(idx_pos) * len(idx_neg))
    return float(np.average(aucs, weights=weights))


def clustered_bootstrap_single_auc(scores, pair_indices, boot_idx_mat):
    B = boot_idx_mat.shape[0]
    n_tot = len(scores)
    pat_neg_masks, pat_pos_masks = [], []
    for idx_neg, idx_pos in pair_indices:
        mn = np.zeros(n_tot, dtype=bool)
        mn[idx_neg] = True
        mp = np.zeros(n_tot, dtype=bool)
        mp[idx_pos] = True
        pat_neg_masks.append(mn)
        pat_pos_masks.append(mp)

    b_auc = np.empty(B, dtype=np.float64)
    for b in range(B):
        ib = boot_idx_mat[b]
        sc_b = scores[ib]
        a_list, w_list = [], []
        for mn, mp in zip(pat_neg_masks, pat_pos_masks):
            in_b, ip_b = mn[ib], mp[ib]
            n1, n0 = int(ip_b.sum()), int(in_b.sum())
            if n1 == 0 or n0 == 0:
                continue
            a_list.append(fast_auc_from_scores(sc_b[ip_b], sc_b[in_b]))
            w_list.append(n1 * n0)
        b_auc[b] = np.average(a_list, weights=w_list)
    return b_auc


def seed_t_ci95(seed_means):
    arr = np.asarray(seed_means, dtype=np.float64)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / np.sqrt(len(arr))
    tcrit = float(student_t.ppf(0.975, df=len(arr) - 1))
    return m - tcrit * se, m + tcrit * se


def sum_family(sh_mat, idxs):
    return sh_mat[:, idxs].sum(axis=1) if len(idxs) > 1 else sh_mat[:, idxs[0]]


def safe_logloss(y_true, proba):
    p = np.clip(proba, 1e-15, 1.0 - 1e-15)
    return float(log_loss(y_true, p))


def main():
    t0 = time.perf_counter()
    cfg, cfg_sha256 = load_config()
    man01 = json.loads((DIR_DATA / "manifest_step01.json").read_text(encoding="utf-8"))
    assert man01["config_sha256"] == cfg_sha256, "Config hash mismatch with Step 01!"

    feats_df = pd.read_csv(DIR_DATA / "features.csv")
    labels_df = pd.read_csv(DIR_DATA / "labels.csv")
    df = pd.merge(feats_df, labels_df, on="signal_id", how="inner")

    feat_cols = cfg["features"]["names"]
    labels = cfg["labels"]
    snrs = cfg["signal"]["snr_levels_db"]
    seeds = cfg["training"]["seeds"]
    threshold = float(cfg["training"]["decision_threshold"])
    bg_size = int(cfg["audit"]["shap_background_size"])
    bg_seed = int(cfg["audit"]["shap_background_seed"])
    B_boot = int(cfg["audit"]["bootstrap_b"])
    n_f1_rep = int(cfg["audit"]["f1_permutation_repeats"])

    f_idx = {c: i for i, c in enumerate(feat_cols)}
    idx_hf3 = [f_idx[c] for c in cfg["features"]["families"]["HF3"]]
    idx_mag = [f_idx[c] for c in cfg["features"]["families"]["Magnitude"]]
    idx_thd = [f_idx["THD"]]
    idx_d1d2 = [f_idx["Ew_D1"], f_idx["Ew_D2"]]
    idx_crest = [f_idx["Crest_Factor"]]
    idx_rms_pair = [f_idx["RMS_min"], f_idx["RMS_max"]]

    pairs_map = {
        "Transient": [
            ("Normal", "Transient"), ("Sag", "Sag+Transient"), ("Swell", "Swell+Transient"),
            ("Harmonics", "Harmonics+Transient"), ("Sag+Harmonics", "Sag+Harmonics+Transient"),
            ("Swell+Harmonics", "Swell+Harmonics+Transient"),
        ],
        "Sag": [
            ("Normal", "Sag"), ("Transient", "Sag+Transient"),
            ("Harmonics", "Sag+Harmonics"), ("Harmonics+Transient", "Sag+Harmonics+Transient"),
        ],
        "Swell": [
            ("Normal", "Swell"), ("Transient", "Swell+Transient"),
            ("Harmonics", "Swell+Harmonics"), ("Harmonics+Transient", "Swell+Harmonics+Transient"),
        ],
        "Harmonics": [
            ("Normal", "Harmonics"), ("Transient", "Harmonics+Transient"),
            ("Sag", "Sag+Harmonics"), ("Sag+Transient", "Sag+Harmonics+Transient"),
            ("Swell", "Swell+Harmonics"), ("Swell+Transient", "Swell+Harmonics+Transient"),
        ],
    }

    df_tr_by_snr, df_te_by_snr, bg_by_snr = {}, {}, {}
    for snr in snrs:
        tr_s = df[(df["split"] == "train") & (df["snr_db"] == snr)].sort_values("signal_id").reset_index(drop=True)
        te_s = df[(df["split"] == "test") & (df["snr_db"] == snr)].sort_values("signal_id").reset_index(drop=True)
        df_tr_by_snr[snr] = tr_s
        df_te_by_snr[snr] = te_s
        bg_by_snr[snr] = tr_s[feat_cols].sample(bg_size, random_state=bg_seed).reset_index(drop=True)

    base_test_ids = df_te_by_snr[40]["signal_id"].to_numpy()
    pair_indices_by_label = {lab: build_pair_index_maps(df_te_by_snr[40], pairs_map[lab]) for lab in labels}

    # Exact same coupled bootstrap index matrix as Step 03
    rng_boot = np.random.default_rng(np.random.SeedSequence([cfg["seed_global"], cfg["seed_domains"]["audit"], 1]))
    boot_idx_mat = rng_boot.integers(0, len(base_test_ids), size=(B_boot, len(base_test_ids)))

    print(f"[Step 03b] Protocol v{cfg['protocol_version']} | full config SHA-256: {cfg_sha256}")

    # =========================================================================
    # 1. LOAD SAVED MODELS & RECOMPUTE FAST XGBOOST TREESHAP ONLY (~30-45 s)
    # =========================================================================
    t1 = time.perf_counter()
    print("[Step 03b] 1/5 Loading saved models & computing fast XGBoost TreeSHAP (4 labels x 7 SNRs x 10 seeds)...")
    xgb_models = {lab: {} for lab in labels}
    for lab in labels:
        for seed in seeds:
            m = xgb.XGBClassifier()
            m.load_model(DIR_MODELS / f"xgb_mixed_s{seed}_{lab}.json")
            xgb_models[lab][seed] = m

    rf_models_tr = {seed: joblib.load(DIR_MODELS / f"rf_mixed_s{seed}_Transient.joblib") for seed in seeds}

    xgb_shap = {lab: {} for lab in labels}
    for lab in labels:
        for snr in snrs:
            X_te = df_te_by_snr[snr][feat_cols]
            bg = bg_by_snr[snr]
            xgb_shap[lab][snr] = np.stack([
                np.asarray(
                    shap.TreeExplainer(
                        xgb_models[lab][seed], data=bg, feature_perturbation="interventional"
                    ).shap_values(X_te),
                    dtype=np.float64,
                )
                for seed in seeds
            ], axis=0)
    print(f"           XGBoost TreeSHAP completed in {time.perf_counter() - t1:.1f} s")

    # =========================================================================
    # 2. MARGIN-SENSITIVE PERMUTATION (F1, LOG-LOSS, ROC-AUC) + CORRECTED CIs
    #    Mirrors exact RNG sequence [seed_global, audit, 3] from Step 03!
    # =========================================================================
    t2 = time.perf_counter()
    print(f"[Step 03b] 2/5 Running margin-sensitive permutation (F1, Log-Loss, ROC-AUC; {n_f1_rep} rep x {len(seeds)} seeds)...")
    rng_f1 = np.random.default_rng(np.random.SeedSequence([cfg["seed_global"], cfg["seed_domains"]["audit"], 3]))
    df_mon_summary = pd.read_csv(DIR_RESULTS / "monitores_contextuales_auditoria.csv")

    group_cols_map = {
        "HF3": cfg["features"]["families"]["HF3"],
        "Magnitude": cfg["features"]["families"]["Magnitude"],
        "THD": ["THD"],
        "Ew_D1+D2": ["Ew_D1", "Ew_D2"],
        "Crest_Factor": ["Crest_Factor"],
    }

    perm_group_rows = []
    perm_indiv_rows = []
    indiv_xgb = {40: {}, 10: {}}

    for model_name, model_dict in [("xgboost", xgb_models["Transient"]), ("random_forest", rf_models_tr)]:
        for snr in [40, 10]:
            df_te_s = df_te_by_snr[snr]
            X_te_base = df_te_s[feat_cols].to_numpy(dtype=np.float64)
            y_te = df_te_s["Transient"].to_numpy(dtype=np.int64)

            base_stats = {}
            for seed in seeds:
                p_b = model_dict[seed].predict_proba(X_te_base)[:, 1]
                yh_b = (p_b >= threshold).astype(np.int64)
                base_stats[seed] = (
                    float(f1_score(y_te, yh_b)),
                    safe_logloss(y_te, p_b),
                    float(roc_auc_score(y_te, p_b)),
                )

            for g_name, cols_g in group_cols_map.items():
                col_idxs = [f_idx[c] for c in cols_g]
                s_f1, s_ll, s_auc = [], [], []
                all_f1, all_ll, all_auc = [], [], []

                for seed in seeds:
                    m = model_dict[seed]
                    f1_b, ll_b, auc_b = base_stats[seed]
                    r_f1, r_ll, r_auc = [], [], []
                    for _ in range(n_f1_rep):
                        X_p = X_te_base.copy()
                        perm_idx = rng_f1.permutation(len(X_p))
                        X_p[:, col_idxs] = X_p[perm_idx][:, col_idxs]
                        p_p = m.predict_proba(X_p)[:, 1]
                        yh_p = (p_p >= threshold).astype(np.int64)
                        r_f1.append(f1_b - float(f1_score(y_te, yh_p)))
                        r_ll.append(safe_logloss(y_te, p_p) - ll_b)   # positive = degradation
                        r_auc.append(auc_b - float(roc_auc_score(y_te, p_p)))
                    s_f1.append(float(np.mean(r_f1)))
                    s_ll.append(float(np.mean(r_ll)))
                    s_auc.append(float(np.mean(r_auc)))
                    all_f1.extend(r_f1)
                    all_ll.extend(r_ll)
                    all_auc.extend(r_auc)

                row_mon = df_mon_summary[(df_mon_summary["SNR_dB"] == snr) & (df_mon_summary["model"] == model_name)].iloc[0]
                f1_tlo, f1_thi = seed_t_ci95(s_f1)
                ll_tlo, ll_thi = seed_t_ci95(s_ll)
                auc_tlo, auc_thi = seed_t_ci95(s_auc)

                perm_group_rows.append({
                    "model": model_name,
                    "SNR_dB": int(snr),
                    "Feature_Group": g_name,
                    "AUC_signed_ens": float(row_mon[f"AUC_{g_name}_ens"]),
                    "AUC_signed_seed_mean": float(row_mon[f"AUC_{g_name}_seed_mean"]),
                    "AUC_signed_seed_sd": float(row_mon[f"AUC_{g_name}_seed_sd"]),
                    "Delta_F1_loss_mean": float(np.mean(all_f1)),
                    "Delta_F1_loss_pooled_sd": float(np.std(all_f1, ddof=1)),
                    "Delta_F1_loss_seed_sd": float(np.std(s_f1, ddof=1)),
                    "Delta_F1_loss_perm95_lo": float(np.percentile(all_f1, 2.5)),
                    "Delta_F1_loss_perm95_hi": float(np.percentile(all_f1, 97.5)),
                    "Delta_F1_loss_seed_tCI95_lo": f1_tlo,
                    "Delta_F1_loss_seed_tCI95_hi": f1_thi,
                    "Delta_LogLoss_mean": float(np.mean(all_ll)),
                    "Delta_LogLoss_pooled_sd": float(np.std(all_ll, ddof=1)),
                    "Delta_LogLoss_seed_sd": float(np.std(s_ll, ddof=1)),
                    "Delta_LogLoss_perm95_lo": float(np.percentile(all_ll, 2.5)),
                    "Delta_LogLoss_perm95_hi": float(np.percentile(all_ll, 97.5)),
                    "Delta_LogLoss_seed_tCI95_lo": ll_tlo,
                    "Delta_LogLoss_seed_tCI95_hi": ll_thi,
                    "Delta_ROCAUC_mean": float(np.mean(all_auc)),
                    "Delta_ROCAUC_pooled_sd": float(np.std(all_auc, ddof=1)),
                    "Delta_ROCAUC_seed_sd": float(np.std(s_auc, ddof=1)),
                    "Delta_ROCAUC_perm95_lo": float(np.percentile(all_auc, 2.5)),
                    "Delta_ROCAUC_perm95_hi": float(np.percentile(all_auc, 97.5)),
                    "Delta_ROCAUC_seed_tCI95_lo": auc_tlo,
                    "Delta_ROCAUC_seed_tCI95_hi": auc_thi,
                })

            if model_name == "xgboost":
                mean_abs_shap_10 = np.mean(np.abs(xgb_shap["Transient"][snr].mean(axis=0)), axis=0)
                f1_vec, ll_vec, auc_vec = np.zeros(len(feat_cols)), np.zeros(len(feat_cols)), np.zeros(len(feat_cols))
                for j, col in enumerate(feat_cols):
                    lj_f1, lj_ll, lj_auc = [], [], []
                    sj_f1, sj_ll, sj_auc = [], [], []
                    for seed in seeds:
                        m = model_dict[seed]
                        f1_b, ll_b, auc_b = base_stats[seed]
                        rf1, rll, rauc = [], [], []
                        for _ in range(n_f1_rep):
                            X_p = X_te_base.copy()
                            X_p[:, j] = X_p[rng_f1.permutation(len(X_p)), j]
                            p_p = m.predict_proba(X_p)[:, 1]
                            yh_p = (p_p >= threshold).astype(np.int64)
                            rf1.append(f1_b - float(f1_score(y_te, yh_p)))
                            rll.append(safe_logloss(y_te, p_p) - ll_b)
                            rauc.append(auc_b - float(roc_auc_score(y_te, p_p)))
                        sj_f1.append(float(np.mean(rf1)))
                        sj_ll.append(float(np.mean(rll)))
                        sj_auc.append(float(np.mean(rauc)))
                        lj_f1.extend(rf1)
                        lj_ll.extend(rll)
                        lj_auc.extend(rauc)
                    f1_vec[j] = float(np.mean(lj_f1))
                    ll_vec[j] = float(np.mean(lj_ll))
                    auc_vec[j] = float(np.mean(lj_auc))
                    perm_indiv_rows.append({
                        "SNR_dB": int(snr),
                        "Feature": col,
                        "MeanAbsSHAP_logodds": float(mean_abs_shap_10[j]),
                        "RelSHAP_pct": float(100.0 * mean_abs_shap_10[j] / mean_abs_shap_10.sum()),
                        "Delta_F1_loss_mean": f1_vec[j],
                        "Delta_F1_loss_seed_sd": float(np.std(sj_f1, ddof=1)),
                        "Delta_LogLoss_mean": ll_vec[j],
                        "Delta_LogLoss_seed_sd": float(np.std(sj_ll, ddof=1)),
                        "Delta_ROCAUC_mean": auc_vec[j],
                        "Delta_ROCAUC_seed_sd": float(np.std(sj_auc, ddof=1)),
                    })
                indiv_xgb[snr] = {
                    "mean_abs_shap": mean_abs_shap_10,
                    "f1": f1_vec,
                    "logloss": ll_vec,
                    "rocauc": auc_vec,
                }

    df_perm_complete = pd.DataFrame(perm_group_rows)
    df_perm_complete.to_csv(DIR_RESULTS / "permutation_sensitivity_complete.csv", index=False)
    df_perm_10 = pd.DataFrame(perm_indiv_rows)
    df_perm_10.to_csv(DIR_RESULTS / "permutation_10features_xgb.csv", index=False)

    spearman_margin = {}
    for snr in [40, 10]:
        sh10 = indiv_xgb[snr]["mean_abs_shap"]
        spearman_margin[f"{snr}dB"] = {}
        for mkey in ["f1", "logloss", "rocauc"]:
            r_val, p_val = spearmanr(sh10, indiv_xgb[snr][mkey])
            spearman_margin[f"{snr}dB"][f"SHAP_vs_{mkey}"] = {
                "rho": float(r_val), "p_value": float(p_val)
            }
    print(f"           Margin-sensitive permutation saved in {time.perf_counter() - t2:.1f} s")

    # =========================================================================
    # 3. 10/10 SEED CONSISTENCY + PER-SIGNATURE TESTS VS 0.50 + SNR* SENSITIVITY
    # =========================================================================
    print("[Step 03b] 3/5 Auditing 10/10 seed consistency, per-signature tests vs 0.50, and SNR* sensitivity...")
    contrasts = [
        ("Transient", "Transient", "Primary", idx_hf3, idx_mag, "HF3", "Magnitude"),
        ("Sag", "Sag", "Primary", [f_idx["RMS_min"]], idx_hf3, "RMS_min", "HF3"),
        ("Swell", "Swell", "Primary", [f_idx["RMS_max"]], idx_hf3, "RMS_max", "HF3"),
        ("Harmonics_Reg", "Harmonics", "Primary", idx_thd, idx_hf3, "THD", "HF3"),
        ("Harmonics_Exp", "Harmonics", "Secondary", idx_thd, idx_rms_pair, "THD", "RMS"),
    ]

    seed_cons_rows = []
    boot_hf3_by_snr = {}
    for c_name, lab, fam_type, idx_p, idx_a, p_lbl, a_lbl in contrasts:
        p_idx = pair_indices_by_label[lab]
        for snr in snrs:
            sh_10 = xgb_shap[lab][snr]
            sh_ens = sh_10.mean(axis=0)
            sc_p = sum_family(sh_ens, idx_p)
            sc_a = sum_family(sh_ens, idx_a)

            seed_deltas = []
            for s_i in range(len(seeds)):
                ap = eval_intrapair_signed_auc(sum_family(sh_10[s_i], idx_p), p_idx)
                aa = eval_intrapair_signed_auc(sum_family(sh_10[s_i], idx_a), p_idx)
                seed_deltas.append(ap - aa)
            sd_arr = np.asarray(seed_deltas, dtype=np.float64)

            auc_p, se_p, z_p05, p_p05 = eval_intrapair_vs_05(sc_p, p_idx)
            auc_a, se_a, z_a05, p_a05 = eval_intrapair_vs_05(sc_a, p_idx)
            b_a = clustered_bootstrap_single_auc(sc_a, p_idx, boot_idx_mat)
            ba_lo, ba_hi = float(np.percentile(b_a, 2.5)), float(np.percentile(b_a, 97.5))

            if c_name == "Transient":
                boot_hf3_by_snr[snr] = clustered_bootstrap_single_auc(sc_p, p_idx, boot_idx_mat)

            seed_cons_rows.append({
                "Contrast": c_name,
                "Tier": fam_type,
                "SNR_dB": int(snr),
                "N_Pairs": len(p_idx),
                "Phys_Sig": p_lbl,
                "Alt_Sig": a_lbl,
                "AUC_Phys_ens": auc_p,
                "AUC_Alt_ens": auc_a,
                "Delta_ens": auc_p - auc_a,
                "n_seeds_delta_gt_0": int(np.sum(sd_arr > 0)),
                "Delta_seed_min": float(sd_arr.min()),
                "Delta_seed_median": float(np.median(sd_arr)),
                "Delta_seed_max": float(sd_arr.max()),
                "Z_Phys_vs_05": z_p05,
                "p_Phys_vs_05_2s": p_p05,
                "Z_Alt_vs_05": z_a05,
                "p_Alt_vs_05_2s": p_a05,
                "Alt_Boot95_lo": ba_lo,
                "Alt_Boot95_hi": ba_hi,
                "Alt_SignInversion_lt_05": bool(ba_hi < 0.50),
            })

    df_cons = pd.DataFrame(seed_cons_rows)
    df_cons.to_csv(DIR_RESULTS / "directional_audit_seed_consistency_35.csv", index=False)

    # SNR* sensitivity for thresholds 0.03, 0.05, 0.10
    b40 = boot_hf3_by_snr[40]
    snr_star_sens = {}
    for thr in [0.03, 0.05, 0.10]:
        triggers = []
        for b in range(B_boot):
            trig = "none"
            for snr in [35, 30, 25, 20, 15, 10]:
                if (b40[b] - boot_hf3_by_snr[snr][b]) > thr:
                    trig = f"{snr}dB"
                    break
            triggers.append(trig)
        dist = (pd.Series(triggers).value_counts(normalize=True) * 100.0).round(2).to_dict()
        snr_star_sens[f"delta_gt_{thr:.2f}"] = {k: float(v) for k, v in dist.items()}

    # =========================================================================
    # 4. FORMAL DISSOCIATION TEST (RELATIVE SHAP MASS vs AUC_signed, BOOTSTRAP CI)
    # =========================================================================
    print("[Step 03b] 4/5 Running formal dissociation test (relative SHAP mass vs AUC_signed)...")
    p_idx_tr = pair_indices_by_label["Transient"]
    group_specs = [
        ("HF3", idx_hf3),
        ("Magnitude", idx_mag),
        ("THD", idx_thd),
        ("Ew_D1+D2", idx_d1d2),
        ("Crest_Factor", idx_crest),
    ]

    rel_mass_all, auc_all, is_non_hf3 = [], [], []
    boot_mass_mat = np.empty((B_boot, 35), dtype=np.float64)
    boot_auc_mat = np.empty((B_boot, 35), dtype=np.float64)

    cell_i = 0
    for snr in snrs:
        sh_ens = xgb_shap["Transient"][snr].mean(axis=0)  # (720, 10)
        abs_sh = np.abs(sh_ens)
        tot_abs_per_row = abs_sh.sum(axis=1)
        tot_mean_abs = float(tot_abs_per_row.mean())
        b_tot_denom = tot_abs_per_row[boot_idx_mat].mean(axis=1)

        for g_name, g_idxs in group_specs:
            g_abs_per_row = abs_sh[:, g_idxs].sum(axis=1)
            rel_m = float(100.0 * g_abs_per_row.mean() / tot_mean_abs)
            sc_g = sum_family(sh_ens, g_idxs)
            auc_g = eval_intrapair_signed_auc(sc_g, p_idx_tr)

            rel_mass_all.append(rel_m)
            auc_all.append(auc_g)
            is_non_hf3.append(g_name != "HF3")

            boot_mass_mat[:, cell_i] = 100.0 * g_abs_per_row[boot_idx_mat].mean(axis=1) / b_tot_denom
            boot_auc_mat[:, cell_i] = clustered_bootstrap_single_auc(sc_g, p_idx_tr, boot_idx_mat)
            cell_i += 1

    rel_mass_all = np.asarray(rel_mass_all)
    auc_all = np.asarray(auc_all)
    non_hf3_mask = np.asarray(is_non_hf3, dtype=bool)
    snr10_mask = np.zeros(35, dtype=bool)
    snr10_mask[30:35] = True

    def boot_spearman_summary(mask, label):
        r_obs, p_obs = spearmanr(rel_mass_all[mask], auc_all[mask])
        b_rhos = np.array([
            spearmanr(boot_mass_mat[b, mask], boot_auc_mat[b, mask])[0] for b in range(B_boot)
        ])
        return {
            "subset": label,
            "n_cells": int(mask.sum()),
            "spearman_rho": float(r_obs),
            "p_value_descriptive": float(p_obs),
            "boot95_ci": [float(np.percentile(b_rhos, 2.5)), float(np.percentile(b_rhos, 97.5))],
        }

    dissociation_tests = {
        "all_5groups_x_7SNRs": boot_spearman_summary(np.ones(35, dtype=bool), "All 5 groups x 7 SNRs (35 cells)"),
        "non_HF3_4groups_x_7SNRs": boot_spearman_summary(non_hf3_mask, "Non-HF3 4 groups x 7 SNRs (28 cells)"),
        "non_HF3_at_10dB": boot_spearman_summary(non_hf3_mask & snr10_mask, "Non-HF3 4 groups at 10 dB (4 cells)"),
    }

    # =========================================================================
    # 5. 40 dB ERROR PROFILE MANN-WHITNEY & FISHER TESTS + REGIME CHECK + FREEZE
    # =========================================================================
    print("[Step 03b] 5/5 Running Mann-Whitney/Fisher tests on 40 dB error profile & verifying Step 02 tables...")
    err_df = pd.read_csv(DIR_RESULTS / "error_profile_40db_transient.csv")
    pos_40 = err_df[err_df["Transient"] == 1].copy()
    neg_40 = err_df[err_df["Transient"] == 0].copy()
    fn_40 = pos_40[pos_40["fn_rate_10seeds"] >= 0.5]
    tp_40 = pos_40[pos_40["fn_rate_10seeds"] < 0.5]
    fp_40 = neg_40[neg_40["fp_rate_10seeds"] >= 0.5]
    tn_40 = neg_40[neg_40["fp_rate_10seeds"] < 0.5]

    mw_rows = []
    for col in ["trans_amp_pu", "trans_freq_hz", "trans_tau_s", "HF_Impulsivity", "Ew_D3", "Ew_D4", "THD"]:
        x_fn = fn_40[col].dropna().to_numpy()
        x_tp = tp_40[col].dropna().to_numpy()
        u_stat, p_mw = mannwhitneyu(x_fn, x_tp, alternative="two-sided")
        # Rank-biserial r = 2*U/(n1*n2) - 1 (positive means FN > TP, negative means FN < TP)
        r_rb = float((2.0 * u_stat) / (len(x_fn) * len(x_tp)) - 1.0)
        mw_rows.append({
            "Variable": col,
            "n_FN": int(len(x_fn)),
            "n_TP": int(len(x_tp)),
            "FN_mean": float(x_fn.mean()),
            "FN_median": float(np.median(x_fn)),
            "TP_mean": float(x_tp.mean()),
            "TP_median": float(np.median(x_tp)),
            "MannWhitney_U": float(u_stat),
            "p_value_2s": float(p_mw),
            "rank_biserial_r": r_rb,
        })
    df_mw = pd.DataFrame(mw_rows)
    df_mw.to_csv(DIR_RESULTS / "error_profile_40db_stats.csv", index=False)

    def cooccur_mask(d):
        return (d["Harmonics"] == 1) & ((d["Sag"] == 1) | (d["Swell"] == 1))

    fn_co = int(cooccur_mask(fn_40).sum())
    tp_co = int(cooccur_mask(tp_40).sum())
    or_fn, p_fish_fn = fisher_exact([[fn_co, len(fn_40) - fn_co], [tp_co, len(tp_40) - tp_co]], alternative="two-sided")

    fp_co = int(cooccur_mask(fp_40).sum())
    tn_co = int(cooccur_mask(tn_40).sum())
    or_fp, p_fish_fp = fisher_exact([[fp_co, len(fp_40) - fp_co], [tn_co, len(tn_40) - tn_co]], alternative="two-sided")

    # Verify RF 4-regime completeness in metrics_summary_mean_sd.csv
    df_met = pd.read_csv(DIR_RESULTS / "metrics_summary_mean_sd.csv")
    rf_test_regimes = sorted(df_met[(df_met["split"] == "test") & (df_met["model"] == "random_forest")]["regime"].unique().tolist())
    xgb_test_regimes = sorted(df_met[(df_met["split"] == "test") & (df_met["model"] == "xgboost")]["regime"].unique().tolist())
    assert len(rf_test_regimes) == 4 and len(xgb_test_regimes) == 4, "Missing regimes in metrics_summary_mean_sd.csv!"
    assert not df_met.isna().any().any(), "NaN found in metrics_summary_mean_sd.csv!"

    # Save exact pip freeze snapshot
    freeze_res = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
    if freeze_res.returncode == 0 and freeze_res.stdout.strip():
        (ROOT / "requirements_freeze.txt").write_text(freeze_res.stdout, encoding="utf-8")

    summary_addendum = {
        "protocol_version": cfg["protocol_version"],
        "protocol_config_sha256_full": cfg_sha256,
        "Seed_Consistency_35_Contrasts": {
            "total_contrasts": int(len(df_cons)),
            "contrasts_10_of_10_seeds_delta_gt_0": int((df_cons["n_seeds_delta_gt_0"] == len(seeds)).sum()),
            "min_seeds_delta_gt_0": int(df_cons["n_seeds_delta_gt_0"].min()),
            "sign_inversions_alt_lt_05": df_cons[df_cons["Alt_SignInversion_lt_05"]][
                ["Contrast", "SNR_dB", "Alt_Sig", "AUC_Alt_ens", "Z_Alt_vs_05", "p_Alt_vs_05_2s", "Alt_Boot95_lo", "Alt_Boot95_hi"]
            ].to_dict(orient="records"),
        },
        "SNR_Star_Threshold_Sensitivity": snr_star_sens,
        "Dissociation_Formal_Tests": dissociation_tests,
        "Spearman_SHAP_vs_Margin_Metrics_XGB": spearman_margin,
        "Error_Profile_40dB_Cooccurrence_Fisher": {
            "definition_note": "Consistent FN/FP defined as misclassified in >= 5 of 10 seeds (n_FN=20, n_FP=21); per-seed means are 19.0 FN and 20.2 FP.",
            "FN_Harmonics_and_SagSwell": {"count": fn_co, "total_FN": int(len(fn_40)), "TP_count": tp_co, "total_TP": int(len(tp_40)), "odds_ratio": float(or_fn), "p_fisher_2s": float(p_fish_fn)},
            "FP_Harmonics_and_SagSwell": {"count": fp_co, "total_FP": int(len(fp_40)), "TN_count": tn_co, "total_TN": int(len(tn_40)), "odds_ratio": float(or_fp), "p_fisher_2s": float(p_fish_fp)},
        },
        "Metrics_4Regimes_Check": {
            "xgboost_test_regimes": xgb_test_regimes,
            "random_forest_test_regimes": rf_test_regimes,
            "total_summary_rows": int(len(df_met)),
        },
    }
    (DIR_RESULTS / "addendum_audit_summary.json").write_text(json.dumps(summary_addendum, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    env_path = DIR_RESULTS / "environment_hardware.json"
    env_info = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    env_info["step03b_elapsed_seconds"] = elapsed
    env_path.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n" + "=" * 98)
    print("MARGIN-SENSITIVE PERMUTATION (Delta F1, Delta Log-Loss, Delta ROC-AUC) — 50 rep x 10 seeds")
    print("=" * 98)
    cols_show = [
        "model", "SNR_dB", "Feature_Group",
        "Delta_F1_loss_mean", "Delta_F1_loss_seed_tCI95_lo", "Delta_F1_loss_seed_tCI95_hi",
        "Delta_LogLoss_mean", "Delta_LogLoss_seed_tCI95_lo", "Delta_LogLoss_seed_tCI95_hi",
        "Delta_ROCAUC_mean",
    ]
    print(df_perm_complete[cols_show].to_string(index=False, float_format="%.4f"))

    print("\n" + "=" * 98)
    print("40 dB ERROR PROFILE — MANN-WHITNEY U TESTS (Consistent FN n=20 vs TP n=340)")
    print("=" * 98)
    print(df_mw[["Variable", "FN_mean", "TP_mean", "MannWhitney_U", "p_value_2s", "rank_biserial_r"]].to_string(index=False, float_format="%.4g"))

    print("\n--- ADDENDUM MASTER SUMMARY ---")
    print(json.dumps(summary_addendum, indent=2))
    print(f"\n[Step 03b] DONE in {elapsed:.2f} s")


if __name__ == "__main__":
    main()