"""03_treeshap_directional_audit.py — Complete Phase 1 XAI & Statistical Audit Pipeline.

Executes all remaining Phase 1 experimental requirements deterministically (zero hardcoded values):
  1. Interventional TreeSHAP (background=100 matched by SNR) across all 10 seeds:
       - XGBoost (mixed_snr): all 4 labels x 7 SNRs x 10 seeds
       - Random Forest (mixed_snr): Transient x 7 SNRs x 10 seeds
  2. 5x7 Directional Audit Matrix (results/directional_audit_35_contrasts.csv):
       - Ensemble-averaged SHAP + 10-seed mean/SD stability
       - Clustered Bootstrap by signal_id (B=1,000) 95% CIs
       - Exact tie-preserving Within-Pair Rank-Swap Permutation Test (H0: AUC_Phys = AUC_Alt, B=20,000)
       - Analytical paired DeLong Z-test verification
       - Holm-Bonferroni adjusted p-values separated by Confirmatory (m=28) vs Exploratory (m=7) + global (m=35)
  3. Relative & Absolute SHAP Mass Distributions (4 labels x 7 SNRs, 10 seeds):
       - results/shap_mass_transient_detail.csv
       - results/shap_mass_all_labels.csv
       - results/figure_data_all.csv (coordinates & 95% CIs for Fig 1, Fig 2, Fig 3)
  4. Multi-seed Contextual Monitors & Learner Comparison (XGBoost vs RF, 10 seeds x 7 SNRs):
       - results/contextual_monitors_all_seeds.csv
       - results/monitores_contextuales_auditoria.csv
  5. Complete Table 14 Permutation F1-Loss (50 repeats x 10 seeds, 5 groups x 4 scenarios, zero '---' cells):
       - results/permutation_f1_loss_complete.csv
       - 10-feature Spearman rank agreement (with Fisher, FHP, and Bonett-Wright 95% CIs)
  6. Multi-SNR Null Control (all 7 SNRs, B=1,000) & Coupled Clustered Bootstrap SNR* Rule:
       - results/null_control_all_snrs.csv
       - results/replica_metricas_consolidadas.json
"""
import hashlib
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import accuracy_score, f1_score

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


def holm_bonferroni(p_vals):
    p_vals = np.asarray(p_vals, dtype=np.float64)
    m = len(p_vals)
    order = np.argsort(p_vals)
    p_adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, val)
        p_adj[idx] = running_max
    return p_adj


def fast_auc_from_scores(pos_scores, neg_scores):
    """Exact tie-preserving Mann-Whitney AUC."""
    n1, n0 = len(pos_scores), len(neg_scores)
    if n1 == 0 or n0 == 0:
        return np.nan
    all_s = np.concatenate([pos_scores, neg_scores])
    r = rankdata(all_s)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def delong_pair_stats(pos1, neg1, pos2, neg2):
    """Exact DeLong placement values & paired variance for one matched pattern pair."""
    n1, n0 = len(pos1), len(neg1)
    all1 = np.concatenate([pos1, neg1])
    r_all1 = rankdata(all1)
    v10_1 = (r_all1[:n1] - rankdata(pos1)) / n0
    v01_1 = 1.0 - (r_all1[n1:] - rankdata(neg1)) / n1

    all2 = np.concatenate([pos2, neg2])
    r_all2 = rankdata(all2)
    v10_2 = (r_all2[:n1] - rankdata(pos2)) / n0
    v01_2 = 1.0 - (r_all2[n1:] - rankdata(neg2)) / n1

    auc1 = float(v10_1.mean())
    auc2 = float(v10_2.mean())
    d10 = v10_1 - v10_2
    d01 = v01_1 - v01_2
    var_d = float(np.var(d10, ddof=1) / n1 + np.var(d01, ddof=1) / n0)
    return auc1, auc2, var_d


def build_pair_index_maps(df_snr, pairs_list):
    """Precompute index arrays for each matched pair (neg_idx, pos_idx)."""
    pats = df_snr["pattern"].to_numpy()
    pair_indices = []
    for p_neg, p_pos in pairs_list:
        idx_neg = np.flatnonzero(pats == p_neg)
        idx_pos = np.flatnonzero(pats == p_pos)
        assert len(idx_neg) > 0 and len(idx_pos) > 0, f"Empty pair: {(p_neg, p_pos)}"
        pair_indices.append((idx_neg, idx_pos))
    return pair_indices


def eval_intrapair_signed_auc(scores, pair_indices):
    """Weighted intra-pair signed AUC across matched pairs."""
    aucs, weights = [], []
    for idx_neg, idx_pos in pair_indices:
        auc_p = fast_auc_from_scores(scores[idx_pos], scores[idx_neg])
        w_p = len(idx_pos) * len(idx_neg)
        aucs.append(auc_p)
        weights.append(w_p)
    return float(np.average(aucs, weights=weights))


def eval_intrapair_paired_delong(scores_phys, scores_alt, pair_indices):
    """Weighted intra-pair AUCs, Delta, and analytical paired DeLong Z & 1-sided p-value."""
    total_w = sum(len(ip) * len(in_) for in_, ip in pair_indices)
    auc_p_tot, auc_a_tot, var_tot = 0.0, 0.0, 0.0
    for idx_neg, idx_pos in pair_indices:
        w_norm = (len(idx_pos) * len(idx_neg)) / total_w
        a1, a2, v_p = delong_pair_stats(
            scores_phys[idx_pos], scores_phys[idx_neg],
            scores_alt[idx_pos], scores_alt[idx_neg],
        )
        auc_p_tot += w_norm * a1
        auc_a_tot += w_norm * a2
        var_tot += (w_norm ** 2) * v_p
    delta = auc_p_tot - auc_a_tot
    if var_tot > 0:
        z_val = delta / np.sqrt(var_tot)
        p_1s = float(norm.sf(z_val))
    else:
        z_val = float(np.sign(delta) * np.inf) if delta != 0 else 0.0
        p_1s = 0.0 if delta > 0 else 1.0
    return auc_p_tot, auc_a_tot, delta, float(np.sqrt(var_tot)), float(z_val), p_1s


def paired_rank_swap_permutation(scores_phys, scores_alt, pair_indices, delta_obs, B, rng):
    """Exact tie-preserving within-pair rank-swap permutation test for H0: AUC_Phys = AUC_Alt.

    Maps each signature to within-pair percentile ranks (preserving exact pairwise AUC while
    removing scale differences between feature families), then independently swaps
    (R_Phys(u), R_Alt(u)) with probability 0.5 per waveform u across B permutations.
    """
    pairs_ranks = []
    total_w = 0
    for idx_neg, idx_pos in pair_indices:
        n1, n0 = len(idx_pos), len(idx_neg)
        s1 = np.concatenate([scores_phys[idx_pos], scores_phys[idx_neg]])
        s2 = np.concatenate([scores_alt[idx_pos], scores_alt[idx_neg]])
        r1 = rankdata(s1) / (n1 + n0)
        r2 = rankdata(s2) / (n1 + n0)
        pairs_ranks.append((r1, r2, n1, n0))
        total_w += n1 * n0

    chunk = 1000
    exceed_1s = 0
    exceed_2s = 0
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        delta_b = np.zeros(m, dtype=np.float64)
        for r1, r2, n1, n0 in pairs_ranks:
            n = n1 + n0
            w = n1 * n0
            swaps = rng.integers(0, 2, size=(m, n), dtype=bool)
            a = np.where(swaps, r2, r1)
            b = np.where(swaps, r1, r2)
            ap, an = a[:, :n1, None], a[:, None, n1:]
            auc_a = ((ap > an).sum(axis=(1, 2)) + 0.5 * (ap == an).sum(axis=(1, 2))) / w
            bp, bn = b[:, :n1, None], b[:, None, n1:]
            auc_b = ((bp > bn).sum(axis=(1, 2)) + 0.5 * (bp == bn).sum(axis=(1, 2))) / w
            delta_b += (w / total_w) * (auc_a - auc_b)
        exceed_1s += int(np.sum(delta_b >= delta_obs - 1e-12))
        exceed_2s += int(np.sum(np.abs(delta_b) >= abs(delta_obs) - 1e-12))

    p_1s = (exceed_1s + 1.0) / (B + 1.0)
    p_2s = (exceed_2s + 1.0) / (B + 1.0)
    return float(p_1s), float(p_2s)


def clustered_bootstrap_delta(scores_phys, scores_alt, pair_indices, boot_idx_mat):
    """Evaluate paired AUC_Phys, AUC_Alt, and Delta across pre-drawn cluster bootstrap indices."""
    B = boot_idx_mat.shape[0]
    n_tot = len(scores_phys)
    pat_neg_masks = []
    pat_pos_masks = []
    for idx_neg, idx_pos in pair_indices:
        mn = np.zeros(n_tot, dtype=bool)
        mn[idx_neg] = True
        mp = np.zeros(n_tot, dtype=bool)
        mp[idx_pos] = True
        pat_neg_masks.append(mn)
        pat_pos_masks.append(mp)

    b_phys = np.empty(B, dtype=np.float64)
    b_alt = np.empty(B, dtype=np.float64)
    for b in range(B):
        ib = boot_idx_mat[b]
        sp_b = scores_phys[ib]
        sa_b = scores_alt[ib]
        ap_list, aa_list, w_list = [], [], []
        for mn, mp in zip(pat_neg_masks, pat_pos_masks):
            in_b = mn[ib]
            ip_b = mp[ib]
            n1, n0 = int(ip_b.sum()), int(in_b.sum())
            if n1 == 0 or n0 == 0:
                continue
            ap_list.append(fast_auc_from_scores(sp_b[ip_b], sp_b[in_b]))
            aa_list.append(fast_auc_from_scores(sa_b[ip_b], sa_b[in_b]))
            w_list.append(n1 * n0)
        b_phys[b] = np.average(ap_list, weights=w_list)
        b_alt[b] = np.average(aa_list, weights=w_list)
    return b_phys, b_alt, b_phys - b_alt


def spearman_cis(rho, n):
    """Return approximate 95% CIs for Spearman rho: Fisher (Pearson SE), FHP, and Bonett-Wright."""
    z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
    z_crit = float(norm.ppf(0.975))
    se_fisher = 1.0 / np.sqrt(n - 3.0)
    se_fhp = np.sqrt(1.06 / (n - 3.0))
    se_bw = np.sqrt((1.0 + (rho ** 2) / 2.0) / (n - 3.0))
    return {
        "fisher_ci95": [float(np.tanh(z - z_crit * se_fisher)), float(np.tanh(z + z_crit * se_fisher))],
        "fhp_ci95": [float(np.tanh(z - z_crit * se_fhp)), float(np.tanh(z + z_crit * se_fhp))],
        "bonett_wright_ci95": [float(np.tanh(z - z_crit * se_bw)), float(np.tanh(z + z_crit * se_bw))],
    }


def extract_rf_shap_pos(explainer, X):
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        return np.asarray(raw[1], dtype=np.float64)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def sum_family(sh_mat, idxs):
    return sh_mat[:, idxs].sum(axis=1) if len(idxs) > 1 else sh_mat[:, idxs[0]]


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
    audit_cfg = cfg["audit"]
    bg_size = int(audit_cfg["shap_background_size"])
    bg_seed = int(audit_cfg["shap_background_seed"])
    B_boot = int(audit_cfg["bootstrap_b"])
    B_perm = int(audit_cfg["permutation_paired_b"])
    B_null = int(audit_cfg["null_control_b"])
    n_f1_rep = int(audit_cfg["f1_permutation_repeats"])
    snr_star_thr = float(audit_cfg["snr_star_drop_threshold"])

    f_idx = {c: i for i, c in enumerate(feat_cols)}
    idx_hf3 = [f_idx[c] for c in cfg["features"]["families"]["HF3"]]
    idx_mag = [f_idx[c] for c in cfg["features"]["families"]["Magnitude"]]
    idx_thd = [f_idx["THD"]]
    idx_d1d2 = [f_idx["Ew_D1"], f_idx["Ew_D2"]]
    idx_crest = [f_idx["Crest_Factor"]]
    idx_rms_pair = [f_idx["RMS_min"], f_idx["RMS_max"]]

    pairs_map = {
        "Transient": [
            ("Normal", "Transient"),
            ("Sag", "Sag+Transient"),
            ("Swell", "Swell+Transient"),
            ("Harmonics", "Harmonics+Transient"),
            ("Sag+Harmonics", "Sag+Harmonics+Transient"),
            ("Swell+Harmonics", "Swell+Harmonics+Transient"),
        ],
        "Sag": [
            ("Normal", "Sag"),
            ("Transient", "Sag+Transient"),
            ("Harmonics", "Sag+Harmonics"),
            ("Harmonics+Transient", "Sag+Harmonics+Transient"),
        ],
        "Swell": [
            ("Normal", "Swell"),
            ("Transient", "Swell+Transient"),
            ("Harmonics", "Swell+Harmonics"),
            ("Harmonics+Transient", "Swell+Harmonics+Transient"),
        ],
        "Harmonics": [
            ("Normal", "Harmonics"),
            ("Transient", "Harmonics+Transient"),
            ("Sag", "Sag+Harmonics"),
            ("Sag+Transient", "Sag+Harmonics+Transient"),
            ("Swell", "Swell+Harmonics"),
            ("Swell+Transient", "Swell+Harmonics+Transient"),
        ],
    }

    df_tr_by_snr = {}
    df_te_by_snr = {}
    bg_by_snr = {}
    for snr in snrs:
        df_tr_s = df[(df["split"] == "train") & (df["snr_db"] == snr)].sort_values("signal_id").reset_index(drop=True)
        df_te_s = df[(df["split"] == "test") & (df["snr_db"] == snr)].sort_values("signal_id").reset_index(drop=True)
        df_tr_by_snr[snr] = df_tr_s
        df_te_by_snr[snr] = df_te_s
        bg_by_snr[snr] = df_tr_s[feat_cols].sample(bg_size, random_state=bg_seed).reset_index(drop=True)

    base_test_ids = df_te_by_snr[40]["signal_id"].to_numpy()
    for snr in snrs:
        assert np.array_equal(df_te_by_snr[snr]["signal_id"].to_numpy(), base_test_ids), "Test IDs misaligned!"

    pair_indices_by_label = {
        lab: build_pair_index_maps(df_te_by_snr[40], pairs_map[lab]) for lab in labels
    }

    rng_boot = np.random.default_rng(np.random.SeedSequence([cfg["seed_global"], cfg["seed_domains"]["audit"], 1]))
    boot_idx_mat = rng_boot.integers(0, len(base_test_ids), size=(B_boot, len(base_test_ids)))

    print(f"[Step 03] Protocol v{cfg['protocol_version']} | config SHA-256: {cfg_sha256[:16]}")

    # =========================================================================
    # 1. LOAD SAVED MODELS & COMPUTE INTERVENTIONAL TREESHAP (ALL 10 SEEDS)
    # =========================================================================
    t_shap = time.perf_counter()
    print(f"[Step 03] 1/6 Loading saved mixed_snr models and computing Interventional TreeSHAP (bg={bg_size})...")

    xgb_models = {lab: {} for lab in labels}
    for lab in labels:
        for seed in seeds:
            m = xgb.XGBClassifier()
            m.load_model(DIR_MODELS / f"xgb_mixed_s{seed}_{lab}.json")
            xgb_models[lab][seed] = m

    rf_models_tr = {
        seed: joblib.load(DIR_MODELS / f"rf_mixed_s{seed}_Transient.joblib") for seed in seeds
    }

    xgb_shap = {lab: {} for lab in labels}
    for lab in labels:
        for snr in snrs:
            X_te = df_te_by_snr[snr][feat_cols]
            bg = bg_by_snr[snr]
            mats = []
            for seed in seeds:
                exp = shap.TreeExplainer(
                    xgb_models[lab][seed], data=bg, feature_perturbation="interventional"
                )
                mats.append(np.asarray(exp.shap_values(X_te), dtype=np.float64))
            xgb_shap[lab][snr] = np.stack(mats, axis=0)
        print(f"          XGBoost TreeSHAP done for label '{lab}' (10 seeds x 7 SNRs)")

    rf_shap_tr = {}
    for snr in snrs:
        X_te = df_te_by_snr[snr][feat_cols]
        bg = bg_by_snr[snr]
        mats = []
        for seed in seeds:
            exp = shap.TreeExplainer(
                rf_models_tr[seed], data=bg, feature_perturbation="interventional"
            )
            mats.append(extract_rf_shap_pos(exp, X_te))
        rf_shap_tr[snr] = np.stack(mats, axis=0)
    print(f"          Random Forest TreeSHAP done for 'Transient' (10 seeds x 7 SNRs) "
          f"in {time.perf_counter() - t_shap:.1f} s")

    # =========================================================================
    # 2. DIRECTIONAL AUDIT MATRIX (5x7, PAIRED RANK-SWAP B=20,000, HOLM SPLIT)
    # =========================================================================
    t_dir = time.perf_counter()
    print(f"\n[Step 03] 2/6 Running 5x7 directional audit (B_boot={B_boot}, B_perm={B_perm} paired rank-swap)...")

    contrasts = [
        ("Transient", "Transient", "Confirmatory", idx_hf3, idx_mag, "HF3", "Magnitude"),
        ("Sag", "Sag", "Confirmatory", [f_idx["RMS_min"]], idx_hf3, "RMS_min", "HF3"),
        ("Swell", "Swell", "Confirmatory", [f_idx["RMS_max"]], idx_hf3, "RMS_max", "HF3"),
        ("Harmonics_Reg", "Harmonics", "Confirmatory", idx_thd, idx_hf3, "THD", "HF3"),
        ("Harmonics_Exp", "Harmonics", "Exploratory", idx_thd, idx_rms_pair, "THD", "RMS"),
    ]

    rng_perm = np.random.default_rng(np.random.SeedSequence([cfg["seed_global"], cfg["seed_domains"]["audit"], 2]))
    dir_rows = []
    boot_hf3_by_snr = {}
    boot_mag_by_snr = {}

    for c_name, lab, fam_type, idx_p, idx_a, p_lbl, a_lbl in contrasts:
        p_idx = pair_indices_by_label[lab]
        for snr in snrs:
            sh_10 = xgb_shap[lab][snr]
            sh_ens = sh_10.mean(axis=0)

            seed_ap, seed_aa, seed_d = [], [], []
            for s_i in range(len(seeds)):
                ap_s = eval_intrapair_signed_auc(sum_family(sh_10[s_i], idx_p), p_idx)
                aa_s = eval_intrapair_signed_auc(sum_family(sh_10[s_i], idx_a), p_idx)
                seed_ap.append(ap_s)
                seed_aa.append(aa_s)
                seed_d.append(ap_s - aa_s)

            sc_p = sum_family(sh_ens, idx_p)
            sc_a = sum_family(sh_ens, idx_a)
            auc_p, auc_a, delta_obs, se_dl, z_dl, p_dl_1s = eval_intrapair_paired_delong(sc_p, sc_a, p_idx)
            b_p, b_a, b_d = clustered_bootstrap_delta(sc_p, sc_a, p_idx, boot_idx_mat)
            if c_name == "Transient":
                boot_hf3_by_snr[snr] = b_p
                boot_mag_by_snr[snr] = b_a

            p_raw_1s, p_raw_2s = paired_rank_swap_permutation(
                sc_p, sc_a, p_idx, delta_obs, B=B_perm, rng=rng_perm
            )

            dir_rows.append({
                "Contrast": c_name,
                "Label": lab,
                "Family": fam_type,
                "SNR_dB": int(snr),
                "N_Pairs": len(p_idx),
                "Phys_Sig": p_lbl,
                "Alt_Sig": a_lbl,
                "AUC_Phys": auc_p,
                "AUC_Phys_CI95_lo": float(np.percentile(b_p, 2.5)),
                "AUC_Phys_CI95_hi": float(np.percentile(b_p, 97.5)),
                "AUC_Alt": auc_a,
                "AUC_Alt_CI95_lo": float(np.percentile(b_a, 2.5)),
                "AUC_Alt_CI95_hi": float(np.percentile(b_a, 97.5)),
                "Delta_AUC": delta_obs,
                "Delta_CI95_lo": float(np.percentile(b_d, 2.5)),
                "Delta_CI95_hi": float(np.percentile(b_d, 97.5)),
                "AUC_Phys_seed_mean": float(np.mean(seed_ap)),
                "AUC_Phys_seed_sd": float(np.std(seed_ap, ddof=1)),
                "AUC_Alt_seed_mean": float(np.mean(seed_aa)),
                "AUC_Alt_seed_sd": float(np.std(seed_aa, ddof=1)),
                "Delta_seed_mean": float(np.mean(seed_d)),
                "Delta_seed_sd": float(np.std(seed_d, ddof=1)),
                "SE_DeLong": se_dl,
                "Z_DeLong": z_dl,
                "p_DeLong_1s": p_dl_1s,
                "p_raw_1s": p_raw_1s,
                "p_raw_2s": p_raw_2s,
            })

    df_dir = pd.DataFrame(dir_rows)
    df_dir["p_Holm_family_1s"] = np.nan
    df_dir["p_Holm_family_2s"] = np.nan
    for fam in ["Confirmatory", "Exploratory"]:
        mask = df_dir["Family"] == fam
        df_dir.loc[mask, "p_Holm_family_1s"] = holm_bonferroni(df_dir.loc[mask, "p_raw_1s"].to_numpy())
        df_dir.loc[mask, "p_Holm_family_2s"] = holm_bonferroni(df_dir.loc[mask, "p_raw_2s"].to_numpy())
    df_dir["p_Holm_all35_1s"] = holm_bonferroni(df_dir["p_raw_1s"].to_numpy())
    df_dir["p_Holm_all35_2s"] = holm_bonferroni(df_dir["p_raw_2s"].to_numpy())
    df_dir.to_csv(DIR_RESULTS / "directional_audit_35_contrasts.csv", index=False)
    print(f"          Directional audit saved in {time.perf_counter() - t_dir:.1f} s")

    # =========================================================================
    # 3. SHAP MASS DISTRIBUTIONS & FIGURE DATA (FIG 1, FIG 2, FIG 3)
    # =========================================================================
    print("[Step 03] 3/6 Computing SHAP attribution mass tables and figure bootstrap data...")
    mass_all_rows = []
    mass_tr_rows = []
    fig_rows = []

    for lab in labels:
        for snr in snrs:
            sh_ens = xgb_shap[lab][snr].mean(axis=0)
            abs_mean = np.mean(np.abs(sh_ens), axis=0)
            tot = float(abs_mean.sum())
            pct = 100.0 * abs_mean / tot

            hf3_pct = float(pct[idx_hf3].sum())
            mag_pct = float(pct[idx_mag].sum())
            thd_pct = float(pct[f_idx["THD"]])
            cr_pct = float(pct[f_idx["Crest_Factor"]])
            d1_pct = float(pct[f_idx["Ew_D1"]])
            d2_pct = float(pct[f_idx["Ew_D2"]])
            d1d2_pct = d1_pct + d2_pct
            ctx_pct = thd_pct + cr_pct + d1d2_pct

            mass_all_rows.append({
                "Label": lab, "SNR_dB": int(snr),
                "HF3_Family_pct": hf3_pct,
                "Magnitude_Family_pct": mag_pct,
                "THD_pct": thd_pct,
                "Crest_Factor_pct": cr_pct,
                "Ew_D1_D2_pct": d1d2_pct,
                "Total_MeanAbsSHAP": tot,
            })

            if lab == "Transient":
                mass_tr_rows.append({
                    "SNR_dB": int(snr),
                    "HF3_Family_pct": hf3_pct,
                    "Magnitude_Family_pct": mag_pct,
                    "THD_pct": thd_pct,
                    "Crest_Factor_pct": cr_pct,
                    "Ew_D1_pct": d1_pct,
                    "Ew_D2_pct": d2_pct,
                    "Contextual_Subtotal_pct": ctx_pct,
                    "HF3_MeanAbsSHAP": float(abs_mean[idx_hf3].sum()),
                    "Magnitude_MeanAbsSHAP": float(abs_mean[idx_mag].sum()),
                    "Contextual_MeanAbsSHAP": float(
                        abs_mean[f_idx["THD"]] + abs_mean[f_idx["Crest_Factor"]]
                        + abs_mean[f_idx["Ew_D1"]] + abs_mean[f_idx["Ew_D2"]]
                    ),
                    "Total_MeanAbsSHAP": tot,
                })

                df_te_s = df_te_by_snr[snr]
                X_te = df_te_s[feat_cols]
                y_true_mat = df_te_s[labels].to_numpy(dtype=np.int64)
                y_pred_ens = np.column_stack([
                    (np.mean([xgb_models[l][s].predict_proba(X_te)[:, 1] for s in seeds], axis=0) >= threshold).astype(np.int64)
                    for l in labels
                ])
                f1_tr_ens = float(f1_score(y_true_mat[:, 0], y_pred_ens[:, 0]))
                em_ens = float(accuracy_score(y_true_mat, y_pred_ens))

                abs_imp = np.abs(sh_ens[:, f_idx["HF_Impulsivity"]])
                abs_d3 = np.abs(sh_ens[:, f_idx["Ew_D3"]])
                abs_d4 = np.abs(sh_ens[:, f_idx["Ew_D4"]])

                b_f1 = np.empty(B_boot)
                b_em = np.empty(B_boot)
                b_imp = abs_imp[boot_idx_mat].mean(axis=1)
                b_d3 = abs_d3[boot_idx_mat].mean(axis=1)
                b_d4 = abs_d4[boot_idx_mat].mean(axis=1)
                for b in range(B_boot):
                    ib = boot_idx_mat[b]
                    b_f1[b] = f1_score(y_true_mat[ib, 0], y_pred_ens[ib, 0])
                    b_em[b] = accuracy_score(y_true_mat[ib], y_pred_ens[ib])

                row_dir_tr = df_dir[(df_dir["Contrast"] == "Transient") & (df_dir["SNR_dB"] == snr)].iloc[0]
                fig_rows.append({
                    "SNR_dB": int(snr),
                    "F1_Transient_ens": f1_tr_ens,
                    "F1_Transient_ci_lo": float(np.percentile(b_f1, 2.5)),
                    "F1_Transient_ci_hi": float(np.percentile(b_f1, 97.5)),
                    "Exact_Match_ens": em_ens,
                    "Exact_Match_ci_lo": float(np.percentile(b_em, 2.5)),
                    "Exact_Match_ci_hi": float(np.percentile(b_em, 97.5)),
                    "HF_Impulsivity_mean": float(abs_imp.mean()),
                    "HF_Impulsivity_ci_lo": float(np.percentile(b_imp, 2.5)),
                    "HF_Impulsivity_ci_hi": float(np.percentile(b_imp, 97.5)),
                    "Ew_D3_mean": float(abs_d3.mean()),
                    "Ew_D3_ci_lo": float(np.percentile(b_d3, 2.5)),
                    "Ew_D3_ci_hi": float(np.percentile(b_d3, 97.5)),
                    "Ew_D4_mean": float(abs_d4.mean()),
                    "Ew_D4_ci_lo": float(np.percentile(b_d4, 2.5)),
                    "Ew_D4_ci_hi": float(np.percentile(b_d4, 97.5)),
                    "AUC_HF3": float(row_dir_tr["AUC_Phys"]),
                    "AUC_HF3_ci_lo": float(row_dir_tr["AUC_Phys_CI95_lo"]),
                    "AUC_HF3_ci_hi": float(row_dir_tr["AUC_Phys_CI95_hi"]),
                    "AUC_Mag": float(row_dir_tr["AUC_Alt"]),
                    "AUC_Mag_ci_lo": float(row_dir_tr["AUC_Alt_CI95_lo"]),
                    "AUC_Mag_ci_hi": float(row_dir_tr["AUC_Alt_CI95_hi"]),
                })

    pd.DataFrame(mass_all_rows).to_csv(DIR_RESULTS / "shap_mass_all_labels.csv", index=False)
    pd.DataFrame(mass_tr_rows).to_csv(DIR_RESULTS / "shap_mass_transient_detail.csv", index=False)
    pd.DataFrame(fig_rows).to_csv(DIR_RESULTS / "figure_data_all.csv", index=False)

    # =========================================================================
    # 4. MULTI-SEED CONTEXTUAL MONITORS & LEARNER COMPARISON (XGB vs RF, 10 SEEDS)
    # =========================================================================
    print("[Step 03] 4/6 Computing multi-seed directional monitors for XGBoost and Random Forest...")
    p_idx_tr = pair_indices_by_label["Transient"]
    groups_map = {
        "HF3": idx_hf3,
        "Magnitude": idx_mag,
        "THD": idx_thd,
        "Ew_D1+D2": idx_d1d2,
        "Crest_Factor": idx_crest,
    }

    mon_seed_rows = []
    mon_summary_rows = []
    rf_ens_delta_info = {}

    for snr in snrs:
        for model_name, tensor in [("xgboost", xgb_shap["Transient"][snr]), ("random_forest", rf_shap_tr[snr])]:
            per_seed_vals = {g: [] for g in groups_map}
            per_seed_delta = []
            for s_i, seed in enumerate(seeds):
                rec = {"SNR_dB": int(snr), "model": model_name, "seed": int(seed)}
                for g_name, g_idxs in groups_map.items():
                    val = eval_intrapair_signed_auc(sum_family(tensor[s_i], g_idxs), p_idx_tr)
                    rec[f"AUC_{g_name}"] = val
                    per_seed_vals[g_name].append(val)
                rec["Delta_HF3_Mag"] = rec["AUC_HF3"] - rec["AUC_Magnitude"]
                per_seed_delta.append(rec["Delta_HF3_Mag"])
                mon_seed_rows.append(rec)

            sh_ens = tensor.mean(axis=0)
            sum_rec = {"SNR_dB": int(snr), "model": model_name}
            for g_name, g_idxs in groups_map.items():
                sum_rec[f"AUC_{g_name}_ens"] = eval_intrapair_signed_auc(sum_family(sh_ens, g_idxs), p_idx_tr)
                sum_rec[f"AUC_{g_name}_seed_mean"] = float(np.mean(per_seed_vals[g_name]))
                sum_rec[f"AUC_{g_name}_seed_sd"] = float(np.std(per_seed_vals[g_name], ddof=1))
            sum_rec["Delta_HF3_Mag_seed_mean"] = float(np.mean(per_seed_delta))
            sum_rec["Delta_HF3_Mag_seed_sd"] = float(np.std(per_seed_delta, ddof=1))

            if model_name == "random_forest" and snr in [40, 10]:
                sc_p = sum_family(sh_ens, idx_hf3)
                sc_a = sum_family(sh_ens, idx_mag)
                ap_rf, aa_rf, d_rf, _, z_rf, p_rf = eval_intrapair_paired_delong(sc_p, sc_a, p_idx_tr)
                _, _, bd_rf = clustered_bootstrap_delta(sc_p, sc_a, p_idx_tr, boot_idx_mat)
                rf_ens_delta_info[f"{snr}dB"] = {
                    "AUC_HF3_ens": ap_rf,
                    "AUC_HF3_seed_mean": sum_rec["AUC_HF3_seed_mean"],
                    "AUC_HF3_seed_sd": sum_rec["AUC_HF3_seed_sd"],
                    "AUC_Mag_ens": aa_rf,
                    "AUC_Mag_seed_mean": sum_rec["AUC_Magnitude_seed_mean"],
                    "AUC_Mag_seed_sd": sum_rec["AUC_Magnitude_seed_sd"],
                    "Delta_AUC_ens": d_rf,
                    "Delta_CI95": [float(np.percentile(bd_rf, 2.5)), float(np.percentile(bd_rf, 97.5))],
                    "Delta_seed_mean": sum_rec["Delta_HF3_Mag_seed_mean"],
                    "Delta_seed_sd": sum_rec["Delta_HF3_Mag_seed_sd"],
                    "Z_DeLong": z_rf,
                    "p_DeLong_1s": p_rf,
                }
            mon_summary_rows.append(sum_rec)

    df_mon_seeds = pd.DataFrame(mon_seed_rows)
    df_mon_summary = pd.DataFrame(mon_summary_rows)
    df_mon_seeds.to_csv(DIR_RESULTS / "contextual_monitors_all_seeds.csv", index=False)
    df_mon_summary.to_csv(DIR_RESULTS / "monitores_contextuales_auditoria.csv", index=False)

    learner_diff = {}
    for snr in [40, 10]:
        sc_mag_xgb = sum_family(xgb_shap["Transient"][snr].mean(axis=0), idx_mag)
        sc_mag_rf = sum_family(rf_shap_tr[snr].mean(axis=0), idx_mag)
        _, _, diff_mag, _, z_mag, _ = eval_intrapair_paired_delong(sc_mag_rf, sc_mag_xgb, p_idx_tr)
        _, _, b_diff = clustered_bootstrap_delta(sc_mag_rf, sc_mag_xgb, p_idx_tr, boot_idx_mat)
        p_2s_dl = float(2.0 * norm.sf(abs(z_mag)))
        xgb_s = df_mon_seeds[(df_mon_seeds["SNR_dB"] == snr) & (df_mon_seeds["model"] == "xgboost")]["AUC_Magnitude"].to_numpy()
        rf_s = df_mon_seeds[(df_mon_seeds["SNR_dB"] == snr) & (df_mon_seeds["model"] == "random_forest")]["AUC_Magnitude"].to_numpy()
        learner_diff[f"{snr}dB"] = {
            "RF_minus_XGB_Mag_AUC_ens": diff_mag,
            "CI95_boot": [float(np.percentile(b_diff, 2.5)), float(np.percentile(b_diff, 97.5))],
            "Z_DeLong": z_mag,
            "p_DeLong_2s": p_2s_dl,
            "RF_seed_range": [float(rf_s.min()), float(rf_s.max())],
            "XGB_seed_range": [float(xgb_s.min()), float(xgb_s.max())],
            "RF_gt_XGB_all_10_seeds": bool(np.all(rf_s > xgb_s)),
        }

    # =========================================================================
    # 5. COMPLETE TABLE 14 PERMUTATION F1-LOSS (50 REPEATS x 10 SEEDS, 4 SCENARIOS)
    # =========================================================================
    t_f1 = time.perf_counter()
    print(f"[Step 03] 5/6 Running complete permutation F1-loss ({n_f1_rep} repeats x {len(seeds)} seeds, 4 scenarios)...")
    rng_f1 = np.random.default_rng(np.random.SeedSequence([cfg["seed_global"], cfg["seed_domains"]["audit"], 3]))

    group_cols_map = {
        "HF3": cfg["features"]["families"]["HF3"],
        "Magnitude": cfg["features"]["families"]["Magnitude"],
        "THD": ["THD"],
        "Ew_D1+D2": ["Ew_D1", "Ew_D2"],
        "Crest_Factor": ["Crest_Factor"],
    }

    perm_f1_rows = []
    indiv_f1_loss_xgb = {}

    for model_name, model_dict in [("xgboost", xgb_models["Transient"]), ("random_forest", rf_models_tr)]:
        for snr in [40, 10]:
            df_te_s = df_te_by_snr[snr]
            X_te_base = df_te_s[feat_cols].to_numpy(dtype=np.float64)
            y_te = df_te_s["Transient"].to_numpy(dtype=np.int64)

            f1_bases = {}
            for seed in seeds:
                yhat = (model_dict[seed].predict_proba(X_te_base)[:, 1] >= threshold).astype(np.int64)
                f1_bases[seed] = float(f1_score(y_te, yhat))

            for g_name, cols_g in group_cols_map.items():
                col_idxs = [f_idx[c] for c in cols_g]
                seed_means = []
                all_losses = []
                for seed in seeds:
                    m = model_dict[seed]
                    f1_b = f1_bases[seed]
                    rep_losses = []
                    for _ in range(n_f1_rep):
                        X_p = X_te_base.copy()
                        perm_idx = rng_f1.permutation(len(X_p))
                        X_p[:, col_idxs] = X_p[perm_idx][:, col_idxs]
                        yhat_p = (m.predict_proba(X_p)[:, 1] >= threshold).astype(np.int64)
                        rep_losses.append(f1_b - float(f1_score(y_te, yhat_p)))
                    seed_means.append(float(np.mean(rep_losses)))
                    all_losses.extend(rep_losses)

                row_mon = df_mon_summary[(df_mon_summary["SNR_dB"] == snr) & (df_mon_summary["model"] == model_name)].iloc[0]
                perm_f1_rows.append({
                    "model": model_name,
                    "SNR_dB": int(snr),
                    "Feature_Group": g_name,
                    "F1_baseline_seed_mean": float(np.mean(list(f1_bases.values()))),
                    "AUC_signed_ens": float(row_mon[f"AUC_{g_name}_ens"]),
                    "AUC_signed_seed_mean": float(row_mon[f"AUC_{g_name}_seed_mean"]),
                    "AUC_signed_seed_sd": float(row_mon[f"AUC_{g_name}_seed_sd"]),
                    "Delta_F1_loss_mean": float(np.mean(all_losses)),
                    "Delta_F1_loss_pooled_sd": float(np.std(all_losses, ddof=1)),
                    "Delta_F1_loss_seed_sd": float(np.std(seed_means, ddof=1)),
                    "Delta_F1_loss_CI95_lo": float(np.percentile(all_losses, 2.5)),
                    "Delta_F1_loss_CI95_hi": float(np.percentile(all_losses, 97.5)),
                    "n_seeds": len(seeds),
                    "n_repeats_per_seed": n_f1_rep,
                })

            if model_name == "xgboost":
                indiv_means = np.zeros(len(feat_cols), dtype=np.float64)
                for j, col in enumerate(feat_cols):
                    losses_j = []
                    for seed in seeds:
                        m = model_dict[seed]
                        f1_b = f1_bases[seed]
                        for _ in range(n_f1_rep):
                            X_p = X_te_base.copy()
                            X_p[:, j] = X_p[rng_f1.permutation(len(X_p)), j]
                            yhat_p = (m.predict_proba(X_p)[:, 1] >= threshold).astype(np.int64)
                            losses_j.append(f1_b - float(f1_score(y_te, yhat_p)))
                    indiv_means[j] = float(np.mean(losses_j))
                indiv_f1_loss_xgb[snr] = indiv_means

    df_perm_f1 = pd.DataFrame(perm_f1_rows)
    df_perm_f1.to_csv(DIR_RESULTS / "permutation_f1_loss_complete.csv", index=False)
    print(f"          Permutation F1-loss table saved in {time.perf_counter() - t_f1:.1f} s")

    spearman_agreement = {}
    for snr in [40, 10]:
        mean_abs_shap_10 = np.mean(np.abs(xgb_shap["Transient"][snr].mean(axis=0)), axis=0)
        rho_s, p_s = spearmanr(mean_abs_shap_10, indiv_f1_loss_xgb[snr])
        spearman_agreement[f"{snr}dB"] = {
            "n_features": len(feat_cols),
            "spearman_rho": float(rho_s),
            "p_value": float(p_s),
            **spearman_cis(float(rho_s), len(feat_cols)),
            "per_feature": {
                feat_cols[j]: {
                    "mean_abs_shap": float(mean_abs_shap_10[j]),
                    "delta_f1_loss": float(indiv_f1_loss_xgb[snr][j]),
                }
                for j in range(len(feat_cols))
            },
        }

    # =========================================================================
    # 6. MULTI-SNR NULL CONTROL (7 SNRs), COUPLED SNR* RULE, RAW SNR SPEARMAN
    # =========================================================================
    print(f"[Step 03] 6/6 Running multi-SNR Null Control (7 SNRs, B={B_null}) & Coupled SNR* Rule...")
    rng_null = np.random.default_rng(np.random.SeedSequence([cfg["seed_global"], cfg["seed_domains"]["audit"], 4]))

    null_rows = []
    for snr in snrs:
        sh_ens = xgb_shap["Transient"][snr].mean(axis=0)
        sc_hf = sum_family(sh_ens, idx_hf3)
        sc_mg = sum_family(sh_ens, idx_mag)

        nhf, nmg, ndl = np.empty(B_null), np.empty(B_null), np.empty(B_null)
        for b in range(B_null):
            ah_list, am_list, w_list = [], [], []
            for idx_neg, idx_pos in p_idx_tr:
                comb = np.concatenate([idx_pos, idx_neg])
                n1, n0 = len(idx_pos), len(idx_neg)
                perm = rng_null.permutation(comb)
                p_pos, p_neg = perm[:n1], perm[n1:]
                ah_list.append(fast_auc_from_scores(sc_hf[p_pos], sc_hf[p_neg]))
                am_list.append(fast_auc_from_scores(sc_mg[p_pos], sc_mg[p_neg]))
                w_list.append(n1 * n0)
            ah = np.average(ah_list, weights=w_list)
            am = np.average(am_list, weights=w_list)
            nhf[b], nmg[b], ndl[b] = ah, am, ah - am

        null_rows.append({
            "SNR_dB": int(snr),
            "B_null": B_null,
            "HF3_null_mean": float(nhf.mean()),
            "HF3_null_CI95_lo": float(np.percentile(nhf, 2.5)),
            "HF3_null_CI95_hi": float(np.percentile(nhf, 97.5)),
            "Mag_null_mean": float(nmg.mean()),
            "Mag_null_CI95_lo": float(np.percentile(nmg, 2.5)),
            "Mag_null_CI95_hi": float(np.percentile(nmg, 97.5)),
            "Delta_null_mean": float(ndl.mean()),
            "Delta_null_CI95_lo": float(np.percentile(ndl, 2.5)),
            "Delta_null_CI95_hi": float(np.percentile(ndl, 97.5)),
        })

    df_null = pd.DataFrame(null_rows)
    df_null.to_csv(DIR_RESULTS / "null_control_all_snrs.csv", index=False)

    b40 = boot_hf3_by_snr[40]
    snr_star_triggers = []
    drop_stats = {}
    for snr in snrs:
        drops_b = b40 - boot_hf3_by_snr[snr]
        obs_40 = float(df_dir[(df_dir["Contrast"] == "Transient") & (df_dir["SNR_dB"] == 40)]["AUC_Phys"].iloc[0])
        obs_s = float(df_dir[(df_dir["Contrast"] == "Transient") & (df_dir["SNR_dB"] == snr)]["AUC_Phys"].iloc[0])
        drop_stats[f"{snr}dB"] = {
            "point_drop_vs_40dB": float(obs_40 - obs_s),
            "drop_CI95": [float(np.percentile(drops_b, 2.5)), float(np.percentile(drops_b, 97.5))],
            "pct_exceed_0_05": float(100.0 * np.mean(drops_b > snr_star_thr)),
        }

    for b in range(B_boot):
        triggered = "none"
        for snr in [35, 30, 25, 20, 15, 10]:
            if (b40[b] - boot_hf3_by_snr[snr][b]) > snr_star_thr:
                triggered = f"{snr}dB"
                break
        snr_star_triggers.append(triggered)

    trig_counts = pd.Series(snr_star_triggers).value_counts(normalize=True) * 100.0
    snr_star_dist = {k: round(float(v), 2) for k, v in trig_counts.items()}

    df_test_all = df[df["split"] == "test"]
    raw_snr_corr = {}
    for col in ["Ew_D1", "Ew_D2", "Crest_Factor", "THD"]:
        r_all, p_all = spearmanr(df_test_all["snr_db"], df_test_all[col])
        med_df = df_test_all.groupby("snr_db")[col].median().reset_index()
        r_med, p_med = spearmanr(med_df["snr_db"], med_df[col])
        raw_snr_corr[col] = {
            "N_scenarios": int(len(df_test_all)),
            "spearman_rho_all": float(r_all),
            "p_value_all": float(p_all),
            **spearman_cis(float(r_all), len(df_test_all)),
            "n_medians": int(len(med_df)),
            "spearman_rho_medians": float(r_med),
            "p_value_medians": float(p_med),
        }

    consolidated = {
        "protocol_version": cfg["protocol_version"],
        "config_sha256": cfg_sha256,
        "Null_Control_All_SNRs": df_null.to_dict(orient="records"),
        "SNR_Star_Rule": {
            "threshold": snr_star_thr,
            "first_trigger_distribution_pct": snr_star_dist,
            "per_snr_drop_vs_40dB": drop_stats,
        },
        "Spearman_SHAP_vs_Permutation": spearman_agreement,
        "Raw_Feature_vs_SNR_Spearman": raw_snr_corr,
        "Random_Forest_Directional_Summary": rf_ens_delta_info,
        "Learner_Divergence_RF_vs_XGB_Magnitude": learner_diff,
    }
    (DIR_RESULTS / "replica_metricas_consolidadas.json").write_text(
        json.dumps(consolidated, indent=2), encoding="utf-8"
    )

    elapsed = round(time.perf_counter() - t0, 3)
    env_path = DIR_RESULTS / "environment_hardware.json"
    env_info = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    env_info["step03_elapsed_seconds"] = elapsed
    env_path.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("DIRECTIONAL AUDIT SUMMARY (40, 15, 10 dB) — Paired Rank-Swap (B=20,000) & Separated Holm")
    print("=" * 96)
    sub_d = df_dir[df_dir["SNR_dB"].isin([40, 15, 10])]
    cols_p = ["Contrast", "Family", "SNR_dB", "AUC_Phys", "AUC_Alt", "Delta_AUC",
              "Delta_CI95_lo", "Delta_CI95_hi", "p_raw_1s", "p_Holm_family_1s", "p_DeLong_1s"]
    print(sub_d[cols_p].to_string(index=False, float_format="%.5f"))

    print("\n" + "=" * 96)
    print("COMPLETE TABLE 14 (Permutation F1-Loss, 50 repeats x 10 seeds)")
    print("=" * 96)
    cols_f1 = ["model", "SNR_dB", "Feature_Group", "AUC_signed_seed_mean", "AUC_signed_seed_sd",
               "Delta_F1_loss_mean", "Delta_F1_loss_pooled_sd", "Delta_F1_loss_seed_sd"]
    print(df_perm_f1[cols_f1].to_string(index=False, float_format="%.4f"))

    print("\n--- SNR* Distribution & Drops ---")
    print(json.dumps(consolidated["SNR_Star_Rule"], indent=2))
    print("\n--- Learner Divergence (RF vs XGB Magnitude AUC) ---")
    print(json.dumps(learner_diff, indent=2))
    print("\n--- Spearman SHAP vs Permutation (40 dB) ---")
    print(json.dumps({k: v for k, v in spearman_agreement["40dB"].items() if k != "per_feature"}, indent=2))
    print("\n--- Raw Ew_D1 vs SNR (N=5,040) ---")
    print(json.dumps(raw_snr_corr["Ew_D1"], indent=2))
    print(f"\n[Step 03] DONE in {elapsed:.2f} s")


if __name__ == "__main__":
    main()