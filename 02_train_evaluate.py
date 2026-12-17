"""02_train_evaluate.py — Deterministic 10-seed Binary Relevance training & evaluation.

Trains XGBoost and Random Forest (10 seeds each, locked hyperparameters, threshold=0.5)
across 4 regimes:
  1. mixed_snr           (N = 15,120: all 2,160 base train waveforms x 7 SNRs)
  2. snr40_only          (N = 2,160: 40 dB train slice)
  3. matched_snr         (N = 2,160 per SNR: trained and tested at the same SNR)
  4. mixed_snr_matched_n (N = 2,160: each base train waveform assigned to 1 SNR,
                          stratified by pattern, isolating noise diversity from 7x size)

Exports:
  - results/metrics_all_regimes_all_seeds.csv
  - results/metrics_summary_mean_sd.csv
  - results/error_profile_40db_transient.csv
  - results/error_profile_40db_summary.json
  - models/xgb_mixed_s{seed}_{label}.json    (40 models: 10 seeds x 4 labels)
  - models/rf_mixed_s{seed}_Transient.joblib (10 models: 10 seeds x Transient)
  - updates results/environment_hardware.json with CPU marketing name & elapsed time
"""
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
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


def get_cpu_brand_name():
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return name.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def build_mixed_matched_n(df_train, snrs, seed_global, dom_split):
    """Assign each unique base train waveform (N=2,160) to exactly 1 SNR, stratified by pattern."""
    selected = []
    global_idx = 0
    unique_pairs = df_train[["signal_id", "pattern"]].drop_duplicates()
    for pi, (_, sub) in enumerate(unique_pairs.groupby("pattern", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([seed_global, dom_split, 999, pi]))
        sids = rng.permutation(sub["signal_id"].to_numpy())
        assigned_snrs = [snrs[(global_idx + i) % len(snrs)] for i in range(len(sids))]
        global_idx += len(sids)
        selected.append(pd.DataFrame({"signal_id": sids, "snr_db": assigned_snrs}))
    sel_df = pd.concat(selected, ignore_index=True)
    out = pd.merge(df_train, sel_df, on=["signal_id", "snr_db"], how="inner")
    assert len(out) == 2160 and out["signal_id"].nunique() == 2160, "Matched-N control size mismatch!"
    return out


def make_model(model_name, cfg, seed):
    if model_name == "xgboost":
        params = dict(cfg["training"]["xgboost_params"])
        params["random_state"] = int(seed)
        return xgb.XGBClassifier(**params)
    if model_name == "random_forest":
        params = dict(cfg["training"]["random_forest_params"])
        params["random_state"] = int(seed)
        return RandomForestClassifier(**params)
    raise ValueError(f"Unknown model: {model_name}")


def predict_binary(model, X, threshold):
    proba = model.predict_proba(X)[:, 1]
    return (proba >= threshold).astype(np.int64), proba


def evaluate_models_on_split(models_by_label, df_split, snrs, feat_cols, labels, threshold,
                             split_name, regime, model_name, seed):
    rows = []
    for snr in snrs:
        sub = df_split[df_split["snr_db"] == snr]
        X_ev = sub[feat_cols]
        y_true_mat = sub[labels].to_numpy(dtype=np.int64)
        preds = {}
        for lab in labels:
            y_hat, _ = predict_binary(models_by_label[lab], X_ev, threshold)
            preds[lab] = y_hat
        y_pred_mat = np.column_stack([preds[lab] for lab in labels])
        row = {
            "split": split_name,
            "regime": regime,
            "model": model_name,
            "seed": int(seed),
            "snr_db": int(snr),
            "Exact_Match": float(accuracy_score(y_true_mat, y_pred_mat)),
        }
        for i, lab in enumerate(labels):
            row[f"F1_{lab}"] = float(f1_score(y_true_mat[:, i], y_pred_mat[:, i], zero_division=0))
        rows.append(row)
    return rows


def main():
    t0 = time.perf_counter()
    DIR_MODELS.mkdir(parents=True, exist_ok=True)
    DIR_RESULTS.mkdir(parents=True, exist_ok=True)

    cfg, cfg_sha256 = load_config()
    man01 = json.loads((DIR_DATA / "manifest_step01.json").read_text(encoding="utf-8"))
    assert man01["config_sha256"] == cfg_sha256, "Config hash mismatch with Step 01 manifest!"

    feats_df = pd.read_csv(DIR_DATA / "features.csv")
    labels_df = pd.read_csv(DIR_DATA / "labels.csv")
    meta_df = pd.read_csv(DIR_DATA / "metadata.csv")
    df = pd.merge(feats_df, labels_df, on="signal_id", how="inner")

    feat_cols = cfg["features"]["names"]
    labels = cfg["labels"]
    snrs = cfg["signal"]["snr_levels_db"]
    seeds = cfg["training"]["seeds"]
    threshold = float(cfg["training"]["decision_threshold"])

    df_train_all = df[df["split"] == "train"].reset_index(drop=True)
    df_val_all = df[df["split"] == "val"].reset_index(drop=True)
    df_test_all = df[df["split"] == "test"].reset_index(drop=True)
    df_train_40 = df_train_all[df_train_all["snr_db"] == 40].reset_index(drop=True)
    df_train_matched_n = build_mixed_matched_n(
        df_train_all, snrs, cfg["seed_global"], cfg["seed_domains"]["split"]
    )

    print(f"[Step 02] Protocol v{cfg['protocol_version']} | config SHA-256: {cfg_sha256[:16]}")
    print(f"[Step 02] Training Binary Relevance models across {len(seeds)} seeds and 4 regimes...")
    print(f"          Train sizes -> mixed_snr={len(df_train_all)}, snr40_only={len(df_train_40)}, "
          f"matched_snr={len(df_train_40)}/SNR, mixed_snr_matched_n={len(df_train_matched_n)}")

    all_rows = []
    seed_check_probas = {"xgboost": {}, "random_forest": {}}
    df_test_10 = df_test_all[df_test_all["snr_db"] == 10].reset_index(drop=True)
    df_test_40 = df_test_all[df_test_all["snr_db"] == 40].reset_index(drop=True)

    # Error profiling accumulators at 40 dB for mixed_snr XGBoost (Transient)
    err_counts_fp = np.zeros(len(df_test_40), dtype=np.int64)
    err_counts_fn = np.zeros(len(df_test_40), dtype=np.int64)

    fixed_regimes = [
        ("mixed_snr", df_train_all),
        ("snr40_only", df_train_40),
        ("mixed_snr_matched_n", df_train_matched_n),
    ]

    for model_name in ["xgboost", "random_forest"]:
        t_mod = time.perf_counter()
        print(f"\n[Step 02] --- Model: {model_name.upper()} ---")

        # A. Fixed-train regimes (fit once per seed & label, evaluate on all 7 SNRs)
        for regime, df_tr in fixed_regimes:
            X_tr = df_tr[feat_cols]
            for seed in seeds:
                models_by_label = {}
                for lab in labels:
                    m = make_model(model_name, cfg, seed)
                    m.fit(X_tr, df_tr[lab].to_numpy(dtype=np.int64))
                    models_by_label[lab] = m

                    # Persist mixed_snr models for Step 03 (TreeSHAP & audit)
                    if regime == "mixed_snr":
                        if model_name == "xgboost":
                            m.save_model(DIR_MODELS / f"xgb_mixed_s{seed}_{lab}.json")
                        elif model_name == "random_forest" and lab == "Transient":
                            joblib.dump(m, DIR_MODELS / f"rf_mixed_s{seed}_Transient.joblib")

                if regime == "mixed_snr":
                    _, p10 = predict_binary(models_by_label["Transient"], df_test_10[feat_cols], threshold)
                    seed_check_probas[model_name][seed] = p10

                    if model_name == "xgboost":
                        yhat40, _ = predict_binary(
                            models_by_label["Transient"], df_test_40[feat_cols], threshold
                        )
                        ytrue40 = df_test_40["Transient"].to_numpy(dtype=np.int64)
                        err_counts_fp += ((yhat40 == 1) & (ytrue40 == 0)).astype(np.int64)
                        err_counts_fn += ((yhat40 == 0) & (ytrue40 == 1)).astype(np.int64)

                all_rows.extend(
                    evaluate_models_on_split(
                        models_by_label, df_val_all, snrs, feat_cols, labels, threshold,
                        "val", regime, model_name, seed,
                    )
                )
                all_rows.extend(
                    evaluate_models_on_split(
                        models_by_label, df_test_all, snrs, feat_cols, labels, threshold,
                        "test", regime, model_name, seed,
                    )
                )
            print(f"          Finished regime '{regime}' ({len(seeds)} seeds)")

        # B. Matched-SNR regime (fit per SNR & seed)
        for snr in snrs:
            df_tr_s = df_train_all[df_train_all["snr_db"] == snr]
            X_tr_s = df_tr_s[feat_cols]
            for seed in seeds:
                models_by_label = {}
                for lab in labels:
                    m = make_model(model_name, cfg, seed)
                    m.fit(X_tr_s, df_tr_s[lab].to_numpy(dtype=np.int64))
                    models_by_label[lab] = m

                all_rows.extend(
                    evaluate_models_on_split(
                        models_by_label, df_val_all, [snr], feat_cols, labels, threshold,
                        "val", "matched_snr", model_name, seed,
                    )
                )
                all_rows.extend(
                    evaluate_models_on_split(
                        models_by_label, df_test_all, [snr], feat_cols, labels, threshold,
                        "test", "matched_snr", model_name, seed,
                    )
                )
        print(f"          Finished regime 'matched_snr' ({len(seeds)} seeds x {len(snrs)} SNRs) "
              f"in {time.perf_counter() - t_mod:.1f} s")

    # Sanity assertion: verify different seeds produce genuinely distinct models
    for model_name in ["xgboost", "random_forest"]:
        p1 = seed_check_probas[model_name][seeds[0]]
        p2 = seed_check_probas[model_name][seeds[1]]
        max_diff = float(np.max(np.abs(p1 - p2)))
        assert max_diff > 1e-4, f"Seed diversity assertion failed for {model_name} (max_diff={max_diff})!"
        print(f"[Sanity OK] {model_name}: seed {seeds[0]} vs {seeds[1]} max |delta_p| at 10 dB = {max_diff:.4f}")

    # Save full per-seed metrics and mean/sd summary
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(DIR_RESULTS / "metrics_all_regimes_all_seeds.csv", index=False)

    metric_cols = ["Exact_Match", "F1_Transient", "F1_Sag", "F1_Swell", "F1_Harmonics"]
    grouped = df_all.groupby(["split", "regime", "model", "snr_db"], sort=False)[metric_cols]
    df_mean = grouped.mean().add_suffix("_mean")
    df_sd = grouped.std(ddof=1).add_suffix("_sd")
    df_summary = pd.concat([df_mean, df_sd], axis=1).reset_index()
    df_summary = df_summary.sort_values(
        ["split", "regime", "model", "snr_db"], ascending=[True, True, True, False]
    ).reset_index(drop=True)
    df_summary.to_csv(DIR_RESULTS / "metrics_summary_mean_sd.csv", index=False)

    # Save 40 dB Transient error profile (mixed_snr XGBoost across 10 seeds)
    err_df = pd.merge(
        df_test_40[["signal_id", "pattern", "Transient", "Sag", "Swell", "Harmonics"] + feat_cols],
        meta_df[["signal_id", "trans_start_idx", "trans_freq_hz", "trans_amp_pu", "trans_tau_s", "thd_true"]],
        on="signal_id",
        how="left",
    )
    err_df["fp_rate_10seeds"] = err_counts_fp / len(seeds)
    err_df["fn_rate_10seeds"] = err_counts_fn / len(seeds)
    err_df["any_error_10seeds"] = (err_counts_fp + err_counts_fn) > 0
    err_df.to_csv(DIR_RESULTS / "error_profile_40db_transient.csv", index=False)

    pos_40 = err_df[err_df["Transient"] == 1]
    fn_40 = pos_40[pos_40["fn_rate_10seeds"] >= 0.5]
    tp_40 = pos_40[pos_40["fn_rate_10seeds"] < 0.5]
    neg_40 = err_df[err_df["Transient"] == 0]
    fp_40 = neg_40[neg_40["fp_rate_10seeds"] >= 0.5]

    err_summary = {
        "n_test_40db": int(len(err_df)),
        "n_positive_transient": int(len(pos_40)),
        "n_negative_transient": int(len(neg_40)),
        "mean_fp_count_per_seed": float(err_counts_fp.sum() / len(seeds)),
        "mean_fn_count_per_seed": float(err_counts_fn.sum() / len(seeds)),
        "consistent_fn_count_ge_50pct_seeds": int(len(fn_40)),
        "consistent_fp_count_ge_50pct_seeds": int(len(fp_40)),
        "fn_by_pattern": fn_40["pattern"].value_counts().to_dict(),
        "fp_by_pattern": fp_40["pattern"].value_counts().to_dict(),
        "fn_vs_tp_physical_means": {
            col: {
                "fn_mean": float(fn_40[col].mean()) if len(fn_40) else None,
                "tp_mean": float(tp_40[col].mean()) if len(tp_40) else None,
            }
            for col in ["trans_amp_pu", "trans_freq_hz", "trans_tau_s", "HF_Impulsivity", "Ew_D3", "Ew_D4"]
        },
    }
    (DIR_RESULTS / "error_profile_40db_summary.json").write_text(
        json.dumps(err_summary, indent=2), encoding="utf-8"
    )

    # Update environment_hardware.json with exact CPU brand name and step02 timing
    elapsed = round(time.perf_counter() - t0, 3)
    env_path = DIR_RESULTS / "environment_hardware.json"
    env_info = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    env_info["cpu_brand_name"] = get_cpu_brand_name()
    env_info["step02_elapsed_seconds"] = elapsed
    env_path.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    # Compact console summary for immediate inspection
    print("\n" + "=" * 88)
    print("TEST SUMMARY (mean +/- sd across 10 seeds) — Key Benchmarks (40, 20, 15, 10 dB)")
    print("=" * 88)
    sub_print = df_summary[
        (df_summary["split"] == "test") & (df_summary["snr_db"].isin([40, 20, 15, 10]))
    ]
    for _, r in sub_print.iterrows():
        print(
            f"{r['regime']:20s} | {r['model']:13s} | {int(r['snr_db']):2d} dB | "
            f"EM={r['Exact_Match_mean']:.4f}({r['Exact_Match_sd']:.4f}) | "
            f"F1_Tr={r['F1_Transient_mean']:.4f}({r['F1_Transient_sd']:.4f}) | "
            f"Sag={r['F1_Sag_mean']:.4f} | Sw={r['F1_Swell_mean']:.4f} | Harm={r['F1_Harmonics_mean']:.4f}"
        )

    print("\n--- 40 dB Transient Error Profile (mixed_snr XGBoost, 10 seeds) ---")
    print(json.dumps(err_summary, indent=2))
    print(f"\n[Step 02] DONE in {elapsed:.2f} s | CPU: {env_info['cpu_brand_name']}")


if __name__ == "__main__":
    main()