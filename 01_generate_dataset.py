"""01_generate_dataset.py — Deterministic IEEE Std 1159 synthetic dataset & feature extraction.

Preserves exact SeedSequence draws, canonical waveform IDs, and group-aware train/val/test
splits from the registered protocol (SEED_GLOBAL = 11592026) while exporting clean
publication-ready tables and hardware/software environment metadata for GitHub/Zenodo.
"""
import ctypes
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pywt

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "protocol_config.json"
DIR_DATA = ROOT / "data"
DIR_RESULTS = ROOT / "results"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    canonical = json.dumps(cfg, sort_keys=True).encode("utf-8")
    cfg_sha256 = hashlib.sha256(canonical).hexdigest()
    return cfg, cfg_sha256


def get_ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
        except Exception:
            return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024 ** 3), 2)
    except Exception:
        return None


def capture_environment(cfg_sha256):
    pkgs = ["numpy", "pandas", "scipy", "pywt", "sklearn", "xgboost", "shap", "matplotlib"]
    versions = {}
    for name in pkgs:
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = "not_installed"
    return {
        "protocol_config_sha256": cfg_sha256,
        "python_version": platform.python_version(),
        "os_platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": get_ram_gb(),
        "library_versions": versions,
    }


def _rng(seed_global, *key):
    return np.random.default_rng(np.random.SeedSequence([seed_global, *key]))


def generate_clean_waveform(cfg, pattern_es, signal_id, t_vec, w0):
    """Exact parametric IEEE Std 1159 waveform with fixed RNG draw order."""
    P = cfg["disturbance_params"]
    sig = cfg["signal"]
    dom_sig = cfg["seed_domains"]["signal"]
    rng = _rng(cfg["seed_global"], dom_sig, signal_id)

    active = cfg["pattern_labels_es"][pattern_es]
    A = float(np.sqrt(2.0) * sig["v_nom_rms_pu"])
    spc = sig["samples_per_cycle"]

    phi1 = rng.uniform(0.0, 2.0 * np.pi)
    v_sag = rng.uniform(*P["sag_v_res"])
    v_swell = rng.uniform(*P["swell_v"])
    ini = rng.uniform(*P["sag_inicio_ciclos"])
    dur = rng.uniform(*P["sag_duracion_ciclos"])
    thd = rng.uniform(*P["thd_objetivo"])
    k = int(rng.integers(P["armonicos_cantidad"][0], P["armonicos_cantidad"][1] + 1))
    orders = np.sort(rng.choice(P["armonicos_ordenes"], size=k, replace=False))
    weights = rng.dirichlet(np.ones(k))
    phases_h = rng.uniform(0.0, 2.0 * np.pi, size=k)
    t_ini = rng.uniform(*P["trans_inicio_ciclos"])
    t_f = rng.uniform(*P["trans_frec_hz"])
    t_a = rng.uniform(*P["trans_amp_pu"])
    t_tau = rng.uniform(*P["trans_tau_s"])

    v = A * np.sin(w0 * t_vec + phi1)
    harm = np.zeros_like(t_vec)
    if "Armonicos" in active:
        for h, w, ph in zip(orders, weights, phases_h):
            harm += A * thd * np.sqrt(w) * np.sin(h * w0 * t_vec + ph)

    info = {
        "v_sag_pu": np.nan,
        "v_swell_pu": np.nan,
        "event_start_idx": -1,
        "event_dur_idx": -1,
        "thd_true": 0.0,
        "harmonic_orders": "",
        "trans_start_idx": -1,
        "trans_freq_hz": np.nan,
        "trans_amp_pu": np.nan,
        "trans_tau_s": np.nan,
    }

    level = None
    if "Sag" in active:
        level, info["v_sag_pu"] = v_sag, v_sag
    elif "Swell" in active:
        level, info["v_swell_pu"] = v_swell, v_swell

    if level is not None:
        i0 = int(round(ini * spc))
        n_ev = int(round(dur * spc))
        env = np.ones_like(t_vec)
        env[i0:i0 + n_ev] = level
        info["event_start_idx"], info["event_dur_idx"] = i0, n_ev
        v = (v + harm) * env if sig["envelope_affects_harmonics"] else v * env + harm
    else:
        v = v + harm

    if "Armonicos" in active:
        info["thd_true"] = thd
        info["harmonic_orders"] = "-".join(str(int(h)) for h in orders)

    if "Transitorio" in active:
        i0t = int(round(t_ini * spc))
        tt = t_vec[i0t:] - t_vec[i0t]
        v = v.copy()
        v[i0t:] += t_a * np.exp(-tt / t_tau) * np.sin(2.0 * np.pi * t_f * tt)
        info.update(
            trans_start_idx=i0t,
            trans_freq_hz=t_f,
            trans_amp_pu=t_a,
            trans_tau_s=t_tau,
        )

    return v, info


def add_awgn(cfg, waveform, snr_db, signal_id):
    p_nom = cfg["signal"]["v_nom_rms_pu"] ** 2
    sigma = np.sqrt(p_nom / (10.0 ** (snr_db / 10.0)))
    noise = _rng(
        cfg["seed_global"], cfg["seed_domains"]["noise"], signal_id, int(snr_db)
    ).standard_normal(waveform.shape[-1])
    return waveform + sigma * noise


def urms_half_cycle(X, spc, cycles, num_samples):
    n = X.shape[0]
    half = spc // 2
    f1_bin = np.fft.rfft(X, axis=-1)[:, cycles]
    phi = np.angle(f1_bin) + np.pi / 2.0
    off = np.mod(np.round(-phi / (2.0 * np.pi) * spc), half).astype(np.int64)
    nw = (num_samples - spc - (half - 1)) // half + 1
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(X ** 2, axis=1)], axis=1)
    ini = off[:, None] + half * np.arange(nw)[None, :]
    rows = np.arange(n)[:, None]
    return np.sqrt((cs[rows, ini + spc] - cs[rows, ini]) / spc)


def fundamental_and_thd(X, cycles, num_samples, h_max):
    amp = np.abs(np.fft.rfft(X, axis=-1)) * 2.0 / num_samples
    fund = amp[:, cycles]
    assert np.all(fund > 0), "Zero fundamental detected."
    harm = amp[:, [cycles * h for h in range(2, h_max + 1)]]
    return fund / np.sqrt(2.0), np.sqrt(np.sum(harm ** 2, axis=1)) / fund


def wavelet_bands(X, wavelet, level, mode, cycles, num_samples):
    coeffs = pywt.wavedec(X, wavelet, mode=mode, level=level, axis=-1)
    det = {j: coeffs[-j] for j in range(1, level + 1)}
    out = {f"Ew_D{j}": np.sum(det[j] ** 2, axis=1) / num_samples for j in range(1, level + 1)}
    per_cycle = sum(
        np.sum(det[j].reshape(X.shape[0], cycles, -1) ** 2, axis=2)
        for j in range(2, level + 1)
    )
    out["HF_Impulsivity"] = per_cycle.max(axis=1) / per_cycle.mean(axis=1)
    return out


def extract_batch(cfg, X):
    sig = cfg["signal"]
    feat_cfg = cfg["features"]
    spc = sig["samples_per_cycle"]
    cycles = sig["cycles"]
    num_samples = cycles * spc

    u = urms_half_cycle(X, spc, cycles, num_samples)
    fund, thd = fundamental_and_thd(X, cycles, num_samples, feat_cfg["harmonic_max_order"])
    crest = np.max(np.abs(X), axis=1) / np.sqrt(np.mean(X ** 2, axis=1))
    out = {
        "RMS_min": u.min(axis=1),
        "RMS_max": u.max(axis=1),
        "Fundamental_Amplitude": fund,
        "THD": thd,
        "Crest_Factor": crest,
    }
    out.update(
        wavelet_bands(
            X, feat_cfg["wavelet"], feat_cfg["dwt_level"], feat_cfg["dwt_mode"], cycles, num_samples
        )
    )
    return {k: out[k] for k in feat_cfg["names"]}


def stratified_group_split(cfg, meta_df):
    """Exact group split preserving canonical Spanish alphabetical pattern order for pi."""
    fracs = cfg["signal"]["split_fractions"]
    dom_split = cfg["seed_domains"]["split"]
    split = pd.Series(index=meta_df.index, dtype=object)
    for pi, (_, sub) in enumerate(meta_df.groupby("pattern_es", sort=True)):
        rng = _rng(cfg["seed_global"], dom_split, pi)
        idx = rng.permutation(sub.index.to_numpy())
        n = len(idx)
        n_tr = int(round(fracs[0] * n))
        n_va = int(round(fracs[1] * n))
        split.loc[idx[:n_tr]] = "train"
        split.loc[idx[n_tr:n_tr + n_va]] = "val"
        split.loc[idx[n_tr + n_va:]] = "test"
    return split


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.perf_counter()
    DIR_DATA.mkdir(parents=True, exist_ok=True)
    DIR_RESULTS.mkdir(parents=True, exist_ok=True)

    cfg, cfg_sha256 = load_config()
    env_info = capture_environment(cfg_sha256)

    sig = cfg["signal"]
    fs = sig["f_nominal_hz"] * sig["samples_per_cycle"]
    num_samples = sig["cycles"] * sig["samples_per_cycle"]
    t_vec = np.arange(num_samples) / fs
    w0 = 2.0 * np.pi * sig["f_nominal_hz"]

    print(f"[Step 01] Protocol v{cfg['protocol_version']} | config SHA-256: {cfg_sha256[:16]}")
    print(f"[Step 01] Generating {len(cfg['patterns_canonical_order']) * sig['n_per_class']} base waveforms...")

    signals, rows = [], []
    es_to_en = cfg["pattern_es_to_en"]
    for ci, pat_es in enumerate(cfg["patterns_canonical_order"]):
        active = cfg["pattern_labels_es"][pat_es]
        for k in range(sig["n_per_class"]):
            signal_id = ci * 1_000_000 + k
            v, info = generate_clean_waveform(cfg, pat_es, signal_id, t_vec, w0)
            signals.append(v)
            row = {
                "signal_id": signal_id,
                "pattern_es": pat_es,
                "pattern": es_to_en[pat_es],
                "Transient": int("Transitorio" in active),
                "Sag": int("Sag" in active),
                "Swell": int("Swell" in active),
                "Harmonics": int("Armonicos" in active),
            }
            row.update(info)
            rows.append(row)

    X_clean = np.asarray(signals, dtype=np.float64)
    meta_df = pd.DataFrame(rows)
    meta_df["split"] = stratified_group_split(cfg, meta_df).to_numpy()

    # Integrity checks: zero ID leakage across splits
    s_tr = set(meta_df.loc[meta_df["split"] == "train", "signal_id"])
    s_va = set(meta_df.loc[meta_df["split"] == "val", "signal_id"])
    s_te = set(meta_df.loc[meta_df["split"] == "test", "signal_id"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "ID leakage detected!"
    assert (len(s_tr), len(s_va), len(s_te)) == (2160, 720, 720), "Unexpected split sizes!"

    # Extract 10 features across all 7 SNR levels
    print(f"[Step 01] Extracting {len(cfg['features']['names'])} features across {len(sig['snr_levels_db'])} SNR levels...")
    ids = meta_df["signal_id"].to_numpy(dtype=np.int64)
    blocks = []
    batch_size = 500
    for snr in sig["snr_levels_db"]:
        for a in range(0, len(ids), batch_size):
            b = min(a + batch_size, len(ids))
            noisy = np.stack([add_awgn(cfg, X_clean[i], snr, int(ids[i])) for i in range(a, b)])
            df_b = pd.DataFrame(extract_batch(cfg, noisy))
            df_b.insert(0, "snr_db", snr)
            df_b.insert(0, "signal_id", ids[a:b])
            blocks.append(df_b)

    feat_names = cfg["features"]["names"]
    feats_df = pd.concat(blocks, ignore_index=True).sort_values(
        ["signal_id", "snr_db"], ascending=[True, False]
    ).reset_index(drop=True)
    assert np.isfinite(feats_df[feat_names].to_numpy()).all(), "Non-finite feature value detected!"

    labels_df = meta_df[["signal_id", "pattern", "Transient", "Sag", "Swell", "Harmonics", "split"]].copy()

    # Save outputs
    np.save(DIR_DATA / "clean_waveforms.npy", X_clean)
    meta_df.drop(columns=["pattern_es"]).to_csv(DIR_DATA / "metadata.csv", index=False)
    feats_df.to_csv(DIR_DATA / "features.csv", index=False)
    labels_df.to_csv(DIR_DATA / "labels.csv", index=False)

    elapsed = round(time.perf_counter() - t0, 3)
    env_info["step01_elapsed_seconds"] = elapsed
    (DIR_RESULTS / "environment_hardware.json").write_text(
        json.dumps(env_info, indent=2), encoding="utf-8"
    )

    signals_sha = hashlib.sha256(X_clean.tobytes()).hexdigest()
    feats_sha = hashlib.sha256(feats_df[feat_names].to_numpy(dtype=np.float64).tobytes()).hexdigest()
    manifest = {
        "protocol_version": cfg["protocol_version"],
        "config_sha256": cfg_sha256,
        "n_base_waveforms": int(X_clean.shape[0]),
        "samples_per_waveform": int(X_clean.shape[1]),
        "n_scenarios": int(len(feats_df)),
        "split_counts": {"train": len(s_tr), "val": len(s_va), "test": len(s_te)},
        "signals_array_sha256": signals_sha,
        "features_array_sha256": feats_sha,
        "file_sha256": {
            "clean_waveforms.npy": sha256_file(DIR_DATA / "clean_waveforms.npy"),
            "metadata.csv": sha256_file(DIR_DATA / "metadata.csv"),
            "features.csv": sha256_file(DIR_DATA / "features.csv"),
            "labels.csv": sha256_file(DIR_DATA / "labels.csv"),
        },
        "elapsed_seconds": elapsed,
    }
    (DIR_DATA / "manifest_step01.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[Step 01] DONE in {elapsed:.2f} s")
    print(f"          signals_array_sha256 : {signals_sha[:16]}")
    print(f"          features_array_sha256: {feats_sha[:16]}")
    print(f"          CPU={env_info['processor']} ({env_info['cpu_logical_cores']} cores) | RAM={env_info['ram_total_gb']} GB")


if __name__ == "__main__":
    main()