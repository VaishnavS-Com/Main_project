"""
=============================================================================
FILE: src/evaluation/mitbih_validation.py
PROJECT: HRV Feature Extraction and Context-Aware False Positive Analysis

EXTERNAL VALIDATION — MIT-BIH Atrial Fibrillation Database (AFDB)
=============================================================================

PURPOSE
-------
Test the models trained on CACHET-CADB against the MIT-BIH Atrial
Fibrillation Database.  This is a CROSS-DATABASE generalisation test:

    Train  → CACHET-CADB  (ambulatory wearable, 250 Hz after resample, 1602 seg)
    Test   → MIT-BIH AFDB (hospital Holter, 250 Hz native,  25 records)

The MIT-BIH AFDB is the gold-standard benchmark used by virtually every AF
detection paper since 1983.  Comparing our results to reported benchmarks
(~96–99% on clean MIT-BIH) directly quantifies the degradation that comes
from real-world wearable deployment — which is the core research question.

DATASET FACTS (MIT-BIH AFDB)
-----------------------------
- 25 long-term 2-lead ECG records (~ 10 h each at 250 Hz)
- Records: 04015, 04043, 04048, 04126, 04746, 04908, 04936, 05091, 05121,
           05261, 06426, 06453, 06995, 07162, 07859, 07879, 07910, 08215,
           08219, 08378, 08405, 08434, 08455
- Records 00735 and 03665 have no signal files — skipped automatically.
- Rhythm annotations use + symbol with aux_note: '(AFIB', '(N', '(AFL', etc.
- '(AFIB' = Atrial Fibrillation   → label 1
- '(N'    = Normal Sinus Rhythm   → label 0
- All other rhythms treated as NSR for binary classification (AF vs non-AF).

HOW THIS MODULE WORKS
---------------------
Step 1  Read each record with wfdb, load ECG lead 1, apply the SAME
        preprocessing chain used on CACHET-CADB (bandpass 0.5-40 Hz,
        50 Hz notch, keep at 250 Hz — already native so no resampling).

Step 2  Slice the record into non-overlapping 10-second windows (2500
        samples at 250 Hz), matching the CACHET-CADB segment length.

Step 3  Label each window from the rhythm annotation: if the window
        falls entirely inside an '(AFIB' episode → AF (1), otherwise → 0.

Step 4  For each window, run R-peak detection and extract the same 10
        HRV features used by the CACHET-CADB pipeline (from selected_features.json).

Step 5  Apply the trained SVM and XGBoost models (loaded from models/).
        Compute accuracy, F1, AUC, sensitivity, specificity.

Step 6  Report results and save figures.

KEY DECISIONS
-------------
- We use Lead 1 (ECG1) only to match the single-lead CACHET-CADB setup.
- 250 Hz is the native rate — we do NOT downsample (no quality loss).
- Notch at 50 Hz is applied even though MIT-BIH is 60 Hz territory — the
  filter is narrow (Q=30) and the signal is already recorded; the worst it
  does is silently remove a non-existent harmonic.
- Windows with fewer than MIN_RR_BEATS (=5) beats are discarded.
- Windows spanning a rhythm transition (both AF and NSR samples) are
  discarded to avoid ambiguous labels.

EXPECTED OUTPUT
---------------
- reports/figures/mitbih_roc.png           ROC curves (SVM + XGBoost)
- reports/figures/mitbih_confusion_svm.png  Confusion matrix
- reports/figures/mitbih_confusion_xgb.png  Confusion matrix
- reports/figures/mitbih_class_dist.png     Class distribution bar chart
- data/features/mitbih_features.csv         Extracted features (all windows)
- Printed results table

AUTHOR: [Your Name]
=============================================================================
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import wfdb
import wfdb.processing
from scipy import signal as sp_signal
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, roc_curve,
    confusion_matrix, recall_score,
    ConfusionMatrixDisplay,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from config.config import (
    FEATURES_DIR, FIGURES_DIR, MODELS_DIR, FIGURE_DPI,
    COLOR_AFIB, COLOR_NORMAL,
    BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, POWERLINE_FREQ_HZ, FILTER_ORDER,
    MIN_RR_BEATS,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

MITBIH_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))),
    "Dataset", "files"
)

# Records that have no .dat signal file
MISSING_SIGNAL_RECORDS = {"00735", "03665"}

SEGMENT_DURATION_SEC = 10     # 10-second windows (same as CACHET-CADB)
FS_MITBIH = 250               # Native sampling rate of MIT-BIH AFDB

N_SAMPLES_PER_WINDOW = SEGMENT_DURATION_SEC * FS_MITBIH  # 2500

AF_AUX_LABELS    = {"(AFIB", "(AFIB\x00"}   # AF rhythm codes in aux_note
NSR_AUX_LABELS   = {"(N", "(N\x00"}          # Normal sinus rhythm codes

# Rhythm codes we will classify as non-AF (label 0)
NON_AF_AUX_LABELS = {"(N", "(N\x00", "(AFL", "(AFL\x00",
                      "(J", "(J\x00", "(B", "(B\x00",
                      "(SBR", "(SBR\x00"}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: PREPROCESSING  (same chain as CACHET-CADB, adapted to 250 Hz)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_ecg_mitbih(raw_ecg: np.ndarray, fs: int = FS_MITBIH) -> np.ndarray:
    """
    Apply the same filter chain used on CACHET-CADB segments:
    1. Butterworth bandpass 0.5–40 Hz (zero-phase)
    2. IIR notch at 50 Hz, Q=30  (narrow; harmless at 250 Hz)
    Returns the cleaned signal at the original fs (no resampling needed).
    """
    nyq = fs / 2.0

    # --- Bandpass ---
    b_bp, a_bp = sp_signal.butter(
        FILTER_ORDER,
        [BANDPASS_LOW_HZ / nyq, BANDPASS_HIGH_HZ / nyq],
        btype="band"
    )
    ecg_bp = sp_signal.filtfilt(b_bp, a_bp, raw_ecg)

    # --- Notch (50 Hz) ---
    b_n, a_n = sp_signal.iirnotch(POWERLINE_FREQ_HZ / nyq, Q=30)
    ecg_clean = sp_signal.filtfilt(b_n, a_n, ecg_bp)

    return ecg_clean.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: LABELLING WINDOWS FROM RHYTHM ANNOTATIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_rhythm_labels(ann: wfdb.Annotation, sig_len: int) -> np.ndarray:
    """
    Expand the rhythm-change annotations into a sample-by-sample label array.

    Returns
    -------
    labels : np.ndarray of int, shape (sig_len,)
        1 = AF sample, 0 = non-AF sample, -1 = unlabelled (discard)
    """
    labels = np.full(sig_len, -1, dtype=np.int8)

    rhythm_starts = []
    for i, aux in enumerate(ann.aux_note):
        aux = aux.strip().rstrip("\x00")
        if aux.startswith("("):
            rhythm_starts.append((ann.sample[i], aux))

    if not rhythm_starts:
        return labels

    for idx, (start, rhythm) in enumerate(rhythm_starts):
        end = rhythm_starts[idx + 1][0] if idx + 1 < len(rhythm_starts) else sig_len
        rhythm = rhythm.strip().rstrip("\x00")
        if rhythm in AF_AUX_LABELS:
            labels[start:end] = 1
        else:
            labels[start:end] = 0

    return labels


def slice_windows(
    ecg_clean: np.ndarray,
    sample_labels: np.ndarray,
) -> tuple[list[np.ndarray], list[int]]:
    """
    Slice the cleaned signal into non-overlapping 10-second windows.

    Windows that span a rhythm transition (contain BOTH 0 and 1 labels)
    are discarded to avoid ambiguous ground truth.  Windows with no label
    (-1) are also discarded.

    Returns
    -------
    windows : list of 1-D float arrays, each of length N_SAMPLES_PER_WINDOW
    win_labels : list of int (0 = non-AF, 1 = AF)
    """
    windows: list[np.ndarray] = []
    win_labels: list[int] = []
    n = len(ecg_clean)

    for start in range(0, n - N_SAMPLES_PER_WINDOW + 1, N_SAMPLES_PER_WINDOW):
        end = start + N_SAMPLES_PER_WINDOW
        seg_labels = sample_labels[start:end]

        # Discard unlabelled windows
        if np.any(seg_labels == -1):
            continue
        # Discard transition windows
        unique = np.unique(seg_labels)
        if len(unique) > 1:
            continue

        windows.append(ecg_clean[start:end])
        win_labels.append(int(unique[0]))

    return windows, win_labels


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: HRV FEATURE EXTRACTION (same 10 MRMR-selected features)
# ─────────────────────────────────────────────────────────────────────────────

def extract_rr_intervals(ecg_segment: np.ndarray, fs: int = FS_MITBIH) -> np.ndarray:
    """
    Detect R-peaks using a simple Pan-Tompkins inspired approach and return
    RR intervals in milliseconds.

    Falls back to an empty array if fewer than MIN_RR_BEATS peaks are found.
    """
    try:
        # Use wfdb's built-in GQRS detector (robust, library is already loaded)
        qrs_inds = wfdb.processing.gqrs_detect(sig=ecg_segment, fs=fs)
        if len(qrs_inds) < MIN_RR_BEATS:
            return np.array([])
        rr_ms = np.diff(qrs_inds) / fs * 1000.0
        # Physiological range filter (same thresholds as CACHET-CADB pipeline)
        rr_ms = rr_ms[(rr_ms >= 300) & (rr_ms <= 2000)]
        return rr_ms if len(rr_ms) >= MIN_RR_BEATS - 1 else np.array([])
    except Exception:
        return np.array([])


def _safe_entropy(rr: np.ndarray) -> float:
    """Shannon entropy of the normalised histogram of RR intervals."""
    if len(rr) < 3:
        return np.nan
    counts, _ = np.histogram(rr, bins=min(10, len(rr)))
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p + 1e-12)))


def compute_hrv_features(rr: np.ndarray) -> dict | None:
    """
    Compute the 10 MRMR-selected HRV features from RR intervals (ms).

    Selected features (in order from mrmr_report.csv):
        pNN50, MCVNN, CVNN, ShannonEn, pNN20, IQRNN, MadNN, SD1, RMSSD, SDNN

    Returns None if RR is too short.
    """
    if len(rr) < MIN_RR_BEATS - 1:
        return None

    diff_rr = np.diff(rr)
    mean_rr = float(np.mean(rr))
    median_rr = float(np.median(rr))
    if mean_rr <= 0 or median_rr <= 0:
        return None

    sdnn     = float(np.std(rr, ddof=1))
    rmssd    = float(np.sqrt(np.mean(diff_rr ** 2)))
    iqrnn    = float(np.percentile(rr, 75) - np.percentile(rr, 25))
    madnn    = float(np.median(np.abs(rr - median_rr)))
    cvnn     = sdnn / mean_rr
    mcvnn    = iqrnn / median_rr if median_rr > 0 else np.nan
    pnn50    = float(np.sum(np.abs(diff_rr) > 50) / len(diff_rr) * 100)
    pnn20    = float(np.sum(np.abs(diff_rr) > 20) / len(diff_rr) * 100)

    # Poincaré SD1
    sd1 = float(np.sqrt(np.var(diff_rr, ddof=1) / 2))

    shannon_en = _safe_entropy(rr)

    return {
        "pNN50":     pnn50,
        "MCVNN":     mcvnn,
        "CVNN":      cvnn,
        "ShannonEn": shannon_en,
        "pNN20":     pnn20,
        "IQRNN":     iqrnn,
        "MadNN":     madnn,
        "SD1":       sd1,
        "RMSSD":     rmssd,
        "SDNN":      sdnn,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3+4 COMBINED: PROCESS ONE RECORD
# ─────────────────────────────────────────────────────────────────────────────

def process_record(record_name: str) -> pd.DataFrame | None:
    """
    Load one MIT-BIH AFDB record, slice it into 10-s windows, label each
    window, extract HRV features, and return a DataFrame.

    Returns None if the record cannot be loaded (missing .dat file).
    """
    record_path = os.path.join(MITBIH_DIR, record_name)

    # Skip records without signal files
    if record_name in MISSING_SIGNAL_RECORDS:
        logger.info("Skipping %s — no signal file", record_name)
        return None
    if not os.path.isfile(record_path + ".dat"):
        logger.warning("Skipping %s — .dat file missing", record_name)
        return None

    try:
        rec = wfdb.rdrecord(record_path, channels=[0])  # Lead 1 only
        ann = wfdb.rdann(record_path, "atr")
    except Exception as exc:
        logger.warning("Failed to load %s: %s", record_name, exc)
        return None

    fs = rec.fs
    raw = rec.p_signal[:, 0].astype(np.float32)

    # Replace NaN samples (unreadable blocks) with linear interpolation
    nan_mask = np.isnan(raw)
    if nan_mask.any():
        raw[nan_mask] = np.interp(
            np.where(nan_mask)[0],
            np.where(~nan_mask)[0],
            raw[~nan_mask]
        )

    ecg_clean = preprocess_ecg_mitbih(raw, fs=fs)
    sample_labels = build_rhythm_labels(ann, len(ecg_clean))
    windows, win_labels = slice_windows(ecg_clean, sample_labels)

    rows = []
    for i, (win, lbl) in enumerate(zip(windows, win_labels)):
        rr = extract_rr_intervals(win, fs=fs)
        feats = compute_hrv_features(rr)
        if feats is None:
            continue
        feats["record"]   = record_name
        feats["window"]   = i
        feats["label"]    = lbl
        feats["n_beats"]  = len(rr) + 1
        rows.append(feats)

    if not rows:
        logger.info("%s — no usable windows", record_name)
        return None

    df = pd.DataFrame(rows)
    logger.info(
        "%s: %d windows  (AF=%d  non-AF=%d)",
        record_name, len(df),
        int((df["label"] == 1).sum()),
        int((df["label"] == 0).sum()),
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: LOAD MODELS AND EVALUATE
# ─────────────────────────────────────────────────────────────────────────────

def load_trained_models() -> tuple:
    """
    Load the SVM and XGBoost models trained on CACHET-CADB.

    Returns (svm, xgb) joblib objects.  Raises FileNotFoundError with a clear
    message if a model file is missing.
    """
    svm_path = os.path.join(MODELS_DIR, "svm_final.joblib")
    xgb_path = os.path.join(MODELS_DIR, "xgb_final.joblib")

    for p in (svm_path, xgb_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"Model not found: {p}\n"
                "Run the CACHET-CADB pipeline first: python main.py --phases 5 6"
            )

    svm = joblib.load(svm_path)
    xgb = joblib.load(xgb_path)
    logger.info("Loaded SVM from  %s", svm_path)
    logger.info("Loaded XGBoost from %s", xgb_path)
    return svm, xgb


SELECTED_FEATURES = [
    "pNN50", "MCVNN", "CVNN", "ShannonEn",
    "pNN20", "IQRNN", "MadNN", "SD1", "RMSSD", "SDNN"
]


def evaluate_model(
    name: str,
    model,
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """Run predictions and return a dict of performance metrics."""
    y_pred = model.predict(X)

    # Probability of AF (class 1)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        # Sigmoid-normalise SVM decision values to [0,1]
        y_prob = 1.0 / (1.0 + np.exp(-raw))
    else:
        y_prob = y_pred.astype(float)

    acc  = accuracy_score(y, y_pred)
    f1   = f1_score(y, y_pred, zero_division=0)
    auc  = roc_auc_score(y, y_prob) if len(np.unique(y)) > 1 else float("nan")
    sens = recall_score(y, y_pred, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else float("nan")

    logger.info(
        "%s — Acc=%.3f  F1=%.3f  AUC=%.3f  Sen=%.3f  Spe=%.3f",
        name, acc, f1, auc, sens, spec
    )

    return {
        "model":       name,
        "n_windows":   len(y),
        "n_af":        int(y.sum()),
        "n_nonaf":     int((y == 0).sum()),
        "accuracy":    acc,
        "f1":          f1,
        "auc":         auc,
        "sensitivity": sens,
        "specificity": spec,
        "ppv":         ppv,
        "y_true":      y,
        "y_pred":      y_pred,
        "y_prob":      y_prob,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_mitbih(results: list[dict], save_name: str = "mitbih_roc.png") -> str:
    """Overlay ROC curves for both models on MIT-BIH data."""
    fig, ax = plt.subplots(figsize=(7, 5))

    colours = {"SVM": COLOR_NORMAL, "XGBoost": COLOR_AFIB}
    for r in results:
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        ax.plot(fpr, tpr, lw=2, color=colours.get(r["model"], "grey"),
                label=f"{r['model']}  AUC = {r['auc']:.3f}")

    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate  (Sensitivity)", fontsize=11)
    ax.set_title(
        "MIT-BIH AFDB External Validation — ROC Curves\n"
        "(Models trained on CACHET-CADB, tested on MIT-BIH AFDB)",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, save_name)
    fig.savefig(out, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("ROC figure saved → %s", out)
    return out


def plot_confusion_mitbih(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_name: str,
) -> str:
    """Plot and save a normalised confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["non-AF", "AF"]
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format=".2f")
    ax.set_title(
        f"MIT-BIH External Validation — {model_name}\n(row-normalised)",
        fontweight="bold"
    )
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, save_name)
    fig.savefig(out, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", out)
    return out


def plot_class_distribution(feat_df: pd.DataFrame, save_name: str = "mitbih_class_dist.png") -> str:
    """Bar chart of AF vs non-AF window counts per record."""
    grp = feat_df.groupby(["record", "label"]).size().unstack(fill_value=0)
    grp.columns = ["non-AF", "AF"] if 0 in grp.columns else ["AF"]
    grp = grp.sort_index()

    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(grp))
    w = 0.35
    if "non-AF" in grp.columns:
        ax.bar(x - w / 2, grp["non-AF"], w, label="non-AF", color=COLOR_NORMAL, alpha=0.8)
    if "AF" in grp.columns:
        ax.bar(x + w / 2, grp["AF"],     w, label="AF",     color=COLOR_AFIB,   alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(grp.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("10-second Windows")
    ax.set_title("MIT-BIH AFDB — AF vs non-AF Window Count per Record", fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, save_name)
    fig.savefig(out, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Class distribution figure saved → %s", out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_validation_results(results: list[dict], n_records_used: int) -> None:
    """Print the external validation results in a format ready for the thesis."""
    print("\n" + "=" * 72)
    print("EXTERNAL VALIDATION — MIT-BIH ATRIAL FIBRILLATION DATABASE")
    print("=" * 72)
    print(f"\n  Records used   : {n_records_used}")
    print(f"  Windows total  : {results[0]['n_windows']}")
    print(f"  AF windows     : {results[0]['n_af']}")
    print(f"  non-AF windows : {results[0]['n_nonaf']}")
    print()

    header = f"  {'Model':<10}  {'Accuracy':>9}  {'F1':>7}  {'AUC':>7}  {'Sen':>7}  {'Spe':>7}  {'PPV':>7}"
    print(header)
    print("  " + "-" * 60)

    for r in results:
        print(
            f"  {r['model']:<10}  "
            f"{r['accuracy']:>8.3f}   "
            f"{r['f1']:>6.3f}   "
            f"{r['auc']:>6.3f}   "
            f"{r['sensitivity']:>6.3f}   "
            f"{r['specificity']:>6.3f}   "
            f"{r['ppv']:>6.3f}"
        )

    print("\n  Comparison with CACHET-CADB (trained + tested in-domain):")
    print(f"  {'SVM':<10}  {'0.877':>9}  {'0.880':>7}  {'0.932':>7}  {'0.847':>7}  {'0.908':>7}")
    print(f"  {'XGBoost':<10}  {'0.887':>9}  {'0.891':>7}  {'0.923':>7}  {'0.884':>7}  {'0.883':>7}")
    print("\n  Interpretation:")
    print("  If MIT-BIH AUC ≫ CACHET-CADB AUC, the model generalises well to")
    print("  clean hospital ECG but was trained on harder wearable data.")
    print("  If MIT-BIH AUC ≈ CACHET-CADB AUC, the feature set is portable.")
    print("  If MIT-BIH AUC ≪ CACHET-CADB AUC, investigate distribution shift.")
    print("=" * 72)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_mitbih_validation(
    save_features: bool = True,
) -> list[dict]:
    """
    Full external validation pipeline.

    Returns
    -------
    list of result dicts (one per model).
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── 1. Load all records ──────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("MIT-BIH AFDB EXTERNAL VALIDATION")
    print("=" * 72)

    records_path = os.path.join(MITBIH_DIR, "RECORDS")
    if not os.path.isfile(records_path):
        raise FileNotFoundError(
            f"RECORDS file not found: {records_path}\n"
            f"Dataset directory: {MITBIH_DIR}"
        )

    with open(records_path) as f:
        all_records = [line.strip() for line in f if line.strip()]

    print(f"\nRecords found   : {len(all_records)}")
    print(f"Dataset directory: {MITBIH_DIR}\n")

    dfs = []
    n_records_used = 0
    for rec in all_records:
        df = process_record(rec)
        if df is not None and len(df) > 0:
            dfs.append(df)
            n_records_used += 1

    if not dfs:
        raise RuntimeError(
            "No usable windows extracted from MIT-BIH AFDB. "
            "Check that .dat files are present in:\n" + MITBIH_DIR
        )

    feat_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal usable windows : {len(feat_df)}")
    print(f"AF windows           : {int((feat_df['label'] == 1).sum())}")
    print(f"non-AF windows       : {int((feat_df['label'] == 0).sum())}")
    print(f"Records with data    : {n_records_used}/{len(all_records)}")

    # Save features
    if save_features:
        feat_path = os.path.join(FEATURES_DIR, "mitbih_features.csv")
        feat_df.to_csv(feat_path, index=False)
        logger.info("MIT-BIH features saved → %s", feat_path)

    # ── 2. Build feature matrix ──────────────────────────────────────────────
    # Drop rows with any NaN in selected features
    clean = feat_df.dropna(subset=SELECTED_FEATURES).copy()
    print(f"\nWindows after NaN drop: {len(clean)}")

    X = clean[SELECTED_FEATURES].values
    y = clean["label"].values

    if len(np.unique(y)) < 2:
        raise RuntimeError(
            "Only one class present in the extracted windows. "
            "Cannot compute AUC. Check annotation parsing."
        )

    # ── 3. Load models & evaluate ────────────────────────────────────────────
    print("\nLoading trained CACHET-CADB models …")
    svm, xgb = load_trained_models()

    print("Evaluating SVM …")
    res_svm = evaluate_model("SVM", svm, X, y)

    print("Evaluating XGBoost …")
    res_xgb = evaluate_model("XGBoost", xgb, X, y)

    results = [res_svm, res_xgb]

    # ── 4. Print results table ────────────────────────────────────────────────
    print_validation_results(results, n_records_used)

    # ── 5. Save figures ───────────────────────────────────────────────────────
    print("\nGenerating figures …")
    plot_roc_mitbih(results)
    plot_confusion_mitbih(
        res_svm["y_true"], res_svm["y_pred"],
        "SVM", "mitbih_confusion_svm.png"
    )
    plot_confusion_mitbih(
        res_xgb["y_true"], res_xgb["y_pred"],
        "XGBoost", "mitbih_confusion_xgb.png"
    )
    plot_class_distribution(feat_df)

    print(f"\nFigures saved to: {FIGURES_DIR}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    run_mitbih_validation()
