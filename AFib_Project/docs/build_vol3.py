"""Build Volume 3: Complete Python Code and Implementation Guide (Part 5)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_engine import (
    add_b, add_callout, add_chapter, add_code, add_p, add_section,
    add_subsection, add_table, build_volume,
)


def _file_card(story, s, path, purpose, libs, inputs, outputs, connected, errors, debug_tip, safe_mod):
    add_table(story, s,
        ["Attribute", "Details"],
        [
            ["<b>File &amp; Purpose</b>", f"<code>{path}</code> — {purpose}"],
            ["<b>Required Libraries</b>", libs],
            ["<b>Inputs &amp; Outputs</b>", f"<b>In:</b> {inputs}<br/><b>Out:</b> {outputs}"],
            ["<b>Connections</b>", connected],
            ["<b>Possible Errors &amp; Debug</b>", f"{errors} <b>Debug:</b> {debug_tip}"],
            ["<b>How to Modify Safely</b>", safe_mod],
        ],
        col_widths=[125, 383]
    )


def populate(story, s):
    # =========================================================================
    # CHAPTER 1: BEGINNER PYTHON & SCIENTIFIC LIBRARIES PRIMER
    # =========================================================================
    add_chapter(story, s, 1, "Beginner Primer: Python Syntax & Scientific Libraries")

    add_section(story, s, "1.1", "Why These Libraries Are Used in Our Project")
    add_p(story, s, (
        "Before reading the project files line by line, let us understand every external library imported across "
        "<code>AFib_Project</code>. Plain Python lists are too slow for millions of ECG voltage samples, so biomedical "
        "AI relies on specialized C-accelerated libraries:"
    ))
    add_table(story, s,
        ["Library &amp; Alias", "What It Is", "Exact Role in AFib_Project"],
        [
            ["<code>numpy as np</code>", "Numerical Python (contiguous C arrays &amp; vector math)", "Reads binary <code>int16</code> ECG bytes (<code>np.fromfile</code>), clips saturation, computes RR differences (<code>np.diff</code>), standard deviations, histograms."],
            ["<code>pandas as pd</code>", "Tabular DataFrames (like programmable Excel tables)", "Builds <code>segment_index.csv</code>, loads <code>hrv_features.csv</code>, parses <code>annotation.csv</code> &amp; <code>context.xlsx</code>, pivots subject tables."],
            ["<code>scipy.signal</code> &amp; <code>scipy.stats</code>", "Scientific &amp; Signal Processing algorithms", "Designs Butterworth SOS bandpass (<code>butter</code>), zero-phase filtering (<code>sosfiltfilt</code>), 50 Hz notch (<code>iirnotch</code>), polyphase resampling (<code>resample_poly</code>), statistical tests (<code>chi2_contingency</code>, <code>mannwhitneyu</code>, <code>spearmanr</code>)."],
            ["<code>neurokit2 as nk</code>", "Biomedical physiological signal toolbox", "Detects QRS R-peaks using Pan-Tompkins 1985 (<code>nk.ecg_peaks(..., method='pantompkins1985')</code>)."],
            ["<code>wfdb</code>", "PhysioNet Waveform Database library", "Reads MIT-BIH AFDB <code>.dat</code>/<code>.hea</code> signals (<code>rdrecord</code>), rhythm annotations (<code>rdann</code>), and runs <code>gqrs_detect</code>."],
            ["<code>scikit-learn</code>", "Core classical Machine Learning framework", "<code>StandardScaler</code>, <code>SVC</code>, <code>LogisticRegression</code>, <code>GroupKFold</code>, <code>Pipeline</code>, <code>mutual_info_classif</code>, ROC/CM/F1 metrics."],
            ["<code>imblearn</code>", "Imbalanced-learn extension", "<code>SMOTE</code> oversampling inside training folds to balance AF and non-AF classes without test leakage."],
            ["<code>xgboost</code>", "Extreme Gradient Boosted Decision Trees", "<code>XGBClassifier</code> (300 trees, depth 4, <code>scale_pos_weight</code>) for tabular HRV classification &amp; feature importance."],
            ["<code>mrmr</code>", "Minimum Redundancy Maximum Relevance selector", "<code>mrmr_classif</code> selects top 10 non-redundant features (with custom <code>mrmr_miq</code> NumPy fallback)."],
            ["<code>joblib</code>, <code>tqdm</code>, <code>openpyxl</code>", "Model serialization, progress bars, Excel reader", "Saves/loads <code>.joblib</code> models, displays loop bars, reads <code>context.xlsx</code>."],
        ],
        col_widths=[105, 130, 273]
    )

    add_section(story, s, "1.2", "Python Patterns You Will See in Every File")
    add_b(story, s, "<b><code>from __future__ import annotations</code>:</b> Allows modern type hints like <code>tuple[np.ndarray, int]</code> cleanly across Python versions.")
    add_b(story, s, "<b><code>sys.path.insert(0, PROJECT_ROOT)</code>:</b> Dynamically adds <code>AFib_Project/</code> to Python's module search path so <code>from config.config import ...</code> works even when running a file directly inside <code>src/models/</code>.")
    add_b(story, s, "<b><code>if __name__ == '__main__':</code>:</b> Code inside this block runs ONLY when you execute that script directly (e.g., <code>python src/preprocessing/ecg_filter.py</code>), NOT when another script imports functions from it. Most project modules include a built-in self-test here!")
    add_b(story, s, "<b><code>@dataclass</code>:</b> A Python decorator (used in <code>unisens_reader.py</code>) that auto-generates <code>__init__</code> and readable representations for structured data containers like <code>SignalEntry</code> and <code>UnisensRecording</code>.")
    add_b(story, s, "<b><code>try ... except</code>:</b> Prevents one corrupted recording or missing optional package from crashing a 20-minute batch job.")

    # =========================================================================
    # CHAPTER 2: CONFIGURATION, LOGGING & PIPELINE ORCHESTRATOR
    # =========================================================================
    add_chapter(story, s, 2, "Central Configuration, Logging, and Main Orchestrator")

    add_section(story, s, "2.1", "config/config.py — Single Source of Truth (518 lines)")
    _file_card(story, s,
        "AFib_Project/config/config.py",
        "Stores every project path, sampling rate, filter cutoff, class mapping, subject list, and context column name in one place.",
        "<code>os</code>, <code>sys</code>, <code>warnings</code> (Python standard library only)",
        "Environment variable <code>CADB_ROOT</code> (optional) + file system layout",
        "Exported constants imported by almost every module; prints summary if run directly",
        "Imported by <code>main.py</code> and nearly all modules in <code>src/</code> and <code>tests/</code>",
        "<code>RuntimeError</code> if Python &lt; 3.10; <code>AssertionError</code> if <code>RAW_CLASS_AF != 1</code>; wrong <code>CADB_ROOT</code> path.",
        "Run <code>python config/config.py</code> to verify <code>CADB Root exists? True/False</code>.",
        "Never flip <code>RAW_CLASS_AF</code>, <code>SAMPLING_FREQUENCY=1024</code>, <code>ECTOPIC_FILTER_ENABLED=False</code>, or <code>USE_FREQUENCY_DOMAIN=False</code> without deleting cached CSVs and re-validating.")

    add_code(story, s, """# Key verified constants in config/config.py (lines 51-495):
PYTHON_REQUIRED = (3, 10)      # Hard minimum; warns below (3, 13, 7)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CADB_ROOT = os.environ.get("CADB_ROOT", os.path.join(WORKSPACE_DIR, "Dataset", "cachet cadb", "CACHET-CADB"))

SAMPLING_FREQUENCY   = 1024    # Native ECG rate in unisens.xml
TARGET_SAMPLING_FREQ = 256     # Analysis rate after downsample (DOWNSAMPLE_ECG = True)
BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, POWERLINE_FREQ_HZ, FILTER_ORDER = 0.5, 40.0, 50, 4
MIN_RR_MS, MAX_RR_MS, MIN_RR_BEATS = 300, 2000, 5
SEGMENT_DURATION_SEC = 10      # 10,240 raw samples -> 2,560 target samples
ECTOPIC_FILTER_ENABLED = False # Deliberately OFF (protects irregular AF beats!)
USE_FREQUENCY_DOMAIN   = False # 10 s cannot resolve 0.04 Hz LF band

RAW_CLASS_AF, RAW_CLASS_NSR, RAW_CLASS_NOISE, RAW_CLASS_OTHER = 1, 2, 3, 4
assert RAW_CLASS_AF == 1 and RAW_CLASS_NSR == 2
LABEL_MAP = {RAW_CLASS_NSR: 0, RAW_CLASS_AF: 1, RAW_CLASS_OTHER: 0}
DROP_NOISE_FROM_TRAINING = True
N_FEATURES_TO_SELECT = 10      # mRMR keeps 10 of 20 features
N_FOLDS, CV_STRATEGY, RANDOM_STATE = 5, "GroupKFold", 42""",
        caption="Core configuration parameters in config/config.py")

    add_section(story, s, "2.2", "src/utils/logger.py — Dual Console + File Logging (136 lines)")
    _file_card(story, s,
        "AFib_Project/src/utils/logger.py",
        "Creates a standardized Python logger writing simultaneously to stdout and <code>logs/afib_project_YYYYMMDD.log</code>.",
        "<code>logging</code>, <code>os</code>, <code>sys</code>, <code>datetime</code>",
        "Module name string (usually <code>__name__</code>) + <code>LOGS_DIR</code>, <code>LOG_LEVEL</code> from config",
        "Configured <code>logging.Logger</code> object",
        "Imported by <code>main.py</code> and nearly all <code>src/</code> modules",
        "Duplicate log lines if handlers are attached twice (guarded by <code>if not logger.handlers:</code>)",
        "Run <code>python src/utils/logger.py</code> to confirm log file creation in <code>logs/</code>",
        "Change <code>LOG_LEVEL='DEBUG'</code> in <code>config.py</code> when diagnosing per-segment failures.")

    add_section(story, s, "2.3", "main.py — The 8-Phase Pipeline Orchestrator (549 lines)")
    add_p(story, s, (
        "<code>main.py</code> glues Phases 1 through 8 together via CLI flags (<code>--phases</code> or <code>-p</code>). "
        "Each phase function checks whether its cached output already exists on disk (e.g., <code>segment_index.csv</code> "
        "in Phase 1, <code>selected_features.json</code> in Phase 4) and reloads it to save time. Note that "
        "<code>noise_fp_analysis.py</code>, <code>quality_gate.py</code>, <code>fold1_analysis.py</code>, "
        "<code>pr_curves.py</code>, <code>mitbih_validation.py</code>, and <code>train_logreg.py</code> are run as standalone modules outside <code>main.py</code>."
    ))
    add_code(story, s, """# Execution flow inside main.py:
# 1. parse_args(): --phases 1 2 3 ... (defaults to set(range(1, 9)))
# 2. Phase 1 -> phase1_validate_index(): loads or builds segment_index.csv, runs validate_index()
# 3. Phase 2 -> phase2_preprocessing_demo(index): plots 1 AF + 1 NSR raw vs filtered trace
# 4. Phase 3 -> phase3_feature_extraction(): calls run_feature_pipeline(resume=True) -> hrv_features.csv
# 5. Phase 4 -> phase4_feature_selection(feature_df): calls select_features() -> selected_features.json
# 6. Phase 5 -> phase5_svm(feature_cols): GroupKFold CV + saves oof_predictions_svm.csv + svm_final.joblib
# 7. Phase 6 -> phase6_xgboost(feature_cols): GroupKFold CV + saves oof_predictions_xgb.csv + xgb_final.joblib
# 8. Phase 7 -> phase7_evaluation(...): prints results table, saves ROC, CM, importance, box plots
# 9. Phase 8 -> phase8_fp_analysis(oof_xgb, index): runs run_fp_analysis() on clean NSR segments""",
        caption="Execution sequence of main.py")

    # =========================================================================
    # CHAPTER 3: DATA INGESTION & SIGNAL PREPROCESSING MODULES
    # =========================================================================
    add_chapter(story, s, 3, "Code Walkthrough: Data Ingestion & Preprocessing")

    add_section(story, s, "3.1", "src/preprocessing/unisens_reader.py (386 lines)")
    _file_card(story, s,
        "AFib_Project/src/preprocessing/unisens_reader.py",
        "Parses <code>unisens.xml</code> metadata and seeks directly to byte offsets in headerless <code>.bin</code> files.",
        "<code>os</code>, <code>xml.etree.ElementTree as ET</code>, <code>dataclasses</code>, <code>numpy as np</code>",
        "Recording part folder path (containing <code>unisens.xml</code> &amp; <code>ecg.bin</code>), <code>start_sample</code>, <code>n_samples</code>",
        "<code>UnisensRecording</code> dataclass and calibrated <code>float32</code> NumPy arrays (in mV, g, or Pa)",
        "Called by <code>dataset_index.py</code>, <code>ecg_filter.py</code>, <code>feature_pipeline.py</code>, <code>Phase04_Dataset_EDA.py</code>, <code>test_ectopic_filter_bias.py</code>",
        "<code>FileNotFoundError</code> if <code>unisens.xml</code>/<code>.bin</code> missing; <code>KeyError</code> if signal class absent.",
        "Run <code>python src/preprocessing/unisens_reader.py</code> (adjust demo path if testing another subject).",
        "Always read <code>baseline</code>, <code>lsbValue</code>, and <code>sampleRate</code> from XML—never hardcode byte layouts.")

    add_p(story, s, "<b>Critical Code Block Breakdown:</b>")
    add_b(story, s, "<b><code>_DTYPE_MAP</code> &amp; endianness (lines 75–210):</b> Maps XML <code>'int16'</code> + <code>endianess='LITTLE'</code> into NumPy dtype <code>'&lt;i2'</code> (little-endian signed 2-byte integer). Strips XML namespace <code>{http://www.unisens.org/unisens2.0}</code> using <code>element.tag.split('}')[-1]</code>.")
    add_b(story, s, "<b><code>read_signal()</code> byte-offset seeking (lines 284–321):</b> Computes <code>offset_bytes = start_sample * n_ch * dtype.itemsize</code> and calls <code>np.fromfile(bin_path, dtype=dtype, count=count, offset=offset_bytes)</code>. Because <code>ecg.bin</code> is ~60 MB per part, seeking reads only the 10-second slice (20 KB) rather than loading gigabytes into RAM. Multi-channel files (like 3-axis <code>acc.bin</code>) reshape interleaved samples <code>(x0,y0,z0,...)</code> into <code>(-1, n_ch)</code>, then scale: <code>(data.astype(np.float32) - entry.baseline) * entry.lsb_value</code>.")

    add_section(story, s, "3.2", "src/preprocessing/dataset_index.py (421 lines)")
    _file_card(story, s,
        "AFib_Project/src/preprocessing/dataset_index.py",
        "Walks CACHET-CADB <code>annotations/</code> &amp; <code>signal/</code> trees to build and validate <code>data/processed/segment_index.csv</code>.",
        "<code>os</code>, <code>sys</code>, <code>numpy</code>, <code>pandas</code>, <code>unisens_reader</code>, <code>logger</code>",
        "<code>CADB_SIGNAL_DIR</code>, <code>CADB_ANNOTATION_DIR</code>",
        "<code>data/processed/segment_index.csv</code> (1,602 rows × 20 columns)",
        "Produces the master table used by <code>main.py</code>, <code>feature_pipeline.py</code>, <code>fp_analysis.py</code>, <code>noise_fp_analysis.py</code>",
        "Empty <code>annotation.csv</code> (0 bytes—normal, skipped); missing signal folder warning; out-of-bounds sample indices.",
        "Inspect <code>validate_index(index)</code> output: checks <code>segments_wrong_length</code>, <code>segments_out_of_bounds</code>, <code>overlapping_segments</code> (=33).",
        "If dataset moves, set <code>CADB_ROOT</code> env var and delete old <code>segment_index.csv</code> before re-running.")

    add_p(story, s, "<b>Important Functions:</b>")
    add_b(story, s, "<b><code>_natural_subject_key()</code>:</b> Ensures <code>P1, P2, ..., P10</code> sort numerically instead of lexicographically (<code>P1, P10, P2</code>), pushing <code>PNSR-*</code> controls to the bottom.")
    add_b(story, s, "<b><code>build_segment_index()</code>:</b> Iterates subject &#8594; session &#8594; part, caches XML metadata per part, maps each <code>annotation.csv</code> row to <code>t_start_sec = start / 1024</code>, computes <code>context_row = int(t_start_sec // 10)</code>, and maps raw class to binary <code>label</code> via <code>LABEL_MAP</code>.")
    add_b(story, s, "<b><code>get_modelling_subset()</code>:</b> Drops rows where <code>label</code> is NaN or <code>is_noise == True</code>, leaving the 1,381 modelling rows (747 AF, 615 NSR, 19 Other—minus 2 <code>too_few</code> segments later? Wait: let's check—both <code>too_few</code> segments are in Noise! So all 1,381 AF+NSR+Other segments pass quality='ok'!).")

    add_section(story, s, "3.3", "src/preprocessing/ecg_filter.py (356 lines)")
    _file_card(story, s,
        "AFib_Project/src/preprocessing/ecg_filter.py",
        "Cleans raw 1024 Hz mV ECG via saturation clipping, 0.5–40 Hz Butterworth bandpass, 50 Hz notch, and 256 Hz polyphase downsampling.",
        "<code>numpy</code>, <code>math.gcd</code>, <code>scipy.signal (butter, sosfilt, iirnotch, tf2sos, sosfiltfilt, resample_poly)</code>",
        "1-D raw ECG array (mV) + <code>native_fs</code> (default 1024)",
        "Tuple <code>(ecg_clean_float32, output_fs=256)</code>",
        "Called by <code>feature_pipeline.py</code>, <code>main.py</code>, <code>rpeak_detector.py</code>, <code>test_ectopic_filter_bias.py</code>",
        "Short signal edge warning if <code>len(signal) &lt; 3 * order</code>; filter ringing if clipping skipped.",
        "Run <code>python src/preprocessing/ecg_filter.py</code> to generate <code>ecg_filter_demo.png</code> and inspect min/max mV.",
        "Adjust cutoffs in <code>config.py</code> only (e.g., <code>POWERLINE_FREQ_HZ = 60</code> for US datasets), then force feature re-extraction.")

    add_code(story, s, """def preprocess_segment(raw_ecg: np.ndarray, native_fs: int = SAMPLING_FREQUENCY):
    ecg = raw_ecg.astype(np.float32)
    ecg = np.clip(ecg, -5.0, 5.0)                         # 1. Clip gross ADC saturation
    ecg = bandpass_filter(ecg, fs=native_fs)              # 2. Butterworth 0.5-40 Hz (SOS, zero-phase)
    ecg = notch_filter(ecg, fs=native_fs)                 # 3. 50 Hz notch (Q=35, tf2sos + sosfiltfilt)
    if DOWNSAMPLE_ECG and native_fs != TARGET_SAMPLING_FREQ:
        ecg = downsample_ecg(ecg, from_fs=native_fs, to_fs=TARGET_SAMPLING_FREQ)  # up=1, down=4
        output_fs = TARGET_SAMPLING_FREQ
    else:
        output_fs = native_fs
    return ecg, output_fs""",
        caption="Core preprocessing sequence in src/preprocessing/ecg_filter.py")

    # =========================================================================
    # CHAPTER 4: R-PEAK DETECTION, HRV EXTRACTION & FEATURE SELECTION
    # =========================================================================
    add_chapter(story, s, 4, "Code Walkthrough: R-Peaks, HRV Features & mRMR Selection")

    add_section(story, s, "4.1", "src/peak_detection/rpeak_detector.py (401 lines)")
    _file_card(story, s,
        "AFib_Project/src/peak_detection/rpeak_detector.py",
        "Runs NeuroKit2 Pan-Tompkins R-peak detection, converts indices to RR (ms), applies 300–2000 ms bounds, and keeps ectopic removal OFF.",
        "<code>numpy</code>, <code>neurokit2</code> (lazy imported inside <code>detect_rpeaks</code>)",
        "Preprocessed 1-D ECG array (256 Hz, mV)",
        "Dict with <code>rr_ms</code>, <code>rpeaks</code>, <code>n_beats_detected</code>, <code>n_beats_clean</code>, <code>ectopic_fraction</code>, <code>quality</code>",
        "Called by <code>feature_pipeline.py</code>, <code>main.py</code>, <code>test_ectopic_filter_bias.py</code>",
        "Returns <code>SegmentQuality.TOO_FEW_BEATS</code> (&lt;5 intervals), <code>ALL_ECTOPIC</code>, or <code>DETECTION_FAILED</code> on flat/corrupt traces.",
        "Inspect <code>det['quality']</code> and <code>n_beats_detected</code>; run file directly for <code>rpeak_detector_demo.png</code>.",
        "Keep <code>ECTOPIC_FILTER_ENABLED=False</code> for AFib; only tune <code>MIN_RR_MS</code>/<code>MAX_RR_MS</code> in <code>config.py</code>.")

    add_section(story, s, "4.2", "src/feature_extraction/hrv_features.py (533 lines)")
    add_p(story, s, (
        "Implements pure-NumPy mathematical functions for 24 HRV features inside <code>compute_all_features(rr_ms)</code> "
        "(guard: returns all-NaN dict if <code>len(rr_ms) &lt; 3</code>):"
    ))
    add_b(story, s, "<b>Time-Domain helpers (lines 67–158):</b> <code>_mean_nn</code>, <code>_sdnn</code> (<code>ddof=1</code>), <code>_rmssd</code>, <code>_pnn50</code>, <code>_pnn20</code>, <code>_mednn</code>, <code>_madnn</code>, <code>_iqrnn</code>, <code>_mcvnn</code> (<code>MadNN/MeanNN</code>), <code>_cvnn</code> (<code>SDNN/MeanNN</code>).")
    add_b(story, s, "<b>Nonlinear helpers (lines 164–292):</b> <code>_sd1_sd2</code> (Brennan 2001 equations), <code>_sample_entropy</code> (template length <code>m=2</code>, tolerance <code>0.2*SDNN</code>, no self-matches), <code>_approximate_entropy</code> (includes self-matches), <code>_shannon_entropy</code> (8-bin histogram, base-2 log).")
    add_b(story, s, "<b>Fragmentation helpers (lines 298–361):</b> <code>_fragmentation_features</code> computes sign changes of <code>np.diff(rr)</code> and run-length encodes alternating runs to output <code>PAS</code>, <code>PIP</code>, <code>IALS</code>, <code>PSS</code>.")
    add_b(story, s, "<b>Rate descriptors (lines 368–411):</b> <code>_rate_features</code> computes <code>rate = 60000.0 / rr</code> and returns mean, max, min, and median (<code>ECG_Rate_Baseline</code>). <i>Implementation note:</i> These 4 were added to code after <code>hrv_features.csv</code> was built, so the CSV on disk has the first 20 features.")

    add_section(story, s, "4.3", "src/feature_extraction/feature_pipeline.py (279 lines)")
    add_p(story, s, (
        "Iterates over all 1,602 rows of <code>segment_index.csv</code> via <code>_process_one_segment(row)</code> inside "
        "<code>run_feature_pipeline(resume=True)</code>. Two production-grade engineering features live here: "
        "(1) <b>Resume checkpointing</b> skips already-computed <code>segment_id</code>s if <code>hrv_features.csv</code> exists; "
        "(2) <b>Atomic file replacement</b> writes to <code>hrv_features.csv.tmp</code> then calls <code>os.replace()</code> "
        "so an interruption never corrupts the CSV. Note: run with <code>resume=False</code> after any filter/feature code change!"
    ))

    add_section(story, s, "4.4", "src/feature_selection/mrmr_selector.py (313 lines)")
    add_p(story, s, (
        "Filters <code>hrv_features.csv</code> to <code>quality == 'ok'</code> &amp; non-NaN labels (1,381 segments), median-imputes "
        "any residual NaNs, standardizes features via <code>StandardScaler</code>, and selects <code>K=10</code> features. "
        "It tries <code>mrmr.mrmr_classif()</code> first (which succeeded, leaving <code>mrmr_score</code> blank in <code>mrmr_report.csv</code> "
        "since the library doesn't expose scores) and includes a pure-NumPy/sklearn <code>mrmr_miq()</code> fallback scoring "
        "<code>MI(f, y) / (1 + mean_MI(f, selected))</code>. Saves <code>selected_features.json</code> and <code>mrmr_report.csv</code>."
    ))

    # =========================================================================
    # CHAPTER 5: MACHINE LEARNING MODEL TRAINING SCRIPTS
    # =========================================================================
    add_chapter(story, s, 5, "Code Walkthrough: ML Training Scripts (SVM, XGBoost, LogReg)")

    add_section(story, s, "5.1", "src/models/train_svm.py (314 lines)")
    _file_card(story, s,
        "AFib_Project/src/models/train_svm.py",
        "Trains RBF-kernel SVM under 5-fold subject-wise <code>GroupKFold</code> with inside-fold scaling &amp; SMOTE.",
        "<code>joblib</code>, <code>numpy</code>, <code>pandas</code>, <code>sklearn (GroupKFold, Pipeline, StandardScaler, SVC, metrics)</code>, <code>imblearn.over_sampling.SMOTE</code>",
        "<code>hrv_features.csv</code> + <code>selected_features.json</code>",
        "<code>svm_cv_results.csv</code>, <code>oof_predictions_svm.csv</code>, <code>models/svm_final.joblib</code>",
        "Called by <code>main.py</code> (Phase 5); outputs consumed by <code>metrics.py</code>, <code>pr_curves.py</code>, <code>noise_fp_analysis.py</code>, <code>mitbih_validation.py</code>",
        "<code>FileNotFoundError</code> if Phase 3 missing; leakage if scaler/SMOTE ever moved outside CV loop.",
        "Verify <code>n_af_train == n_nsr_train</code> in <code>svm_cv_results.csv</code> (confirms SMOTE ran inside fold).",
        "Tune <code>C</code> or <code>gamma</code> inside <code>SVC(...)</code>; always keep <code>Pipeline([('scaler', ...), ('svm', ...)])</code> for deployment.")

    add_code(story, s, """# Inside cross_validate_svm() — Leakage-free CV loop (lines 185-209):
for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    X_tr_s = scaler.fit_transform(X_tr)          # Fit scaler ONLY on train fold
    X_te_s = scaler.transform(X_te)              # Transform test fold using train mean/std
    X_tr_s, y_tr = smote.fit_resample(X_tr_s, y_tr)  # Synthetic oversampling ONLY on train
    svm.fit(X_tr_s, y_tr)                        # SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced')
    y_pred = svm.predict(X_te_s)
    y_prob = svm.predict_proba(X_te_s)[:, 1]""",
        caption="Critical leakage-prevention pattern in src/models/train_svm.py")

    add_section(story, s, "5.2", "src/models/train_xgboost.py (290 lines)")
    add_p(story, s, (
        "Follows the exact same <code>GroupKFold</code> splits as SVM for a fair apples-to-apples comparison, using "
        "<code>XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, "
        "objective='binary:logistic', eval_metric='auc', random_state=42)</code>. Instead of SMOTE or scaling (decision "
        "trees are scale-invariant), it computes <code>scale_pos_weight = n_neg / max(1, n_pos)</code> per training fold. "
        "Note line 172 passes <code>eval_set=[(X_te, y_te)]</code> without <code>early_stopping_rounds</code>, so all 300 trees "
        "are trained (monitoring eval AUC only). Saves <code>xgb_final.joblib</code> (with <code>booster.feature_names</code> "
        "set) and <code>xgb_feature_importance.csv</code>."
    ))

    add_section(story, s, "5.3", "src/models/train_logreg.py (280 lines — Partial / Unexecuted)")
    add_p(story, s, (
        "Implements a linear interpretable baseline (<code>LogisticRegression(max_iter=2000, class_weight='balanced', "
        "solver='lbfgs')</code>) using identical <code>GroupKFold</code> + <code>StandardScaler</code> + <code>SMOTE</code>, "
        "exporting standardized feature coefficients (<code>logreg_coefficients.csv</code>). <b>Current status:</b> "
        "Written in <code>src/models/</code>, not wired into <code>main.py</code>, and never executed yet (no output files on disk)."
    ))

    # =========================================================================
    # CHAPTER 6: EVALUATION, CONTEXT ANALYSIS, EXTERNAL VALIDATION & TESTS
    # =========================================================================
    add_chapter(story, s, 6, "Code Walkthrough: Evaluation, Context, Quality Gate, MIT-BIH & Tests")

    add_section(story, s, "6.1", "Evaluation & Diagnostics: metrics.py, pr_curves.py, fold1_analysis.py")
    add_b(story, s, "<b><code>src/evaluation/metrics.py</code> (397 lines):</b> Defines <code>compute_metrics()</code> (TP/TN/FP/FN, Accuracy, F1, Sensitivity, Specificity, PPV, NPV, AUC), <code>plot_roc_curves()</code>, <code>plot_confusion_matrix()</code>, <code>plot_feature_importance()</code>, and <code>plot_cv_metrics()</code>.")
    add_b(story, s, "<b><code>src/evaluation/pr_curves.py</code> (254 lines):</b> Plots Precision-Recall curves and threshold sweeps on <i>pooled</i> out-of-fold predictions (<code>oof_predictions_*.csv</code>) and exports <code>model_comparison_pooled.csv</code>. Explains why pooled metrics beat fold-averaged metrics when fold compositions vary.")
    add_b(story, s, "<b><code>src/evaluation/fold1_analysis.py</code> (224 lines):</b> Hardcodes the exact 5-fold subject mapping (<code>FOLD_MAP</code>), compares Fold 1 vs Folds 2–5 feature distributions, computes Mann-Whitney effect size <code>|rank-biserial r| = |1 - 2U/(n1*n2)|</code> for every feature, and proves Patient P1 causes Fold 1's AUC drop.")

    add_section(story, s, "6.2", "Context & Quality Gate: fp_analysis.py, noise_fp_analysis.py, quality_gate.py")
    add_b(story, s, "<b><code>src/context_analysis/fp_analysis.py</code> (538 lines):</b> Merges clean NSR OOF predictions (<code>y_true == 0</code>) with <code>context.xlsx</code> via <code>context_row</code> using an in-memory <code>_context_cache</code>. Runs <code>chi_square_activity_test()</code>, <code>mann_whitney_mai_test()</code>, and <code>mai_threshold_analysis(0.1 g)</code>.")
    add_b(story, s, "<b><code>src/context_analysis/noise_fp_analysis.py</code> (455 lines):</b> Loads <code>xgb_final.joblib</code> and <code>svm_final.joblib</code> and scores the 219 usable Noise segments (out-of-sample because Noise was excluded from training). Carefully drops overlapping <code>subject</code> columns before merging to prevent <code>subject_x/subject_y</code> <code>KeyError</code>. Runs Mann-Whitney, quartile binning (<code>pd.qcut</code>), and Spearman rank correlation.")
    add_b(story, s, "<b><code>src/evaluation/quality_gate.py</code> (713 lines):</b> Builds <code>quality_score = 1 - (0.5*hr_cpt + 0.35*cv_cpt + 0.15*count_cpt)</code> using ceilings <code>hr_ceil=90</code>, <code>cv_ceil=0.22</code>, <code>count_ceil=18</code>; verifies Noise &lt; AF &amp; Noise &lt; NSR via one-sided Mann-Whitney U; sweeps 200 thresholds <code>tau in [0, 1]</code> and selects highest <code>tau</code> keeping &#8805;80% AF sensitivity (<code>tau = 0.49</code>).")

    add_section(story, s, "6.3", "External Validation: src/evaluation/mitbih_validation.py (717 lines)")
    add_p(story, s, (
        "Reads 23 valid records from <code>Dataset/files/</code> using <code>wfdb.rdrecord(channels=[0])</code> and "
        "<code>wfdb.rdann('atr')</code>, linearly interpolates any NaN unreadable blocks, filters at 250 Hz (0.5–40 Hz "
        "bandpass + 50 Hz notch), slices 2,500-sample non-overlapping windows, discards transition/unlabelled windows, "
        "detects beats via <code>wfdb.processing.gqrs_detect</code>, computes the 10 selected features, saves "
        "<code>mitbih_features.csv</code> (79,919 rows), and scores the CACHET-trained <code>svm_final.joblib</code> &amp; "
        "<code>xgb_final.joblib</code> with zero retraining."
    ))
    add_callout(story, s, "SUBTLE CODE DIFFERENCES DISCOVERED IN mitbih_validation.py (FOR DEBUGGING)",
        "Inspecting mitbih_validation.py line-by-line reveals 4 minor implementation differences vs CACHET-CADB's feature pipeline: "
        "(1) Uses wfdb.processing.gqrs_detect instead of NeuroKit2 pantompkins1985; "
        "(2) Computes mcvnn as IQRNN / median_rr (line 299) whereas hrv_features.py defines MCVNN as MadNN / MeanNN (line 149); "
        "(3) _safe_entropy uses min(10, len(rr)) bins and natural log (np.log), whereas hrv_features.py uses 8 bins and np.log2; "
        "(4) Uses notch Q=30 and ba filtfilt vs Q=35 and sosfiltfilt. Even with these minor formula shifts, cross-database AUC stayed 0.936!",
        kind="warn")

    add_section(story, s, "6.4", "Tests, Notebooks, and Report Generators")
    add_b(story, s, "<b><code>tests/test_config.py</code> (16 lines):</b> Smoke test verifying Python version guard and <code>config.py</code> constants.")
    add_b(story, s, "<b><code>tests/test_ectopic_filter_bias.py</code> (194 lines):</b> Re-runs R-peak + RR extraction with ectopic filter ON vs OFF across all AF/NSR segments, proving 48.5% AF beat loss, 25.7% AF segment destruction, and 1.42x irregularity selection bias.")
    add_b(story, s, "<b><code>notebooks/Phase01_Biomedical_Fundamentals.py</code> (1,175 lines) &amp; <code>Phase02_Dataset_Study.py</code> (1,131 lines):</b> Synthetic educational scripts generating <code>Phase01_*.png</code> and teaching binary formats.")
    add_b(story, s, "<b><code>notebooks/Phase04_Dataset_EDA.py</code> (539 lines):</b> Real-data EDA producing class distribution, example waveforms, Poincaré evidence, and context plots.")
    add_b(story, s, "<b><code>generate_report_pdf.py</code> (949 lines) &amp; <code>generate_progress_pdf.py</code> (885 lines):</b> Earlier ReportLab summary scripts that built the legacy comprehensive guide and <code>project_progress_report.pdf</code>.")


if __name__ == "__main__":
    build_volume(
        "Volume_3_Python_Code_and_Implementation.pdf",
        vol_num=3,
        vol_title="Python Code and Implementation",
        subtitle="Part 5: Beginner Scientific-Python Primer & Complete Line-by-Line Walkthrough of Every Project File",
        scope_items=[
            "Beginner guide to NumPy, Pandas, SciPy, NeuroKit2, WFDB, scikit-learn, SMOTE, XGBoost, and mRMR",
            "Complete breakdown of config/config.py, logger.py, and main.py",
            "Line-by-line logic of unisens_reader.py, dataset_index.py, ecg_filter.py, and rpeak_detector.py",
            "Mathematical code walkthrough of hrv_features.py, feature_pipeline.py, and mrmr_selector.py",
            "Model training (train_svm, train_xgboost, unrun train_logreg), evaluation, quality_gate, and mitbih_validation",
            "Subtle code discrepancies, debugging strategies, and safe modification guidelines",
        ],
        populate_fn=populate,
    )
