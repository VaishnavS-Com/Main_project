"""Build Volume 2: Development Phases, Dataset Understanding, and ECG Signal Processing."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_engine import (
    DIAG_DIR, FIG_DIR, add_b, add_callout, add_chapter, add_code,
    add_equation, add_figure, add_p, add_section, add_subsection, add_table,
    build_volume,
)


def populate(story, s):
    # =========================================================================
    # CHAPTER 1: COMPLETE PROJECT DEVELOPMENT PHASES (PART 2)
    # =========================================================================
    add_chapter(story, s, 1, "Complete Project Development Phases & Chronological Timeline")

    add_section(story, s, "1.1", "How the Project Actually Evolved (Evidence from Files & Logs)")
    add_p(story, s, (
        "By inspecting the repository structure, timestamps in <code>CONTINUE_HERE.md</code>, git commit history, "
        "<code>notebooks/</code>, <code>src/</code>, <code>tests/</code>, and <code>data/features/</code>, we can "
        "reconstruct the exact chronological development of this project—separating <b>Completed</b> work, "
        "<b>Partially Completed</b> items, and <b>Planned / Future</b> ideas."
    ))

    add_table(story, s,
        ["Stage", "Phase Name", "Core Files", "Key Output Generated", "Status"],
        [
            ["<b>Phase 0</b>", "Literature Review &amp; Fundamentals", "<code>references/</code>, <code>Phase01_Biomedical_Fundamentals.py</code>, <code>Phase02_Dataset_Study.py</code>", "<code>Phase01_ECG_Fundamentals.png</code>, <code>Phase01_Sampling.png</code>, Zeroth/Second Review PPT/PDFs", "<b>Completed</b>"],
            ["<b>Phase 1</b>", "Dataset Ingestion &amp; Indexing", "<code>config/config.py</code>, <code>unisens_reader.py</code>, <code>dataset_index.py</code>, <code>Phase04_Dataset_EDA.py</code>", "<code>data/processed/segment_index.csv</code> (1,602 rows, 23 subjects), EDA figures", "<b>Completed</b>"],
            ["<b>Phase 2</b>", "ECG Signal Preprocessing", "<code>src/preprocessing/ecg_filter.py</code>, <code>main.py (phase 2)</code>", "<code>phase2_preprocessing_demo.png</code>, clean 256 Hz filter pipeline", "<b>Completed</b>"],
            ["<b>Phase 3</b>", "R-Peak Detection &amp; HRV Extraction", "<code>rpeak_detector.py</code>, <code>hrv_features.py</code>, <code>feature_pipeline.py</code>, <code>test_ectopic_filter_bias.py</code>", "<code>data/features/hrv_features.csv</code> (1,602 rows, 1,600 OK, 20 HRV features)", "<b>Completed*</b> (4 rate features added later in code)"],
            ["<b>Phase 4</b>", "mRMR Feature Selection", "<code>src/feature_selection/mrmr_selector.py</code>", "<code>selected_features.json</code> (10 features), <code>mrmr_report.csv</code>", "<b>Completed</b>"],
            ["<b>Phase 5</b>", "SVM Training + GroupKFold CV", "<code>src/models/train_svm.py</code>", "<code>svm_final.joblib</code>, <code>svm_cv_results.csv</code>, <code>oof_predictions_svm.csv</code>", "<b>Completed</b>"],
            ["<b>Phase 6</b>", "XGBoost Training + GroupKFold CV", "<code>src/models/train_xgboost.py</code>", "<code>xgb_final.joblib</code>, <code>xgb_cv_results.csv</code>, <code>oof_predictions_xgb.csv</code>, <code>xgb_feature_importance.csv</code>", "<b>Completed</b>"],
            ["<b>Phase 6b</b>", "Logistic Regression Baseline", "<code>src/models/train_logreg.py</code>", "Code written &amp; documented; <b>not yet executed</b> (no joblib/csv on disk)", "<b>Partially Completed</b>"],
            ["<b>Phase 7</b>", "Model Evaluation &amp; Fold 1 Diagnostic", "<code>metrics.py</code>, <code>pr_curves.py</code>, <code>fold1_analysis.py</code>", "ROC/PR curves, confusion matrices, <code>model_comparison_pooled.csv</code>, Fold 1 figures", "<b>Completed</b>"],
            ["<b>Phase 8</b>", "Context-Aware FP Analysis (NSR &amp; Noise)", "<code>fp_analysis.py</code>, <code>noise_fp_analysis.py</code>", "<code>noise_fp_context_*.csv</code>, <code>fp_by_activity_*.png</code>, 7–10x Noise risk ratio", "<b>Completed</b>"],
            ["<b>Phase 9</b>", "Signal-Quality Gate Experiment", "<code>src/evaluation/quality_gate.py</code>", "<code>quality_gate_results.csv</code>, <code>quality_gate_curve.png</code>, <code>quality_gate_scores.png</code>", "<b>Completed</b>"],
            ["<b>Phase 10</b>", "MIT-BIH AFDB External Validation", "<code>src/evaluation/mitbih_validation.py</code>", "<code>mitbih_features.csv</code> (79,919 rows), <code>mitbih_roc.png</code>, confusion matrices", "<b>Completed</b>"],
            ["<b>Phase 11</b>", "Thesis Write-up, DL &amp; Real-Time App", "<code>generate_report_pdf.py</code>, <code>generate_progress_pdf.py</code>", "Progress/Guide PDFs built; final thesis, DL models, edge/web deployment pending", "<b>Planned / In Progress</b>"],
        ],
        col_widths=[48, 100, 128, 145, 87]
    )

    add_section(story, s, "1.2", "Detailed Phase-by-Phase Engineering Walkthrough")
    phases_detail = [
        ("Phase 0: Biomedical Foundations & Synthetic Prototyping",
         "Teach ECG physiology, sampling, and Unisens concepts using synthetic waveforms before touching 10 GB of raw binary files.",
         "Phase01_Biomedical_Fundamentals.py, Phase02_Dataset_Study.py",
         "NumPy, Matplotlib, Pandas",
         "Synthetic PQRST Gaussian sums & simulated binary arrays",
         "Generated synthetic NSR/AF traces, compared .bin vs .txt file sizes, plotted sampling effects",
         "Phase01_ECG_Fundamentals.png, Phase01_Sampling.png",
         "Initial drafts assumed 256 Hz raw sampling and 300 s windows—both corrected once real data was inspected.",
         "Connects directly to Phase 1 by teaching the binary/XML concepts needed to build unisens_reader.py."),
        ("Phase 1: Dataset Indexing, Calibration & Real EDA",
         "Flatten the multi-subject/session/part Unisens directory tree into one validated lookup table (segment_index.csv) and verify class codes.",
         "config/config.py, unisens_reader.py, dataset_index.py, Phase04_Dataset_EDA.py",
         "xml.etree.ElementTree, NumPy, Pandas, OpenPyXL, SciPy",
         "CACHET-CADB signal/ (unisens.xml, ecg.bin) and annotations/ (annotation.csv, context.xlsx)",
         "Walked annotations tree, parsed XML calibration, converted ADC counts to mV, verified part-relative bounds & overlaps",
         "data/processed/segment_index.csv (1,602 rows across 23 usable subjects), Phase04_*.png",
         "Four critical bugs caught: (1) sampleRate is 1024 Hz not 256 Hz; (2) 1=AF and 2=NSR (verified 3 ways); (3) P20/P22 absent & P16 unlabelled; (4) indices are part-relative.",
         "Supplies segment_index.csv with exact byte offsets and context_row pointers to Phases 2, 3, and 8."),
        ("Phase 2: ECG Signal Preprocessing",
         "Remove baseline drift, powerline hum, and high-frequency EMG noise without distorting R-peak timing, then downsample 4x for speed.",
         "src/preprocessing/ecg_filter.py, main.py (phase2_preprocessing_demo)",
         "SciPy (butter, sosfilt, sosfiltfilt, iirnotch, tf2sos, resample_poly), NumPy",
         "Raw 10 s float32 ECG array (10,240 samples @ 1024 Hz)",
         "Clipped +/-5 mV saturation -> 4th-order Butterworth bandpass 0.5-40 Hz (SOS zero-phase) -> 50 Hz Notch (Q=35) -> polyphase resample 1024->256 Hz",
         "Clean 2,560-sample float32 ECG + phase2_preprocessing_demo.png",
         "Avoided unstable BA filter form (used SOS) and avoided naive decimation/FFT resample (used resample_poly).",
         "Feeds clean 256 Hz waveforms into Phase 3 R-peak detection."),
        ("Phase 3: R-Peak Detection & HRV Feature Extraction",
         "Locate ventricular R-peaks, compute beat-to-beat RR intervals, validate ectopic filtering, and extract 20 short-window HRV descriptors.",
         "rpeak_detector.py, hrv_features.py, feature_pipeline.py, test_ectopic_filter_bias.py",
         "NeuroKit2 (pantompkins1985), NumPy, Pandas, tqdm",
         "segment_index.csv + raw ecg.bin slices",
         "Detected R-peaks, enforced 300-2000 ms limits, disabled 20% ectopic filter, computed time/nonlinear/fragmentation features with atomic CSV resume support",
         "data/features/hrv_features.csv (1,602 rows; 1,600 quality='ok', 2 'too_few')",
         "Enabling the 20% ectopic filter destroyed 48.5% of AF beats and 25.7% of AF segments (selecting out the clearest AF!). Disabling it lifted AUC from 0.897 to 0.947 (in early test).",
         "Supplies the clean tabular feature matrix to Phase 4 mRMR selection."),
        ("Phase 4: mRMR Feature Selection",
         "Eliminate redundant HRV metrics (e.g., SD1 vs RMSSD) to keep the top 10 informative, non-redundant features.",
         "src/feature_selection/mrmr_selector.py",
         "mrmr-selection 0.2.8 (with custom pure-NumPy MIQ fallback), scikit-learn",
         "hrv_features.csv (1,381 quality='ok' non-noise labelled segments)",
         "Median-imputed NaNs, standardized features, ran mRMR-MIQ for K=10 (after fixing an early bug where K=20 selected everything)",
         "selected_features.json, mrmr_report.csv (pNN50, MCVNN, CVNN, ShannonEn, pNN20, IQRNN, MadNN, SD1, RMSSD, SDNN)",
         "All 4 fragmentation features (PAS, PIP, IALS, PSS) were dropped; AUC remained ~0.93 with half the features.",
         "selected_features.json defines the exact 10-column feature matrix used by Phases 5, 6, and 10."),
        ("Phases 5–7: Subject-Wise ML Training, CV & Fold-1 Diagnostic",
         "Train & evaluate RBF-SVM and XGBoost without patient data leakage, compute pooled metrics, PR curves, and diagnose Fold 1.",
         "train_svm.py, train_xgboost.py, train_logreg.py [unrun], metrics.py, pr_curves.py, fold1_analysis.py",
         "scikit-learn (SVC, GroupKFold, StandardScaler, metrics), imbalanced-learn (SMOTE), XGBoost, SciPy stats",
         "hrv_features.csv (1,381 rows: 747 AF, 634 non-AF [615 NSR + 19 Other]) + selected_features.json",
         "5-fold GroupKFold by subject; StandardScaler + SMOTE inside training fold for SVM; scale_pos_weight for XGBoost; pooled OOF evaluation + Mann-Whitney effect sizes",
         "svm_final.joblib, xgb_final.joblib, oof_predictions_*.csv, model_comparison_pooled.csv, ROC/PR/CM/Fold1 PNGs",
         "Fold 1 AUC dropped to 0.77-0.80 vs >0.95 in Folds 2-5; fold1_analysis.py traced it to Patient P1 (184/185 Fold-1 AF segments) having organized AF (RMSSD 124.4 ms) and high-RSA NSR (161.3 ms).",
         "Produces trained models & OOF predictions consumed by Phases 8, 9, and 10."),
        ("Phases 8–9: Context-Aware FP Analysis & Signal-Quality Gate",
         "Explain why false positives happen using context.xlsx and Noise segments, and build a pre-classification quality gate.",
         "fp_analysis.py, noise_fp_analysis.py, quality_gate.py",
         "OpenPyXL, SciPy stats (chi2, mannwhitneyu, spearmanr), Matplotlib/Seaborn",
         "oof_predictions_*.csv, segment_index.csv, context.xlsx, hrv_features.csv (219 usable Noise rows)",
         "Clean NSR showed null context effect; scoring 219 Noise segments revealed 78.1% (XGB) / 83.6% (SVM) false alarm rate (7-10x NSR); built quality_score from HR, CVNN, beat count and swept tau in [0,1]",
         "noise_fp_context_*.csv, quality_gate_results.csv, quality_gate_curve.png, quality_gate_scores.png",
         "Discovered MovementAcceleration test inside Noise is saturated (~80% alarm across all quartiles, Spearman p=0.33); fixed subject_x/subject_y merge KeyError.",
         "Establishes the clinical mitigation curve before external validation."),
        ("Phase 10: MIT-BIH AFDB External Validation",
         "Test zero-retraining portability of CACHET-trained models on clinical 250 Hz Holter ECGs.",
         "src/evaluation/mitbih_validation.py",
         "wfdb 4.3.1 (rdrecord, rdann, gqrs_detect), SciPy, scikit-learn, joblib",
         "Dataset/files/ (25 MIT-BIH AFDB records; 23 with .dat signals)",
         "Bandpass 0.5-40 + 50 Hz notch, 10 s non-overlapping windows (2,500 samples), discarded transitions, GQRS peaks, 10 HRV features, evaluated svm_final & xgb_final",
         "mitbih_features.csv (79,919 windows: 29,820 AF / 50,099 non-AF), mitbih_roc.png, confusion matrices",
         "Identical AUC=0.936 on MIT-BIH vs 0.932/0.923 on CACHET; note XGBoost sensitivity dropped to 0.566 at default 0.5 threshold due to domain shift (while ranking AUC stayed 0.936).",
         "Completes cross-database validation; feeds final thesis & paper write-up."),
    ]
    for title, purpose, files, libs, inp, proc, outp, probs, conn in phases_detail:
        add_subsection(story, s, title)
        add_b(story, s, f"<b>Purpose &amp; Need:</b> {purpose}")
        add_b(story, s, f"<b>Files &amp; Libraries:</b> <code>{files}</code> | Tools: {libs}")
        add_b(story, s, f"<b>Input -> Processing -> Output:</b> {inp} &#8594; {proc} &#8594; {outp}")
        add_b(story, s, f"<b>Problems, Debugging &amp; Next Link:</b> {probs} | <i>Next:</i> {conn}")

    add_callout(story, s, "TRANSPARENCY CHECK: PARTIAL & UNEXECUTED ITEMS ON DISK",
        "1. src/models/train_logreg.py is fully written (matching the SVM/XGBoost GroupKFold+SMOTE protocol), "
        "but it has NEVER been executed—no logreg_final.joblib or logreg_cv_results.csv exists in models/ or data/features/. "
        "2. src/feature_extraction/hrv_features.py currently defines 24 features (adding 4 _rate_features: ECG_Rate_Mean/Max/Min/Baseline), "
        "whereas the cached data/features/hrv_features.csv on disk still has the original 20 features (31 total columns). "
        "3. config.py points CADB_ROOT to Dataset/cachet cadb/CACHET-CADB, whereas the workspace currently holds a partial Dataset/dataset/CACHET-CADB/signal/ folder (14 subjects, no annotations/). All cached CSVs were built earlier from the complete 24-subject dataset.",
        kind="warn")

    # =========================================================================
    # CHAPTER 2: DATASET UNDERSTANDING (PART 3)
    # =========================================================================
    add_chapter(story, s, 2, "Dataset Understanding: CACHET-CADB & MIT-BIH AFDB")

    add_section(story, s, "2.1", "Primary Dataset: CACHET-CADB (Name, Source, DOI & Selection)")
    add_p(story, s, (
        "The primary dataset is <b>CACHET-CADB</b> (<i>CACHET Contextualized Ambulatory Electrocardiography Arrhythmia Database</i>), "
        "published by Kumar, Puthusserypady, Dominguez, Sharma, and Bardram (<i>Frontiers in Cardiovascular Medicine</i>, "
        "vol. 9, art. 893090, July 2022, DOI: <code>10.3389/fcvm.2022.893090</code>; Zenodo repository DOI: "
        "<code>10.5281/zenodo.4244447</code>). Note: <code>README.md</code> loosely writes 'Context-Aware Cardiac Holter Dataset', "
        "but the verified official name from the paper is CACHET-CADB."
    ))
    add_p(story, s, (
        "<b>Why CACHET-CADB Was Selected:</b> Unlike classic hospital databases (MIT-BIH AFDB), CACHET-CADB pairs "
        "free-living wearable ECG recordings with synchronized <b>contextual sensor streams</b> (activity class, body posture, "
        "movement acceleration, step count, stress, sleep/non-wear). That pairing makes our false-positive-vs-context research possible."
    ))

    add_table(story, s,
        ["Property", "CACHET-CADB (Primary)", "MIT-BIH AFDB (External Validation)"],
        [
            ["<b>Setting &amp; Hardware</b>", "Free-living ambulatory chest sensor (movisens EcgMove4)", "Hospital/clinical ambulatory 2-lead Holter monitor"],
            ["<b>Channels / Leads</b>", "Single-lead ECG (<code>ECG I</code>) + 3-axis Acc, Gyro, Pressure", "2-lead ECG (<code>ECG1</code>, <code>ECG2</code>); we use Lead 1 only"],
            ["<b>Native Sampling Rate</b>", "<b>1024 Hz</b> ECG (downsampled to <b>256 Hz</b>); 64 Hz Acc/Gyro", "<b>250 Hz</b> native ECG (no downsampling applied)"],
            ["<b>Subjects / Records</b>", "24 subjects listed (23 usable: P1–P19, P21, P23, PNSR-1/3/4; P16 unlabelled)", "25 records total; 23 with <code>.dat</code> signals (00735 &amp; 03665 lack signals)"],
            ["<b>Segment / Window Size</b>", "Pre-labelled <b>10-second</b> segments (10,240 raw / 2,560 analysis samples)", "Sliced into non-overlapping <b>10-second</b> windows (2,500 samples)"],
            ["<b>Labels / Classes</b>", "4 raw codes: <code>1=AF</code> (747), <code>2=NSR</code> (615), <code>3=Noise</code> (221), <code>4=Other</code> (19) = 1,602", "<code>.atr</code> rhythm annotations: <code>(AFIB</code>=1 (29,820), non-AF=0 (50,099) = 79,919"],
            ["<b>Context Metadata</b>", "32-column <code>context.xlsx</code> aligned on exact 10 s grid", "None (ECG &amp; rhythm annotations only)"],
        ],
        col_widths=[115, 200, 193]
    )

    add_section(story, s, "2.2", "CACHET-CADB Folder Structure, Unisens Format, and Annotations")
    add_p(story, s, (
        "CACHET-CADB organizes data into two parallel trees—<code>signal/</code> and <code>annotations/</code>—nested as "
        "<code>&lt;subject&gt;/&lt;session&gt;/&lt;part&gt;/</code>. Because the wearable sensor rotates files periodically, "
        "each session is split into parts (<code>0</code>, <code>1</code>, ..., <code>4-last</code>). Crucially, sample indices "
        "in <code>annotation.csv</code> are <b>relative to their own part</b>, not cumulative across the session."
    ))
    add_code(story, s, """CACHET-CADB/
├── signal/
│   └── P11/
│       └── v2c3r4@cachet.dk1/       # Session folder
│           └── 0/                   # Part folder (0, 1, ..., n-last)
│               ├── unisens.xml      # XML metadata: sampleRate=1024, baseline=2048, lsbValue=...
│               ├── ecg.bin          # Headerless little-endian int16 binary ECG
│               ├── acc.bin          # 3-channel interleaved accelerometer (64 Hz)
│               └── angularrate.bin  # 3-channel gyroscope (64 Hz)
└── annotations/
    └── P11/
        └── v2c3r4@cachet.dk1/
            └── 0/
                ├── annotation.csv   # Columns: Start,End,Class (many parts are 0 bytes!)
                └── context.xlsx     # 32 columns on a 10-second grid (Time rel [s] = 0,10,20...)""",
        caption="Actual CACHET-CADB hierarchical layout handled by src/preprocessing/dataset_index.py")

    add_p(story, s, "<b>How Binary ECG Bytes Become Millivolts &amp; How Labels Are Mapped:</b>")
    add_equation(story, s,
        "ecg_mV = (int16_raw - baseline) * lsbValue   =   (int16_raw - 2048) * 0.0026858184230029595",
        "Reading unisens.xml dynamically guarantees exact physical scaling and sample rate (1024 Hz) per part.")

    add_code(story, s, """from src.preprocessing.unisens_reader import read_unisens_metadata, read_ecg_segment
rec = read_unisens_metadata(part_signal_dir)
raw_mv = read_ecg_segment(rec, start_sample=32196064, end_sample=32206304)  # 10,240 samples = 10 s

# Label mapping in config/config.py:
# Raw annotation.csv: 1=AF, 2=NSR, 3=Noise, 4=Other
# Binary target: LABEL_MAP = {2: 0 (non-AF), 1: 1 (AF), 4: 0 (Other grouped with non-AF)}
# Noise (3) is dropped from supervised training (1,381 segments kept) and saved for Phase 8/9 FP tests.""",
        caption="Loading a 10-second segment and mapping raw CACHET-CADB classes to binary targets")

    add_figure(story, s, os.path.join(FIG_DIR, "Phase04_Class_Distribution.png"),
               "Figure 2.1: Actual CACHET-CADB class distribution across all 1,602 labelled segments (left) and per-subject composition across the 23 usable subjects including PNSR healthy controls (right).",
               max_h=3.0 * 72)

    add_section(story, s, "2.3", "Dataset Limitations & Train/Test Split Strategy")
    add_b(story, s, "<b>Cohort Skew &amp; Missing Labels:</b> P16 has no usable annotations (leaving 23 subjects, not 24); P20 and P22 do not exist; only <b>7 of 23 subjects</b> contain both AF and NSR labels, causing strong fold-to-fold heterogeneity.")
    add_b(story, s, "<b>Sparse Annotations &amp; Overlaps:</b> Cardiologists labelled only 1,602 10-s windows (~4.45 hours) out of ~259 days of total recordings; 33 consecutive segments overlap slightly in the index.")
    add_b(story, s, "<b>Subject-Wise Split:</b> Training/testing splits NEVER use random segment shuffling; instead, 5-fold <code>GroupKFold</code> assigns all segments of a subject to the same fold so healthy controls (<code>PNSR-1/3/4</code>) and patients are strictly evaluated out-of-subject.")

    # =========================================================================
    # CHAPTER 3: ECG SIGNAL PROCESSING FROM SCRATCH (PART 4)
    # =========================================================================
    add_chapter(story, s, 3, "ECG Signal Processing: Beginner Theory to Project Pipeline")

    add_section(story, s, "3.1", "Analog vs Digital Signals, Sampling Frequency & Nyquist Theorem")
    add_p(story, s, (
        "The heart's electrical voltage on the chest is an <b>analog signal</b>—continuous in both time and amplitude. "
        "Computers can only store lists of numbers, so an Analog-to-Digital Converter (ADC) measures the voltage at "
        "fixed ticks (<b>sampling</b>) and rounds it to integer levels (<b>quantization</b>, 16-bit in CACHET-CADB)."
    ))
    add_p(story, s, (
        "<b>Nyquist-Shannon Sampling Theorem:</b> To capture a wave of maximum frequency <i>f</i><sub>max</sub> without "
        "false slow-wave distortion called <b>aliasing</b>, the sampling rate must satisfy <i>f<sub>s</sub></i> &gt; 2<i>f</i><sub>max</sub>. "
        "Because diagnostic ECG energy sits below ~40 Hz, our target analysis rate of <b>256 Hz</b> (Nyquist = 128 Hz) provides "
        "over 3× safety margin while cutting memory and compute by 4× compared to the native 1024 Hz."
    ))

    add_figure(story, s, os.path.join(FIG_DIR, "Phase01_Sampling.png"),
               "Figure 2.2: Effect of sampling rate on ECG fidelity (Phase 1 notebook): too-low sampling misses sharp R-peak tops, whereas 256 Hz preserves QRS timing to ~3.9 ms.",
               max_h=2.5 * 72)

    add_section(story, s, "3.2", "Sources of Noise in Wearable ECG Signals")
    add_table(story, s,
        ["Noise Type", "Frequency Band", "Physical Cause", "How Our Code Handles It"],
        [
            ["<b>Baseline Wander</b>", "&lt; 0.5 Hz", "Chest expansion during breathing &amp; slow electrode impedance drift", "Removed by 0.5 Hz high-pass edge of Butterworth bandpass"],
            ["<b>Power-Line Interference</b>", "50 Hz (India/EU) / 60 Hz (US)", "Electromagnetic coupling from AC mains wiring", "Removed by 50 Hz zero-phase IIR Notch filter (Q=35)"],
            ["<b>Muscle Noise (EMG)</b>", "20–500 Hz", "Skeletal muscle contraction (arm/chest movement)", "Attenuated above 40 Hz by Butterworth low-pass edge"],
            ["<b>Sensor Saturation</b>", "Broadband spikes", "Electrode detachment / ADC rail clipping", "Hard-clipped to <code>[-5.0, +5.0] mV</code> before filtering to stop filter ringing"],
            ["<b>Motion Artifact</b>", "0.5–25 Hz (overlaps QRS!)", "Mechanical tugging of chest strap during walking/motion", "<b>Cannot be filtered cleanly</b>; handled by Phase 8/9 Noise analysis &amp; Quality Gate"],
        ],
        col_widths=[100, 85, 160, 163]
    )

    add_section(story, s, "3.3", "Project Filtering Pipeline (ecg_filter.py): Math & Implementation")
    add_p(story, s, (
        "In <code>src/preprocessing/ecg_filter.py</code>, <code>preprocess_segment()</code> runs four operations in a strict order:"
    ))
    add_b(story, s, "<b>1. Saturation Clipping (<code>np.clip(ecg, -5.0, 5.0)</code>):</b> Prevents extreme ADC glitches from causing giant oscillatory 'ringing' artifacts inside IIR filters.")
    add_b(story, s, "<b>2. 4th-Order Butterworth Bandpass (0.5–40 Hz) in SOS Form:</b> A Butterworth filter has a maximally flat passband (zero ripples distorting P/QRS/T amplitudes), with roll-off steepness controlled by <code>order=4</code>. Using Second-Order Sections (<code>output='sos'</code>) avoids floating-point instability of high-order polynomial (<code>ba</code>) coefficients. Applying <code>sosfiltfilt()</code> filters forwards then backwards, giving <b>zero phase shift</b> (exact R-peak timestamps preserved).")
    add_b(story, s, "<b>3. 50 Hz IIR Notch Filter (Q = 35):</b> Bandwidth = 50 / 35 &#8776; 1.43 Hz. Converted via <code>tf2sos(b, a)</code> and applied with <code>sosfiltfilt()</code> so grid hum vanishes without shifting QRS peaks.")
    add_b(story, s, "<b>4. Polyphase Downsampling (1024 Hz &#8594; 256 Hz):</b> <code>resample_poly(signal, up=1, down=4)</code> applies an anti-aliasing FIR low-pass filter before keeping every 4th sample—strictly <i>after</i> filtering so 50 Hz noise never aliases down.")

    add_figure(story, s, os.path.join(DIAG_DIR, "diag_dsp_filters.png"),
               "Figure 2.3: Magnitude responses of the 4th-order Butterworth bandpass (A) and 50 Hz Q=35 notch (B), plus simulated time-domain removal of baseline drift, 50 Hz hum, and EMG noise (C vs D).",
               max_h=3.6 * 72)

    add_figure(story, s, os.path.join(FIG_DIR, "phase2_preprocessing_demo.png"),
               "Figure 2.4: Real CACHET-CADB output (reports/figures/phase2_preprocessing_demo.png) showing raw 1024 Hz traces (top) vs filtered 256 Hz traces with Pan-Tompkins R-peaks (bottom) for AF and NSR.",
               max_h=3.0 * 72)

    add_section(story, s, "3.4", "Segmentation, R-Peak Detection & Why Ectopic Filtering Is OFF")
    add_p(story, s, (
        "<b>Segmentation:</b> Every labelled unit in CACHET-CADB is a pre-defined non-overlapping <b>10-second</b> window "
        "(10,240 raw samples; 2,560 downsampled samples). Because 10 seconds contains only ~10–15 beats, frequency-domain "
        "HRV (LF at 0.04–0.15 Hz requires &#8805;25 s) is deliberately disabled (<code>USE_FREQUENCY_DOMAIN = False</code>)."
    ))
    add_p(story, s, (
        "<b>R-Peak Detection &amp; Physiological Limits:</b> <code>rpeak_detector.py</code> calls NeuroKit2's "
        "<code>nk.ecg_peaks(..., method='pantompkins1985', correct_artifacts=True)</code>, converts peak indices to RR "
        "intervals in ms, and retains only physiologically possible beats between <code>300 ms</code> (200 BPM) and "
        "<code>2000 ms</code> (30 BPM). Segments with fewer than 5 intervals are marked <code>too_few</code> (only 2 of 1,602 segments failed)."
    ))
    add_callout(story, s, "CRITICAL ENGINEERING DISCOVERY: ECTOPIC BEAT FILTER DISABLED",
        "Standard HRV pipelines drop RR intervals differing >20% from a 5-beat local median. Our A/B test "
        "(tests/test_ectopic_filter_bias.py) proved that turning it ON deletes 48.5% of AF beats and destroys 25.7% "
        "(192/747) of AF segments—specifically the most irregular, unambiguous AF cases—while leaving NSR nearly untouched (0.5% lost). "
        "In AFib, >20% beat-to-beat jumps ARE the disease signature, not noise! Therefore ECTOPIC_FILTER_ENABLED = False.",
        kind="alert")

    add_section(story, s, "3.5", "Feature Extraction Summary (20 Cached + 4 Newly Coded Rate Features)")
    add_p(story, s, (
        "From each clean RR array, <code>src/feature_extraction/hrv_features.py</code> computes four families of features "
        "(note: the 4 <code>ECG_Rate_*</code> features were added to code after <code>hrv_features.csv</code> was cached, so "
        "the CSV on disk holds the first 20 features):"
    ))
    add_table(story, s,
        ["Family", "Features", "Mathematical Idea &amp; AFib Behavior"],
        [
            ["<b>Time-Domain (10)</b>", "MeanNN, SDNN, RMSSD, pNN50, pNN20, MedNN, MadNN, IQRNN, MCVNN, CVNN", "Spread &amp; beat-to-beat jump statistics (e.g., RMSSD = sqrt(mean(diff(RR)^2)), CVNN = SDNN/MeanNN). Dramatically higher in AF."],
            ["<b>Poincaré Nonlinear (3)</b>", "SD1, SD2, SD1_SD2", "Geometry of RR[k+1] vs RR[k]: SD1 = short-term width (RMSSD/sqrt(2)); SD2 = long-term length."],
            ["<b>Entropy (3)</b>", "SampEn, ApEn, ShannonEn", "Unpredictability / disorder of RR templates or 8-bin histogram. Higher entropy in chaotic AF."],
            ["<b>Fragmentation (4)</b>", "PAS, PIP, IALS, PSS", "Frequency of acceleration/deceleration sign reversals (Costa et al. 2017). Dropped by mRMR as redundant."],
            ["<b>Rate Descriptors (4, code-only)</b>", "ECG_Rate_Mean, Max, Min, Baseline", "60,000 / RR (BPM) summary stats; present in hrv_features.py but not yet re-extracted into hrv_features.csv."],
        ],
        col_widths=[105, 165, 238]
    )


if __name__ == "__main__":
    build_volume(
        "Volume_2_Dataset_and_Signal_Processing.pdf",
        vol_num=2,
        vol_title="Dataset and Signal Processing",
        subtitle="Parts 2, 3, and 4: Chronological Development Phases, CACHET-CADB & MIT-BIH Datasets, and ECG Digital Signal Processing",
        scope_items=[
            "Complete chronological timeline from Phase 0 to Phase 10 (Completed vs Partial vs Planned)",
            "Hard-won project invariants (1024 Hz native rate, 1=AF/2=NSR, part-relative indexing, ectopic filter OFF)",
            "CACHET-CADB Unisens XML + binary format, annotation.csv, context.xlsx, and MIT-BIH AFDB comparison",
            "Digital signal processing from scratch: Nyquist theorem, ECG noise sources, Butterworth SOS, 50 Hz notch, polyphase resampling",
            "Pan-Tompkins R-peak detection, RR extraction, and mathematical formulas for all HRV features",
        ],
        populate_fn=populate,
    )
