"""Build Volume 5: System Architecture, Connectivity, and Zero-to-Run Guide (Parts 8 & 9)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_engine import (
    DIAG_DIR, FIG_DIR, add_b, add_callout, add_chapter, add_code,
    add_figure, add_p, add_section, add_subsection, add_table,
    build_volume,
)


def populate(story, s):
    # =========================================================================
    # CHAPTER 1: SYSTEM ARCHITECTURE & COMPONENT CONNECTIVITY (PART 8)
    # =========================================================================
    add_chapter(story, s, 1, "Complete System Architecture & Component Connectivity")

    add_section(story, s, "1.1", "Actual End-to-End Pipeline Flow (Matched to Code)")
    add_p(story, s, (
        "Unlike idealized diagrams that invent web APIs or deep networks, our actual implemented system is a "
        "modular offline Python scientific pipeline anchored by <code>config/config.py</code> and orchestrated by "
        "<code>main.py</code> (Phases 1–8) plus five standalone analytical/validation scripts:"
    ))
    add_code(story, s, """CACHET-CADB Raw Data (unisens.xml, ecg.bin, annotation.csv, context.xlsx)
   │
   ▼  [Phase 1: unisens_reader.py + dataset_index.py]
data/processed/segment_index.csv  (1,602 labelled 10 s segments, 23 subjects)
   │
   ▼  [Phase 2 & 3: ecg_filter.py -> rpeak_detector.py -> hrv_features.py -> feature_pipeline.py]
      (Clip +/-5 mV -> 0.5-40 Hz Butterworth SOS -> 50 Hz Notch -> 256 Hz -> Pan-Tompkins -> 20 HRV feats)
data/features/hrv_features.csv    (1,600 quality='ok', 2 'too_few')
   │
   ▼  [Phase 4: mrmr_selector.py] (drops 219 Noise segments; runs mRMR-MIQ on 1,381 segments)
data/features/selected_features.json  (10 dispersion features)
   │
   ├──▶ [Phase 5: train_svm.py]     ──▶ models/svm_final.joblib + oof_predictions_svm.csv
   ├──▶ [Phase 6: train_xgboost.py] ──▶ models/xgb_final.joblib + oof_predictions_xgb.csv + xgb_feature_importance.csv
   └──▶ [Unrun:   train_logreg.py]  ──▶ (scripted baseline; not yet executed)
           │
           ├──▶ [Phase 7: metrics.py, pr_curves.py, fold1_analysis.py] ──▶ ROC, PR, CM, Fold-1 PNGs
           ├──▶ [Phase 8: fp_analysis.py]                              ──▶ Clean NSR vs context.xlsx
           ├──▶ [Standalone: noise_fp_analysis.py]                     ──▶ 219 Noise segs (78-84% FA!)
           ├──▶ [Standalone: quality_gate.py]                          ──▶ tau sweep -> quality_gate_results.csv
           └──▶ [Standalone: mitbih_validation.py]                     ──▶ 79,919 MIT-BIH AFDB windows""",
        caption="Exact implemented data & control flow across AFib_Project")

    add_figure(story, s, os.path.join(FIG_DIR, "system_architecture.png"),
               "Figure 5.1: Project system architecture overview (reports/figures/system_architecture.png).",
               max_h=3.3 * 72)
    add_figure(story, s, os.path.join(DIAG_DIR, "diag_module_connectivity.png"),
               "Figure 5.2: Detailed Python module import dependencies, data artifacts, and execution boundaries.",
               max_h=3.6 * 72)

    add_section(story, s, "1.2", "How Files Import & Communicate with Each Other")
    add_table(story, s,
        ["Artifact / Module", "Producer", "Consumer(s)", "Role in Connectivity"],
        [
            ["<code>config/config.py</code>", "Static configuration", "All modules in <code>main.py</code>, <code>src/</code>, <code>tests/</code>, <code>notebooks/</code>", "Single source of truth for paths, sampling rates, cutoffs, labels"],
            ["<code>segment_index.csv</code>", "<code>dataset_index.py</code>", "<code>feature_pipeline.py</code>, <code>fp_analysis.py</code>, <code>noise_fp_analysis.py</code>, <code>Phase04_Dataset_EDA.py</code>", "Connects binary <code>ecg.bin</code> byte offsets &amp; <code>context.xlsx</code> rows to <code>segment_id</code>"],
            ["<code>hrv_features.csv</code>", "<code>feature_pipeline.py</code>", "<code>mrmr_selector.py</code>, <code>train_*.py</code>, <code>noise_fp_analysis.py</code>, <code>quality_gate.py</code>, <code>fold1_analysis.py</code>", "Master tabular dataset (1,602 rows) bridging DSP and ML"],
            ["<code>selected_features.json</code>", "<code>mrmr_selector.py</code>", "<code>train_svm.py</code>, <code>train_xgboost.py</code>, <code>noise_fp_analysis.py</code>, <code>fold1_analysis.py</code>", "Guarantees training, Noise scoring, and external validation use identical 10 columns"],
            ["<code>svm_final.joblib</code> / <code>xgb_final.joblib</code>", "<code>train_svm.py</code> / <code>train_xgboost.py</code>", "<code>noise_fp_analysis.py</code>, <code>mitbih_validation.py</code>", "Serialized deployment models loaded for out-of-sample inference"],
            ["<code>oof_predictions_*.csv</code>", "<code>main.py</code> (Phases 5–6)", "<code>metrics.py</code>, <code>pr_curves.py</code>, <code>fp_analysis.py</code>, <code>quality_gate.py</code>", "Leakage-free out-of-fold predictions for honest evaluation &amp; FP analysis"],
        ],
        col_widths=[105, 95, 140, 168]
    )

    add_callout(story, s, "NO FRONTEND, API, OR DATABASE SERVER EXISTS",
        "Note that README.md lists a dashboard/ folder and logs/ folder, but inspecting the actual workspace confirms "
        "there is NO web frontend, NO Flask/FastAPI backend, NO SQL database, and NO Plotly dashboard code in AFib_Project/. "
        "All outputs are CSV tables, JSON configs, .joblib models, PNG figures, and ReportLab PDF reports.",
        kind="warn")

    add_section(story, s, "1.3", "Complete Actual Project Folder Tree & Environment")
    add_code(story, s, """Main_Project/
├── Dataset/
│   ├── dataset/CACHET-CADB/signal/   # Partial local signal copy (14 subjects on disk currently)
│   └── files/                        # Complete MIT-BIH AFDB (.dat/.hea/.atr/.qrs, 25 records)
├── AFi/                              # Review PDFs & reference IEEE/Elsevier papers
└── AFib_Project/
    ├── config/config.py              # Central configuration (CADB_ROOT expects Dataset/cachet cadb/CACHET-CADB)
    ├── data/
    │   ├── processed/segment_index.csv
    │   └── features/                 # hrv_features.csv, mitbih_features.csv, oof_*.csv, quality_gate_results.csv
    ├── docs/                         # THIS 6-volume textbook series + diagrams/ + builder scripts
    ├── models/                       # svm_final.joblib, xgb_final.joblib
    ├── notebooks/                    # Phase01_Biomedical_Fundamentals.py, Phase02_Dataset_Study.py, Phase04_Dataset_EDA.py
    ├── reports/figures/              # 25+ PNG figures + explainer/ (A_pipeline..F_circular)
    ├── src/
    │   ├── preprocessing/            # unisens_reader.py, dataset_index.py, ecg_filter.py
    │   ├── peak_detection/           # rpeak_detector.py
    │   ├── feature_extraction/       # hrv_features.py, feature_pipeline.py
    │   ├── feature_selection/        # mrmr_selector.py
    │   ├── models/                   # train_svm.py, train_xgboost.py, train_logreg.py [unrun]
    │   ├── evaluation/               # metrics.py, pr_curves.py, fold1_analysis.py, quality_gate.py, mitbih_validation.py
    │   ├── context_analysis/         # fp_analysis.py, noise_fp_analysis.py
    │   └── utils/                    # logger.py
    ├── tests/                        # test_config.py, test_ectopic_filter_bias.py
    ├── main.py                       # Phases 1-8 CLI orchestrator
    ├── generate_report_pdf.py / generate_progress_pdf.py
    ├── CONTINUE_HERE.md &amp; README.md &amp; requirements.txt""",
        caption="Verified folder tree of c:\\vaishnav\\projects\\Main_Project")

    add_p(story, s, (
        "<b>Software &amp; Hardware Requirements:</b> Developed on Windows with <b>Python 3.13.7</b> (minimum 3.10 enforced by "
        "<code>config.py</code>). Key pinned/installed venv packages: <code>numpy</code>, <code>pandas</code>, "
        "<code>scipy</code>, <code>neurokit2 0.2.13</code>, <code>wfdb 4.3.1</code>, <code>scikit-learn 1.9.0</code>, "
        "<code>xgboost 3.3.0</code>, <code>imbalanced-learn 0.14.2</code>, <code>mrmr-selection 0.2.8</code>, "
        "<code>matplotlib 3.11.0</code>, <code>seaborn 0.13.2</code>, <code>openpyxl</code>, <code>joblib</code>, "
        "<code>tqdm</code>, <code>reportlab 5.0.1</code>. Note: <code>pyunisens</code> is listed in <code>requirements.txt</code> "
        "but is NOT installed or imported anywhere—our custom <code>unisens_reader.py</code> replaced it! Standard multi-core CPU "
        "and 8–16 GB RAM suffice (no GPU required)."
    ))

    # =========================================================================
    # CHAPTER 2: HOW TO REPRODUCE & RUN FROM ZERO ON A NEW PC (PART 9)
    # =========================================================================
    add_chapter(story, s, 2, "How to Run the Entire Project from Zero on a New PC")

    add_section(story, s, "2.1", "Step 1–4: Software, Python, Virtual Environment & Dependencies")
    add_code(story, s, """# 1. Install Python 3.13.7 (check "Add Python to PATH" on Windows) and verify:
python --version

# 2. Navigate to the project folder and create an isolated virtual environment:
cd C:\\vaishnav\\projects\\Main_Project\\AFib_Project
python -m venv venv

# 3. Activate the virtual environment &amp; enable UTF-8 console output (prevents PowerShell encoding crashes):
.\\venv\\Scripts\\activate
$env:PYTHONIOENCODING = "utf-8"

# 4. Upgrade pip and install all project dependencies:
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Verify configuration &amp; Python version guard:
python tests\\test_config.py
python config\\config.py""",
        caption="Windows PowerShell commands to set up a clean environment")

    add_section(story, s, "2.2", "Step 5–6: Dataset Placement & Critical Path Caveat")
    add_p(story, s, (
        "<b>1. CACHET-CADB Setup:</b> Download the complete CACHET-CADB dataset from Zenodo "
        "(<code>https://doi.org/10.5281/zenodo.4244447</code>) so that both <code>signal/</code> (24 subject folders) "
        "and <code>annotations/</code> (with <code>annotation.csv</code> and <code>context.xlsx</code>) exist. Place them at "
        "<code>Main_Project/Dataset/cachet cadb/CACHET-CADB/</code>, OR set the environment variable before running:"
    ))
    add_code(story, s, """$env:CADB_ROOT = "D:\\your\\path\\to\\CACHET-CADB"   # Must contain signal/ and annotations/""",
        caption="Overriding CADB_ROOT without editing config.py")
    add_callout(story, s, "CURRENT WORKSPACE DISK NOTE (BEFORE RE-RUNNING PHASES 1–3)",
        "On this machine right now, Dataset/dataset/CACHET-CADB/ contains only signal/ for 14 subjects and NO annotations/ "
        "folder, while Dataset/cachet cadb/CACHET-CADB does not exist. Because data/processed/segment_index.csv and "
        "data/features/hrv_features.csv are ALREADY cached on disk from the full 24-subject run, Phases 4–9 and "
        "MIT-BIH validation (Dataset/files/) run immediately without touching raw CACHET-CADB files! Only delete "
        "segment_index.csv or hrv_features.csv if you have the full CACHET-CADB signal/ + annotations/ mounted.",
        kind="alert")

    add_section(story, s, "2.3", "Step 7–12: Exact Execution Commands (All Phases & Modules)")
    add_code(story, s, """# Run full 8-phase main pipeline (skips cached outputs unless deleted):
python main.py

# Or run specific phases step-by-step:
python main.py --phases 1          # Build/validate segment_index.csv (~15 s)
python main.py --phases 2          # Preprocessing demo plot (~2 s)
python main.py --phases 3          # HRV feature extraction (~20 min on 1,602 raw segments)
python main.py --phases 4          # mRMR feature selection -> selected_features.json (~7 s)
python main.py --phases 5 6        # Train SVM + XGBoost (5-fold GroupKFold) &amp; save .joblib (~8 s)
python main.py --phases 7 8        # Evaluation figures + clean NSR FP analysis (~72 s)

# Force clean re-extraction of hrv_features.csv (ONLY when raw CACHET-CADB is connected):
python -c "import sys; sys.path.insert(0,'.'); from src.feature_extraction.feature_pipeline import run_feature_pipeline; run_feature_pipeline(resume=False)"

# Run standalone research &amp; validation modules:
python -m src.context_analysis.noise_fp_analysis   # Noise 7-10x false-alarm analysis
python src\\evaluation\\quality_gate.py              # Signal-quality gate tau sweep
python src\\evaluation\\fold1_analysis.py            # Fold 1 P1 diagnostic
python src\\evaluation\\pr_curves.py                 # Precision-Recall curves + pooled table
python src\\evaluation\\mitbih_validation.py         # External MIT-BIH validation (79,919 windows)
python tests\\test_ectopic_filter_bias.py            # Reproduce ectopic filter bias A/B proof""",
        caption="Complete command reference for running and reproducing every experiment")

    add_section(story, s, "2.4", "Caching Gotchas & Troubleshooting Guide")
    add_table(story, s,
        ["Symptom / Error", "Root Cause", "Exact Fix"],
        [
            ["Edited filter/peak settings but metrics didn't change", "Phase 3/4 load cached <code>hrv_features.csv</code> / <code>selected_features.json</code>", "Delete <code>selected_features.json</code> or run <code>run_feature_pipeline(resume=False)</code>"],
            ["<code>KeyError: 'subject'</code> during merge", "<code>hrv_features.csv</code> and <code>segment_index.csv</code> both have a <code>subject</code> column", "Drop overlapping columns before <code>.merge()</code> (already fixed in <code>noise_fp_analysis.py</code>)"],
            ["<code>UnicodeEncodeError</code> in Windows terminal", "PowerShell default cp1252 chokes on arrows/checkmarks", "Run <code>$env:PYTHONIOENCODING='utf-8'</code> before running scripts"],
            ["Accuracy suspiciously near 99% on CACHET", "Accidental segment-level split or SMOTE before split", "Verify <code>GroupKFold</code> by <code>subject</code> and SMOTE inside training loop only"],
            ["Metrics look inverted (~10% acc)", "Raw CACHET classes swapped", "Verify <code>RAW_CLASS_AF == 1</code> and <code>RAW_CLASS_NSR == 2</code> in <code>config.py</code>"],
            ["Repeated <code>openpyxl</code> UserWarning", "<code>context.xlsx</code> files lack default XML style block", "Harmless warning from openpyxl; data values read cleanly"],
        ],
        col_widths=[145, 175, 188]
    )


if __name__ == "__main__":
    build_volume(
        "Volume_5_Architecture_Connectivity_and_Execution.pdf",
        vol_num=5,
        vol_title="Architecture, Connectivity and Execution",
        subtitle="Parts 8 and 9: System Architecture, File/Data Connectivity, Environment Setup, and Step-by-Step Reproduction Guide",
        scope_items=[
            "End-to-end architecture matching the actual codebase (no invented APIs/UIs)",
            "Module import relationships and intermediate CSV/JSON/joblib data lineage",
            "Complete folder tree, hardware/OS specs, and Python 3.13.7 dependency breakdown",
            "Zero-to-run setup commands for a brand-new Windows/Linux computer",
            "Dataset placement notes, cache invalidation rules, and error troubleshooting matrix",
        ],
        populate_fn=populate,
    )
