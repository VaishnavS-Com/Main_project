"""Build Volume 6: Results, Research References, Limitations, 108 Interview Q&As, Viva, Future Scope & Roadmap."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_engine import (
    FIG_DIR, add_b, add_callout, add_chapter, add_figure, add_p,
    add_section, add_subsection, add_table, build_volume,
)


def _add_qa_section(story, s, sec_num, cat_title, qa_list):
    add_section(story, s, sec_num, cat_title)
    for idx, (level, q, a) in enumerate(qa_list, 1):
        add_p(story, s, f"<b>Q{idx} [{level}]: {q}</b><br/><i>Answer:</i> {a}")


def populate(story, s):
    # =========================================================================
    # CHAPTER 1: COMPLETE RESULTS & ANALYSIS (PART 10)
    # =========================================================================
    add_chapter(story, s, 1, "Complete Experimental Results & Deep Analysis")

    add_section(story, s, "1.1", "CACHET-CADB Cohort & HRV Statistics (Actual On-Disk Outputs)")
    add_p(story, s, (
        "From <code>segment_index.csv</code> (1,602 labelled 10 s segments across 23 usable subjects; P16 has no usable "
        "labels; P20/P22 absent), <code>feature_pipeline.py</code> extracted usable features (<code>quality == 'ok'</code>) "
        "for <b>1,600 segments</b> (747 AF, 615 NSR, 219 Noise, 19 Other; 2 Noise segments failed with <code>too_few</code> beats). "
        "Because 19 Other segments were grouped with non-AF (label 0) and Noise was held out from training, supervised modelling "
        "used <b>1,381 segments</b> (747 AF = 54.1%, 634 non-AF = 45.9%)."
    ))
    add_table(story, s,
        ["Class (quality='ok')", "n", "RMSSD Mean / Med (ms)", "SDNN Mean / Med (ms)", "CVNN Mean / Med", "pNN50 Mean / Med (%)", "Mean HR (60000/MeanNN)"],
        [
            ["<b>NSR</b>", "615", "121.5 / <b>96.6</b>", "102.4 / 83.3", "0.123 / <b>0.101</b>", "42.4 / <b>43.8</b>", "~72 BPM (MeanNN 833.7)"],
            ["<b>AF</b>", "747", "257.3 / <b>240.8</b>", "199.9 / 181.8", "0.250 / <b>0.236</b>", "76.8 / <b>77.8</b>", "~77 BPM (MeanNN 776.7)"],
            ["<b>Noise</b>", "219", "240.8 / <b>212.1</b>", "184.0 / 169.6", "<b>0.321 / 0.302</b>", "68.0 / <b>71.4</b>", "<b>~106 BPM</b> (MeanNN 565.5)"],
            ["<b>Other</b>", "19", "205.8 / 211.5", "163.7 / 179.1", "0.233 / 0.228", "59.6 / 57.9", "~83 BPM (MeanNN 722.0)"],
        ],
        col_widths=[78, 30, 88, 86, 76, 76, 74]
    )

    add_section(story, s, "1.2", "5-Fold GroupKFold Cross-Validation & Pooled OOF Performance")
    add_table(story, s,
        ["Fold (Test Subjects)", "n_test", "SVM Acc / F1 / AUC", "XGB Acc / F1 / AUC"],
        [
            ["Fold 1 (P1, P2, P23, PNSR-4)", "276", "0.728 / 0.781 / <b>0.804</b>", "0.786 / 0.838 / <b>0.771</b>"],
            ["Fold 2 (P12, P17, P7, PNSR-3)", "277", "0.935 / 0.950 / <b>0.977</b>", "0.931 / 0.947 / <b>0.973</b>"],
            ["Fold 3 (P10, P3, P5, P6, PNSR-1)", "276", "0.888 / 0.885 / <b>0.955</b>", "0.899 / 0.899 / <b>0.956</b>"],
            ["Fold 4 (P14, P18, P19, P4, P8)", "277", "0.888 / 0.841 / <b>0.964</b>", "0.881 / 0.834 / <b>0.938</b>"],
            ["Fold 5 (P11, P13, P15, P21, P9)", "275", "0.945 / 0.943 / <b>0.962</b>", "0.938 / 0.938 / <b>0.975</b>"],
            ["<b>Pooled OOF (All 1,381)</b>", "<b>1,381</b>", "<b>0.8769 / 0.8811 / 0.9375</b>", "<b>0.8870 / 0.8943 / 0.9279</b>"],
        ],
        col_widths=[145, 45, 159, 159]
    )
    add_figure(story, s, os.path.join(FIG_DIR, "confusion_matrix_svm.png"),
               "Figure 6.1: Pooled OOF Confusion Matrix for SVM (TN=581, FP=53, FN=117, TP=630; Sensitivity=84.3%, Specificity=91.6%).",
               max_h=2.3 * 72)
    add_figure(story, s, os.path.join(FIG_DIR, "confusion_matrix_xgb.png"),
               "Figure 6.2: Pooled OOF Confusion Matrix for XGBoost (TN=565, FP=69, FN=87, TP=660; Sensitivity=88.4%, Specificity=89.1%).",
               max_h=2.3 * 72)

    add_section(story, s, "1.3", "Fold 1 Root-Cause Investigation (Patient P1 Divergence)")
    add_p(story, s, (
        "While Folds 2–5 achieved AUC 0.938–0.977, Fold 1 dropped to 0.804 (SVM) and 0.771 (XGBoost). "
        "<code>fold1_analysis.py</code> traced this to <b>Patient P1</b>, who supplies 184 of Fold 1's 185 AF segments: "
        "P1's AF episodes are unusually regular (mean RMSSD = <b>124.4 ms</b> vs 300.9 ms in training folds, delta = -176.0 ms), "
        "while P1's NSR segments show strong respiratory sinus arrhythmia (RMSSD = <b>161.3 ms</b>)—higher than P1's own AF! "
        "Consequently, RMSSD rank-biserial effect size <code>|r|</code> collapsed from 0.77+ to <b>0.059</b> in Fold 1."
    ))
    add_figure(story, s, os.path.join(FIG_DIR, "fold1_overlap_heatmap.png"),
               "Figure 6.3: Feature separation effect size (|rank-biserial r|) across all 5 folds showing Fold 1 collapse.",
               max_h=2.7 * 72)

    add_section(story, s, "1.4", "Context-Aware False Positive Discovery & Signal-Quality Gate")
    add_p(story, s, (
        "<b>1. Clean NSR Control Condition (<code>fp_analysis.py</code>):</b> On clean non-AF segments (<code>n=634</code>), "
        "false-positive rates were <b>8.36%</b> (53/634, SVM) and <b>10.88%</b> (69/634, XGBoost). Because 95.1% of NSR "
        "segments occurred nearly motionless (median MAI = 0.008 g), Chi-square and Mann-Whitney tests found no significant "
        "context effect (p &gt; 0.14)—a clean control condition."
    ))
    add_p(story, s, (
        "<b>2. Motion-Corrupted Noise Segments (<code>noise_fp_analysis.py</code>):</b> Scoring the 219 usable Noise segments "
        "revealed false-alarm rates of <b>83.56%</b> (183/219, SVM) and <b>78.08%</b> (171/219, XGBoost)—a <b>7–10× risk ratio</b> "
        "over clean NSR! Why? Artifact breaks Pan-Tompkins peak detection, inflating CVNN (0.321 mean) above AF itself (0.250). "
        "Inside Noise, movement quartiles showed near-ceiling alarm rates across all quartiles (XGB: 78.2%, 76.4%, 85.2%, 72.7%; "
        "Spearman <code>rho = -0.066, p = 0.328</code>), meaning the covariate test is <b>saturated</b> (not evidence that motion doesn't matter!)."
    ))
    add_figure(story, s, os.path.join(FIG_DIR, "noise_fp_analysis_xgb.png"),
               "Figure 6.4: XGBoost Noise false-alarm analysis: MAI boxplots (left), near-ceiling alarm rates across quartiles (middle), and P(AF) scatter (right).",
               max_h=2.4 * 72)

    add_p(story, s, (
        "<b>3. Signal-Quality Gate (<code>quality_gate.py</code>):</b> Quality score medians cleanly separated Noise (<b>0.564</b>), "
        "AF (<b>0.860</b>), and NSR (<b>1.000</b>) (Mann-Whitney <i>p</i> &lt; 0.0001). Sweeping <code>tau &#8712; [0, 1]</code> "
        "gives an actionable operating ladder: at recommended <b>tau = 0.49</b>, the gate retains <b>80.3%</b> AF sensitivity "
        "(600/747) while rejecting <b>41.2%</b> of Noise (91/221), dropping Noise FA from 77.4% to 68.5%."
    ))
    add_figure(story, s, os.path.join(FIG_DIR, "quality_gate_curve.png"),
               "Figure 6.5: Signal-Quality Gate Pareto operating curve (Noise/NSR FA rate vs AF sensitivity retained).",
               max_h=2.6 * 72)

    add_section(story, s, "1.5", "External Validation Results on MIT-BIH AFDB (79,919 Windows)")
    add_table(story, s,
        ["Dataset &amp; Cohort", "Model", "Accuracy", "F1-Score", "ROC-AUC", "Sensitivity", "Specificity", "PPV"],
        [
            ["CACHET-CADB (1,381 segs, OOF)", "SVM (RBF)", "0.877", "0.881", "0.937", "0.843", "0.916", "0.922"],
            ["CACHET-CADB (1,381 segs, OOF)", "XGBoost", "0.887", "0.894", "0.928", "0.884", "0.891", "0.905"],
            ["<b>MIT-BIH AFDB (79,919 win, zero retrain)</b>", "SVM (RBF)", "<b>0.883</b>", "<b>0.840</b>", "<b>0.936</b>", "<b>0.825</b>", "0.918", "0.857"],
            ["<b>MIT-BIH AFDB (79,919 win, zero retrain)</b>", "XGBoost", "0.803", "0.681", "<b>0.936</b>", "0.566", "<b>0.944</b>", "0.857"],
        ],
        col_widths=[145, 58, 50, 50, 50, 55, 55, 45]
    )
    add_p(story, s, (
        "<b>Key Interpretation:</b> Cross-database ROC-AUC stayed <b>0.936</b> for both models—proving the 10 HRV dispersion "
        "features transfer directly from chest wearables to hospital Holter ECGs. Note that XGBoost's sensitivity dropped to "
        "0.566 at the default 0.50 probability cutoff (while AUC remained 0.9365), indicating threshold calibration shift across "
        "hardware/peak detectors (<code>gqrs</code> vs <code>pantompkins1985</code>), whereas SVM remained well calibrated."
    ))
    add_figure(story, s, os.path.join(FIG_DIR, "mitbih_roc.png"),
               "Figure 6.6: MIT-BIH AFDB external validation ROC curves (23 records, 79,919 windows; zero retraining).",
               max_h=2.5 * 72)

    # =========================================================================
    # CHAPTER 2: VERIFIED RESEARCH REFERENCES & LIMITATIONS (PARTS 11 & 12)
    # =========================================================================
    add_chapter(story, s, 2, "Research Literature & Medical/Engineering Limitations")

    add_section(story, s, "2.1", "Verified Research Papers Behind This Project (Part 11)")
    add_table(story, s,
        ["Ref &amp; Year", "Authors &amp; Title", "Dataset &amp; Method / Key Result", "Relevance &amp; Limitation"],
        [
            ["<b>[B1]</b> 2022<br/><code>10.3389/fcvm.2022.893090</code>", "Kumar et al., <i>CACHET-CADB: A Contextualized Ambulatory ECG Arrhythmia Database</i>", "24 subjects, 259 days, 1,602 10 s annotations + 32-col context", "Primary dataset; enables FP vs context study. Sparse labels."],
            ["<b>[B2]</b> 2022<br/><code>10.3390/jcm11144004</code>", "Buś, Jędrzejewski &amp; Guzik, <i>Using mRMR to Select Minimal HRV Sets for AF</i>", "&gt;53,000 60 s ECGs; mRMR + HRV", "Template for mRMR dispersion reduction; used 60 s vs our 10 s."],
            ["<b>[B3]</b> 2022<br/><code>10.1016/j.ijmedinf.2022.104790</code>", "Jahan et al., <i>Short-term AF detection using ECG: Comparison of ML</i>", "10–20 beat short segments; ML classifiers benchmark", "Same DTU research group; no false-alarm context analysis."],
            ["<b>[B4]</b> 2017<br/><code>10.1109/EMBC.2017.8037253</code>", "Andersen, Poulsen &amp; Puthusserypady, <i>AF Detection Based on IBI &amp; SVM</i>", "MIT-BIH AFDB; RR features + SVM (~96.8% acc)", "Clean clinical benchmark motivating wearable gap."],
            ["<b>[B5]</b> 2019<br/><code>10.1056/NEJMoa1901183</code>", "Perez et al., <i>Large-Scale Assessment of a Smartwatch (Apple Heart Study)</i>", "419,297 participants; only ~34% alerts confirmed AF", "Real-world false-positive evidence justifying our work."],
            ["<b>[P6]</b> 1985<br/><code>10.1109/TBME.1985.325532</code>", "Pan &amp; Tompkins, <i>A Real-Time QRS Detection Algorithm</i>", "MIT-BIH; bandpass + diff + square + MWI + adaptive thresh", "Exact QRS detector algorithm used via NeuroKit2."],
            ["<b>[P7]</b> 2005<br/><code>10.1109/TPAMI.2005.159</code>", "Peng, Long &amp; Ding, <i>mRMR Feature Selection</i>", "Mutual information relevance minus/quotient redundancy", "Mathematical basis of mrmr_selector.py."],
            ["<b>[P8]</b> 2016<br/><code>10.1145/2939672.2939785</code>", "Chen &amp; Guestrin, <i>XGBoost: Scalable Tree Boosting</i>", "Regularized 2nd-order gradient boosted trees", "Core classifier #2 in train_xgboost.py."],
            ["<b>[P9]</b> 2017/2018<br/>(IEEE IoTJ / RBME)", "Satija, Ramkumar &amp; Manikandan, <i>Real-Time Signal Quality-Aware ECG Telemetry</i> &amp; <i>SQA Review</i>", "MIT-BIH / PhysioNet; lightweight SQA before transmission", "Theoretical foundation for our Signal-Quality Gate."],
        ],
        col_widths=[80, 145, 138, 145]
    )
    add_callout(story, s, "CITATION HYGIENE WARNING (FROM References_Zeroth_Review.md)",
        "Do NOT cite 'Hasan MI, Motin MA (2025)' in your viva or thesis—References_Zeroth_Review.md noted it could not be "
        "verified in indexed databases. Also ensure the 2022 IJMI paper is cited under Jahan et al., not 'Islam & Motin'.",
        kind="warn")

    add_section(story, s, "2.2", "Medical & Engineering Limitations (Part 12)")
    add_b(story, s, "<b>Dataset Bias &amp; Small Cohort:</b> Only 23 usable subjects; only 7 contain both AF and NSR; 3 are healthy controls (<code>PNSR-*</code>). Small cohorts cause high inter-fold variance (e.g., Patient P1 in Fold 1).")
    add_b(story, s, "<b>Patient-Level Leakage Hazard:</b> Mitigated via <code>GroupKFold</code> and inside-fold SMOTE, though 33 overlapping annotated segments exist within parts.")
    add_b(story, s, "<b>Threshold Calibration Shift:</b> XGBoost maintained AUC=0.9365 on MIT-BIH yet dropped to 56.6% sensitivity at the 0.5 cutoff—showing probability thresholds must be recalibrated per sensor/peak-detector.")
    add_b(story, s, "<b>Asymmetric Clinical Risk:</b> False negatives risk untreated stroke; false positives risk ER burden and alert fatigue.")
    add_callout(story, s, "MANDATORY CLINICAL DISCLAIMER",
        "This software is an academic B.Tech research prototype for retrospective signal analysis. It has NOT undergone "
        "prospective clinical trials, FDA 510(k), or CE medical-device certification, and MUST NOT be used for clinical diagnosis.",
        kind="alert")

    # =========================================================================
    # CHAPTER 3: 108 TECHNICAL INTERVIEW QUESTIONS & ANSWERS (PART 13)
    # =========================================================================
    add_chapter(story, s, 3, "Technical Interview Preparation (108 Q&As Across 12 Topics)")

    cats = [
        ("3.1", "Basic Python (9 Q&As)", [
            ("Beginner", "What does <code>if __name__ == '__main__':</code> do?", "It ensures test/execution code runs only when the script is invoked directly, not when imported by <code>main.py</code>."),
            ("Beginner", "Why do we put <code>sys.path.insert(0, PROJECT_ROOT)</code> at the top of <code>src/</code> files?", "So Python finds <code>config/config.py</code> regardless of which directory the user runs the script from."),
            ("Beginner", "What is a Python virtual environment (<code>venv</code>)?", "An isolated Python copy with project-specific package versions (e.g., scikit-learn 1.9.0, xgboost 3.3.0) preventing global conflicts."),
            ("Intermediate", "What is a <code>@dataclass</code> in <code>unisens_reader.py</code>?", "A decorator that auto-creates <code>__init__</code> and structured fields for metadata objects like <code>SignalEntry</code> and <code>UnisensRecording</code>."),
            ("Intermediate", "Why use <code>os.path.join()</code> instead of string concatenation with <code>'/'</code> or <code>'\\\\'</code>?", "It constructs OS-independent paths cleanly across Windows and Linux."),
            ("Intermediate", "What is the purpose of <code>argparse</code> in <code>main.py</code>?", "Parses command-line flags like <code>--phases 4 5 6</code> into Python variables so individual stages can run selectively."),
            ("Advanced", "Why does <code>feature_pipeline.py</code> write to <code>.tmp</code> and call <code>os.replace()</code>?", "Atomic file replacement prevents leaving a corrupted half-written CSV if the 20-minute run is interrupted."),
            ("Intermediate", "Why does <code>logger.py</code> check <code>if not logger.handlers:</code>?", "Calling <code>get_logger()</code> multiple times would otherwise attach duplicate console/file handlers and print every log line repeatedly."),
            ("Practical", "How does <code>from __future__ import annotations</code> help?", "It postpones evaluation of type annotations like <code>tuple[np.ndarray, int]</code> as strings, avoiding forward-reference errors."),
        ]),
        ("3.2", "NumPy, Pandas & SciPy (9 Q&As)", [
            ("Beginner", "Why use NumPy arrays instead of Python lists for ECG?", "NumPy stores homogeneous C arrays (e.g., <code>float32</code>), enabling vectorized math 50–100× faster with minimal RAM."),
            ("Beginner", "What does <code>np.diff(rpeaks)</code> compute?", "Adjacent differences <code>rpeaks[k+1] - rpeaks[k]</code>—giving beat-to-beat durations in samples."),
            ("Intermediate", "What does <code>np.fromfile(path, dtype='&lt;i2', count=..., offset=...)</code> do?", "Seeks directly to a byte offset in <code>ecg.bin</code> and reads signed little-endian 16-bit integers without loading the 60 MB file."),
            ("Intermediate", "Why use <code>ddof=1</code> in <code>np.std(rr, ddof=1)</code>?", "Computes sample standard deviation (dividing by N-1 instead of N), unbiased for short 10-beat segments."),
            ("Beginner", "What is the difference between a Pandas <code>DataFrame</code> and <code>Series</code>?", "A Series is a single 1-D labelled column; a DataFrame is a 2-D table of aligned Series (like <code>hrv_features.csv</code>)."),
            ("Intermediate", "Why did merging <code>hrv_features.csv</code> and <code>segment_index.csv</code> raise <code>KeyError: 'subject'</code>?", "Both frames had a <code>subject</code> column, so naive merge renamed them <code>subject_x</code> and <code>subject_y</code>; dropping overlapping columns fixed it."),
            ("Intermediate", "What does <code>pd.qcut(..., 4)</code> do in <code>noise_fp_analysis.py</code>?", "Splits MovementAcceleration into 4 equal-count quartile bins derived from the actual data distribution."),
            ("Advanced", "Why use <code>butter(..., output='sos')</code> + <code>sosfiltfilt</code> instead of <code>ba</code>?", "Second-Order Sections prevent floating-point polynomial instability in IIR filters, and <code>sosfiltfilt</code> eliminates phase delay."),
            ("Advanced", "Why use <code>scipy.signal.resample_poly</code> instead of <code>resample</code> or slicing <code>[::4]</code>?", "Slicing aliases high frequencies; FFT <code>resample</code> assumes periodicity (edge ringing); <code>resample_poly</code> applies time-domain anti-alias FIR filtering."),
        ]),
        ("3.3", "ECG Fundamentals (9 Q&As)", [
            ("Beginner", "What do the P, QRS, and T waves represent?", "P = atrial depolarization; QRS = ventricular depolarization; T = ventricular repolarization."),
            ("Beginner", "Why is the R-peak easiest to detect automatically?", "It is the tallest (0.5–2.0 mV), sharpest upward spike of each cardiac cycle."),
            ("Beginner", "What is an RR interval and how do you convert it to BPM?", "Time between consecutive R-peaks in ms; <code>HR = 60,000 / RR_ms</code>."),
            ("Intermediate", "What are the two ECG hallmarks of Atrial Fibrillation?", "Absent P waves (replaced by chaotic f-waves) and irregularly irregular RR intervals."),
            ("Intermediate", "Why does AFib increase stroke risk 5-fold?", "Quivering atria fail to pump cleanly, causing blood stasis in the left atrial appendage and clot formation."),
            ("Intermediate", "What is the role of the AV node during AFib?", "It delays and irregularly filters chaotic 400/min atrial impulses so ventricles beat irregularly without arresting."),
            ("Advanced", "Why do we detect AFib from HRV instead of P waves in wearables?", "Low-amplitude (0.1 mV) P waves are easily buried by chest-electrode noise, whereas tall R-peaks survive."),
            ("Intermediate", "What is Respiratory Sinus Arrhythmia (RSA)?", "Natural heart-rate acceleration on inhale and slowing on exhale—which caused high NSR RMSSD (161 ms) in Patient P1."),
            ("Practical", "What is the physiological meaning of <code>MIN_RR_MS=300</code> and <code>MAX_RR_MS=2000</code>?", "Bounds valid heart rates to 30–200 BPM, discarding double-detections (&lt;300 ms) and missed beats (&gt;2000 ms)."),
        ]),
        ("3.4", "Biomedical Signal Processing (9 Q&As)", [
            ("Beginner", "What is the Nyquist frequency for 256 Hz ECG?", "128 Hz (<code>fs/2</code>)—more than 3× the ~40 Hz maximum diagnostic ECG frequency."),
            ("Beginner", "What noise sits below 0.5 Hz and how is it removed?", "Baseline wander from breathing/sweat; removed by the 0.5 Hz high-pass edge of our Butterworth bandpass."),
            ("Beginner", "Why is our notch filter centered at 50 Hz?", "AC mains power frequency in India/Europe (Denmark, where CACHET-CADB was recorded) is 50 Hz."),
            ("Intermediate", "What does Quality Factor <code>Q=35</code> mean in <code>iirnotch(50, 35, fs)</code>?", "Bandwidth = <code>50/35 ≈ 1.43 Hz</code>—narrow enough to spare nearby ECG waves while catching slight grid drift."),
            ("Intermediate", "Why do we filter BEFORE downsampling from 1024 to 256 Hz?", "To remove 50+ Hz noise before decimation so high-frequency interference cannot alias into lower bands."),
            ("Intermediate", "Why clip raw ECG to <code>[-5.0, +5.0] mV</code> first?", "Prevents sudden electrode-detachment saturation spikes from inducing severe oscillatory ringing in IIR filters."),
            ("Advanced", "Explain how NeuroKit2's <code>pantompkins1985</code> finds R-peaks.", "Bandpass (5–15 Hz) &#8594; derivative &#8594; squaring &#8594; 150 ms moving-window integration &#8594; adaptive dual-thresholding + refractory check."),
            ("Advanced", "Why is frequency-domain HRV (LF/HF) disabled in our project?", "Resolving LF at 0.04 Hz requires at least 1/0.04 = 25 seconds (ideally 5 min); our segments are only 10 seconds."),
            ("Project-Specific", "Why is <code>ECTOPIC_FILTER_ENABLED = False</code>?", "A 20% local-median filter deleted 48.5% of AF beats and 25.7% of AF segments—removing the clearest irregular AF cases."),
        ]),
        ("3.5", "Dataset Questions (9 Q&As)", [
            ("Beginner", "What is CACHET-CADB and why was it chosen?", "Contextualized Ambulatory ECG Arrhythmia Database (Kumar et al. 2022) pairing wearable ECG with physical context."),
            ("Beginner", "What are the 4 raw classes in CACHET-CADB?", "<code>1=AF</code> (747), <code>2=NSR</code> (615), <code>3=Noise</code> (221), <code>4=Other</code> (19) = 1,602 total segments."),
            ("Intermediate", "How did you verify 1=AF and 2=NSR (not vice versa)?", "Three checks: RR irregularity (7× RMSSD gap), device firmware <code>HrvRmssd</code> column, and <code>PNSR-*</code> controls having 0 class-1 segments."),
            ("Intermediate", "Why are there 23 usable subjects instead of 24?", "P20 and P22 do not exist; P16 exists on disk but has zero usable annotations."),
            ("Intermediate", "Why are sample indices in <code>annotation.csv</code> part-relative?", "Sensor file rotation resets sample indices per part folder (<code>0</code>, <code>1</code>, ..., <code>4-last</code>), verified by <code>validate_index()</code>."),
            ("Intermediate", "How does <code>context.xlsx</code> align with ECG segments?", "<code>context.xlsx</code> is sampled every 10 seconds (<code>Time rel [s]</code>), matching our 10 s segments 1-to-1 via <code>int(t_start_sec // 10)</code>."),
            ("Advanced", "Why did you exclude <code>CONTEXT_DEVICE_HRV_COLUMNS</code> from ML training?", "Training on firmware-computed HRV would be circular (predicting AF from someone else's algorithm); we use them only for sanity checks."),
            ("Project-Specific", "How were the 19 'Other' segments handled?", "Mapped to non-AF (label 0) because 19 samples cannot support a separate class and screening asks 'AF vs not-AF'."),
            ("Project-Specific", "What is MIT-BIH AFDB and how was it used?", "25 clinical 250 Hz Holter records (23 with signals, 79,919 clean 10 s windows) used purely as a zero-retraining external test set."),
        ]),
        ("3.6", "Machine Learning (9 Q&As)", [
            ("Beginner", "What is supervised binary classification?", "Learning a mapping from feature vector <i>x</i> to binary label <i>y &#8712; {0, 1}</i> using annotated examples."),
            ("Beginner", "Why do we standardize features before SVM and Logistic Regression?", "Features span 0.1 (CVNN) to 800 ms (MeanNN); without <code>StandardScaler</code>, large-scale features dominate distance/regularization."),
            ("Intermediate", "Why does XGBoost NOT need <code>StandardScaler</code>?", "Decision trees split one feature at a threshold (<code>x_j &gt; t</code>), which is invariant to monotone rescaling."),
            ("Intermediate", "How does mRMR differ from univariate correlation ranking?", "mRMR maximizes relevance to the label while penalizing redundancy with already-selected features (avoiding picking both RMSSD and SD1 first)."),
            ("Intermediate", "What did mRMR reveal about our 20 HRV features?", "All 10 kept features are dispersion metrics; all 4 fragmentation indices (PAS, PIP, IALS, PSS) were dropped with zero AUC loss."),
            ("Intermediate", "How does SMOTE work and where MUST it run?", "Interpolates synthetic minority samples between nearest neighbors; MUST run strictly inside each training fold after splitting."),
            ("Advanced", "How does XGBoost handle class imbalance without SMOTE?", "Sets <code>scale_pos_weight = n_neg / n_pos</code> inside each training fold, upweighting AF gradients."),
            ("Practical", "Why use <code>GroupKFold</code> instead of <code>StratifiedKFold</code>?", "<code>StratifiedKFold</code> splits segments of the same patient across train and test, causing severe patient-identity data leakage."),
            ("Project-Specific", "Why is <code>train_logreg.py</code> in the repo yet unrun?", "It was scripted as an interpretable linear baseline matching SVM/XGBoost protocols, but not yet wired into <code>main.py</code>."),
        ]),
        ("3.7", "Deep Learning (9 Q&As)", [
            ("Beginner", "How does Deep Learning differ from our HRV ML pipeline?", "DL learns hierarchical filters directly from raw ECG arrays, whereas our pipeline hand-crafts 20 HRV features first."),
            ("Beginner", "What is an activation function like ReLU or Sigmoid?", "Non-linear functions (<code>ReLU(x)=max(0,x)</code>; <code>Sigmoid(z)=1/(1+e^-z)</code>) enabling neural nets to model curved boundaries and probabilities."),
            ("Beginner", "Define Epoch, Batch Size, and Learning Rate.", "Epoch = 1 pass over all training samples; Batch size = samples per weight update; Learning rate = gradient step size."),
            ("Intermediate", "Did you implement any CNN, RNN, or LSTM in this project?", "No—honestly, only classical ML (SVM, XGBoost, unrun LogReg) is implemented. DL is future scope."),
            ("Intermediate", "How would a 1D-CNN detect AFib on raw ECG?", "Convolutional kernels learn QRS/P-wave/f-wave templates along time, pooling across 2,560 samples."),
            ("Intermediate", "Why would a 1D-CNN struggle on raw CACHET-CADB today?", "With only 1,381 segments from 23 subjects, a deep CNN easily memorizes patient baseline morphology rather than AF."),
            ("Advanced", "What loss function is used for binary DL (and XGBoost logistic)?", "Binary Cross-Entropy: <code>-[y log(p) + (1-y) log(1-p)]</code>."),
            ("Advanced", "How could RNN/BiLSTM complement CNNs for AFib?", "CNN extracts local beat morphology while BiLSTM tracks irregular beat-to-beat timing across the window."),
            ("Practical", "Why are classical HRV models better for smartwatch battery life?", "Computing 10 RR statistics + shallow trees takes microseconds vs millions of multiply-adds in CNNs."),
        ]),
        ("3.8", "Model Architecture (9 Q&As)", [
            ("Beginner", "What is a Support Vector Machine (SVM)?", "A classifier that finds the hyperplane maximizing the geometric margin between two classes."),
            ("Intermediate", "What does the RBF kernel do in SVM?", "Projects data into a curved similarity space via <code>exp(-gamma ||x_i - x_j||^2)</code> so non-linearly separable AF/NSR can be separated."),
            ("Intermediate", "How does SVM produce probabilities (<code>predict_proba</code>)?", "Setting <code>probability=True</code> fits Platt scaling (logistic regression on decision scores via internal CV)."),
            ("Intermediate", "Explain XGBoost architecture in simple terms.", "300 sequential depth-4 decision trees where each new tree corrects the residual log-loss errors of prior trees."),
            ("Intermediate", "What do <code>subsample=0.8</code> and <code>colsample_bytree=0.8</code> prevent?", "Each tree sees only 80% of rows and 80% of features, reducing tree correlation and overfitting."),
            ("Intermediate", "Why cap XGBoost at <code>max_depth=4</code> instead of 6 or 10?", "Shallow trees prevent memorizing individual patients in a 23-subject dataset."),
            ("Advanced", "Which features mattered most to XGBoost?", "<code>MCVNN</code> (34.5% gain) and <code>IQRNN</code> (19.8% gain)—both robust normalized/quartile dispersion measures."),
            ("Advanced", "What is the architecture of <code>svm_final.joblib</code>?", "A scikit-learn <code>Pipeline([('scaler', StandardScaler), ('svm', SVC)])</code> so scaling happens automatically at inference."),
            ("Practical", "Why does <code>train_xgboost.py</code> set <code>booster.feature_names = list(feature_cols)</code>?", "Stores human-readable feature names inside the saved booster for inspection and importance plotting."),
        ]),
        ("3.9", "Model Evaluation (9 Q&As)", [
            ("Beginner", "Define TP, TN, FP, and FN in AFib detection.", "TP=AF caught; TN=NSR cleared; FP=NSR/Noise false alarm; FN=missed AFib."),
            ("Beginner", "Why is Recall (Sensitivity) critical in AFib screening?", "Missing AFib (FN) leaves a patient exposed to a 5× stroke risk without anticoagulation."),
            ("Intermediate", "Why is Precision (PPV) equally vital for wearables?", "Low PPV (like Apple Heart Study's 34%) floods ERs with anxious healthy users and causes alert fatigue."),
            ("Intermediate", "Why report Pooled OOF metrics instead of averaging 5 fold scores?", "Fold class balances differ wildly (some folds are mostly one cohort); pooling gives exact system-wide performance across all 1,381 segments."),
            ("Intermediate", "What does ROC-AUC = 0.937 mean intuitively?", "A randomly chosen AF segment has a 93.7% chance of receiving a higher AF probability than a randomly chosen non-AF segment."),
            ("Intermediate", "When is a Precision-Recall curve better than ROC?", "When positives are rare or false positives dominate—PR puts FP directly in the precision denominator."),
            ("Advanced", "Explain why Fold 1 AUC dropped to 0.77–0.80.", "Patient P1 (184/185 Fold-1 AF segments) has organized AF (RMSSD 124.4 ms) and high-RSA NSR (161.3 ms), inverting feature separation."),
            ("Advanced", "Why did XGBoost MIT-BIH sensitivity drop to 56.6% while AUC stayed 0.9365?", "Probability calibration shifted across datasets/detectors, so the fixed 0.50 cutoff became too conservative; ranking power (AUC) was unchanged."),
            ("Practical", "What is rank-biserial correlation <code>r = 1 - 2U/(n1*n2)</code>?", "Non-parametric effect size paired with Mann-Whitney U measuring distribution overlap (0=identical, ±1=perfect separation)."),
        ]),
        ("3.10", "Project Architecture (9 Q&As)", [
            ("Beginner", "How is <code>config/config.py</code> used across the project?", "Acts as Single Source of Truth—changing <code>N_FEATURES_TO_SELECT</code> or <code>POWERLINE_FREQ_HZ</code> updates every module."),
            ("Beginner", "What is the role of <code>segment_index.csv</code>?", "Decouples downstream ML code from the messy Unisens folder hierarchy by indexing offsets, labels, and context rows."),
            ("Intermediate", "What phases does <code>main.py</code> execute vs standalone modules?", "<code>main.py</code> runs Phases 1–8; <code>noise_fp_analysis.py</code>, <code>quality_gate.py</code>, <code>fold1_analysis.py</code>, <code>pr_curves.py</code>, and <code>mitbih_validation.py</code> run standalone."),
            ("Intermediate", "How does <code>fp_analysis.py</code> look up context for each segment?", "Reads <code>context_path</code> (cached per Excel file) and indexes row <code>int(t_start_sec // 10)</code>."),
            ("Intermediate", "Why is scoring Noise segments in <code>noise_fp_analysis.py</code> NOT data leakage?", "Because <code>DROP_NOISE_FROM_TRAINING=True</code> kept all 221 Noise segments completely out of model training."),
            ("Intermediate", "How does the Signal-Quality Gate score each segment?", "Combines implied HR (&gt;90 bpm), CVNN (&gt;0.22), and beat count (&gt;18) into <code>quality_score &#8712; [0, 1]</code>."),
            ("Advanced", "Explain the trade-off controlled by threshold <code>tau</code> in <code>quality_gate.py</code>.", "Higher <code>tau</code> rejects more Noise (cutting false alarms) at the cost of rejecting some true rapid AF (lower sensitivity)."),
            ("Practical", "Does the project have a web API, database, or dashboard running?", "No—everything runs as local Python CLI scripts writing CSVs, JSONs, <code>.joblib</code> models, PNGs, and PDFs."),
            ("Practical", "Why did you write custom <code>unisens_reader.py</code> instead of using <code>pyunisens</code>?", "Explicit byte-offset seeking via <code>np.fromfile</code> avoids loading 60 MB files and ensures Python 3.13 compatibility."),
        ]),
        ("3.11", "Coding & Debugging (9 Q&As)", [
            ("Beginner", "Why did changing a filter parameter in <code>config.py</code> not change SVM AUC?", "Phase 3 and Phase 4 load cached <code>hrv_features.csv</code> and <code>selected_features.json</code> unless cleared or run with <code>resume=False</code>."),
            ("Beginner", "How do you fix <code>UnicodeEncodeError</code> in Windows PowerShell?", "Set <code>$env:PYTHONIOENCODING='utf-8'</code> before executing Python."),
            ("Intermediate", "What bug occurred when `N_FEATURES_TO_SELECT` was 20?", "With 20 total features, mRMR selected all 20 (a no-op); reducing it to 10 proved half the features achieve the same AUC."),
            ("Intermediate", "What happened when <code>SAMPLING_FREQUENCY</code> was initially 256 instead of 1024?", "All time intervals and heart rates were wrong by 4× until verified against <code>unisens.xml</code>."),
            ("Intermediate", "What mismatch exists between <code>hrv_features.py</code> and <code>hrv_features.csv</code> right now?", "<code>hrv_features.py</code> defines 24 features (with 4 <code>ECG_Rate_*</code> metrics), while cached <code>hrv_features.csv</code> still holds the 20 earlier features."),
            ("Advanced", "What differences exist between <code>mitbih_validation.py</code> and the CACHET pipeline?", "MIT-BIH uses <code>gqrs_detect</code>, <code>Q=30</code> notch, <code>IQRNN/median_rr</code> for MCVNN, and natural-log 10-bin ShannonEn."),
            ("Practical", "How do you verify ectopic filter bias in one command?", "Run <code>python tests\\test_ectopic_filter_bias.py</code>."),
            ("Practical", "Why does <code>Dataset/dataset/CACHET-CADB</code> fail Phase 1 re-indexing right now?", "Only 14 subjects' <code>signal/</code> folders are present locally without <code>annotations/</code>; cached CSVs preserve the full 23-subject run."),
            ("Practical", "How would you run <code>train_logreg.py</code> safely?", "Run <code>python src\\models\\train_logreg.py</code>—it reads cached <code>hrv_features.csv</code> and <code>selected_features.json</code> directly."),
        ]),
        ("3.12", "Research & Future Scope (9 Q&As)", [
            ("Beginner", "What is your project's main original research contribution?", "Quantifying the 7–10× false-alarm spike on motion-corrupted Noise segments and mitigating it via a Pareto Signal-Quality Gate."),
            ("Intermediate", "Why is the MovementAcceleration Spearman test inside Noise inconclusive?", "Alarm rate is saturated at ~78–84% across all quartiles (p=0.33), leaving too little outcome variance to detect a slope."),
            ("Intermediate", "What does your MIT-BIH external validation prove?", "10 HRV dispersion features generalize across sensors (wearable &#8594; Holter) with identical AUC = 0.936."),
            ("Intermediate", "What would improve the Signal-Quality Gate next?", "Adding raw-waveform SQIs (baseline wander power, skewness, kurtosis, template matching per Satija et al. 2018)."),
            ("Intermediate", "How could you fix Patient P1 / organized AF errors?", "Combine HRV with P-wave absence / fibrillatory-wave spectral features or train on larger multi-center cohorts."),
            ("Advanced", "How can XGBoost sensitivity on MIT-BIH be restored without hurting AUC?", "Threshold tuning / Platt or isotonic probability calibration on a held-out calibration set."),
            ("Advanced", "How would you make this system real-time on an edge wearable?", "Maintain a 10 s sliding ring buffer at 256 Hz, run causal IIR filtering + lightweight SQA, and export XGBoost via ONNX/C."),
            ("Advanced", "How would Explainable AI (SHAP) help clinicians?", "SHAP values explain per-segment why an alert fired (e.g., 'MCVNN=0.28 pushed P(AF) +0.31')."),
            ("Practical", "Is this ready for hospital deployment?", "No—requires prospective clinical trials, calibration, and regulatory approval (FDA/CDSCO)."),
        ]),
    ]

    for sec_num, cat_title, qa_list in cats:
        _add_qa_section(story, s, sec_num, cat_title, qa_list)

    # =========================================================================
    # CHAPTER 4: PROJECT VIVA, FUTURE SCOPE & ROADMAP (PARTS 14–16)
    # =========================================================================
    add_chapter(story, s, 4, "Project Viva, Future Improvements & Learning Roadmap")

    add_section(story, s, "4.1", "Viva Scripts: 2-Minute, 5-Minute & 10-Minute Explanations (Part 14)")
    add_callout(story, s, "2-MINUTE ELEVATOR PITCH",
        "Our project detects Atrial Fibrillation from 10-second wearable ECG segments and—uniquely—explains why wearable "
        "AF detectors produce false alarms in daily life. Using the CACHET-CADB dataset (23 usable subjects, 1,602 segments), "
        "we preprocess 1024 Hz raw Unisens ECGs down to 256 Hz, detect R-peaks via Pan-Tompkins, extract 20 short-window HRV "
        "features with the ectopic filter deliberately disabled, and select 10 dispersion features via mRMR. Under strict "
        "subject-wise 5-fold GroupKFold, SVM and XGBoost reach 0.937 and 0.928 pooled AUC, and transfer with 0.936 AUC to "
        "79,919 MIT-BIH Holter windows. Crucially, testing on motion-corrupted Noise segments exposes a 78–84% false-alarm "
        "rate (7–10x higher than clean NSR), which our Signal-Quality Gate reduces by rejecting 41.2% of Noise at 80.3% AF sensitivity.",
        kind="viva")

    add_p(story, s, (
        "<b>5-Minute Technical Walkthrough Outline:</b> (1) Clinical motivation: AFib 5× stroke risk + Apple Heart Study 34% PPV; "
        "(2) Data engineering: Unisens 1024 Hz binary parsing, 1=AF/2=NSR verification, part-relative indexing; "
        "(3) DSP &amp; Feature pipeline: 0.5–40 Hz Butterworth SOS + 50 Hz notch + polyphase 256 Hz + Pan-Tompkins + ectopic-filter OFF evidence; "
        "(4) mRMR (20&#8594;10) &amp; GroupKFold + inside-fold SMOTE (SVM 0.937 / XGB 0.928); "
        "(5) Research findings: Fold-1 P1 root cause, Noise 7–10× FA mechanism, Quality Gate tau=0.49, and MIT-BIH 0.936 portability."
    ))
    add_p(story, s, (
        "<b>10-Minute Detailed Viva Structure:</b> Spend 2 min on Heart/AFib/Problem Statement, 2 min on CACHET-CADB &amp; "
        "Hard-Won Invariants, 2 min on Signal Filtering &amp; Ectopic Filter A/B Proof, 2 min on mRMR + GroupKFold Models + "
        "Fold-1 P1 Analysis, and 2 min on Noise False-Alarm Discovery + Quality Gate + MIT-BIH External Validation + Limitations."
    ))

    add_section(story, s, "4.2", "Tough Examiner Questions & Honest, Confident Answers")
    add_table(story, s,
        ["Tough Examiner Question", "Confident, Honest Answer"],
        [
            ["Why didn't you use Deep Learning (CNN/LSTM)?", "With 1,381 segments across 23 subjects, deep networks easily overfit patient identity. Compact 10-feature HRV models generalize cleanly (0.936 AUC on 79,919 MIT-BIH windows) and fit low-power wearables."],
            ["Why is your ectopic filter disabled? Isn't that standard in HRV?", "Yes for normal sinus HRV, but in AFib beat-to-beat >20% jumps ARE the diagnostic signal. Our A/B test proved enabling it deletes 48.5% of AF beats and 25.7% of AF segments."],
            ["Why did Fold 1 drop to 0.77–0.80 AUC?", "We ran <code>fold1_analysis.py</code> and traced it to Patient P1 (184/185 Fold-1 AF segments), whose AF was unusually organized (RMSSD 124.4 ms) while NSR had high RSA (161.3 ms)."],
            ["If Spearman p=0.33 inside Noise, did motion fail to cause FPs?", "No—Noise segments ALREADY represent motion-corrupted ECGs with 78–84% alarm rate vs 8–11% on clean NSR (7–10× risk). Inside Noise, alarms are near-ceiling everywhere, so the test is saturated."],
            ["Why is <code>train_logreg.py</code> unexecuted?", "It was scripted as an interpretable baseline matching SVM/XGBoost protocols and remains ready to run as an immediate next step before thesis submission."],
        ],
        col_widths=[185, 323]
    )

    add_section(story, s, "4.3", "Future Improvements (Clearly Separated from Implemented Work — Part 15)")
    add_b(story, s, "<b>Already Implemented:</b> 8-phase CACHET-CADB pipeline, ectopic A/B test, mRMR-10, SVM &amp; XGBoost GroupKFold, Fold-1 P1 diagnostic, Noise FP discovery, Quality Gate sweep, MIT-BIH AFDB external validation (79,919 windows).")
    add_b(story, s, "<b>Immediate Next (Code Ready / Low Effort):</b> Execute <code>train_logreg.py</code>; re-run <code>hrv_features.py</code> (with 4 rate features) when full CACHET-CADB is mounted; unify minor formula differences in <code>mitbih_validation.py</code>; calibrate XGBoost threshold on MIT-BIH.")
    add_b(story, s, "<b>Long-Term Future Scope:</b> Raw-waveform SQI features (Satija et al. 2018), hybrid 1D-CNN/BiLSTM on larger cohorts, SHAP explainability per segment, real-time sliding-window streaming, and Edge/Mobile deployment (ONNX / TFLite).")

    add_section(story, s, "4.4", "9-Level Independent Learning Roadmap (Part 16)")
    add_table(story, s,
        ["Level &amp; Topic", "What to Practice", "Self-Check Question"],
        [
            ["<b>L1: Python Basics</b>", "Write functions, loops, dicts, file paths, <code>argparse</code>", "Can you explain <code>if __name__ == '__main__'</code>?"],
            ["<b>L2: NumPy/Pandas/SciPy</b>", "Slice arrays, read binary <code>int16</code>, merge DataFrames safely", "Why did merging on <code>segment_id</code> fail if both frames had <code>subject</code>?"],
            ["<b>L3: ECG Fundamentals</b>", "Run <code>Phase01_Biomedical_Fundamentals.py</code>, sketch PQRST &amp; AFib", "Why are P waves absent and RR erratic in AFib?"],
            ["<b>L4: Digital Signal Processing</b>", "Plot raw vs filtered ECGs in <code>ecg_filter.py</code>", "Why SOS + <code>sosfiltfilt</code> before <code>resample_poly</code>?"],
            ["<b>L5: Machine Learning</b>", "Trace <code>train_svm.py</code> &amp; <code>train_xgboost.py</code> step by step", "Why must <code>StandardScaler</code> &amp; <code>SMOTE</code> run inside CV folds?"],
            ["<b>L6: Deep Learning Theory</b>", "Study 1D-CNN vs tabular HRV trade-offs on small cohorts", "Why did classical ML beat DL for a 23-subject dataset?"],
            ["<b>L7: Full Pipeline Execution</b>", "Run <code>main.py --phases 4 5 6 7 8</code> and standalone scripts", "Which cached files must be deleted after changing <code>N_FEATURES_TO_SELECT</code>?"],
            ["<b>L8: Debugging &amp; Optimization</b>", "Run <code>test_ectopic_filter_bias.py</code> and <code>fold1_analysis.py</code>", "How did P1 invert Fold 1's RMSSD effect size?"],
            ["<b>L9: Research &amp; Viva Prep</b>", "Rehearse 2/5/10-min pitches &amp; read Kumar 2022 + Perez 2019", "Can you defend every number in Table 1 without notes?"],
        ],
        col_widths=[115, 195, 198]
    )

    add_section(story, s, "4.5", "Glossary of Key Terms & Final Revision Checklist")
    add_table(story, s,
        ["Term", "Plain-English Definition"],
        [
            ["<b>AFib (Atrial Fibrillation)</b>", "Chaotic atrial firing causing absent P waves and irregularly irregular RR intervals."],
            ["<b>NSR (Normal Sinus Rhythm)</b>", "Healthy regular heartbeat driven by the SA node with clear P-QRS-T waves."],
            ["<b>HRV (Heart Rate Variability)</b>", "Statistical variation in time intervals between consecutive R-peaks (ms)."],
            ["<b>mRMR</b>", "Minimum Redundancy Maximum Relevance: picks features predictive of AFib yet non-redundant with each other."],
            ["<b>GroupKFold</b>", "Cross-validation ensuring all segments of one patient stay in either train or test (prevents data leakage)."],
            ["<b>SMOTE</b>", "Synthetic Minority Over-sampling Technique: balances training classes inside each training fold."],
            ["<b>MAI</b>", "Movement Acceleration Index (<code>MovementAcceleration [g]</code>) from chest accelerometer."],
            ["<b>Signal-Quality Gate (tau)</b>", "Pre-classifier readability filter rejecting corrupted segments scoring below threshold <code>tau</code>."],
        ],
        col_widths=[145, 363]
    )
    add_callout(story, s, "FINAL VIVA REVISION CHECKLIST",
        "[ ] Know the 5 verified invariants: 1024->256 Hz | 1=AF, 2=NSR | 10 s windows (no LF/HF) | Ectopic filter OFF | 23 usable subjects. "
        "[ ] Know pooled CACHET results: SVM AUC 0.9375 (Acc 87.7%, F1 88.1%), XGBoost AUC 0.9279 (Acc 88.7%, F1 89.4%). "
        "[ ] Know main contribution: Noise FA 78.1-83.6% vs NSR 8.4-10.9% (7-10x risk); Quality Gate tau=0.49 (41.2% Noise rej, 80.3% AF sen). "
        "[ ] Know Fold 1 root cause (Patient P1) and MIT-BIH external validation (79,919 windows, AUC 0.936). "
        "[ ] Be honest about partial/unexecuted work (train_logreg.py, 4 code-only rate features, partial local CACHET signal copy, no DL).",
        kind="success")


if __name__ == "__main__":
    build_volume(
        "Volume_6_Results_Research_and_Interview_Prep.pdf",
        vol_num=6,
        vol_title="Results, Research and Technical Interview Preparation",
        subtitle="Parts 10–16: Actual Results, Fold-1 & Noise Analysis, Quality Gate, MIT-BIH Validation, Papers, 108 Q&As, Viva & Roadmap",
        scope_items=[
            "All verified CACHET-CADB, Fold-1, Noise FP, Quality Gate, and MIT-BIH AFDB metrics & figures",
            "Genuine research references with verified DOIs and citation-hygiene notes",
            "Medical & engineering limitations plus clinical-device disclaimer",
            "108 beginner-to-advanced interview Q&As across all 12 technical categories",
            "2/5/10-minute viva scripts, tough examiner Q&As, future scope, 9-level roadmap, glossary & checklist",
        ],
        populate_fn=populate,
    )
