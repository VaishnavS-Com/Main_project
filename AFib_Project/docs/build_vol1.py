"""Build Volume 1: Project Fundamentals and ECG."""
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
    # CHAPTER 1: BIOMEDICAL FOUNDATIONS OF THE HEART AND ECG
    # =========================================================================
    add_chapter(story, s, 1, "Heart Anatomy, Electrophysiology, and ECG Basics")

    add_section(story, s, "1.1", "How a Normal Human Heart Functions")
    add_p(story, s, (
        "At its core, the human heart is a muscular <b>dual-stage mechanical pump</b> driven by a "
        "built-in biological electrical system. Understanding both the <i>plumbing</i> (chambers and blood flow) "
        "and the <i>wiring</i> (electrical conduction) is essential before reading a single line of ECG code."
    ))
    add_p(story, s, (
        "The heart has four chambers arranged in two sides separated by a muscular wall (the septum):"
    ))
    add_b(story, s, "<b>Right Atrium (RA):</b> Receives oxygen-poor (deoxygenated) blood returning from the body via the superior and inferior vena cava, and pushes it downward into the Right Ventricle.")
    add_b(story, s, "<b>Right Ventricle (RV):</b> Pumps deoxygenated blood through the pulmonary artery to the lungs, where carbon dioxide is exchanged for fresh oxygen.")
    add_b(story, s, "<b>Left Atrium (LA):</b> Receives oxygen-rich (oxygenated) blood returning from the lungs via the pulmonary veins, and pushes it into the Left Ventricle.")
    add_b(story, s, "<b>Left Ventricle (LV):</b> The thickest, strongest chamber. It pumps oxygenated blood through the aorta to the entire body (brain, organs, and muscles).")

    add_callout(story, s, "BEGINNER ANALOGY: THE TWO-STAGE PUMP & STADIUM WAVE",
        "Think of the atria as 'priming boosters' that top off the ventricles with the final 20% of blood "
        "(called the 'atrial kick'), and the ventricles as the heavy-duty main pistons. For blood to flow smoothly, "
        "the atria must squeeze FIRST, pause briefly while blood fills the ventricles, and THEN the ventricles squeeze "
        "together from bottom to top. In a healthy heart, electrical depolarization sweeps across muscle cells like "
        "a coordinated 'stadium wave' started by one leader.",
        kind="info")

    add_section(story, s, "1.2", "The Cardiac Electrical Conduction Pathway")
    add_p(story, s, (
        "Heart muscle cells do not wait for commands from the brain to beat—the heart has its own autonomous "
        "<b>electrical conduction system</b> (though the brain's Autonomic Nervous System modulates how fast or slow it fires):"
    ))
    add_table(story, s,
        ["Structure", "Role / Analogy", "Normal Rate / Timing", "What Happens in AFib"],
        [
            ["<b>SA Node</b> (Sinoatrial Node)", "Natural pacemaker in upper Right Atrium", "60–100 BPM at rest", "Overwhelmed by chaotic atrial wavelets (350–600/min)"],
            ["<b>Atrial Myocardium</b>", "Carries impulse across RA &amp; LA", "Produces the <b>P wave</b>", "Quivers chaotically; no uniform contraction; P wave vanishes"],
            ["<b>AV Node</b> (Atrioventricular Node)", "Electrical gatekeeper / tollbooth", "~120 ms physiological delay", "Bombarded randomly; lets only some impulses pass irregularly"],
            ["<b>Bundle of His &amp; Branches</b>", "High-speed electrical highway to ventricles", "Rapid conduction", "Conducts whichever irregular impulses survive the AV gate"],
            ["<b>Purkinje Fibers</b>", "Ventricular distribution network", "Produces the <b>QRS complex</b>", "Ventricles beat at erratic intervals ('irregularly irregular')"],
        ],
        col_widths=[125, 130, 115, 138]
    )

    add_section(story, s, "1.3", "What is an Electrocardiogram (ECG) and How is It Generated?")
    add_p(story, s, (
        "An <b>Electrocardiogram (ECG or EKG)</b> is a non-invasive recording of the heart's electrical voltage "
        "over time measured at the skin surface. At rest, cardiac muscle cells maintain a negative internal voltage "
        "(polarized state, roughly -90 mV across the cell membrane). When an electrical impulse triggers a cell, "
        "sodium and calcium ions rush in—<b>depolarization</b>—causing the muscle to contract. Afterward, potassium "
        "ions flow out to reset the cell—<b>repolarization</b>—allowing the muscle to relax."
    ))
    add_p(story, s, (
        "Because human body tissues and fluids contain dissolved electrolytes (salt water), electrical fields from "
        "millions of simultaneously depolarizing heart cells propagate outward to the skin. Adhesive chest electrodes "
        "detect these tiny surface potential differences—typically only <b>0.1 to 2.0 millivolts (mV)</b>, i.e., "
        "one-thousandth of a volt. An analog front-end amplifier boosts this weak voltage, and an Analog-to-Digital "
        "Converter (ADC) samples it into discrete digital numbers."
    ))
    add_p(story, s, (
        "In our project's primary dataset (<b>CACHET-CADB</b>), ECG is recorded using a chest-worn single-lead wearable "
        "sensor (<b>movisens EcgMove4</b>, channel <code>ECG I</code>) at <b>1024 Hz</b> with 16-bit ADC resolution "
        "(each integer step equals <code>0.0026858 mV</code> around baseline <code>2048</code>). In our external "
        "validation dataset (<b>MIT-BIH AFDB</b>), two-lead hospital Holter ECGs are recorded at <b>250 Hz</b> (we evaluate Lead 1)."
    ))

    # =========================================================================
    # CHAPTER 2: ECG WAVEFORMS — P, QRS, T, AND RR INTERVALS
    # =========================================================================
    add_chapter(story, s, 2, "ECG Waveform Components and Physiological Meaning")

    add_section(story, s, "2.1", "P Wave, QRS Complex, T Wave, and Intervals")
    add_p(story, s, (
        "Every normal cardiac cycle traces a recognizable sequence of upward (positive) and downward (negative) "
        "deflections relative to the flat <b>isoelectric baseline</b> (0 mV reference):"
    ))
    add_table(story, s,
        ["Waveform / Interval", "Biological Event", "Normal Duration", "Typical Amplitude", "Relevance to Our AFib Project"],
        [
            ["<b>P Wave</b>", "Atrial depolarization (atria squeeze)", "80–120 ms", "0.10–0.25 mV", "<b>Absent in AFib</b>; replaced by chaotic baseline f-waves."],
            ["<b>PR Interval</b>", "P start to QRS start (AV node delay)", "120–200 ms", "—", "Undefined in AFib because no discrete P wave exists."],
            ["<b>QRS Complex</b>", "Ventricular depolarization (main pump)", "80–120 ms", "0.5–2.0 mV", "The sharp <b>R-peak</b> is detected by Pan-Tompkins to timestamp beats."],
            ["<b>T Wave</b>", "Ventricular repolarization (reset)", "160–320 ms", "0.1–0.5 mV", "Broad wave; bandpass 5–15 Hz inside QRS detector suppresses it."],
            ["<b>RR Interval</b>", "Time from one R-peak to the next", "600–1000 ms (60–100 BPM)", "Time axis (ms)", "<b>Primary signal</b> used to compute all HRV features in this project."],
        ],
        col_widths=[95, 115, 80, 75, 143]
    )

    add_figure(story, s, os.path.join(DIAG_DIR, "diag_pqrst_anatomy.png"),
               "Figure 1.1: Annotated PQRST cardiac cycle (A), electrical conduction pathway (B), Normal Sinus Rhythm with regular RR intervals (C), and Atrial Fibrillation showing absent P waves, fibrillatory f-waves, and irregular RR intervals (D).",
               max_h=4.3 * 72)

    add_section(story, s, "2.2", "From R-Peaks to RR Intervals and Heart Rate")
    add_p(story, s, (
        "In digital ECG analysis, each R-peak is recorded as an integer <b>sample index</b> <i>n<sub>k</sub></i>. "
        "If the sampling frequency is <i>f<sub>s</sub></i> (samples per second), the time elapsed between two consecutive "
        "R-peaks in milliseconds (the <b>RR interval</b>) and the instantaneous heart rate in Beats Per Minute (BPM) are:"
    ))
    add_equation(story, s,
        "RR[k] (ms) = ((rpeaks[k+1] - rpeaks[k]) / fs) * 1000      |      HR (BPM) = 60,000 / RR (ms)",
        "Example at fs = 256 Hz: rpeaks = [256, 461] -> RR = (205 / 256) * 1000 = 800.8 ms -> HR = 60,000 / 800.8 = 74.9 BPM.")

    add_figure(story, s, os.path.join(FIG_DIR, "Phase01_ECG_Fundamentals.png"),
               "Figure 1.2: Project Phase 1 pedagogical plot generated by notebooks/Phase01_Biomedical_Fundamentals.py comparing synthetic PQRST morphology, NSR, and AFib rhythm patterns.",
               max_h=3.9 * 72)

    # =========================================================================
    # CHAPTER 3: ATRIAL FIBRILLATION VS NORMAL SINUS RHYTHM
    # =========================================================================
    add_chapter(story, s, 3, "Atrial Fibrillation (AFib) vs Normal Sinus Rhythm (NSR)")

    add_section(story, s, "3.1", "What Happens in the Heart and ECG During AFib?")
    add_p(story, s, (
        "<b>Atrial Fibrillation (AF or AFib)</b> is the most common sustained cardiac arrhythmia worldwide, affecting "
        "over 37 million people and elevating ischemic stroke risk by roughly <b>5×</b>. Instead of a single clean "
        "pacemaker signal from the SA node, hundreds of disorganized electrical wavelets fire simultaneously across "
        "the atria (often near the pulmonary veins) at 350 to 600 impulses per minute."
    ))
    add_p(story, s, (
        "Because the atria quiver rather than contract coherently, blood can stagnate inside a small pouch called "
        "the <i>left atrial appendage</i>, forming clots that can travel to the brain and trigger a stroke. Meanwhile, "
        "the AV node acts as a random refractory filter: it blocks most of the 400+ atrial impulses, letting only "
        "some pass unpredictably to the ventricles. On the ECG trace, two diagnostic hallmarks appear:"
    ))
    add_b(story, s, "<b>1. Irregularly Irregular RR Intervals:</b> There is no repeating cycle or predictable rhythm; consecutive beat-to-beat intervals jump wildly (e.g., 450 ms, then 890 ms, then 520 ms).")
    add_b(story, s, "<b>2. Absence of Distinct P Waves:</b> Replaced by tiny, rapid, irregular baseline oscillations called <b>fibrillatory (f) waves</b>.")

    add_section(story, s, "3.2", "Direct Comparison: Normal Sinus Rhythm vs Atrial Fibrillation")
    add_table(story, s,
        ["Characteristic", "Normal Sinus Rhythm (NSR)", "Atrial Fibrillation (AFib)"],
        [
            ["<b>Pacemaker Origin</b>", "Single SA node firing regularly", "Multiple chaotic micro-reentrant wavelets in atria"],
            ["<b>Atrial Contraction</b>", "Coordinated squeeze (~20% ventricular filling)", "Ineffective quivering (loss of atrial kick)"],
            ["<b>P Wave on ECG</b>", "Clear, upright P wave before every QRS", "Absent; replaced by irregular low-amplitude f-waves"],
            ["<b>QRS Morphology</b>", "Usually narrow (80–120 ms)", "Usually narrow (unless bundle branch block exists)"],
            ["<b>RR Interval Pattern</b>", "Regular (mild breathing modulation / RSA)", "<b>Irregularly irregular</b> (unpredictable beat-to-beat)"],
            ["<b>CACHET-CADB RMSSD (Median)</b>", "<b>96.6 ms</b> (mean 121.5 ms)", "<b>240.8 ms</b> (mean 257.3 ms)"],
            ["<b>CACHET-CADB CVNN (Median)</b>", "<b>0.101</b> (mean 0.123)", "<b>0.236</b> (mean 0.250)"],
            ["<b>CACHET-CADB pNN50 (Median)</b>", "<b>43.8%</b> (mean 42.4%)", "<b>77.8%</b> (mean 76.8%)"],
            ["<b>Clinical Risk</b>", "Healthy baseline rhythm", "5x higher stroke risk, heart failure, fatigue"],
        ],
        col_widths=[135, 185, 188]
    )

    add_figure(story, s, os.path.join(FIG_DIR, "Phase04_Example_Waveforms.png"),
               "Figure 1.3: Real 10-second ECG segments extracted directly from CACHET-CADB ecg.bin in notebooks/Phase04_Dataset_EDA.py showing AF, NSR, Noise, and Other classes.",
               max_h=3.9 * 72)

    add_callout(story, s, "WHY OUR PROJECT DETECTS AFib FROM RR INTERVALS (HRV) ALONE",
        "In noisy single-lead chest wearables, small 0.1 mV P waves are often buried under electrode contact noise or "
        "muscle artifacts, whereas the tall 1.0+ mV R-peak remains much easier to locate. Therefore, instead of relying "
        "on fragile P-wave morphology, our pipeline extracts R-peaks, computes RR intervals, and quantifies beat-to-beat "
        "irregularity using Heart Rate Variability (HRV) dispersion metrics.",
        kind="success")

    # =========================================================================
    # CHAPTER 4: MOTIVATION, PROBLEM STATEMENT, SOLUTION, OBJECTIVES & LIMITATIONS
    # =========================================================================
    add_chapter(story, s, 4, "Project Scope, Problem Statement, and Objectives")

    add_section(story, s, "4.1", "Why Automatic AFib Detection Matters & Real-World Applications")
    add_p(story, s, (
        "Up to one-third of AFib patients are asymptomatic (<i>silent AFib</i>) or experience intermittent episodes "
        "(<i>paroxysmal AFib</i>) that vanish before a 10-second clinic ECG is taken. Automated ML/DSP algorithms enable:"
    ))
    add_b(story, s, "<b>Wearable Consumer Screening:</b> Smartwatches and chest patches (Apple Watch, Fitbit, EcgMove4) monitor users continuously across days in free-living conditions.")
    add_b(story, s, "<b>Ambulatory Holter Triage:</b> Automatically scanning 24-to-72-hour Holter recordings to flag suspect AFib windows for cardiologist review, saving hours of manual annotation.")
    add_b(story, s, "<b>Post-Stroke &amp; Telemedicine Monitoring:</b> Remote home cardiac surveillance for elderly or post-ablation patients to catch AFib recurrence early and initiate anticoagulation.")
    add_p(story, s, (
        "<b>The Real-World False-Alarm Crisis:</b> While algorithms score 96–99% accuracy on clean clinical databases like "
        "MIT-BIH AFDB, real-world wearables struggle. In the landmark <b>Apple Heart Study</b> (Perez et al., <i>NEJM</i> 2019), "
        "only <b>34%</b> of irregular-pulse notifications were confirmed as AFib on follow-up ECG patches. False alarms cause "
        "patient anxiety, unnecessary ER visits, and clinician alert fatigue."
    ))

    add_section(story, s, "4.2", "Problem Statement & Proposed Solution")
    add_callout(story, s, "FORMAL PROBLEM STATEMENT",
        "Automated AFib detectors trained on clinical ECG databases degrade severely during free-living wearable use due "
        "to motion artifacts and poor signal quality, yet standard benchmarks report only overall accuracy without explaining "
        "when or why false positives occur. We need (1) an interpretable, leakage-free short-window (10 s) HRV-based AFib "
        "classifier validated across both wearable (CACHET-CADB) and hospital (MIT-BIH AFDB) ECGs, and (2) a quantitative "
        "investigation of how physical context and signal corruption drive false alarms, paired with an engineering mitigation.",
        kind="info")

    add_p(story, s, "<b>Proposed Solution (Implemented in This Project):</b>")
    add_b(story, s, "<b>Stage 1 — Rigorous Signal Ingestion &amp; Filtering:</b> Parse raw Unisens binary ECG (<code>1024 Hz</code>) using XML calibration metadata, apply zero-phase <code>0.5–40 Hz</code> 4th-order Butterworth bandpass + <code>50 Hz</code> notch filtering, and polyphase-downsample to <code>256 Hz</code>.")
    add_b(story, s, "<b>Stage 2 — Physiological R-Peak &amp; HRV Pipeline:</b> Detect R-peaks via NeuroKit2 Pan-Tompkins, keep physiological RR intervals (<code>300–2000 ms</code>) with the ectopic filter deliberately disabled (proven via A/B test), and extract short-term time, nonlinear, and fragmentation HRV features.")
    add_b(story, s, "<b>Stage 3 — mRMR Selection &amp; Subject-Wise ML:</b> Select 10 non-redundant dispersion features via mRMR-MIQ and train RBF-SVM and XGBoost (plus a written Logistic Regression baseline) under strict 5-fold subject-wise <code>GroupKFold</code> with inside-fold SMOTE.")
    add_b(story, s, "<b>Stage 4 — Context-Aware False Positive &amp; Quality-Gate Analysis:</b> Correlate model errors with <code>context.xlsx</code> (activity, MAI), test the 219 usable Noise segments (discovering a 7–10× false-alarm risk ratio), build a heuristic Signal-Quality Gate sweep (<code>quality_gate.py</code>), diagnose Fold-1 cohort divergence (Patient P1), and validate cross-database generalization on 79,919 MIT-BIH AFDB windows.")

    add_section(story, s, "4.3", "Project Objectives, Outcomes, and High-Level Limitations")
    add_table(story, s,
        ["Objective", "Actual Implemented Outcome", "Status"],
        [
            ["Build end-to-end 10 s ECG-to-HRV pipeline on CACHET-CADB", "1,602 segments indexed; 1,600 passed R-peak extraction; 1,381 modelling segments", "<b>Completed</b>"],
            ["Prevent patient-level leakage &amp; selection bias", "5-fold GroupKFold by subject; inside-fold SMOTE; ectopic filter OFF proven", "<b>Completed</b>"],
            ["Minimize feature footprint via mRMR", "10 dispersion features selected (pNN50..SDNN); AUC preserved (~0.93)", "<b>Completed</b>"],
            ["Train &amp; compare classical ML classifiers", "SVM (AUC 0.9375 pooled / 0.932 mean) &amp; XGBoost (AUC 0.9279 / 0.923) trained; LogReg scripted only", "<b>Completed (SVM/XGB) / Partial (LogReg)</b>"],
            ["Explain false positives via real-world context", "Clean NSR null (p&gt;0.14); Noise FA rate 78.1–83.6% (7–10x over NSR)", "<b>Completed</b>"],
            ["Mitigate noise false alarms via Quality Gate", "Pareto sweep built; at tau=0.49, 41.2% Noise rejected at 80.3% AF sensitivity", "<b>Completed</b>"],
            ["Validate externally on MIT-BIH AFDB", "23/25 records, 79,919 windows; zero retraining; AUC = 0.936 (SVM &amp; XGB)", "<b>Completed</b>"],
            ["Deep Learning / Real-time deployment", "Reviewed in literature slides only; not implemented in Python source", "<b>Planned / Future Scope</b>"],
        ],
        col_widths=[175, 240, 93]
    )

    add_callout(story, s, "IMPORTANT PROJECT LIMITATIONS (BE HONEST IN VIVA!)",
        "1. Academic prototype only—NOT a clinically validated or FDA/CE-cleared medical device. "
        "2. Small training cohort: 23 usable subjects (P16 unlabelled; only 7 subjects contain both AF and NSR). "
        "3. No frequency-domain HRV (LF/HF) because 10-second windows cannot resolve 0.04 Hz cycles. "
        "4. Classical ML on tabular HRV features only—no CNN/RNN/LSTM deep learning models are implemented. "
        "5. The Quality Gate operates on post-R-peak HRV proxies (HR, CVNN, beat count) rather than raw waveform SQIs.",
        kind="alert")


if __name__ == "__main__":
    build_volume(
        "Volume_1_Project_Fundamentals_and_ECG.pdf",
        vol_num=1,
        vol_title="Project Fundamentals and ECG",
        subtitle="Part 1: Cardiac Electrophysiology, ECG Waveforms, Atrial Fibrillation, Problem Statement, and Project Scope",
        scope_items=[
            "Normal heart chambers, valves, and electrical conduction (SA node -> Purkinje fibers)",
            "How ECG voltages (mV) are generated and sampled digitally (1024 Hz -> 256 Hz)",
            "P wave, QRS complex, T wave, and RR-interval calculation from R-peaks",
            "Pathophysiology of Atrial Fibrillation (AFib) vs Normal Sinus Rhythm (NSR)",
            "Why wearable false alarms occur (Apple Heart Study) and our project's exact problem statement",
            "Completed vs Partially Completed vs Planned scope of our implementation",
        ],
        populate_fn=populate,
    )
