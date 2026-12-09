"""Generate custom pedagogical diagrams for the 6-volume AFib project documentation."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos, freqz

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)


def make_pqrst_and_afib_diagram():
    """Diagram 1: Single PQRST cardiac cycle + NSR vs AFib comparison."""
    fig = plt.figure(figsize=(12, 7.2), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.42, wspace=0.25)

    # Panel A: Annotated PQRST beat
    ax1 = fig.add_subplot(gs[0, 0])
    t = np.linspace(0, 1.0, 500)
    ecg = (
        0.16 * np.exp(-((t - 0.22) ** 2) / (2 * 0.028 ** 2))
        - 0.10 * np.exp(-((t - 0.37) ** 2) / (2 * 0.010 ** 2))
        + 1.25 * np.exp(-((t - 0.40) ** 2) / (2 * 0.012 ** 2))
        - 0.22 * np.exp(-((t - 0.435) ** 2) / (2 * 0.014 ** 2))
        + 0.34 * np.exp(-((t - 0.65) ** 2) / (2 * 0.048 ** 2))
    )
    ax1.plot(t, ecg, color="#1E3A8A", lw=2.2)
    ax1.axhline(0, color="#94A3B8", ls="--", lw=0.8)
    ax1.annotate("P wave\n(Atrial depol.)", xy=(0.22, 0.16), xytext=(0.06, 0.48),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2),
                 fontsize=8.5, fontweight="bold", color="#0F766E")
    ax1.annotate("Q", xy=(0.37, -0.10), xytext=(0.28, -0.32),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0), fontsize=8.5, fontweight="bold")
    ax1.annotate("R peak\n(Ventricular depol.)", xy=(0.40, 1.25), xytext=(0.48, 1.12),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
                 fontsize=8.5, fontweight="bold", color="#DC2626")
    ax1.annotate("S", xy=(0.435, -0.22), xytext=(0.48, -0.35),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0), fontsize=8.5, fontweight="bold")
    ax1.annotate("T wave\n(Ventricular repol.)", xy=(0.65, 0.34), xytext=(0.68, 0.68),
                 arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.2),
                 fontsize=8.5, fontweight="bold", color="#0284C7")
    ax1.annotate("", xy=(0.17, -0.18), xytext=(0.37, -0.18),
                 arrowprops=dict(arrowstyle="<->", color="#7C3AED", lw=1.2))
    ax1.text(0.27, -0.29, "PR interval\n(120-200 ms)", ha="center", fontsize=7.5, color="#7C3AED")
    ax1.set_title("A. Normal Cardiac Cycle (P-QRS-T Components)", fontweight="bold", fontsize=10.5, color="#0F172A")
    ax1.set_xlabel("Time (s)", fontsize=9)
    ax1.set_ylabel("Voltage (mV)", fontsize=9)
    ax1.set_ylim(-0.48, 1.45)
    ax1.grid(alpha=0.25)

    # Panel B: Heart Conduction Pathway schematic
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("B. Cardiac Electrical Conduction Pathway", fontweight="bold", fontsize=10.5, color="#0F172A")
    steps = [
        (5, 8.7, "1. SA Node (Natural Pacemaker)\n60-100 BPM, Right Atrium", "#DBEAFE", "#1E3A8A"),
        (5, 6.9, "2. Atrial Pathways -> P Wave\n(Chaotic multiple wavelets in AFib!)", "#CCFBF1", "#0F766E"),
        (5, 5.1, "3. AV Node (~0.12 s Gate Delay)\nFilters erratic impulses in AFib", "#FEF3C7", "#B45309"),
        (5, 3.3, "4. Bundle of His & Bundle Branches\nFast conduction to ventricles", "#E0E7FF", "#4338CA"),
        (5, 1.5, "5. Purkinje Fibers -> QRS Complex\nSynchronized ventricular squeeze", "#FEE2E2", "#B91C1C"),
    ]
    for i, (x, y, txt, bg, fg) in enumerate(steps):
        box = FancyBboxPatch((1.1, y - 0.65), 7.8, 1.3, boxstyle="round,pad=0.12",
                             facecolor=bg, edgecolor=fg, linewidth=1.3)
        ax2.add_patch(box)
        ax2.text(x, y, txt, ha="center", va="center", fontsize=8.3, fontweight="bold", color=fg)
        if i < len(steps) - 1:
            ax2.annotate("", xy=(5, steps[i + 1][1] + 0.68), xytext=(5, y - 0.68),
                         arrowprops=dict(arrowstyle="->", color="#475569", lw=1.4))

    # Panel C: Normal Sinus Rhythm (NSR)
    ax3 = fig.add_subplot(gs[1, 0])
    t5 = np.linspace(0, 5.0, 1280)
    nsr = np.zeros_like(t5)
    nsr_beats = [0.5, 1.35, 2.21, 3.06, 3.92, 4.77]
    for b in nsr_beats:
        nsr += (
            0.15 * np.exp(-((t5 - (b - 0.17)) ** 2) / (2 * 0.025 ** 2))
            - 0.08 * np.exp(-((t5 - (b - 0.03)) ** 2) / (2 * 0.010 ** 2))
            + 1.15 * np.exp(-((t5 - b) ** 2) / (2 * 0.012 ** 2))
            - 0.16 * np.exp(-((t5 - (b + 0.035)) ** 2) / (2 * 0.014 ** 2))
            + 0.28 * np.exp(-((t5 - (b + 0.22)) ** 2) / (2 * 0.045 ** 2))
        )
    ax3.plot(t5, nsr, color="#059669", lw=1.4)
    for b in nsr_beats:
        ax3.plot(b, 1.15, "rv", ms=5)
    for i in range(len(nsr_beats) - 1):
        mid = (nsr_beats[i] + nsr_beats[i + 1]) / 2
        ax3.annotate("", xy=(nsr_beats[i + 1], 1.28), xytext=(nsr_beats[i], 1.28),
                     arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.9))
        ax3.text(mid, 1.34, f"{int(round((nsr_beats[i+1]-nsr_beats[i])*1000))}ms",
                 ha="center", fontsize=7.5, color="#0F172A")
    ax3.set_title("C. Normal Sinus Rhythm (NSR): Regular RR & Clear P Waves", fontweight="bold", fontsize=10, color="#047857")
    ax3.set_xlabel("Time (s)", fontsize=9)
    ax3.set_ylabel("Voltage (mV)", fontsize=9)
    ax3.set_ylim(-0.35, 1.55)
    ax3.grid(alpha=0.25)

    # Panel D: Atrial Fibrillation (AFib)
    ax4 = fig.add_subplot(gs[1, 1])
    rng = np.random.default_rng(12)
    af = 0.035 * np.sin(2 * np.pi * 6.5 * t5) + 0.025 * np.sin(2 * np.pi * 9.2 * t5 + 1.1) + rng.normal(0, 0.015, len(t5))
    af_beats = [0.38, 0.89, 1.78, 2.22, 2.68, 3.65, 4.18, 4.62]
    for b in af_beats:
        af += (
            -0.08 * np.exp(-((t5 - (b - 0.03)) ** 2) / (2 * 0.010 ** 2))
            + 1.12 * np.exp(-((t5 - b) ** 2) / (2 * 0.012 ** 2))
            - 0.16 * np.exp(-((t5 - (b + 0.035)) ** 2) / (2 * 0.014 ** 2))
            + 0.25 * np.exp(-((t5 - (b + 0.21)) ** 2) / (2 * 0.045 ** 2))
        )
    ax4.plot(t5, af, color="#DC2626", lw=1.4)
    for b in af_beats:
        ax4.plot(b, 1.15, "kv", ms=5)
    for i in range(len(af_beats) - 1):
        mid = (af_beats[i] + af_beats[i + 1]) / 2
        ax4.annotate("", xy=(af_beats[i + 1], 1.28), xytext=(af_beats[i], 1.28),
                     arrowprops=dict(arrowstyle="<->", color="#7F1D1D", lw=0.9))
        ax4.text(mid, 1.34, f"{int(round((af_beats[i+1]-af_beats[i])*1000))}",
                 ha="center", fontsize=7.2, color="#7F1D1D")
    ax4.set_title("D. Atrial Fibrillation (AFib): Irregular RR & Absent P Waves (f-waves)", fontweight="bold", fontsize=10, color="#B91C1C")
    ax4.set_xlabel("Time (s)", fontsize=9)
    ax4.set_ylabel("Voltage (mV)", fontsize=9)
    ax4.set_ylim(-0.35, 1.55)
    ax4.grid(alpha=0.25)

    out = os.path.join(OUT_DIR, "diag_pqrst_anatomy.png")
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved:", out)


def make_dsp_filter_diagram():
    """Diagram 2: Butterworth bandpass + 50 Hz notch frequency response & time-domain effect."""
    fs = 1024.0
    nyq = fs / 2.0
    sos_bp = butter(4, [0.5 / nyq, 40.0 / nyq], btype="band", output="sos")
    b_n, a_n = iirnotch(50.0, 35.0, fs)
    sos_n = tf2sos(b_n, a_n)

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), dpi=180)

    # Frequency response: Bandpass
    w_bp, h_bp = freqz(sos_bp[0][:3], sos_bp[0][3:], worN=4096, fs=fs)
    # Full SOS frequency response
    from scipy.signal import sosfreqz
    w1, h1 = sosfreqz(sos_bp, worN=8192, fs=fs)
    w2, h2 = sosfreqz(sos_n, worN=8192, fs=fs)

    axes[0, 0].plot(w1, 20 * np.log10(np.maximum(np.abs(h1), 1e-6)), color="#1E3A8A", lw=2)
    axes[0, 0].axvspan(0.5, 40.0, color="#DBEAFE", alpha=0.5, label="Passband (0.5-40 Hz)")
    axes[0, 0].axvline(0.5, color="#0F766E", ls="--", lw=1)
    axes[0, 0].axvline(40.0, color="#DC2626", ls="--", lw=1)
    axes[0, 0].set_xlim(0, 80)
    axes[0, 0].set_ylim(-60, 5)
    axes[0, 0].set_title("A. 4th-Order Butterworth Bandpass (0.5-40 Hz)", fontweight="bold", fontsize=10)
    axes[0, 0].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("Gain (dB)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    # Frequency response: Notch
    axes[0, 1].plot(w2, 20 * np.log10(np.maximum(np.abs(h2), 1e-6)), color="#B91C1C", lw=2)
    axes[0, 1].axvline(50.0, color="#0F172A", ls="--", lw=1, label="50 Hz Powerline Grid")
    axes[0, 1].set_xlim(35, 65)
    axes[0, 1].set_ylim(-45, 3)
    axes[0, 1].set_title("B. IIR Notch Filter (50 Hz, Q=35, BW ~1.43 Hz)", fontweight="bold", fontsize=10)
    axes[0, 1].set_xlabel("Frequency (Hz)")
    axes[0, 1].set_ylabel("Gain (dB)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    # Time domain before vs after
    t = np.linspace(0, 4.0, int(4 * fs), endpoint=False)
    clean_ref = np.zeros_like(t)
    for b in [0.5, 1.35, 2.2, 3.05]:
        clean_ref += (
            0.15 * np.exp(-((t - (b - 0.17)) ** 2) / (2 * 0.025 ** 2))
            + 1.1 * np.exp(-((t - b) ** 2) / (2 * 0.012 ** 2))
            + 0.28 * np.exp(-((t - (b + 0.22)) ** 2) / (2 * 0.045 ** 2))
        )
    rng = np.random.default_rng(7)
    wander = 0.45 * np.sin(2 * np.pi * 0.22 * t)
    powerline = 0.12 * np.sin(2 * np.pi * 50.0 * t)
    emg = rng.normal(0, 0.045, len(t))
    noisy = clean_ref + wander + powerline + emg
    filtered = sosfiltfilt(sos_n, sosfiltfilt(sos_bp, noisy))

    axes[1, 0].plot(t, noisy, color="#64748B", lw=0.8)
    axes[1, 0].plot(t, wander, color="#F59E0B", lw=1.4, ls="--", label="Baseline wander (0.22 Hz)")
    axes[1, 0].set_title("C. Raw Contaminated ECG (Wander + 50 Hz + EMG)", fontweight="bold", fontsize=10)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Voltage (mV)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(t, filtered, color="#0284C7", lw=1.1, label="Zero-phase filtered ECG")
    axes[1, 1].set_title("D. Cleaned ECG After Bandpass + Notch (Zero Phase Shift)", fontweight="bold", fontsize=10)
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Voltage (mV)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "diag_dsp_filters.png")
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved:", out)


def make_ml_models_and_cv_diagram():
    """Diagram 3: GroupKFold vs Standard KFold + SVM/XGBoost/LogReg concepts."""
    fig = plt.figure(figsize=(12, 6.8), dpi=180)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.22)

    # Panel A: Standard KFold (Leakage!) vs GroupKFold (Subject-wise)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_title("A. Standard K-Fold (LEAKAGE) vs GroupKFold (VALID)", fontweight="bold", fontsize=10)
    ax1.text(0.3, 8.7, "Standard K-Fold (WRONG for ECG):", fontsize=8.8, fontweight="bold", color="#B91C1C")
    for i, c in enumerate(["#FCA5A5", "#93C5FD", "#FCA5A5", "#93C5FD", "#FCA5A5", "#93C5FD", "#FCA5A5", "#93C5FD"]):
        ax1.add_patch(FancyBboxPatch((0.4 + i * 1.1, 7.1), 0.95, 0.9, boxstyle="round,pad=0.05", facecolor=c, edgecolor="#334155"))
        ax1.text(0.88 + i * 1.1, 7.55, f"P{(i//2)+1}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax1.text(0.4, 6.3, "Same patient (P1..P4) split into BOTH Train (blue) & Test (red) -> Leakage!", fontsize=7.8, color="#7F1D1D")

    ax1.text(0.3, 4.6, "Subject-Wise GroupKFold (OUR PROJECT):", fontsize=8.8, fontweight="bold", color="#047857")
    for i, (lbl, c) in enumerate([("P1", "#FCA5A5"), ("P2", "#FCA5A5"), ("P3", "#93C5FD"), ("P4", "#93C5FD"),
                                  ("P5", "#93C5FD"), ("P6", "#93C5FD"), ("P7", "#93C5FD"), ("PNSR", "#93C5FD")]):
        ax1.add_patch(FancyBboxPatch((0.4 + i * 1.1, 3.0), 0.95, 0.9, boxstyle="round,pad=0.05", facecolor=c, edgecolor="#334155"))
        ax1.text(0.88 + i * 1.1, 3.45, lbl, ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax1.text(0.4, 2.1, "All segments of a patient stay together -> Tested on UNSEEN patients!", fontsize=7.8, color="#065F46")
    ax1.text(0.4, 0.9, "SMOTE & StandardScaler fitted INSIDE training fold only.", fontsize=8.0, fontweight="bold", color="#1E3A8A")

    # Panel B: RBF-SVM Decision Boundary
    ax2 = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(42)
    nsr_x = rng.normal(80, 22, 40)
    nsr_y = rng.normal(0.09, 0.03, 40)
    af_x = rng.normal(240, 55, 40)
    af_y = rng.normal(0.24, 0.05, 40)
    ax2.scatter(nsr_x, nsr_y, c="#10B981", s=28, label="NSR (Class 0)", alpha=0.85, edgecolors="k", linewidths=0.4)
    ax2.scatter(af_x, af_y, c="#EF4444", s=28, label="AFib (Class 1)", alpha=0.85, edgecolors="k", linewidths=0.4)
    xx = np.linspace(20, 380, 200)
    boundary = 0.25 - 0.0008 * xx + 0.0000005 * (xx - 150) ** 2
    ax2.plot(xx, boundary, "k-", lw=2, label="RBF Decision Boundary")
    ax2.plot(xx, boundary + 0.028, "k--", lw=1, alpha=0.7, label="Margin (+/-)")
    ax2.plot(xx, boundary - 0.028, "k--", lw=1, alpha=0.7)
    ax2.set_title("B. SVM (RBF Kernel): Maximum-Margin Curved Separator", fontweight="bold", fontsize=10)
    ax2.set_xlabel("RMSSD (ms)")
    ax2.set_ylabel("CVNN")
    ax2.set_ylim(0.0, 0.38)
    ax2.legend(fontsize=7.5, loc="lower right")
    ax2.grid(alpha=0.25)

    # Panel C: XGBoost Sequential Boosting
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axis("off")
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.set_title("C. XGBoost Architecture (300 Sequential Trees, max_depth=4)", fontweight="bold", fontsize=10)
    boxes = [
        (0.4, 6.2, 2.3, 2.3, "10 HRV Features\n(pNN50, MCVNN,\nCVNN, ...)", "#F1F5F9", "#334155"),
        (3.3, 6.2, 1.8, 2.3, "Tree 1\n(depth <= 4)\nBase score", "#DBEAFE", "#1E3A8A"),
        (5.6, 6.2, 1.8, 2.3, "Tree 2\nFits residual\nerrors of T1", "#DBEAFE", "#1E3A8A"),
        (7.9, 6.2, 1.7, 2.3, "Tree 300\nRefines small\nresiduals", "#DBEAFE", "#1E3A8A"),
        (2.5, 1.8, 5.0, 2.2, "Weighted Sum + Sigmoid\nP(AF) = 1 / (1 + exp(-sum f_k(x)))\nscale_pos_weight = n_neg / n_pos", "#ECFDF5", "#047857"),
    ]
    for x, y, w, h, txt, bg, fg in boxes:
        ax3.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", facecolor=bg, edgecolor=fg, lw=1.3))
        ax3.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=fg)
    for x1, x2 in [(2.75, 3.25), (5.15, 5.55), (7.45, 7.85)]:
        ax3.annotate("", xy=(x2, 7.35), xytext=(x1, 7.35), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.3))
    ax3.annotate("", xy=(5.0, 4.05), xytext=(6.5, 6.15), arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4))

    # Panel D: Poincare Plot illustration
    ax4 = fig.add_subplot(gs[1, 1])
    rr_nsr = 820 + rng.normal(0, 28, 60)
    rr_af = 760 + rng.normal(0, 170, 60)
    ax4.scatter(rr_nsr[:-1], rr_nsr[1:], c="#10B981", s=22, alpha=0.8, label="NSR (Tight cluster)")
    ax4.scatter(rr_af[:-1], rr_af[1:], c="#EF4444", s=22, alpha=0.65, label="AFib (Diffuse cloud)")
    ax4.plot([400, 1200], [400, 1200], "k--", lw=1, label="Identity line (RR_n = RR_{n+1})")
    ax4.annotate("SD1 (width:\nbeat-to-beat)", xy=(820, 920), xytext=(500, 1080),
                 arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.2), fontsize=8, fontweight="bold", color="#1E3A8A")
    ax4.set_title("D. Poincare Plot Geometry (SD1 & SD2 Nonlinear HRV)", fontweight="bold", fontsize=10)
    ax4.set_xlabel("RR_n (ms)")
    ax4.set_ylabel("RR_{n+1} (ms)")
    ax4.set_xlim(380, 1220)
    ax4.set_ylim(380, 1220)
    ax4.legend(fontsize=7.5, loc="lower right")
    ax4.grid(alpha=0.25)

    out = os.path.join(OUT_DIR, "diag_ml_models.png")
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved:", out)


def make_module_connectivity_diagram():
    """Diagram 4: Complete Python Module Import & Data Artifact Connectivity Map."""
    fig, ax = plt.subplots(figsize=(12.5, 7.6), dpi=180)
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.set_title("Complete Codebase & Data Connectivity Architecture (AFib_Project)", fontweight="bold", fontsize=13, color="#1E3A8A", pad=10)

    def box(x, y, w, h, title, sub, bg="#F8FAFC", border="#1E3A8A", tc="#0F172A"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=bg, edgecolor=border, lw=1.3))
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.9, color="#334155")

    def arr(x1, y1, x2, y2, color="#475569", style="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2, linestyle=style))

    # Top: Central Config & Logger
    box(0.3, 7.6, 5.2, 1.0, "config/config.py (Single Source of Truth)",
        "fs=1024->256 Hz | 0.5-40 Hz | 50 Hz notch | 1=AF, 2=NSR | ECTOPIC=False", "#FEF3C7", "#D97706", "#92400E")
    box(6.2, 7.6, 2.7, 1.0, "src/utils/logger.py",
        "Console + logs/afib_project_*.log", "#F1F5F9", "#64748B")
    box(9.2, 7.6, 2.5, 1.0, "main.py (--phases 1..8)",
        "Orchestrates Phases 1-8", "#DBEAFE", "#1E3A8A", "#1E3A8A")

    # Row 2: Dataset -> Preprocessing -> Peaks -> HRV
    box(0.3, 5.6, 2.3, 1.2, "Dataset (CACHET-CADB)",
        "unisens.xml, ecg.bin,\nannotation.csv, context.xlsx", "#ECFDF5", "#059669", "#065F46")
    box(3.0, 5.6, 2.5, 1.2, "unisens_reader.py\n& dataset_index.py",
        "-> segment_index.csv\n(1,602 rows, 23 subj)", "#EFF6FF", "#0284C7")
    box(5.9, 5.6, 2.6, 1.2, "ecg_filter.py &\nrpeak_detector.py",
        "Bandpass+Notch+256Hz\nPan-Tompkins -> RR ms", "#EFF6FF", "#0284C7")
    box(8.9, 5.6, 2.8, 1.2, "hrv_features.py &\nfeature_pipeline.py",
        "-> hrv_features.csv\n(1,600 OK, 20/24 feats)", "#EFF6FF", "#0284C7")

    # Row 3: Feature Selection -> Models -> Evaluation
    box(0.3, 3.4, 2.5, 1.2, "mrmr_selector.py",
        "-> selected_features.json\n(Top 10 dispersion feats)", "#EFF6FF", "#0284C7")
    box(3.2, 3.4, 2.8, 1.2, "train_svm.py &\ntrain_xgboost.py",
        "5-fold GroupKFold + SMOTE\n-> *.joblib + oof_*.csv", "#EFF6FF", "#0284C7")
    box(6.4, 3.4, 2.4, 1.2, "train_logreg.py\n[PARTIAL / UNRUN]",
        "Baseline code written;\nno .joblib/.csv on disk", "#FEF2F2", "#DC2626", "#991B1B")
    box(9.2, 3.4, 2.5, 1.2, "metrics.py, pr_curves.py,\nfold1_analysis.py",
        "ROC, PR, CM, Fold-1 P1\n-> reports/figures/*.png", "#F0FDF4", "#15803D")

    # Row 4: Context Analysis, Quality Gate, MIT-BIH, Tests
    box(0.3, 1.1, 2.6, 1.3, "fp_analysis.py (Phase 8)",
        "Clean NSR + context.xlsx\n(Chi2, MAI, null result)", "#F5F3FF", "#6D28D9")
    box(3.3, 1.1, 2.7, 1.3, "noise_fp_analysis.py\n[Standalone]",
        "219 Noise segs: 78-84% FA\n(7-10x risk ratio!)", "#F5F3FF", "#6D28D9")
    box(6.4, 1.1, 2.6, 1.3, "quality_gate.py\n[Standalone]",
        "Q score (HR, CVNN, Beats)\ntau=0.49: 41% Noise rej.", "#F5F3FF", "#6D28D9")
    box(9.4, 1.1, 2.3, 1.3, "mitbih_validation.py\n[External Test]",
        "23 recs, 79,919 windows\nAUC=0.936 (zero retrain)", "#F5F3FF", "#6D28D9")

    # Arrows
    arr(2.6, 6.2, 3.0, 6.2)
    arr(5.5, 6.2, 5.9, 6.2)
    arr(8.5, 6.2, 8.9, 6.2)
    arr(10.3, 5.6, 1.5, 4.6, color="#0284C7")
    arr(2.8, 4.0, 3.2, 4.0)
    arr(6.0, 4.0, 9.2, 4.0)
    arr(4.6, 3.4, 1.6, 2.4, color="#6D28D9")
    arr(4.6, 3.4, 4.6, 2.4, color="#6D28D9")
    arr(4.8, 3.4, 7.7, 2.4, color="#6D28D9")
    arr(5.0, 3.4, 10.5, 2.4, color="#6D28D9")
    arr(2.9, 7.6, 4.2, 6.8, color="#D97706", style="--")

    out = os.path.join(OUT_DIR, "diag_module_connectivity.png")
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    make_pqrst_and_afib_diagram()
    make_dsp_filter_diagram()
    make_ml_models_and_cv_diagram()
    make_module_connectivity_diagram()
    print("All custom diagrams created successfully.")
