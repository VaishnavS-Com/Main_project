"""Build Volume 4: Machine Learning, Deep Learning, and Model Evaluation (Parts 6 & 7)."""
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
    # CHAPTER 1: AI, MACHINE LEARNING & DEEP LEARNING FUNDAMENTALS (PART 6)
    # =========================================================================
    add_chapter(story, s, 1, "AI, Machine Learning & Deep Learning Fundamentals")

    add_section(story, s, "1.1", "Core Concepts from Scratch")
    add_b(story, s, "<b>Artificial Intelligence (AI):</b> Any computer technique that mimics human decision-making (here, screening ECG rhythms).")
    add_b(story, s, "<b>Machine Learning (ML):</b> Algorithms that learn mathematical decision rules from labelled data examples rather than hand-coded if/else thresholds.")
    add_b(story, s, "<b>Deep Learning (DL):</b> Multi-layered neural networks that learn representations directly from raw signals (e.g., raw 256 Hz ECG samples) without manual HRV feature engineering.")
    add_b(story, s, "<b>Supervised Binary Classification:</b> Every training example <i>x</i> (10 HRV features) is paired with a cardiologist ground-truth label <i>y</i> &#8712; {0: non-AF, 1: AFib}. The model learns a function <i>f(x) &#8594; P(AF) &#8712; [0, 1]</i>.")
    add_b(story, s, "<b>Overfitting vs Underfitting:</b> <i>Underfitting</i> happens when a model is too simple to capture AF irregularity (high training and test error). <i>Overfitting</i> happens when a model memorizes patient-specific quirks or noise in the training set (near-100% train accuracy, poor unseen-patient test accuracy). We prevent overfitting via mRMR feature reduction (20 &#8594; 10), shallow trees (<code>max_depth=4</code>), and strict subject-wise <code>GroupKFold</code>.")
    add_b(story, s, "<b>Loss Functions, Optimizers, Epochs, Batch Size &amp; Learning Rate:</b> A <i>loss function</i> measures prediction error (e.g., Hinge loss for SVM; Binary Cross-Entropy / Log-Loss for Logistic Regression and XGBoost). Neural networks minimize loss iteratively using mini-batch gradient descent over <i>epochs</i> (full dataset passes), <i>batch sizes</i>, and a <i>learning rate</i>. By contrast, our classical ML models use specialized solvers: SVM solves a convex quadratic program (SMO), Logistic Regression uses <code>lbfgs</code> quasi-Newton optimization, and XGBoost adds 300 sequential trees at step size <code>learning_rate=0.1</code>.")

    add_section(story, s, "1.2", "Why Classical Tabular ML Was Chosen Over Deep Learning Here")
    add_callout(story, s, "IMPLEMENTATION REALITY CHECK: CLASSICAL ML vs DEEP LEARNING",
        "This codebase implements ONLY classical supervised Machine Learning on tabular HRV features: "
        "(1) Support Vector Machine (RBF-SVM), (2) XGBoost, and (3) a scripted Logistic Regression baseline. "
        "NO Convolutional Neural Networks (CNNs), Recurrent Neural Networks (RNN/LSTM/GRU), or Transformers "
        "are implemented in AFib_Project/. Why? CACHET-CADB has only 1,381 usable labelled segments from 23 subjects—"
        "far too small to train deep end-to-end waveforms without severe patient memorization—and compact HRV dispersion "
        "models run in milliseconds on wearable microcontrollers while remaining clinically interpretable.",
        kind="info")

    # =========================================================================
    # CHAPTER 2: IMPLEMENTED & ALTERNATIVE MODEL ARCHITECTURES
    # =========================================================================
    add_chapter(story, s, 2, "Implemented Models & Unimplemented Deep Learning Alternatives")

    add_section(story, s, "2.1", "Model 1: Support Vector Machine with RBF Kernel (train_svm.py)")
    add_b(story, s, "<b>Why Selected:</b> Excels on small, low-dimensional (10-feature) biomedical datasets by finding the widest safety margin separating AFib from non-AFib.")
    add_b(story, s, "<b>Input / Output Dimensions:</b> Input <code>X</code> shape <code>(N, 10)</code> (standardized via <code>StandardScaler</code> inside pipeline); Output <code>y_pred &#8712; {0, 1}</code> and Platt-calibrated <code>y_prob &#8712; [0, 1]</code> (<code>probability=True</code>).")
    add_b(story, s, "<b>Mathematical Working:</b> Maps standardized 10-D vectors into an infinite-dimensional feature space using the Radial Basis Function (Gaussian) kernel:")
    add_equation(story, s,
        "K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2),   gamma = 'scale' = 1 / (n_features * Var(X))",
        "Decision function: f(x) = sign( sum_i alpha_i * y_i * K(x_i, x) + b ), penalized by C = 1.0 and class_weight='balanced'.")
    add_b(story, s, "<b>Hyperparameters &amp; Trade-offs:</b> <code>kernel='rbf'</code>, <code>C=1.0</code>, <code>gamma='scale'</code>, <code>probability=True</code>, <code>class_weight='balanced'</code>, <code>random_state=42</code>. Pros: Strong AUC (0.9375 pooled on CACHET, 0.936 on MIT-BIH). Cons: Sensitive to feature scaling; no native feature-importance scores; O(N<super>2</super>)–O(N<super>3</super>) scaling for huge datasets.")

    add_section(story, s, "2.2", "Model 2: XGBoost Classifier (train_xgboost.py)")
    add_b(story, s, "<b>Why Selected:</b> Gradient-boosted decision tree ensemble that handles non-linear feature interactions, requires no feature scaling, handles imbalance natively via <code>scale_pos_weight</code>, and outputs feature importances.")
    add_b(story, s, "<b>Input / Output Dimensions:</b> Input <code>X</code> shape <code>(N, 10)</code> raw unscaled HRV features; Output <code>P(AF) = sigmoid(sum_{k=1..300} f_k(x))</code>.")
    add_b(story, s, "<b>Mathematical Working:</b> Builds 300 shallow decision trees sequentially. Tree <i>t</i> minimizes a regularized second-order Taylor approximation of logistic loss using first gradients <i>g<sub>i</sub></i> and Hessians <i>h<sub>i</sub></i>:")
    add_equation(story, s,
        "Obj^(t) = sum_i [ g_i * f_t(x_i) + 0.5 * h_i * f_t(x_i)^2 ] + gamma_T * T + 0.5 * lambda * sum_j w_j^2",
        "Each tree is shrunk by learning_rate (eta = 0.1) with max_depth=4, subsample=0.8, colsample_bytree=0.8.")
    add_b(story, s, "<b>Hyperparameters &amp; Trade-offs:</b> <code>n_estimators=300</code>, <code>max_depth=4</code>, <code>learning_rate=0.1</code>, <code>subsample=0.8</code>, <code>colsample_bytree=0.8</code>, <code>scale_pos_weight=n_neg/n_pos</code>, <code>eval_metric='auc'</code>. Pros: Fast, scale-invariant, highest F1 on CACHET (0.8943 pooled). Cons: On external MIT-BIH Holter data, default 0.5 threshold sensitivity dropped to 0.566 despite 0.9365 AUC (probability calibration shift).")

    add_section(story, s, "2.3", "Model 3: Logistic Regression Baseline (train_logreg.py — Unexecuted)")
    add_p(story, s, (
        "Written in <code>src/models/train_logreg.py</code> (not yet run) as an interpretable linear baseline: "
        "<code>P(AF) = 1 / (1 + exp(-(w&#183;x + b)))</code> with <code>StandardScaler</code>, <code>SMOTE</code>, "
        "<code>max_iter=2000</code>, <code>solver='lbfgs'</code>, <code>class_weight='balanced'</code>. Its purpose "
        "is to check whether non-linear SVM/XGBoost genuinely outperform a simple linear model and inspect signed feature weights."
    ))

    add_figure(story, s, os.path.join(DIAG_DIR, "diag_ml_models.png"),
               "Figure 4.1: Subject-wise GroupKFold vs leaky K-Fold (A), RBF-SVM boundary (B), XGBoost sequential boosting architecture (C), and Poincaré SD1/SD2 geometry (D).",
               max_h=3.8 * 72)

    add_figure(story, s, os.path.join(FIG_DIR, "feature_importance.png"),
               "Figure 4.2: XGBoost gain-based feature importance across the 10 mRMR-selected HRV dispersion features (MCVNN = 0.345 and IQRNN = 0.198 dominate).",
               max_h=2.7 * 72)

    add_section(story, s, "2.4", "Alternative Deep Learning Architectures (Future Scope — NOT Implemented)")
    add_table(story, s,
        ["Architecture", "How It Works on ECG", "Why Not Implemented in Current Project"],
        [
            ["<b>1D-CNN</b>", "1D convolutional kernels slide across raw ECG samples (2,560 × 1) to learn morphological shapes (missing P waves, QRS peaks) automatically.", "Requires large labelled raw-waveform cohorts; high risk of overfitting to 23 subjects' electrode placement."],
            ["<b>RNN / BiLSTM / GRU</b>", "Maintains hidden state across sequential RR intervals or ECG frames to capture long-range temporal rhythm dependencies.", "Slower training, harder hyperparameter tuning, and overkill for short 10 s (~12-beat) RR sequences."],
            ["<b>CNN-BiLSTM / Transformer</b>", "Hybrid CNN local feature extractor + attention/BiLSTM temporal aggregator (often trained on 2D spectrograms or raw leads).", "Computationally heavier for low-power wearables and less transparent for clinical viva defense."],
        ],
        col_widths=[105, 225, 178]
    )

    # =========================================================================
    # CHAPTER 3: TRAINING PIPELINE & EVALUATION METRICS (PART 7)
    # =========================================================================
    add_chapter(story, s, 3, "Training Pipeline, Leakage Prevention & Evaluation Mathematics")

    add_section(story, s, "3.1", "End-to-End Training, Saving & Inference Flow")
    add_b(story, s, "<b>1. Data Loading &amp; Imputation:</b> Load <code>hrv_features.csv</code>, keep <code>quality=='ok'</code>, non-NaN <code>label</code>, <code>~is_noise</code> (1,381 rows: 747 AF, 634 non-AF [615 NSR + 19 Other]), select the 10 mRMR columns, and impute any NaN with column median.")
    add_b(story, s, "<b>2. Subject-Wise 5-Fold GroupKFold:</b> Splits the 23 subjects into 5 disjoint patient groups so every segment of a test patient is completely unseen during training.")
    add_b(story, s, "<b>3. Inside-Fold Scaling &amp; SMOTE:</b> For SVM, <code>StandardScaler</code> fits mean/std ONLY on <code>X_tr</code>, transforms <code>X_te</code>, and <code>SMOTE(random_state=42)</code> synthesizes minority-class points ONLY inside <code>X_tr_s</code>. XGBoost uses <code>scale_pos_weight = n_neg / n_pos</code> per training fold.")
    add_b(story, s, "<b>4. Out-of-Fold (OOF) Aggregation &amp; Model Saving:</b> Predictions on each held-out fold are saved to <code>oof_predictions_svm.csv</code> and <code>oof_predictions_xgb.csv</code>. Final deployment models are fitted on all 1,381 segments and serialized via <code>joblib.dump()</code> to <code>models/svm_final.joblib</code> and <code>models/xgb_final.joblib</code>.")
    add_b(story, s, "<b>5. Inference on New Data:</b> <code>joblib.load()</code> restores the saved pipeline/model; calling <code>model.predict(X_new)</code> and <code>model.predict_proba(X_new)[:, 1]</code> scores new segments (as done in <code>noise_fp_analysis.py</code> and <code>mitbih_validation.py</code>).")

    add_section(story, s, "3.2", "Confusion Matrix & All Evaluation Metrics (With Worked Example)")
    add_p(story, s, (
        "Let Positive = AFib (1) and Negative = non-AFib (0). Every prediction falls into one of four counts: "
        "<b>TP</b> (True Positive: AFib caught as AFib), <b>TN</b> (True Negative: NSR cleared as non-AF), "
        "<b>FP</b> (False Positive: NSR wrongly alarmed as AFib), <b>FN</b> (False Negative: missed AFib)."
    ))
    add_table(story, s,
        ["Metric", "Formula", "Worked Example (Actual XGBoost Pooled OOF: TN=565, FP=69, FN=87, TP=660)"],
        [
            ["<b>Accuracy</b>", "(TP + TN) / Total", "(660 + 565) / 1381 = 1225 / 1381 = <b>0.8870 (88.70%)</b>"],
            ["<b>Precision (PPV)</b>", "TP / (TP + FP)", "660 / (660 + 69) = 660 / 729 = <b>0.9053 (90.53%)</b>"],
            ["<b>Sensitivity (Recall / TPR)</b>", "TP / (TP + FN)", "660 / (660 + 87) = 660 / 747 = <b>0.8835 (88.35%)</b>"],
            ["<b>Specificity (TNR)</b>", "TN / (TN + FP)", "565 / (565 + 69) = 565 / 634 = <b>0.8912 (89.12%)</b>"],
            ["<b>F1-Score</b>", "2 * Prec * Rec / (Prec + Rec)", "2 * 0.9053 * 0.8835 / (0.9053 + 0.8835) = <b>0.8943 (89.43%)</b>"],
            ["<b>False Positive Rate (FPR)</b>", "FP / (FP + TN) = 1 - Spec", "69 / 634 = <b>0.1088 (10.88%)</b>"],
            ["<b>False Negative Rate (FNR)</b>", "FN / (FN + TP) = 1 - Sen", "87 / 747 = <b>0.1165 (11.65%)</b>"],
            ["<b>ROC-AUC &amp; PR-AUC (AP)</b>", "Area under TPR-vs-FPR &amp; Prec-vs-Rec curves", "Threshold-free ranking metrics: XGBoost <b>ROC-AUC = 0.9279</b>, <b>AP = 0.8948</b>"],
        ],
        col_widths=[125, 145, 238]
    )

    add_callout(story, s, "WHY ACCURACY ALONE IS DANGEROUS IN MEDICAL AFib DETECTION",
        "1. Prevalence Trap: In general population screening where AFib prevalence is only ~2%, a broken model that "
        "predicts 'Healthy' for EVERYONE achieves 98% accuracy while having 0% Sensitivity (missing every stroke-risk patient)! "
        "2. Asymmetric Clinical Cost: A False Negative leaves a patient unprotected from a 5x stroke risk; a False Positive "
        "triggers unnecessary ER visits and alert fatigue. That is why we report Sensitivity, Specificity, Precision, F1, "
        "ROC-AUC, and PR-AUC—and compute them on POOLED OOF predictions rather than misleading per-fold averages.",
        kind="alert")

    add_section(story, s, "3.3", "Actual Project Model Performance Comparison (CACHET-CADB)")
    add_table(story, s,
        ["Evaluation Mode", "Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"],
        [
            ["<b>Pooled OOF (1,381 segs)</b>", "SVM (RBF)", "0.8769", "0.9224", "0.8434", "0.9164", "0.8811", "<b>0.9375</b>"],
            ["<b>Pooled OOF (1,381 segs)</b>", "XGBoost", "<b>0.8870</b>", "0.9053", "<b>0.8835</b>", "0.8912", "<b>0.8943</b>", "0.9279"],
            ["<b>5-Fold Mean ± Std</b>", "SVM (RBF)", "0.877 ± 0.087", "—", "0.847", "<b>0.908</b>", "0.880 ± 0.071", "0.932 ± 0.072"],
            ["<b>5-Fold Mean ± Std</b>", "XGBoost", "0.887 ± 0.061", "—", "0.884", "0.883", "0.891 ± 0.053", "0.923 ± 0.086"],
        ],
        col_widths=[110, 65, 62, 55, 58, 58, 55, 45]
    )

    add_figure(story, s, os.path.join(FIG_DIR, "roc_curves.png"),
               "Figure 4.3: Pooled out-of-fold ROC curves on CACHET-CADB (SVM AUC = 0.9375, XGBoost AUC = 0.9279).",
               max_h=2.7 * 72)
    add_figure(story, s, os.path.join(FIG_DIR, "pr_curves.png"),
               "Figure 4.4: Pooled Precision-Recall curves (left) and Precision/Recall vs decision threshold (right) from src/evaluation/pr_curves.py.",
               max_h=2.5 * 72)


if __name__ == "__main__":
    build_volume(
        "Volume_4_Machine_Learning_and_Deep_Learning.pdf",
        vol_num=4,
        vol_title="Machine Learning and Deep Learning",
        subtitle="Parts 6 and 7: ML/DL Foundations, Implemented Models (SVM, XGBoost, LogReg), GroupKFold + SMOTE, and Evaluation Metrics",
        scope_items=[
            "Beginner-to-advanced ML/DL concepts: classification, loss, optimization, overfitting, hyperparameters",
            "Mathematical & architectural breakdown of RBF-SVM, XGBoost, and Logistic Regression",
            "Honest scope check: why CNN/RNN/Transformers are NOT implemented here and when they apply",
            "Leakage-free 5-fold subject-wise GroupKFold and inside-fold SMOTE workflow",
            "Complete evaluation metric derivations (Confusion Matrix, Sens/Spec, PPV, F1, ROC-AUC, PR-AUC) with real numbers",
        ],
        populate_fn=populate,
    )
