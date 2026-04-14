"""
train_model.py
──────────────
Trains a Random Forest classifier on fused (FFT + URL) features
and generates a comprehensive set of evaluation plots saved to outputs/.

Plots generated:
  1. confusion_matrix.png        — heatmap of TP/FP/TN/FN
  2. roc_curve.png               — ROC curve with AUC score
  3. precision_recall_curve.png  — PR curve with average precision
  4. cv_scores.png               — 5-fold cross-validation scores (acc / F1 / AUC)
  5. feature_importance.png      — Top-30 most important features
  6. class_distribution.png      — Train vs test class balance bar chart

Saves:
  model/qr_model.joblib
  model/feature_config.json
  outputs/*.png
"""

import os
import sys
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')                       # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

os.environ["PATH"] += r";C:\Program Files (x86)\ZBar\bin"

from sklearn.ensemble       import RandomForestClassifier
from sklearn.preprocessing  import StandardScaler
from sklearn.pipeline       import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics        import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_loader  import load_dataset
from feature_fusion  import save_feature_config, TOTAL_FEATURE_DIM, FFT_FEATURE_DIM
from url_features    import URL_FEATURE_DIM

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATASET_DIR = os.path.join(ROOT, 'dataset')
MODEL_DIR   = os.path.join(ROOT, 'model')
OUTPUTS_DIR = os.path.join(ROOT, 'outputs')
MODEL_PATH  = os.path.join(MODEL_DIR, 'qr_model.joblib')

# ── Plot style ─────────────────────────────────────────────────────────────────
DARK_BG     = '#0a0c0f'
SURFACE     = '#111418'
SURFACE2    = '#181c22'
BORDER      = '#252a33'
ACCENT      = '#00e5ff'
ACCENT2     = '#00ffa3'
DANGER      = '#ff3b5c'
TEXT        = '#e4e8ef'
MUTED       = '#5a6278'

plt.rcParams.update({
    'figure.facecolor':  DARK_BG,
    'axes.facecolor':    SURFACE,
    'axes.edgecolor':    BORDER,
    'axes.labelcolor':   TEXT,
    'axes.titlecolor':   TEXT,
    'xtick.color':       MUTED,
    'ytick.color':       MUTED,
    'text.color':        TEXT,
    'grid.color':        BORDER,
    'grid.linestyle':    '--',
    'grid.alpha':        0.5,
    'font.family':       'monospace',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

LABELS = ['Benign', 'Malicious']


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _savefig(fig: plt.Figure, name: str) -> str:
    """Save figure to outputs/ and close it. Returns saved path."""
    path = os.path.join(OUTPUTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [PLOT] Saved → {path}")
    return path


# ── 1. Confusion Matrix ────────────────────────────────────────────────────────
def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(DARK_BG)

    # Custom cyan → dark colormap
    cmap = LinearSegmentedColormap.from_list('qr', [SURFACE2, ACCENT], N=256)
    im   = ax.imshow(cm, cmap=cmap, aspect='auto')
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_yticklabels(LABELS, fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=12, labelpad=8)
    ax.set_ylabel('True Label',      fontsize=12, labelpad=8)
    ax.set_title('Confusion Matrix', fontsize=14, pad=14, color=ACCENT)

    for i in range(2):
        for j in range(2):
            color = DARK_BG if cm[i, j] > cm.max() / 2 else TEXT
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=22, fontweight='bold', color=color)

    # Annotate quadrants
    ann = {(0,0): 'TN', (0,1): 'FP', (1,0): 'FN', (1,1): 'TP'}
    for (i,j), label in ann.items():
        ax.text(j, i + 0.32, label, ha='center', va='center',
                fontsize=9, color=MUTED, alpha=0.8)

    ax.set_facecolor(SURFACE)
    fig.tight_layout()
    _savefig(fig, 'confusion_matrix.png')


# ── 2. ROC Curve ──────────────────────────────────────────────────────────────
def plot_roc_curve(y_test: np.ndarray, y_prob: np.ndarray) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))

    # Diagonal baseline
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, linestyle='--', label='Random (AUC = 0.50)')

    # Filled area under curve
    ax.fill_between(fpr, tpr, alpha=0.12, color=ACCENT)
    ax.plot(fpr, tpr, color=ACCENT, lw=2.5,
            label=f'Classifier (AUC = {roc_auc:.4f})')

    # Mark optimal threshold point (closest to top-left)
    optimal_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx],
               color=ACCENT2, zorder=5, s=80,
               label=f'Optimal point ({fpr[optimal_idx]:.2f}, {tpr[optimal_idx]:.2f})')

    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate',  fontsize=12)
    ax.set_title('ROC Curve', fontsize=14, pad=14, color=ACCENT)
    ax.legend(loc='lower right', fontsize=9, facecolor=SURFACE2,
              edgecolor=BORDER, labelcolor=TEXT)
    ax.grid(True)
    ax.set_facecolor(SURFACE)

    # AUC score annotation
    ax.annotate(f'AUC = {roc_auc:.4f}',
                xy=(0.55, 0.12), fontsize=13, color=ACCENT,
                fontweight='bold', xycoords='axes fraction')

    fig.tight_layout()
    _savefig(fig, 'roc_curve.png')


# ── 3. Precision-Recall Curve ──────────────────────────────────────────────────
def plot_precision_recall(y_test: np.ndarray, y_prob: np.ndarray) -> None:
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.fill_between(recall, precision, alpha=0.12, color=ACCENT2)
    ax.plot(recall, precision, color=ACCENT2, lw=2.5,
            label=f'AP = {ap:.4f}')

    # Baseline (random classifier)
    baseline = y_test.sum() / len(y_test)
    ax.axhline(baseline, color=MUTED, linestyle='--', lw=1,
               label=f'Baseline (P = {baseline:.2f})')

    ax.set_xlim([0.0, 1.01])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall',    fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, pad=14, color=ACCENT2)
    ax.legend(fontsize=9, facecolor=SURFACE2, edgecolor=BORDER, labelcolor=TEXT)
    ax.grid(True)
    ax.set_facecolor(SURFACE)

    ax.annotate(f'Avg Precision = {ap:.4f}',
                xy=(0.32, 0.10), fontsize=12, color=ACCENT2,
                fontweight='bold', xycoords='axes fraction')

    fig.tight_layout()
    _savefig(fig, 'precision_recall_curve.png')


# ── 4. Cross-Validation Scores ────────────────────────────────────────────────
def plot_cv_scores(pipeline: Pipeline,
                   X_train: np.ndarray,
                   y_train: np.ndarray) -> None:
    metrics = {
        'Accuracy': 'accuracy',
        'F1 Score': 'f1',
        'ROC-AUC':  'roc_auc',
        'Precision':'precision',
        'Recall':   'recall',
    }
    colors  = [ACCENT, ACCENT2, '#f0a500', DANGER, '#b388ff']
    cv      = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    names, means, stds = [], [], []
    all_fold_scores = []

    for name, scorer in metrics.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=scorer)
        names.append(name)
        means.append(scores.mean())
        stds.append(scores.std())
        all_fold_scores.append(scores)
        print(f"  {name:12s}: {scores.mean():.4f} ± {scores.std():.4f}  "
              f"[{scores.min():.4f} – {scores.max():.4f}]")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left — bar chart with error bars
    x = np.arange(len(names))
    bars = ax1.bar(x, means, color=colors, alpha=0.85,
                   width=0.55, zorder=3)
    ax1.errorbar(x, means, yerr=stds, fmt='none',
                 color=TEXT, capsize=5, capthick=1.5, elinewidth=1.5, zorder=4)

    for bar, mean in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2, mean + 0.012,
                 f'{mean:.3f}', ha='center', va='bottom',
                 fontsize=9.5, fontweight='bold', color=TEXT)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_ylim([0, 1.12])
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('3-Fold CV Metrics (mean ± std)', fontsize=12, color=ACCENT)
    ax1.grid(True, axis='y')
    ax1.set_facecolor(SURFACE)

    # Right — fold-by-fold line chart
    fold_x = np.arange(1, cv.get_n_splits() + 1)
    for i, (name, fold_scores) in enumerate(zip(names, all_fold_scores)):
        ax2.plot(fold_x, fold_scores, marker='o', lw=2,
                 color=colors[i], label=name, markersize=6)

    ax2.set_xticks(fold_x)
    ax2.set_xticklabels([f'Fold {i}' for i in fold_x], fontsize=9)
    ax2.set_ylim([0, 1.05])
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('Per-Fold Score Breakdown', fontsize=12, color=ACCENT)
    ax2.legend(fontsize=8.5, facecolor=SURFACE2, edgecolor=BORDER, labelcolor=TEXT,
               loc='lower right')
    ax2.grid(True)
    ax2.set_facecolor(SURFACE)

    fig.suptitle('Cross-Validation Analysis', fontsize=15,
                 color=TEXT, fontweight='bold', y=1.01)
    fig.tight_layout()
    _savefig(fig, 'cv_scores.png')


# ── 5. Feature Importance ─────────────────────────────────────────────────────
def plot_feature_importance(pipeline: Pipeline,
                            top_n: int = 30) -> None:
    clf         = pipeline.named_steps['clf']
    importances = clf.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]

    # Build readable feature names
    fft_names = (
        [f'FFT_ring_mean_{i}'  for i in range(32)] +
        [f'FFT_ring_std_{i}'   for i in range(32)] +
        [f'FFT_stat_{s}'       for s in ['mean','std','p25','p50','p75','p90','max','min']] +
        [f'FFT_h_proj_{i}'     for i in range(32)] +
        [f'FFT_v_proj_{i}'     for i in range(32)]
    )
    url_names = [
        'URL_length', 'URL_dots', 'URL_slashes', 'URL_hyphens',
        'URL_underscores', 'URL_digits', 'URL_at_signs', 'URL_equals',
        'URL_ampersands', 'URL_percent', 'URL_subdomains', 'URL_is_https',
        'URL_shortener', 'URL_has_ip', 'URL_phishing_kw', 'URL_path_len',
        'URL_query_len', 'URL_query_params', 'URL_domain_len', 'URL_has_port',
    ]
    all_names = fft_names + url_names

    top_names  = [all_names[i] for i in indices]
    top_values = importances[indices]

    # Color bars by feature group
    bar_colors = [ACCENT2 if n.startswith('URL') else ACCENT for n in top_names]

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos   = np.arange(top_n)

    ax.barh(y_pos, top_values[::-1], color=bar_colors[::-1],
            alpha=0.85, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names[::-1], fontsize=8.5)
    ax.set_xlabel('Importance Score (Mean Decrease in Impurity)', fontsize=11)
    ax.set_title(f'Top {top_n} Feature Importances', fontsize=14,
                 pad=14, color=ACCENT)
    ax.grid(True, axis='x')
    ax.set_facecolor(SURFACE)

    # Legend for feature groups
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=ACCENT,  label=f'FFT features ({FFT_FEATURE_DIM})'),
        Patch(facecolor=ACCENT2, label=f'URL features ({URL_FEATURE_DIM})'),
    ]
    ax.legend(handles=legend_elements, loc='lower right',
              facecolor=SURFACE2, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)

    fig.tight_layout()
    _savefig(fig, 'feature_importance.png')


# ── 6. Class Distribution ─────────────────────────────────────────────────────
def plot_class_distribution(y_train: np.ndarray, y_test: np.ndarray) -> None:
    train_counts = [int((y_train == 0).sum()), int((y_train == 1).sum())]
    test_counts  = [int((y_test  == 0).sum()), int((y_test  == 1).sum())]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, counts, split, colors in zip(
        axes,
        [train_counts, test_counts],
        ['Training Set', 'Test Set'],
        [[ACCENT, DANGER], [ACCENT, DANGER]],
    ):
        bars = ax.bar(LABELS, counts, color=colors, alpha=0.85, width=0.5)

        for bar, count in zip(bars, counts):
            pct = count / sum(counts) * 100
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(counts) * 0.02,
                    f'{count}\n({pct:.1f}%)',
                    ha='center', va='bottom',
                    fontsize=11, fontweight='bold', color=TEXT)

        ax.set_title(f'{split}  (n={sum(counts)})', fontsize=12, color=ACCENT)
        ax.set_ylabel('Sample Count', fontsize=11)
        ax.set_ylim([0, max(counts) * 1.22])
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis='y')

    fig.suptitle('Class Distribution', fontsize=15,
                 color=TEXT, fontweight='bold')
    fig.tight_layout()
    _savefig(fig, 'class_distribution.png')


# ── 7. Classification Report Heatmap ──────────────────────────────────────────
def plot_classification_report(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

    metrics = {
        'Precision': [
            precision_score(y_test, y_pred, pos_label=0),
            precision_score(y_test, y_pred, pos_label=1),
            precision_score(y_test, y_pred, average='macro'),
        ],
        'Recall': [
            recall_score(y_test, y_pred, pos_label=0),
            recall_score(y_test, y_pred, pos_label=1),
            recall_score(y_test, y_pred, average='macro'),
        ],
        'F1 Score': [
            f1_score(y_test, y_pred, pos_label=0),
            f1_score(y_test, y_pred, pos_label=1),
            f1_score(y_test, y_pred, average='macro'),
        ],
    }
    row_labels = ['Benign', 'Malicious', 'Macro Avg']
    data       = np.array(list(metrics.values()))   # shape (3 metrics, 3 classes)

    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = LinearSegmentedColormap.from_list('qr', [SURFACE2, ACCENT], N=256)
    im   = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)

    ax.set_xticks(range(len(row_labels)))
    ax.set_yticks(range(len(metrics)))
    ax.set_xticklabels(row_labels, fontsize=11)
    ax.set_yticklabels(list(metrics.keys()), fontsize=11)
    ax.set_title('Classification Report Heatmap', fontsize=14, pad=14, color=ACCENT)

    for i in range(len(metrics)):
        for j in range(len(row_labels)):
            val   = data[i, j]
            color = DARK_BG if val > 0.6 else TEXT
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=13, fontweight='bold', color=color)

    ax.set_facecolor(SURFACE)
    overall_acc = accuracy_score(y_test, y_pred)
    fig.text(0.5, -0.04,
             f'Overall Accuracy: {overall_acc:.4f}',
             ha='center', fontsize=12, color=ACCENT2, fontweight='bold')

    fig.tight_layout()
    _savefig(fig, 'classification_report_heatmap.png')


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TRAIN FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def train(dataset_dir: str = DATASET_DIR, model_path: str = MODEL_PATH) -> None:
    os.makedirs(MODEL_DIR,   exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # ── 1. Load data ───────────────────────────────────────────────────────────
    X_train, y_train, X_test, y_test = load_dataset(dataset_dir)

    if X_train.shape[0] == 0:
        raise RuntimeError("No training samples found.")

    print(f"\n[INFO] Feature dim: {X_train.shape[1]} (expected {TOTAL_FEATURE_DIM})")
    assert X_train.shape[1] == TOTAL_FEATURE_DIM, \
        f"Dim mismatch: {X_train.shape[1]} vs {TOTAL_FEATURE_DIM}"

    # ── 2. Build pipeline ─────────────────────────────────────────────────────
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=2,
        ))
    ])

    # ── 3. Cross-validation plots ─────────────────────────────────────────────
    print("\n[INFO] Running cross-validation…")
    plot_cv_scores(pipeline, X_train, y_train)

    # ── 4. Class distribution plot ────────────────────────────────────────────
    print("\n[INFO] Plotting class distribution…")
    plot_class_distribution(y_train, y_test)

    # ── 5. Fit final model ────────────────────────────────────────────────────
    print("\n[INFO] Training final model on full training set…")
    pipeline.fit(X_train, y_train)

    # ── 6. Test set predictions ───────────────────────────────────────────────
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Adjust threshold (VERY IMPORTANT)
    threshold = 0.6   # try 0.6–0.7

    y_pred = (y_prob >= threshold).astype(int)

    print("\n[INFO] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=LABELS))

    # ── 7. Generate all evaluation plots ─────────────────────────────────────
    print("\n[INFO] Generating evaluation plots…")
    plot_confusion_matrix(y_test, y_pred)
    plot_classification_report(y_test, y_pred)

    if y_prob is not None:
        plot_roc_curve(y_test, y_prob)
        plot_precision_recall(y_test, y_prob)

    plot_feature_importance(pipeline, top_n=30)

    # ── 8. Save model ─────────────────────────────────────────────────────────
    joblib.dump(pipeline, model_path)
    print(f"\n[INFO] Model saved → {model_path}")
    save_feature_config(MODEL_DIR)

    print(f"\n[INFO] All plots saved to → {OUTPUTS_DIR}/")
    print("       confusion_matrix.png")
    print("       classification_report_heatmap.png")
    print("       roc_curve.png")
    print("       precision_recall_curve.png")
    print("       cv_scores.png")
    print("       feature_importance.png")
    print("       class_distribution.png")


if __name__ == '__main__':
    train()