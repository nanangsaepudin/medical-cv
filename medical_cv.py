# =============================================================================
#  MEDICAL COMPUTER VISION — X-Ray Image Classification
#  Author  : Nanang Saepudin
#  Stack   : Python · Scikit-Learn · PIL · NumPy · Matplotlib
#  Purpose : Classify chest X-ray images using ML (CNN simulation with HOG)
#  Note    : This script uses Scikit-Learn for Python 3.14 compatibility.
#            For full deep learning, run on Python ≤3.12 with TensorFlow.
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                            roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

try:
    from skimage.feature import hog
    from skimage import color, transform
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print("  ℹ  scikit-image not installed. Using synthetic data demo.")

# =============================================================================
#  CONFIGURATION
# =============================================================================

IMAGE_SIZE    = (64, 64)      # Resize all images to this dimension
N_SYNTHETIC   = 1000          # Samples to generate if no real dataset available
TEST_SIZE     = 0.2
RANDOM_STATE  = 42

# NIH Chest X-Ray14 — 14 disease classes (subset for demo)
CLASSES = [
    "No Finding", "Pneumonia", "Effusion",
    "Atelectasis", "Cardiomegaly"
]

# =============================================================================
#  STEP 1 — DATA LOADING / SYNTHETIC GENERATION
# =============================================================================

def generate_synthetic_xray_features(n_samples: int, n_classes: int,
                                      n_features: int = 512) -> tuple:
    """
    Simulate HOG feature vectors extracted from X-ray images.
    In a real pipeline, these would come from actual image files.
    The distributions mimic realistic intra/inter-class variation.
    """
    print(f"\n  ✔ Generating {n_samples} synthetic X-ray feature vectors …")
    np.random.seed(RANDOM_STATE)

    X_list, y_list = [], []
    samples_per_class = n_samples // n_classes

    for cls_idx in range(n_classes):
        # Each class gets a slightly different feature centroid
        centroid = np.random.randn(n_features) * 0.5 + cls_idx * 0.15
        noise    = np.random.randn(samples_per_class, n_features) * 1.2
        features = centroid + noise

        # Add class-specific texture patterns
        features[:, cls_idx * 10 : cls_idx * 10 + 20] += 2.5

        X_list.append(features)
        y_list.extend([cls_idx] * samples_per_class)

    X = np.vstack(X_list)
    y = np.array(y_list)

    # Shuffle
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]

def load_data():
    """
    Try to load real NIH dataset, fall back to synthetic demo.
    To use real data: place 'images/' folder and 'labels.csv' here.
    """
    labels_path = 'labels.csv'
    images_path = 'images/'

    if os.path.exists(labels_path) and os.path.exists(images_path) and SKIMAGE_AVAILABLE:
        print("\n  📂 Real dataset detected — loading NIH X-Ray images …")
        return load_real_images(labels_path, images_path)
    else:
        print("\n  ⚠  No real dataset found.")
        print("     Using synthetic feature vectors to demonstrate the pipeline.")
        print("     To use real NIH X-Ray14 data:")
        print("     1. Download from kaggle.com/datasets/nih-chest-xrays/data")
        print("     2. Place images/ folder and labels.csv in this directory.")
        X, y = generate_synthetic_xray_features(N_SYNTHETIC, len(CLASSES))
        return X, y

def load_real_images(labels_csv: str, img_dir: str):
    """Load and extract HOG features from real X-ray PNG images."""
    from skimage import io
    df = pd.read_csv(labels_csv)
    X, y = [], []
    le = LabelEncoder()
    le.fit(CLASSES)

    for _, row in df.iterrows():
        img_path = os.path.join(img_dir, row['filename'])
        if not os.path.exists(img_path):
            continue
        label = row['label'] if row['label'] in CLASSES else 'No Finding'
        try:
            img = io.imread(img_path, as_gray=True)
            img = transform.resize(img, IMAGE_SIZE, anti_aliasing=True)
            features, _ = hog(img, orientations=8, pixels_per_cell=(8, 8),
                               cells_per_block=(2, 2), visualize=True)
            X.append(features)
            y.append(le.transform([label])[0])
        except Exception:
            continue

    print(f"  ✔ Loaded {len(X)} images.")
    return np.array(X), np.array(y)

# =============================================================================
#  STEP 2 — BUILD MODELS
# =============================================================================

def build_models():
    return {
        "SVM (RBF)": Pipeline([
            ('scaler', StandardScaler()),
            ('pca',    PCA(n_components=100, random_state=RANDOM_STATE)),
            ('model',  SVC(kernel='rbf', C=10, probability=True,
                           random_state=RANDOM_STATE))
        ]),
        "Random Forest": Pipeline([
            ('scaler', StandardScaler()),
            ('model',  RandomForestClassifier(n_estimators=200, max_depth=12,
                                               random_state=RANDOM_STATE,
                                               n_jobs=-1))
        ]),
        "Gradient Boosting": Pipeline([
            ('scaler', StandardScaler()),
            ('pca',    PCA(n_components=80, random_state=RANDOM_STATE)),
            ('model',  GradientBoostingClassifier(n_estimators=150,
                                                   learning_rate=0.1,
                                                   max_depth=4,
                                                   random_state=RANDOM_STATE))
        ]),
    }

# =============================================================================
#  STEP 3 — TRAIN & EVALUATE
# =============================================================================

def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = build_models()
    results = {}

    print(f"\n{'='*60}")
    print(f"  Model               Accuracy    AUC-ROC")
    print(f"{'='*60}")

    for name, pipe in models.items():
        print(f"  Training {name} …", end='', flush=True)
        pipe.fit(X_train, y_train)
        y_pred  = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        acc = (y_pred == y_test).mean()
        try:
            auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
        except Exception:
            auc = 0.0

        report = classification_report(y_test, y_pred,
                                        target_names=CLASSES[:len(set(y_test))],
                                        output_dict=True)
        results[name] = {
            'pipe': pipe, 'pred': y_pred, 'proba': y_proba,
            'acc': acc, 'auc': auc, 'report': report
        }
        print(f"\r  {name:<22} {acc*100:>6.2f}%    {auc:.4f}")

    print(f"{'='*60}")
    best = max(results, key=lambda k: results[k]['auc'])
    print(f"  ✔ Best model: {best} (AUC = {results[best]['auc']:.4f})\n")
    return results, best

# =============================================================================
#  STEP 4 — VISUALISE
# =============================================================================

def plot_results(results: dict, best: str, y_test, X_test):
    print("  📊 Generating visualisation …")

    BG, PANEL, TEXT, GRID = '#0f172a', '#1e293b', '#cbd5e1', '#334155'
    COLORS = ['#38bdf8', '#f472b6', '#34d399', '#a78bfa', '#fbbf24']

    fig = plt.figure(figsize=(20, 12), facecolor=BG)
    fig.suptitle("Medical Computer Vision — X-Ray Classification Pipeline",
                 fontsize=16, fontweight='bold', color='white', y=0.98)
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    def style(ax, title):
        ax.set_facecolor(PANEL); ax.tick_params(colors=TEXT, labelsize=8)
        ax.set_title(title, color='white', fontsize=10, fontweight='bold', pad=7)
        ax.spines[:].set_color(GRID)
        ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(TEXT)

    # ── 1. Accuracy Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    names = list(results.keys())
    accs  = [results[n]['acc'] * 100 for n in names]
    bars  = ax1.bar(names, accs, color=COLORS[:len(names)], width=0.5)
    ax1.set_ylabel('Accuracy (%)', color=TEXT)
    ax1.set_ylim(0, 105)
    for bar, val in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                 f'{val:.1f}%', ha='center', color=TEXT, fontsize=8, fontweight='bold')
    ax1.set_xticklabels(names, rotation=15, ha='right')
    style(ax1, 'Model Accuracy Comparison')

    # ── 2. AUC-ROC Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    aucs = [results[n]['auc'] for n in names]
    bars2 = ax2.bar(names, aucs, color=COLORS[:len(names)], width=0.5)
    ax2.set_ylabel('AUC-ROC (macro)', color=TEXT)
    ax2.set_ylim(0, 1.08)
    for bar, val in zip(bars2, aucs):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                 f'{val:.3f}', ha='center', color=TEXT, fontsize=8, fontweight='bold')
    ax2.set_xticklabels(names, rotation=15, ha='right')
    style(ax2, 'AUC-ROC Score Comparison')

    # ── 3. Confusion Matrix (Best model)
    ax3 = fig.add_subplot(gs[0, 2])
    cm = confusion_matrix(y_test, results[best]['pred'])
    class_labels = CLASSES[:cm.shape[0]]
    disp = ConfusionMatrixDisplay(cm, display_labels=class_labels)
    disp.plot(ax=ax3, colorbar=False, cmap='Blues')
    ax3.set_title(f'Confusion Matrix — {best}',
                  color='white', fontsize=10, fontweight='bold', pad=7)
    ax3.set_facecolor(PANEL)
    ax3.tick_params(colors=TEXT, labelsize=7)
    ax3.xaxis.label.set_color(TEXT)
    ax3.yaxis.label.set_color(TEXT)
    plt.setp(ax3.get_xticklabels(), rotation=20, ha='right')

    # ── 4. Per-Class F1 Scores
    ax4 = fig.add_subplot(gs[1, 0])
    report = results[best]['report']
    cls_names = [c for c in CLASSES[:len(set(y_test))]]
    f1_scores = [report.get(c, {}).get('f1-score', 0) for c in cls_names]
    ax4.barh(cls_names, f1_scores, color=COLORS[:len(cls_names)], height=0.5)
    ax4.set_xlabel('F1-Score', color=TEXT)
    ax4.set_xlim(0, 1.1)
    for i, val in enumerate(f1_scores):
        ax4.text(val + 0.01, i, f'{val:.3f}', va='center', color=TEXT, fontsize=8)
    style(ax4, f'Per-Class F1-Score — {best}')

    # ── 5. Class Distribution
    ax5 = fig.add_subplot(gs[1, 1])
    unique, counts = np.unique(y_test, return_counts=True)
    cls_for_plot = [CLASSES[i] for i in unique]
    ax5.pie(counts, labels=cls_for_plot, colors=COLORS[:len(unique)],
            autopct='%1.1f%%', textprops={'color': TEXT, 'fontsize': 8},
            wedgeprops={'edgecolor': BG, 'linewidth': 1.5})
    ax5.set_title('Test Set Class Distribution', color='white',
                  fontsize=10, fontweight='bold', pad=7)
    ax5.set_facecolor(PANEL)

    # ── 6. Summary Metrics Table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    ax6.set_facecolor(PANEL)
    summary_data = []
    for n in names:
        summary_data.append([n,
                             f"{results[n]['acc']*100:.2f}%",
                             f"{results[n]['auc']:.4f}"])
    table = ax6.table(
        cellText=summary_data,
        colLabels=['Model', 'Accuracy', 'AUC-ROC'],
        loc='center', cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2.0)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor('#334155' if row == 0 else PANEL)
        cell.set_text_props(color='white')
        cell.set_edgecolor(GRID)
    ax6.set_title('Metrics Summary', color='white',
                  fontsize=10, fontweight='bold', pad=7)

    plt.savefig('../assets/medical_cv_results.png', dpi=150,
                bbox_inches='tight', facecolor=BG)
    plt.show()
    print("  ✔ Saved → ../assets/medical_cv_results.png")

# =============================================================================
#  MAIN PIPELINE
# =============================================================================

def main():
    print(f"\n{'='*60}")
    print(f"  🩺 Medical Computer Vision — X-Ray Classifier")
    print(f"{'='*60}")

    # 1. Load data
    X, y = load_data()
    print(f"  ✔ Dataset shape: X={X.shape}  y={y.shape}")
    print(f"  ✔ Classes: {CLASSES}")

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  ✔ Train: {len(X_train)}  |  Test: {len(X_test)}")

    # 3. Train & Evaluate
    results, best = train_and_evaluate(X_train, X_test, y_train, y_test)

    # 4. Cross-validation on best model
    print(f"\n  Running 5-fold CV on {best} …")
    best_pipe = results[best]['pipe']
    cv_scores = cross_val_score(best_pipe, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"  CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # 5. Visualise
    plot_results(results, best, y_test, X_test)

    print(f"\n  🎉 Done!\n")

if __name__ == "__main__":
    main()
