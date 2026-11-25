"""
Visualizations for the graph-embedding project.
Run AFTER experiment.py (which writes results_g3p7.npz).

  B. proj2d.png      – 2D scatter of each method's projection (8 classes)
  C. acc_vs_dim.png  – accuracy as we increase the number of kept dims
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from experiment import knn_acc


# ---------- B. 2D scatter ----------

def _plot_2d(ax, W, X, y, title, offset=0):
    """Projects data to 2D and plots."""
    Y = W[:, offset:offset+2].T @ X
    for c in np.unique(y):
        m = y == c
        ax.scatter(Y[0, m], Y[1, m], s=20, alpha=0.8)
    ax.set_title(title, fontsize=30)
    ax.set_xticks([]); ax.set_yticks([])


def viz_B_2d(npz='./results/results_g3p7.npz', out='./visuals/proj2d.png'):
    d = np.load(npz)
    y_tr = d['y_tr']
    
    # Filter to keep only the first 8 classes (people) for cleaner visualization
    mask = y_tr < 8
    y_tr_8 = y_tr[mask]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Pass the masked X matrices: X[:, mask]
    _plot_2d(axes[0], d['W_pca'],  d['X_tr_c'][:, mask],   y_tr_8, 'PCA')
    _plot_2d(axes[1], d['W_fish'], d['X_tr_pca'][:, mask], y_tr_8, 'Fisherface')
    
    # LPP uses offset=40 to skip the degenerate null-space eigenvectors
    _plot_2d(axes[2], d['W_lpp'],  d['X_tr_lpp'][:, mask], y_tr_8, 'LPP', offset=40)
    
    _plot_2d(axes[3], d['W_mfa'],  d['X_tr_pca'][:, mask], y_tr_8, 'MFA')
    
    fig.suptitle('First 2 projection directions — 8 people, one colour each',
                 fontsize=30)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'saved {out}')


# ---------- C. Accuracy vs dimension ----------

def _acc_curve(W, X_tr, X_te, y_tr, y_te, d_max):
    out = []
    for d in range(1, min(d_max, W.shape[1]) + 1):
        out.append(knn_acc(W[:, :d].T @ X_tr,
                           W[:, :d].T @ X_te, y_tr, y_te))
    return np.array(out)


def viz_C_acc_curve(npz='./results/results_g3p7.npz', out='./visuals/acc_vs_dim.png', d_max=120):
    d = np.load(npz)
    y_tr, y_te = d['y_tr'], d['y_te']
    curves = {
        'PCA':        (d['W_pca'],  d['X_tr_c'],   d['X_te_c']),
        'Fisherface': (d['W_fish'], d['X_tr_pca'], d['X_te_pca']),
        'LPP':        (d['W_lpp'],  d['X_tr_lpp'], d['X_te_lpp']), 
        'MFA':        (d['W_mfa'],  d['X_tr_pca'], d['X_te_pca']),
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, (W, Xt, Xe) in curves.items():
        c = _acc_curve(W, Xt, Xe, y_tr, y_te, d_max)
        ax.plot(np.arange(1, len(c) + 1), c * 100, label=name, lw=1.8)
    ax.set_xlabel('numbers kept per photo (dimension)')
    ax.set_ylabel('1-NN accuracy (%)')
    ax.set_title('Accuracy vs. projected dimension  (G3/P7 split)')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'saved {out}')


# ---------- run all ----------

if __name__ == '__main__':
    os.makedirs('./visuals', exist_ok=True)
    viz_B_2d()
    viz_C_acc_curve()
    print('\nAll figures written to disk.')