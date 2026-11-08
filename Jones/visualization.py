"""
Visualizations A–D for the graph-embedding project.
Run AFTER experiment.py (which writes results_g3p7.npz).

  A. faces.png       – a few example photos (context)
  B. proj2d.png      – 2D scatter of each method's projection
  C. acc_vs_dim.png  – accuracy as we increase the number of kept dims
  D. toy.png         – non-Gaussian toy: LDA vs MFA directions
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

from experiment import (knn_acc, graph_embed, lda_graphs, mfa_graphs)


# ---------- A. Faces ----------

def viz_A_faces(out='./visuals/faces.png', n_classes=10, n_per_class=10):
    data = fetch_olivetti_faces(shuffle=True, random_state=42)
    fig, axes = plt.subplots(n_classes, n_per_class, figsize=(5, 6))
    for r in range(n_classes):
        idx = np.where(data.target == r)[0][:n_per_class]
        for c, i in enumerate(idx):
            axes[r, c].imshow(data.images[i], cmap='gray')
            axes[r, c].axis('off')
            if c == 0:
                axes[r, c].set_ylabel(f'person {r}', fontsize=10)
    fig.suptitle('ORL: each row = one person, each image = one photo',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'saved {out}')


# ---------- B. 2D scatter ----------

def _plot_2d(ax, W, X, y, title):
    Y = W[:, :2].T @ X
    for c in np.unique(y):
        m = y == c
        ax.scatter(Y[0, m], Y[1, m], s=12, alpha=0.75)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])


def viz_B_2d(npz='results_g3p7.npz', out='./visuals/proj2d.png'):
    d = np.load(npz)
    y_tr = d['y_tr']
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    _plot_2d(axes[0], d['W_pca'],  d['X_tr_c'],   y_tr, 'PCA')
    _plot_2d(axes[1], d['W_fish'], d['X_tr_pca'], y_tr, 'Fisherface')
    _plot_2d(axes[2], d['W_lpp'],  d['X_tr_pca'], y_tr, 'LPP')
    _plot_2d(axes[3], d['W_mfa'],  d['X_tr_pca'], y_tr, 'MFA')
    fig.suptitle('First 2 projection directions — same-colour dots = same person',
                 fontsize=12)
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


def viz_C_acc_curve(npz='results_g3p7.npz', out='./visuals/acc_vs_dim.png', d_max=120):
    d = np.load(npz)
    y_tr, y_te = d['y_tr'], d['y_te']
    curves = {
        'PCA':        (d['W_pca'],  d['X_tr_c'],   d['X_te_c']),
        'Fisherface': (d['W_fish'], d['X_tr_pca'], d['X_te_pca']),
        'LPP':        (d['W_lpp'],  d['X_tr_pca'], d['X_te_pca']),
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


# ---------- D. Non-Gaussian toy (paper Fig 6) ----------

def _make_toy(n=150, seed=0):
    """Two interlocking crescents — non-Gaussian, inspired by paper Fig 6."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.2, np.pi - 0.2, n)
    X_A = np.c_[-0.3 + np.cos(t), 0.3 + np.sin(t)]
    X_B = np.c_[ 0.3 - np.cos(t), -0.3 - np.sin(t)]
    X_A += rng.normal(0, 0.05, X_A.shape)
    X_B += rng.normal(0, 0.05, X_B.shape)
    return np.vstack([X_A, X_B]).T, np.r_[np.zeros(n, int), np.ones(n, int)]


# ---------- run all ----------

if __name__ == '__main__':
    viz_A_faces()
    viz_B_2d()
    viz_C_acc_curve()
    print('\nAll figures written to disk.')