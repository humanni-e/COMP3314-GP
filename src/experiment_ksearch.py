"""Fixed, validation, and test-set choices of MFA (k1, k2).

Five random G8/P2 Olivetti splits, scored at dimension 39.
Images stay in olivettifaces.mat order and are shuffled once within each person.
Run from the repository root: python src/experiment_ksearch.py
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiment import graph_embed, knn_acc, lda_graphs, mfa_graphs

D_FIX = 39
K1_GRID = (2, 3, 5)
K2_GRID = (20, 40, 80, 160)
SEEDS = (0, 1, 2, 3, 4)
TRAIN_PER = 8
FIT_PER = 6


def load_faces():
    """Olivetti in file order, scaled to [0, 1]. X is (D, N)."""
    mat = Path(__file__).resolve().parents[1] / "data" / "olivettifaces.mat"
    faces = loadmat(mat)["faces"].T.copy()
    faces = np.float64(faces)
    faces -= faces.min()
    faces /= faces.max()
    y = np.arange(400) // 10
    return faces.T, y


def g8_p2(y, train_per, rng):
    """Within each person, shuffle and cut into train and test column indices."""
    rng = np.random.RandomState(rng)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        tr.extend(idx[:train_per])
        te.extend(idx[train_per:])
    return np.array(tr), np.array(te)


def fit_span(X, y, d_out):
    """PCA of these columns down to N - N_c.

    The outer PCA space has 280 dimensions and this fit has 240 images, so the
    smallest MFA eigenvectors are empty directions. N - N_c of the fit is 200,
    which these images span.
    """
    n_cls = len(np.unique(y))
    mu = X.mean(1, keepdims=True)
    Xc = X - mu
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    rank = int(np.sum(S > S[0] * 1e-8)) if S.size and S[0] > 0 else 0
    r = min(max(X.shape[1] - n_cls, d_out), rank)
    return U[:, :r], mu


def grid_best(X, y, fit_idx, probe_idx, d_out):
    """Train each (k1, k2) on fit_idx and return the pair with the best probe score."""
    best_acc, best_pair = -1.0, (K1_GRID[0], K2_GRID[0])
    Xf, yf = X[:, fit_idx], y[fit_idx]
    Xp, yp = X[:, probe_idx], y[probe_idx]
    U, mu = fit_span(Xf, yf, d_out)
    Xf, Xp = U.T @ (Xf - mu), U.T @ (Xp - mu)
    for k1 in K1_GRID:
        for k2 in K2_GRID:
            L, B = mfa_graphs(Xf, yf, k1, k2)
            W = graph_embed(Xf, L, B, d_out)
            acc = knn_acc(W.T @ Xf, W.T @ Xp, yf, yp)
            if acc > best_acc:
                best_acc, best_pair = acc, (k1, k2)
    return best_pair, float(best_acc)


def mfa_acc(X_tr, y_tr, X_te, y_te, k1, k2, d_out):
    L, B = mfa_graphs(X_tr, y_tr, k1, k2)
    W = graph_embed(X_tr, L, B, d_out)
    return float(knn_acc(W.T @ X_tr, W.T @ X_te, y_tr, y_te))


def run_seed(X, y, seed):
    tr, te = g8_p2(y, TRAIN_PER, seed)
    X_tr, y_tr = X[:, tr], y[tr]
    X_te, y_te = X[:, te], y[te]
    n_cls = len(np.unique(y_tr))

    mu = X_tr.mean(1, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu
    U, _, _ = np.linalg.svd(X_tr_c, full_matrices=False)
    pca_dim = X_tr.shape[1] - n_cls
    d = min(D_FIX, pca_dim, n_cls - 1)
    W_pca = U[:, :pca_dim]
    Z_tr, Z_te = W_pca.T @ X_tr_c, W_pca.T @ X_te_c

    acc_pca = float(knn_acc(Z_tr[:d], Z_te[:d], y_tr, y_te))

    L, B = lda_graphs(y_tr)
    W_lda = graph_embed(Z_tr, L, B, d)
    acc_lda = float(knn_acc(W_lda.T @ Z_tr, W_lda.T @ Z_te, y_tr, y_te))

    acc_fix = mfa_acc(Z_tr, y_tr, Z_te, y_te, 5, 40, d)

    fit_idx, val_idx = g8_p2(y_tr, FIT_PER, seed + 100)
    pair_val, _ = grid_best(Z_tr, y_tr, fit_idx, val_idx, d)
    acc_val = mfa_acc(Z_tr, y_tr, Z_te, y_te, pair_val[0], pair_val[1], d)

    pair_test, acc_test = _grid_on_test(Z_tr, y_tr, Z_te, y_te, d)

    return {
        "pca": acc_pca,
        "lda": acc_lda,
        "mfa_fixed": acc_fix,
        "mfa_val": acc_val,
        "mfa_test": acc_test,
        "pair_val": pair_val,
        "pair_test": pair_test,
    }


def _grid_on_test(Z_tr, y_tr, Z_te, y_te, d):
    best_acc, best_pair = -1.0, (K1_GRID[0], K2_GRID[0])
    for k1 in K1_GRID:
        for k2 in K2_GRID:
            acc = mfa_acc(Z_tr, y_tr, Z_te, y_te, k1, k2, d)
            if acc > best_acc:
                best_acc, best_pair = acc, (k1, k2)
    return best_pair, best_acc


def main():
    X, y = load_faces()
    rows = []
    for seed in SEEDS:
        print(f"seed {seed}...", flush=True)
        row = run_seed(X, y, seed)
        rows.append(row)
        print(
            f"  PCA={row['pca']:.3f} LDA={row['lda']:.3f} "
            f"MFA_fixed={row['mfa_fixed']:.3f} "
            f"MFA_val{row['pair_val']}={row['mfa_val']:.3f} "
            f"MFA_test{row['pair_test']}={row['mfa_test']:.3f}",
            flush=True,
        )

    keys = ("pca", "lda", "mfa_fixed", "mfa_val", "mfa_test")
    labels = (
        "PCA",
        "LDA",
        "MFA k1=5,k2=40",
        "MFA k from validation",
        "MFA k from test",
    )
    print("\n=== mean +/- std over 5 G8/P2 splits, dim=39, 1-NN ===")
    for key, lab in zip(keys, labels):
        a = np.array([row[key] for row in rows])
        print(f"{lab:28s}  {a.mean():.3f} +/- {a.std(ddof=1):.3f}  {np.round(a, 3)}")


if __name__ == "__main__":
    main()
