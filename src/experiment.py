"""
Recreation of (the linear rows of) Table 4 from Yan et al. 2007.
Runs the experiment; saves projections to results_g3p7.npz for visualization.
"""
import os
import numpy as np
import scipy.linalg
from sklearn.datasets import fetch_olivetti_faces

# ---------- core framework ----------

def graph_embed(X, L, B, d_out):
    """Solve (XLX^T) w = λ (XBX^T) w.  X: (D, N).  Returns (D, d_out)."""
    XLX = X @ L @ X.T
    XBX = X @ B @ X.T
    XBX += np.eye(XBX.shape[0]) * 1e-5
    eigvals, eigvecs = scipy.linalg.eigh(XLX, XBX)
    return eigvecs[:, np.argsort(eigvals)[:d_out]]

def knn_acc(Y_tr, Y_te, y_tr, y_te):
    """1-NN accuracy via squared distances."""
    d2 = (np.sum(Y_te**2, 0)[:, None] + np.sum(Y_tr**2, 0)[None, :]
          - 2 * Y_te.T @ Y_tr)
    return np.mean(y_te == y_tr[np.argmin(d2, axis=1)])

def pairwise_dist(X):
    sq = np.sum(X**2, 0)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X.T @ X, 0))

# ---------- graph builders ----------

def lda_graphs(y):
    N = len(y)
    W = np.zeros((N, N))
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        W[np.ix_(idx, idx)] = 1.0 / len(idx)
    L = np.diag(W.sum(1)) - W
    B = np.eye(N) - np.ones((N, N)) / N
    return L, B

def mfa_graphs(X, y, k1, k2):
    N = X.shape[1]
    D = pairwise_dist(X)
    W, Wp = np.zeros((N, N)), np.zeros((N, N))
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        for i in idx_c:
            order = np.argsort(D[i, idx_c])
            nbrs = idx_c[order[1:k1 + 1]]
            W[i, nbrs] = W[nbrs, i] = 1.0
        idx_o = np.where(y != c)[0]
        cross = D[np.ix_(idx_c, idx_o)]
        for f in np.argsort(cross.ravel())[:k2]:
            r, col = divmod(f, cross.shape[1])
            i, j = idx_c[r], idx_o[col]
            Wp[i, j] = Wp[j, i] = 1.0
    return np.diag(W.sum(1)) - W, np.diag(Wp.sum(1)) - Wp

def lpp_graphs(X, k):
    N = X.shape[1]
    D = pairwise_dist(X)
    # BUG FIX 1: Bandwidth must be the mean of SQUARED distances
    t = np.mean(D[D > 0]**2) 
    W = np.zeros((N, N))
    for i in range(N):
        nbrs = np.argsort(D[i])[1:k + 1]
        W[i, nbrs] = np.exp(-D[i, nbrs]**2 / t)
    # BUG FIX 2: Symmetrize without overwriting stronger weights
    W = np.maximum(W, W.T) 
    Dw = np.diag(W.sum(1))
    return Dw - W, Dw

def best_over_dims(W_basis, X_tr, X_te, y_tr, y_te, d_max=None):
    """Try prefix lengths 1..d_max; return (best_acc, best_dim)."""
    d_max = d_max or W_basis.shape[1]
    best_acc, best_d = 0.0, 1
    for d in range(1, d_max + 1):
        acc = knn_acc(W_basis[:, :d].T @ X_tr,
                      W_basis[:, :d].T @ X_te, y_tr, y_te)
        if acc > best_acc:
            best_acc, best_d = acc, d
    return best_acc, best_d

# ---------- the experiment ----------

def run_experiment(split_ratio, save_viz=False, viz_path=None):
    g, p = split_ratio
    data = fetch_olivetti_faces(shuffle=True, random_state=42)
    X = data.images.reshape(400, -1).T
    y = data.target
    N_c = len(np.unique(y))

    tr, te = [], []
    for c in range(N_c):
        idx_c = np.where(y == c)[0]
        tr.extend(idx_c[:g]); te.extend(idx_c[g:g + p])
    tr, te = np.array(tr), np.array(te)
    X_tr, y_tr = X[:, tr], y[tr]
    X_te, y_te = X[:, te], y[te]
    N_train = X_tr.shape[1]

    mu = X_tr.mean(1, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu

    U, _, _ = np.linalg.svd(X_tr_c, full_matrices=False)
    W_pca = U[:, :N_train - N_c]
    X_tr_pca, X_te_pca = W_pca.T @ X_tr_c, W_pca.T @ X_te_c

    res, projections = {}, {}

    # PCA
    d_cap = min(N_train - 1, 200)
    res['PCA'] = best_over_dims(U[:, :d_cap], X_tr_c, X_te_c,
                                y_tr, y_te, d_cap)
    projections['W_pca'] = U[:, :d_cap]

    # Fisherface
    L, B = lda_graphs(y_tr)
    W_fish = graph_embed(X_tr_pca, L, B, d_out=N_c - 1)
    res['Fisherface'] = best_over_dims(W_fish, X_tr_pca, X_te_pca,
                                       y_tr, y_te)
    projections['W_fish'] = W_fish

    # LPP (best over k and dimension)
    # BUG FIX 3: LPP uses N-1 dimensions, and k must start at 2 and cap at min_c-1
    d_lpp = min(N_train - 1, 200)
    U_lpp = U[:, :d_lpp]
    X_tr_lpp = U_lpp.T @ X_tr_c
    X_te_lpp = U_lpp.T @ X_te_c

    min_c = int(np.min(np.bincount(y_tr)[np.bincount(y_tr) > 0]))
    best, best_W = (0.0, 1), None
    for k in sorted(set([2, 3, 4, 5]) & set(range(2, min_c))):
        L, B = lpp_graphs(X_tr_lpp, k)
        W_lpp = graph_embed(X_tr_lpp, L, B, d_out=d_lpp)
        acc, d = best_over_dims(W_lpp, X_tr_lpp, X_te_lpp, y_tr, y_te)
        if acc > best[0]:
            best, best_W = (acc, d), W_lpp
    
    res['LPP'] = best
    projections['W_lpp'] = best_W
    projections['X_tr_lpp'] = X_tr_lpp
    projections['X_te_lpp'] = X_te_lpp

    # MFA (best over k1, k2 and dimension)
    best, best_W = (0.0, 1), None
    for k1 in [k for k in (2, 3, 4, 5) if k <= min_c - 1]:
        for k2 in (20, 40, 80, 160):
            L, B = mfa_graphs(X_tr_pca, y_tr, k1, k2)
            W_mfa = graph_embed(X_tr_pca, L, B,
                                d_out=min(N_train - 1, 200))
            acc, d = best_over_dims(W_mfa, X_tr_pca, X_te_pca, y_tr, y_te)
            if acc > best[0]:
                best, best_W = (acc, d), W_mfa
    res['MFA'] = best
    projections['W_mfa'] = best_W

    if save_viz and viz_path:
        np.savez_compressed(
            viz_path,
            X_tr_c=X_tr_c, X_te_c=X_te_c,
            X_tr_pca=X_tr_pca, X_te_pca=X_te_pca,
            y_tr=y_tr, y_te=y_te,
            split=np.array(split_ratio),
            **projections,
        )
        print(f"[saved viz data -> {viz_path}]")

    return res

if __name__ == '__main__':
    os.makedirs('./results', exist_ok=True)
    splits = [(3, 7), (4, 6), (5, 5)]
    all_res = {}
    for i, s in enumerate(splits):
        print(f"\nRunning split G{s[0]}/P{s[1]}...")
        all_res[s] = run_experiment(
            s,
            save_viz=(i == 0),
            viz_path='./results/results_g3p7.npz',
        )

    print(f"\n{'Algorithm':<12}", end='')
    for s in splits:
        print(f" | G{s[0]}/P{s[1]:<12}", end='')
    print("\n" + "-" * 60)
    for alg in ('PCA', 'Fisherface', 'LPP', 'MFA'):
        print(f"{alg:<12}", end='')
        for s in splits:
            acc, d = all_res[s][alg]
            print(f" | {acc*100:5.1f}% (dim {d:<3})", end='')
        print()