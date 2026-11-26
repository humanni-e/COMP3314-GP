"""
Recreation of (the linear rows of) Table 4 from Yan et al. 2007.
Runs the experiment; saves projections to results_g3p7.npz for visualization.
"""
import os
import numpy as np
import scipy.linalg
from preprocessing import load_and_preprocess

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
        n_pairs = min(k2, cross.size)
        for f in np.argsort(cross.ravel())[:n_pairs]:
            r, col = divmod(f, cross.shape[1])
            i, j = idx_c[r], idx_o[col]
            Wp[i, j] = Wp[j, i] = 1.0
    return np.diag(W.sum(1)) - W, np.diag(Wp.sum(1)) - Wp

def lpp_graphs(X, k):
    N = X.shape[1]
    D = pairwise_dist(X)
    t = np.mean(D[D > 0]**2)
    W = np.zeros((N, N))
    for i in range(N):
        nbrs = np.argsort(D[i])[1:k + 1]
        W[i, nbrs] = np.exp(-D[i, nbrs]**2 / t)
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

def _fit_subspace(diffs, m_sub):
    """
    Fit PCA subspace on difference vectors (shape: n_diffs x dim) and estimate
    in-subspace variances + orthogonal residual variance rho.
    """
    # Centering difference vectors (symmetric around 0 in theory, centered for stability)
    centered = diffs - np.mean(diffs, axis=0, keepdims=True)
    # Economy SVD on (n_samples, dim)
    _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    eigvals = (s**2) / max(len(diffs) - 1, 1)

    m = min(m_sub, len(eigvals), Vt.shape[0])
    U_sub = Vt[:m].T  # (dim, m)
    lam_sub = np.maximum(eigvals[:m], 1e-6)

    if len(eigvals) > m:
        rho = float(np.mean(np.maximum(eigvals[m:], 1e-6)))
    else:
        rho = float(np.mean(lam_sub)) * 0.1
    rho = max(rho, 1e-6)
    return U_sub, lam_sub, rho

def _dual_subspace_loglik(diffs, U_sub, lam_sub, rho):
    """
    Compute Moghaddam-style dual-subspace log-likelihood for difference vectors.
    diffs: (K, dim) where K = n_test * n_train (or single batch).
    """
    proj = diffs @ U_sub  # (K, m)
    total_sq = np.sum(diffs**2, axis=1)
    proj_sq = np.sum(proj**2, axis=1)
    orth_sq = np.maximum(total_sq - proj_sq, 0.0)

    # Principal subspace Gaussian log-density (diagonal in eigenbasis)
    ll_sub = -0.5 * np.sum(np.log(2 * np.pi * lam_sub) + (proj**2) / lam_sub, axis=1)
    # Orthogonal complement treated as isotropic with variance rho
    d_orth = max(diffs.shape[1] - U_sub.shape[1], 1)
    ll_orth = -0.5 * (d_orth * np.log(2 * np.pi * rho) + orth_sq / rho)
    return ll_sub + ll_orth

def bayesian_face_acc(X_tr, y_tr, X_te, y_te, m_sub=20, max_extra_pairs=3000, seed=42):
    """
    Bayesian Face (Moghaddam et al., 2000) using intrapersonal (Omega_I) and
    extrapersonal (Omega_E) difference subspaces.
    X_tr: (D, N_tr), X_te: (D, N_te).
    """
    N_tr = X_tr.shape[1]
    intra_list, extra_list = [], []

    for i in range(N_tr):
        for j in range(i + 1, N_tr):
            diff = X_tr[:, i] - X_tr[:, j]
            if y_tr[i] == y_tr[j]:
                intra_list.append(diff)
            else:
                extra_list.append(diff)

    if not intra_list or not extra_list:
        return 0.0

    diffs_intra = np.asarray(intra_list, dtype=np.float64)
    diffs_extra = np.asarray(extra_list, dtype=np.float64)

    if len(diffs_extra) > max_extra_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(diffs_extra), size=max_extra_pairs, replace=False)
        diffs_extra = diffs_extra[idx]

    n_intra, n_extra = len(diffs_intra), len(diffs_extra)
    prior_intra = n_intra / (n_intra + n_extra)
    prior_extra = n_extra / (n_intra + n_extra)
    log_prior_ratio = np.log(max(prior_intra, 1e-12)) - np.log(max(prior_extra, 1e-12))

    # Optional pre-PCA to keep SVD fast on high-dimensional raw pixels
    mu = np.mean(X_tr, axis=1, keepdims=True)
    n_pca = min(N_tr - 1, 150)
    U_pca, _, _ = np.linalg.svd(X_tr - mu, full_matrices=False)
    W_pca = U_pca[:, :n_pca]

    d_intra_proj = diffs_intra @ W_pca
    d_extra_proj = diffs_extra @ W_pca

    U_I, lam_I, rho_I = _fit_subspace(d_intra_proj, m_sub=min(m_sub, n_intra - 1))
    U_E, lam_E, rho_E = _fit_subspace(d_extra_proj, m_sub=min(m_sub, n_extra - 1))

    X_tr_p = (W_pca.T @ (X_tr - mu)).T  # (N_tr, d)
    X_te_p = (W_pca.T @ (X_te - mu)).T  # (N_te, d)

    correct = 0
    for i in range(X_te_p.shape[0]):
        # All pairwise differences between test sample i and training gallery
        test_diffs = X_te_p[i][None, :] - X_tr_p  # (N_tr, d)
        ll_I = _dual_subspace_loglik(test_diffs, U_I, lam_I, rho_I)
        ll_E = _dual_subspace_loglik(test_diffs, U_E, lam_E, rho_E)
        score = (ll_I - ll_E) + log_prior_ratio
        if y_te[i] == y_tr[int(np.argmax(score))]:
            correct += 1

    return correct / len(y_te)

# ---------- the experiment ----------

def run_experiment(split_ratio, save_viz=False, viz_path=None):
    g, p = split_ratio
    X, y = load_and_preprocess(seed=42, use_hist_eq=False)

    N_c = len(np.unique(y))
    k2_grid = list(range(20, min(321, 8 * N_c + 1), 20))

    tr, te = [], []
    for c in range(N_c):
        idx_c = np.where(y == c)[0]
        tr.extend(idx_c[:g])
        te.extend(idx_c[g:g + p])
    tr, te = np.array(tr), np.array(te)
    X_tr, y_tr = X[:, tr], y[tr]
    X_te, y_te = X[:, te], y[te]
    N_train = X_tr.shape[1]

    mu = X_tr.mean(1, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu

    U, S, Vt = np.linalg.svd(X_tr_c, full_matrices=False)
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
        for k2 in k2_grid:
            L, B = mfa_graphs(X_tr_pca, y_tr, k1, k2)
            W_mfa = graph_embed(X_tr_pca, L, B,
                                d_out=min(N_train - 1, 200))
            acc, d = best_over_dims(W_mfa, X_tr_pca, X_te_pca, y_tr, y_te)
            if acc > best[0]:
                best, best_W = (acc, d), W_mfa
    res['MFA'] = best

    # --- BAYESIAN FACE ---
    res['Bayesian Face'] = (bayesian_face_acc(X_tr, y_tr, X_te, y_te), "-")

    # --- PCA+LDA and PCA+MFA (99% Energy) ---
    S_squared = S**2
    var_ratio = np.cumsum(S_squared) / np.sum(S_squared)
    d_99 = np.searchsorted(var_ratio, 0.99) + 1
    W_pca_99 = U[:, :d_99]
    X_tr_pca_99 = W_pca_99.T @ X_tr_c
    X_te_pca_99 = W_pca_99.T @ X_te_c

    # PCA + LDA
    L, B = lda_graphs(y_tr)
    W_fish_99 = graph_embed(X_tr_pca_99, L, B, d_out=N_c - 1)
    res['PCA+LDA'] = best_over_dims(W_fish_99, X_tr_pca_99, X_te_pca_99, y_tr, y_te)

    # PCA + MFA
    best_mfa_99 = (0.0, 1)
    for k1 in [k for k in (2, 3, 4, 5) if k <= min_c - 1]:
        for k2 in k2_grid:
            L, B = mfa_graphs(X_tr_pca_99, y_tr, k1, k2)
            W_mfa_99 = graph_embed(X_tr_pca_99, L, B, d_out=min(d_99 - 1, 200))
            acc, d = best_over_dims(W_mfa_99, X_tr_pca_99, X_te_pca_99, y_tr, y_te)
            if acc > best_mfa_99[0]:
                best_mfa_99 = (acc, d)
    res['PCA+MFA'] = best_mfa_99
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

    print(f"\n{'Algorithm':<13}", end='')
    for s in splits:
        print(f" | G{s[0]}/P{s[1]:<12}", end='')
    print("\n" + "-" * 61)
    for alg in ('PCA', 'Fisherface', 'LPP', 'MFA', 'Bayesian Face', 'PCA+LDA', 'PCA+MFA'):
        print(f"{alg:<13}", end='')
        for s in splits:
            acc, d = all_res[s][alg]
            print(f" | {acc*100:5.1f}% (dim {d:<3})", end='')
        print()