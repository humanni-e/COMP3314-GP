"""
Extensions: Kernel (KDA, KMFA) and Tensor (DATER, TMFA) methods.
Run from root: python src/experiment_ext.py
"""
import math
import numpy as np
import scipy.linalg
from experiment import lda_graphs, best_over_dims, pairwise_dist, knn_acc
from preprocessing import load_and_preprocess


# ---------- KERNEL METHODS ----------

def rbf_gamma(X):
    sq = np.sum(X**2, axis=0, keepdims=True)
    D2 = np.maximum(sq.T + sq - 2 * X.T @ X, 0.0)
    pos = D2[D2 > 0]
    return 1.0 / np.mean(pos) if pos.size else 1.0

def compute_rbf_kernel(X1, X2, gamma):
    sq1 = np.sum(X1**2, axis=0)[:, None]
    sq2 = np.sum(X2**2, axis=0)[None, :]
    D2 = np.maximum(sq1 + sq2 - 2 * X1.T @ X2, 0.0)
    return np.exp(-gamma * D2)

def mfa_pair_graphs(D_mat, y, k1, k2):
    N = len(y)
    W, Wp = np.zeros((N, N)), np.zeros((N, N))
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        for i in idx_c:
            order = np.argsort(D_mat[i, idx_c])
            nbrs = idx_c[order[1:k1 + 1]]
            W[i, nbrs] = W[nbrs, i] = 1.0
        idx_o = np.where(y != c)[0]
        cross = D_mat[np.ix_(idx_c, idx_o)]
        n_pairs = min(k2, cross.size)
        for f in np.argsort(cross.ravel())[:n_pairs]:
            r, col = divmod(f, cross.shape[1])
            i, j = idx_c[r], idx_o[col]
            Wp[i, j] = Wp[j, i] = 1.0
    W = np.maximum(W, W.T)
    Wp = np.maximum(Wp, Wp.T)
    return np.diag(W.sum(1)) - W, np.diag(Wp.sum(1)) - Wp

def kernel_embed(K, L, B, d_out):
    KLK = K @ L @ K
    KBK = K @ B @ K
    KLK = 0.5 * (KLK + KLK.T)
    KBK = 0.5 * (KBK + KBK.T)

    trace_scale = np.trace(KBK) / max(KBK.shape[0], 1)
    reg = max(1e-4 * trace_scale, 1e-8)
    eigvals_B, eigvecs_B = np.linalg.eigh(KBK)
    eigvals_B = np.maximum(eigvals_B, reg)
    KBK = eigvecs_B @ np.diag(eigvals_B) @ eigvecs_B.T

    eigvals, eigvecs = scipy.linalg.eigh(KLK, KBK)
    return eigvecs[:, np.argsort(eigvals)[:d_out]]


# ---------- TENSOR METHODS ----------

def tensor_embed(X_images, L, B, d_rows, d_cols, iterations=5):
    _, h, w = X_images.shape
    d_rows = min(d_rows, h)
    d_cols = min(d_cols, w)
    V = np.eye(w)[:, :d_cols]

    for _ in range(iterations):
        # Fix V, solve for U along rows (h x h)
        Y_tensor = np.einsum('nij,jk->nik', X_images, V)
        YL = np.einsum('nm,mik->nik', L, Y_tensor)
        YB = np.einsum('nm,mik->nik', B, Y_tensor)
        S_W = np.einsum('nik,njk->ij', Y_tensor, YL)
        S_B = np.einsum('nik,njk->ij', Y_tensor, YB) + np.eye(h) * 1e-5
        eigvals, eigvecs = scipy.linalg.eigh(S_W, S_B)
        U = eigvecs[:, np.argsort(eigvals)[:d_rows]]

        # Fix U, solve for V along cols (w x w)
        Z_tensor = np.einsum('nij,ik->nkj', X_images, U)
        ZL = np.einsum('nm,mkj->nkj', L, Z_tensor)
        ZB = np.einsum('nm,mkj->nkj', B, Z_tensor)
        S_W = np.einsum('nki,nkj->ij', Z_tensor, ZL)
        S_B = np.einsum('nki,nkj->ij', Z_tensor, ZB) + np.eye(w) * 1e-5
        eigvals, eigvecs = scipy.linalg.eigh(S_W, S_B)
        V = eigvecs[:, np.argsort(eigvals)[:d_cols]]

    return U, V


# ---------- THE EXPERIMENT ----------

def run_extensions(split_ratio):
    g, p = split_ratio
    X, y = load_and_preprocess(seed=42, use_hist_eq=False)
    N_c = len(np.unique(y))
    img_side = int(math.isqrt(X.shape[0]))
    if img_side * img_side != X.shape[0]:
        raise ValueError(f"Expected square images, got {X.shape[0]} features.")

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
    U_svd, _, _ = np.linalg.svd(X_tr_c, full_matrices=False)
    W_pca = U_svd[:, :N_train - N_c]

    X_tr_pca = W_pca.T @ X_tr_c
    X_te_pca = W_pca.T @ X_te_c
    std_val = np.std(X_tr_pca) + 1e-8
    X_tr_pca /= std_val
    X_te_pca /= std_val

    res = {}
    min_c = int(np.min(np.bincount(y_tr)[np.bincount(y_tr) > 0]))
    k1_grid = [k for k in (2, 3, 4, 5) if k <= min_c - 1]

    # --- KERNEL METHODS ---
    gamma = rbf_gamma(X_tr_pca)
    K_tr = compute_rbf_kernel(X_tr_pca, X_tr_pca, gamma)
    K_te = compute_rbf_kernel(X_te_pca, X_tr_pca, gamma)  # (N_te, N_tr)

    L, B = lda_graphs(y_tr)
    alpha_kda = kernel_embed(K_tr, L, B, d_out=N_c - 1)
    acc_kda, dim_kda = best_over_dims(alpha_kda, K_tr, K_te.T, y_tr, y_te)
    res['KDA'] = (acc_kda, f"({dim_kda})")

    best_kmfa = (0.0, "(0)")
    D_kernel = pairwise_dist(K_tr)
    for k1 in k1_grid:
        for k2 in k2_grid:
            L_k, B_k = mfa_pair_graphs(D_kernel, y_tr, k1, k2)
            alpha_kmfa = kernel_embed(K_tr, L_k, B_k, d_out=min(N_train - 1, 200))
            acc, d = best_over_dims(alpha_kmfa, K_tr, K_te.T, y_tr, y_te)
            if acc > best_kmfa[0]:
                best_kmfa = (acc, f"({d})")
    res['KMFA'] = best_kmfa

    # --- TENSOR METHODS ---
    X_tr_img = X_tr_c.T.reshape(-1, img_side, img_side)
    X_te_img = X_te_c.T.reshape(-1, img_side, img_side)

    # DATER
    L, B = lda_graphs(y_tr)
    best_dater = (0.0, "(0,0)")
    for d_r in [10, 15, 18, 20, 25, 30]:
        for d_c in [5, 8, 10, 15, 20, 37]:
            U, V = tensor_embed(X_tr_img, L, B, d_rows=d_r, d_cols=d_c, iterations=5)
            Z_tr = np.array([(U.T @ img @ V).flatten() for img in X_tr_img]).T
            Z_te = np.array([(U.T @ img @ V).flatten() for img in X_te_img]).T
            Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=0, keepdims=True) + 1e-8)
            Z_te = Z_te / (np.linalg.norm(Z_te, axis=0, keepdims=True) + 1e-8)
            acc = knn_acc(Z_tr, Z_te, y_tr, y_te)
            if acc > best_dater[0]:
                best_dater = (acc, f"({d_r},{d_c})")
    res['DATER'] = best_dater

    # TMFA
    best_tmfa = (0.0, "(0,0)")
    D_flat = pairwise_dist(X_tr_c)
    for k1 in k1_grid:
        for k2 in k2_grid:
            L_m, B_m = mfa_pair_graphs(D_flat, y_tr, k1, k2)
            for d_r in [10, 20, 30, 40, 41]:
                for d_c in [5, 8, 10, 15, 20]:
                    U, V = tensor_embed(X_tr_img, L_m, B_m, d_rows=d_r, d_cols=d_c, iterations=5)
                    Z_tr = np.array([(U.T @ img @ V).flatten() for img in X_tr_img]).T
                    Z_te = np.array([(U.T @ img @ V).flatten() for img in X_te_img]).T
                    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=0, keepdims=True) + 1e-8)
                    Z_te = Z_te / (np.linalg.norm(Z_te, axis=0, keepdims=True) + 1e-8)
                    acc = knn_acc(Z_tr, Z_te, y_tr, y_te)
                    if acc > best_tmfa[0]:
                        best_tmfa = (acc, f"({d_r},{d_c})")
    res['TMFA'] = best_tmfa

    return res

if __name__ == '__main__':
    splits = [(3, 7), (4, 6), (5, 5)]
    all_res = {}

    for s in splits:
        print(f"\nRunning Extensions for G{s[0]}/P{s[1]}...")
        all_res[s] = run_extensions(split_ratio=s)

    print(f"\n{'Algorithm':<12}", end='')
    for s in splits:
        print(f" | G{s[0]}/P{s[1]:<15}", end='')
    print("\n" + "-" * 65)

    for alg in ('KDA', 'KMFA', 'DATER', 'TMFA'):
        print(f"{alg:<12}", end='')
        for s in splits:
            acc, dims = all_res[s][alg]
            print(f" | {acc*100:5.1f}% {dims:<10}", end='')
        print()