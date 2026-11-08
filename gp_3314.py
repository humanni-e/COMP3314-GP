import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_blobs
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from scipy.linalg import eigh


# ==========================================
# 1. 核心求解器 graph_embed (已修复 B 矩阵兼容性)
# ==========================================
def graph_embed(X, L, B):
    XLXT = X @ L @ X.T
    # 如果 B 的维度等于特征维度 m (如 PCA 的单位阵)，直接用 B
    # 如果 B 的维度等于样本数 N (如 LDA 的惩罚图)，则计算 XBX^T
    if B.shape[0] == X.shape[0]:
        XBXT = B
    else:
        XBXT = X @ B @ X.T

    XBXT += np.eye(XBXT.shape[0]) * 1e-8  # 防止奇异

    # 求解广义特征值问题
    eigenvalues, eigenvectors = eigh(XLXT, XBXT)

    # 返回从小到大排序的特征值和特征向量
    idx = np.argsort(eigenvalues)
    return eigenvectors[:, idx], eigenvalues[idx]


# ==========================================
# 2. 验证 PCA 和 LDA (彻底修复版)
# ==========================================
def test_pca_lda_match():
    print("--- 正在验证 Graph-PCA 和 Graph-LDA 是否与 sklearn 匹配 ---")
    data = load_iris()
    X = data.data.T  # 论文里是 m x N
    N = X.shape[1]
    labels = data.target

    # --- 1. Graph-PCA ---
    # 论文 Table 1: W_ij = 1/N (不需要把对角线设为0)
    W_pca = np.ones((N, N)) / N
    D_pca = np.diag(np.sum(W_pca, axis=1))
    L_pca = D_pca - W_pca
    # 约束矩阵 B 应该是特征维度 m x m 的单位阵
    B_pca = np.eye(X.shape[0])

    # PCA 需要最大方差，所以取最后两个特征向量
    w_pca = graph_embed(X, L_pca, B_pca)[0][:, -2:]
    X_proj_my_pca = X.T @ w_pca

    # sklearn PCA
    pca = PCA(n_components=2)
    X_proj_sk_pca = pca.fit_transform(X.T)

    # --- 2. Graph-LDA ---
    # 论文 Table 1: W_ij = \delta / n_c (必须包含对角线 i=j)
    W_lda = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if labels[i] == labels[j]:  # 去掉了 i != j
                W_lda[i, j] = 1.0 / np.sum(labels == labels[i])
    D_lda = np.diag(np.sum(W_lda, axis=1))
    L_lda = D_lda - W_lda

    e = np.ones((N, 1))
    B_lda = np.eye(N) - (1.0 / N) * (e @ e.T)

    # LDA 需要最小化类内散度，所以取前两个特征向量
    w_lda = graph_embed(X, L_lda, B_lda)[0][:, :2]
    X_proj_my_lda = X.T @ w_lda

    # sklearn LDA
    lda = LDA(n_components=2)
    X_proj_sk_lda = lda.fit_transform(X.T, labels)

    # ==========================================
    # 画图证明 Match
    # ==========================================
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].scatter(X_proj_my_pca[:, 0], X_proj_my_pca[:, 1], c=labels, cmap='viridis', alpha=0.7)
    axes[0, 0].set_title('My Graph-PCA (Corrected)')

    axes[0, 1].scatter(X_proj_sk_pca[:, 0], X_proj_sk_pca[:, 1], c=labels, cmap='viridis', alpha=0.7)
    axes[0, 1].set_title('Sklearn PCA')

    axes[1, 0].scatter(X_proj_my_lda[:, 0], X_proj_my_lda[:, 1], c=labels, cmap='viridis', alpha=0.7)
    axes[1, 0].set_title('My Graph-LDA (Corrected)')

    axes[1, 1].scatter(X_proj_sk_lda[:, 0], X_proj_sk_lda[:, 1], c=labels, cmap='viridis', alpha=0.7)
    axes[1, 1].set_title('Sklearn LDA')

    plt.tight_layout()
    plt.savefig('matching.png')


# ==========================================
# 3. 实现 MFA (用于 2D 玩具实验)
# ==========================================
def my_mfa(X, labels, k1=5, k2=30):
    m, N = X.shape
    W = np.zeros((N, N))
    Wp = np.zeros((N, N))

    for i in range(N):
        same_class_idx = np.where(labels == labels[i])[0]
        same_class_idx = same_class_idx[same_class_idx != i]
        if len(same_class_idx) > 0:
            dist = np.linalg.norm(X[:, i:i + 1] - X[:, same_class_idx], axis=0)
            nearest = same_class_idx[np.argsort(dist)[:min(k1, len(same_class_idx))]]
            W[i, nearest] = 1
            W[nearest, i] = 1

    for i in range(N):
        diff_class_idx = np.where(labels != labels[i])[0]
        dist = np.linalg.norm(X[:, i:i + 1] - X[:, diff_class_idx], axis=0)
        nearest = diff_class_idx[np.argsort(dist)[:min(k2, len(diff_class_idx))]]
        Wp[i, nearest] = 1
        Wp[nearest, i] = 1

    D = np.diag(np.sum(W, axis=1))
    Dp = np.diag(np.sum(Wp, axis=1))
    L = D - W
    B = Dp - Wp
    # MFA 也是最小化，取前两个
    return graph_embed(X, L, B)[0][:, :2]


# ==========================================
# 补上：实现 LPP
# ==========================================
def my_lpp(X, k=5):
    m, N = X.shape
    W = np.zeros((N, N))

    # 构造 k 近邻图
    for i in range(N):
        # 计算当前点到所有点的距离
        dist = np.linalg.norm(X[:, i:i + 1] - X, axis=0)
        # 找最近的 k 个点（排除自己）
        nearest = np.argsort(dist)[1:k + 1]
        W[i, nearest] = 1
        W[nearest, i] = 1

    D = np.diag(np.sum(W, axis=1))
    L = D - W
    B = D  # 根据论文 Table 1，LPP 的约束矩阵 B = D

    # LPP 是最小化，取前两个特征向量
    return graph_embed(X, L, B)[0][:, :2]


# ==========================================
# 4. 2D Toy Experiment
# ==========================================
def run_2d_toy():
    print("--- 正在生成 2D Toy 实验图 ---")
    X, y = make_blobs(n_samples=200, centers=2, n_features=2, random_state=42, cluster_std=3.0)
    X = X.T

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.T).T

    lda = LDA(n_components=2)
    X_lda = lda.fit_transform(X.T, y).T

    X_mfa = my_mfa(X, y, k1=10, k2=50)

    X_lpp = my_lpp(X, k=10)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))

    axes[0].scatter(X_pca[0, y == 0], X_pca[1, y == 0], c='r', marker='o')
    axes[0].scatter(X_pca[0, y == 1], X_pca[1, y == 1], c='b', marker='^')
    axes[0].set_title('PCA (Mixed)')

    axes[1].scatter(X_lda[0, y == 0], X_lda[1, y == 0], c='r', marker='o')
    axes[1].scatter(X_lda[0, y == 1], X_lda[1, y == 1], c='b', marker='^')
    axes[1].set_title('LDA (Separated)')

    axes[2].scatter(X_mfa[0, y == 0], X_mfa[1, y == 0], c='r', marker='o')
    axes[2].scatter(X_mfa[0, y == 1], X_mfa[1, y == 1], c='b', marker='^')
    axes[2].set_title('MFA (Separated)')

    axes[3].scatter(X_lpp[0, y == 0], X_lpp[1, y == 0], c='r', marker='o')
    axes[3].scatter(X_lpp[0, y == 1], X_lpp[1, y == 1], c='b', marker='^')
    axes[3].set_title('LPP (Manifold)')

    plt.tight_layout()
    plt.savefig('toy_experiment.png')
    print("=> 2D 实验图已保存为 'toy_experiment.png'。\n")


if __name__ == "__main__":
    test_pca_lda_match()
    run_2d_toy()