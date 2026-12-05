# Bab 14 - Validasi eksternal dan statistik Gap
import numpy as np
from math import comb
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])     # kelas acuan A, B, C
c = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2])     # hasil klaster
T = metrics.cluster.contingency_matrix(y, c)  # baris = kelas
print(T)                       # [[2 1 0] [0 3 0] [0 0 3]]

purity = T.max(axis=0).sum() / T.sum()
sum_ij = sum(comb(int(v), 2) for v in T.ravel())
sum_a = sum(comb(int(v), 2) for v in T.sum(axis=1))
sum_b = sum(comb(int(v), 2) for v in T.sum(axis=0))
harap = sum_a * sum_b / comb(int(T.sum()), 2)
ari = (sum_ij - harap) / ((sum_a + sum_b) / 2 - harap)
print(round(purity, 3), round(ari, 3))                 # 0.889 0.643
print(round(metrics.rand_score(y, c), 3),              # 0.861
      round(metrics.adjusted_rand_score(y, c), 3),     # 0.643
      round(metrics.normalized_mutual_info_score(y, c), 3),  # 0.786
      round(metrics.fowlkes_mallows_score(y, c), 3))   # 0.738

# Statistik Gap (Tibshirani dkk., 2001)
X, _ = make_blobs(150, centers=[[0, 0], [5, 0], [2.5, 4.3]],
                  cluster_std=0.6, random_state=3)

def log_w(X, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    return np.log(km.inertia_)

rng, B = np.random.default_rng(0), 100
lo, hi = X.min(axis=0), X.max(axis=0)
gap, s = [], []
for k in range(1, 7):
    ref = [log_w(rng.uniform(lo, hi, X.shape), k) for _ in range(B)]
    gap.append(np.mean(ref) - log_w(X, k))
    s.append(np.std(ref) * np.sqrt(1 + 1 / B))
print(np.round(gap, 3))   # [0.065 0.159 1.606 1.373 1.311 1.239]
k_terpilih = next(k + 1 for k in range(5)
                  if gap[k] >= gap[k + 1] - s[k + 1])
print(k_terpilih)                                      # 3
