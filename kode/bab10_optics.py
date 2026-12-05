# Bab 10 - OPTICS
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import OPTICS, cluster_optics_dbscan

X = np.array([[1, 1], [2, 1], [1, 2], [4, 1], [5, 1], [4, 2],
              [8, 5], [10, 5], [9, 7], [5, 8]], float)
min_pts = 3

def optics(X, min_pts):
    """OPTICS tanpa batas eps; kembalikan urutan dan reachability."""
    D = cdist(X, X)
    core = np.sort(D, axis=1)[:, min_pts - 1]   # jarak inti
    n = len(X)
    reach = np.full(n, np.inf)
    selesai = np.zeros(n, bool)
    urutan = []
    for _ in range(n):
        sisa = np.flatnonzero(~selesai)
        p = sisa[np.argmin(reach[sisa])]          # reach terkecil
        selesai[p] = True
        urutan.append(p)
        for j in np.flatnonzero(~selesai):        # perbarui benih
            reach[j] = min(reach[j], max(core[p], D[p, j]))
    return np.array(urutan), reach, core

urutan, reach, core = optics(X, min_pts)
print(urutan + 1)                  # [ 1  2  3  4  5  6  7  8  9 10]
print(np.round(reach[urutan], 3))
# [  inf 1.    1.    2.    1.    1.    5.    2.236 2.236 4.123]

op = OPTICS(min_samples=min_pts).fit(X)
print(np.round(op.reachability_[op.ordering_], 3))   # sama

for eps in [1.5, 3.0]:             # ekstraksi gaya DBSCAN
    lab = cluster_optics_dbscan(
        reachability=op.reachability_,
        core_distances=op.core_distances_,
        ordering=op.ordering_, eps=eps)
    print(eps, lab)
# 1.5 [ 0  0  0  1  1  1 -1 -1 -1 -1]
# 3.0 [ 0  0  0  0  0  0  1  1  1 -1]

print(op.labels_)                  # metode xi: [0 0 0 1 1 1 2 2 2 2]
