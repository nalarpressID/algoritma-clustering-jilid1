# Bab 9 - DBSCAN
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

X = np.array([[1, 1], [2, 1], [1, 2], [2, 2], [3.4, 2],
              [6, 5], [7, 5], [7, 6], [8.4, 6], [4, 5]])
eps, min_pts = 1.5, 3

def dbscan(X, eps, min_pts):
    """DBSCAN sederhana; label -1 = noise."""
    D = cdist(X, X); tetangga = [np.flatnonzero(D[i] <= eps) for i in range(len(X))]
    inti = [len(N) >= min_pts for N in tetangga]
    label, c = np.full(len(X), -2), -1     # -2 = belum dikunjungi
    for i in range(len(X)):
        if label[i] != -2:
            continue
        if not inti[i]:
            label[i] = -1                  # sementara noise
            continue
        c += 1; label[i] = c
        antre = list(tetangga[i])
        while antre:
            j = antre.pop(0)
            if label[j] == -1:
                label[j] = c               # noise -> border
            if label[j] != -2: continue
            label[j] = c
            if inti[j]:                    # hanya inti yang diperluas
                antre += list(tetangga[j])
    return label, np.array(inti)
label, inti = dbscan(X, eps, min_pts)
print(label)                       # [ 0  0  0  0  0  1  1  1  1 -1]
print(np.flatnonzero(inti) + 1)    # objek inti: [1 2 3 4 6 7 8]

db = DBSCAN(eps=eps, min_samples=min_pts).fit(X)
print(db.labels_)                  # [ 0  0  0  0  0  1  1  1  1 -1]

# Grafik k-jarak: jarak ke tetangga ke-(MinPts - 1)
nn = NearestNeighbors(n_neighbors=min_pts).fit(X)
jarak, _ = nn.kneighbors(X)        # kolom 0 = objek itu sendiri
print(np.round(np.sort(jarak[:, -1]), 3))
# [1.    1.    1.    1.    1.    1.4   1.414 1.72  1.72  3.   ]
