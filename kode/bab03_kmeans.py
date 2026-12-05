# Bab 3 - K-Means: implementasi manual dan verifikasi scikit-learn
import numpy as np
from sklearn.cluster import KMeans

X = np.array([[1, 1], [1, 2], [2, 1], [5, 4], [6, 4], [6, 5]], dtype=float)
mu = np.array([[1, 2], [2, 1]], dtype=float)      # centroid awal

label_lama = None
for t in range(1, 20):
    jarak = np.linalg.norm(X[:, None, :] - mu[None, :, :], axis=2)
    label = np.argmin(jarak, axis=1)        # seri: indeks terkecil
    if label_lama is not None and np.array_equal(label, label_lama):
        print(f"Iterasi {t}: keanggotaan tidak berubah, berhenti.")
        break
    mu = np.array([X[label == q].mean(axis=0) for q in range(2)])
    J = np.sum((X - mu[label]) ** 2)
    print(f"Iterasi {t}: {label}, {np.round(mu, 3).tolist()}, J={J:.3f}")
    label_lama = label
# Iterasi 1: [0 0 1 1 1 1], [[1.0, 1.5], [4.75, 3.5]], J=20.250
# Iterasi 2: [0 0 0 1 1 1], [[1.333, 1.333], [5.667, 4.333]], J=2.667
# Iterasi 3: keanggotaan tidak berubah, berhenti.

# Verifikasi scikit-learn (centroid awal sama, satu kali jalan)
km = KMeans(n_clusters=2, init=np.array([[1, 2], [2, 1]]), n_init=1)
km.fit(X)
print(km.labels_, np.round(km.cluster_centers_, 3).tolist(),
      round(km.inertia_, 3))
# [0 0 0 1 1 1] [[1.333, 1.333], [5.667, 4.333]] 2.667

# Optimum lokal: empat titik sudut persegi panjang
Y = np.array([[0, 0], [0, 2], [6, 0], [6, 2]], dtype=float)
for awal in ([[3, 0], [3, 2]], [[0, 1], [6, 1]]):
    km = KMeans(n_clusters=2, init=np.array(awal, float), n_init=1).fit(Y)
    print(awal, "->", km.labels_, "J =", round(km.inertia_, 3))
# [[3, 0], [3, 2]] -> [0 1 0 1] J = 36.0  (lokal)
# [[0, 1], [6, 1]] -> [0 0 1 1] J = 4.0   (global)
