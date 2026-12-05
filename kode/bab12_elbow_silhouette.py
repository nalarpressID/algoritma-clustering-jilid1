# Bab 12 - WCSS, metode Elbow, dan Silhouette
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

X = np.array([[1, 1], [1, 2], [2, 1], [5, 4], [6, 5], [2, 5], [3, 6]],
             float)
label = np.array([0, 0, 0, 1, 1, 2, 2])            # C1, C2, C3

def wcss(X, label):
    return sum(((X[label == c] - X[label == c].mean(0)) ** 2).sum()
               for c in np.unique(label))

tss = ((X - X.mean(0)) ** 2).sum()
print(round(tss, 3), round(wcss(X, label), 3))      # 48.571 3.333

# Metode Elbow: WCSS (inertia_) untuk k = 1..5
for k in range(1, 6):
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
    print(k, round(km.inertia_, 3))
# 1 48.571 | 2 13.333 | 3 3.333 | 4 2.333 | 5 1.333

# Silhouette manual
D = cdist(X, X)
s = []
for i in range(len(X)):
    sama = (label == label[i]) & (np.arange(len(X)) != i)
    a = D[i, sama].mean()
    b = min(D[i, label == c].mean()
            for c in np.unique(label) if c != label[i])
    s.append((b - a) / max(a, b))
print(np.round(s, 3))      # [0.79 0.684 0.735 0.528 0.605 0.605 0.528]
print(np.round(silhouette_samples(X, label), 3))    # sama
print(round(silhouette_score(X, label), 3))         # 0.639
