# Bab 13 - Davies-Bouldin, Calinski-Harabasz, dan indeks Dunn
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import (davies_bouldin_score,
                             calinski_harabasz_score)

X = np.array([[1, 1], [1, 2], [2, 1], [5, 4], [6, 5], [2, 5], [3, 6]],
             float)
label = np.array([0, 0, 0, 1, 1, 2, 2])
C = np.unique(label)
k, n = len(C), len(X)
mu = np.array([X[label == c].mean(axis=0) for c in C])

# Davies-Bouldin
S = np.array([np.linalg.norm(X[label == c] - mu[c], axis=1).mean()
              for c in C])
M = cdist(mu, mu)
R = (S[:, None] + S[None, :]) / np.where(M > 0, M, np.inf)
dbi = R.max(axis=1).mean()
print(np.round(S, 3), round(dbi, 3))   # [0.654 0.707 0.707] 0.403

# Calinski-Harabasz
xbar = X.mean(axis=0)
W = sum(((X[label == c] - mu[c]) ** 2).sum() for c in C)
B = sum((label == c).sum() * ((mu[c] - xbar) ** 2).sum() for c in C)
ch = (B / (k - 1)) / (W / (n - k))
print(round(W, 3), round(B, 3), round(ch, 3))  # 3.333 45.238 27.143

# Dunn
D = cdist(X, X)
diam = max(D[np.ix_(label == c, label == c)].max() for c in C)
sep = min(D[np.ix_(label == a, label == b)].min()
          for a in C for b in C if a < b)
print(round(sep, 3), round(diam, 3), round(sep / diam, 3))
# 2.828 1.414 2.0

print(round(davies_bouldin_score(X, label), 3),       # 0.403
      round(calinski_harabasz_score(X, label), 3))    # 27.143
