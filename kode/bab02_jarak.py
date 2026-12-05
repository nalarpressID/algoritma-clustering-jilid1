# Bab 2 - Data, Kemiripan, dan Jarak
import numpy as np
from scipy.spatial.distance import pdist, squareform, minkowski, cosine
from sklearn.preprocessing import MinMaxScaler, StandardScaler

X = np.array([[25, 4000], [27, 9000], [52, 4500], [55, 9500]], float)
for nama, skala in [("min-maks", MinMaxScaler()),
                    ("skor-z", StandardScaler())]:
    D = squareform(pdist(skala.fit_transform(X)))
    print(nama, np.round(D[0], 3))       # jarak A ke A, B, C, D
# min-maks [0.    0.912 0.905 1.414]
# skor-z [0.    1.995 1.965 3.084]

x, y = np.array([1, 2, 3]), np.array([4, 0, 5])
print([round(float(minkowski(x, y, r)), 3) for r in (1, 2, 3)],
      int(np.max(np.abs(x - y))))
# [7.0, 4.123, 3.503] 3

D1, D3 = np.array([3, 0, 2, 1]), np.array([0, 4, 1, 3])
print(round(1 - cosine(D1, D3), 3))      # kemiripan kosinus: 0.262

p = np.array([1, 0, 1, 0, 0, 1])
q = np.array([1, 1, 0, 0, 0, 1])
print(round(1 - pdist([p, q], "jaccard")[0], 3))   # Jaccard: 0.5
