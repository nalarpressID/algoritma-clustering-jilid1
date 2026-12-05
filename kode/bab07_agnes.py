# Bab 7 - Agglomerative clustering (AGNES)
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, dendrogram
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering

X = np.array([[1, 1], [1, 2], [2, 1], [5, 5], [5, 7], [7, 5]], float)
d = pdist(X)                                  # jarak Euclidean berpasangan

for metode in ["single", "complete", "average", "ward"]:
    Z = linkage(X, method=metode)             # matriks riwayat penggabungan
    r, _ = cophenet(Z, d)
    print(f"{metode:8s} tinggi={np.round(Z[:, 2], 3)} kofenetik={r:.3f}")
# single   tinggi=[1. 1. 2. 2. 5.] kofenetik=0.961
# complete tinggi=[1.    1.414 2.    2.828 7.211] kofenetik=0.961
# average  tinggi=[1.    1.207 2.    2.414 6.256] kofenetik=0.962
# ward     tinggi=[ 1.     1.291  2.     2.582 10.614] kofenetik=0.959

Z = linkage(X, method="complete")
print(fcluster(Z, t=3.5, criterion="distance"))   # potong di h = 3,5
# [1 1 1 2 2 2]
print(AgglomerativeClustering(n_clusters=2, linkage="complete")
      .fit_predict(X))                            # [1 1 1 0 0 0]

# Gambar dendrogram (memerlukan matplotlib)
# import matplotlib.pyplot as plt
# dendrogram(Z, labels=["P1", "P2", "P3", "P4", "P5", "P6"]); plt.show()
