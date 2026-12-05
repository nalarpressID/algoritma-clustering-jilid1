# Bab 15 - Studi kasus: data Iris
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn import metrics as m

iris = load_iris()                   # tersedia luring di scikit-learn
X, y = iris.data, iris.target        # 150 x 4; y hanya untuk evaluasi
Z = StandardScaler().fit_transform(X)            # langkah 2: z-score

# Langkah 3: memilih k dengan beberapa indeks internal
print(" k   WCSS   Sil    CH     DBI    BIC")
for k in range(2, 7):
    km = KMeans(k, n_init=20, random_state=0).fit(Z)
    lab, km_w = km.labels_, km.inertia_
    bic = GaussianMixture(k, n_init=5, random_state=0).fit(Z).bic(Z)
    print(f"{k:2d} {km_w:6.1f} {m.silhouette_score(Z, lab):.3f}"
          f" {m.calinski_harabasz_score(Z, lab):6.1f}"
          f" {m.davies_bouldin_score(Z, lab):.3f} {bic:6.1f}")
# k=2 terbaik menurut Silhouette, CH, DBI, dan BIC

# Langkah 4-5: empat algoritma, dievaluasi dengan label spesies
model = {
    "K-Means": KMeans(3, n_init=20, random_state=0),
    "Ward": AgglomerativeClustering(3, linkage="ward"),
    "GMM": GaussianMixture(3, n_init=5, random_state=0),
    "DBSCAN": DBSCAN(eps=0.8, min_samples=8),
}
for nama, mdl in model.items():
    lab = mdl.fit_predict(Z)
    print(f"{nama:8s} ARI={m.adjusted_rand_score(y, lab):.3f}"
          f" NMI={m.normalized_mutual_info_score(y, lab):.3f}")
# K-Means  ARI=0.620 NMI=0.659
# Ward     ARI=0.615 NMI=0.675
# GMM      ARI=0.904 NMI=0.900
# DBSCAN   ARI=0.534 NMI=0.645
