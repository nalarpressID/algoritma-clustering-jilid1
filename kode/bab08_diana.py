# Bab 8 - Divisive Analysis (DIANA)
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import BisectingKMeans

X = np.array([[1, 1], [1, 2], [2, 1], [5, 5], [5, 7], [7, 5]], float)
D = cdist(X, X)
nama = lambda C: "{" + ",".join(f"P{i + 1}" for i in sorted(C)) + "}"

def pecah(C):
    """Memecah klaster C menjadi (old party, splinter group)."""
    rata = lambda i, G: np.mean([D[i, j] for j in G if j != i])
    benih = max(C, key=lambda i: (round(rata(i, C), 9), -i))
    S, O = [benih], [i for i in C if i != benih]
    while len(O) > 1:
        selisih = {i: rata(i, O) - rata(i, S) for i in O}
        i = max(selisih, key=selisih.get)
        if selisih[i] <= 0:
            break
        O.remove(i); S.append(i)
    return O, S

klaster = [list(range(len(X)))]
while any(len(C) > 1 for C in klaster):
    besar = [C for C in klaster if len(C) > 1]
    C = max(besar, key=lambda C: D[np.ix_(C, C)].max())   # diameter
    O, S = pecah(C)
    print(f"pecah {nama(C)} (diam={D[np.ix_(C, C)].max():.3f})"
          f" -> O={nama(O)}, S={nama(S)}")
    klaster.remove(C); klaster += [O, S]
# pecah {P1,P2,P3,P4,P5,P6} (diam=7.211) -> O={P1,P2,P3}, S={P4,P5,P6}
# pecah {P4,P5,P6} (diam=2.828) -> O={P4,P6}, S={P5}
# pecah {P4,P6} (diam=2.000) -> O={P6}, S={P4}
# pecah {P1,P2,P3} (diam=1.414) -> O={P1,P3}, S={P2}
# pecah {P1,P3} (diam=1.000) -> O={P3}, S={P1}

# Pembanding top-down modern: Bisecting K-Means
bkm = BisectingKMeans(n_clusters=2, random_state=0).fit(X)
print(bkm.labels_)                                  # [0 0 0 1 1 1]
