# Bab 4 - K-Medoids (PAM): fase BUILD dan SWAP
import numpy as np
from itertools import combinations
from scipy.spatial.distance import cdist

X = np.array([[1, 1], [1, 2], [2, 1], [2, 2],
              [5, 4], [6, 4], [6, 5], [9, 8]])
D = cdist(X, X, metric="cityblock")       # jarak Manhattan
n, k = len(X), 2

def TC(M):                                # total biaya
    return D[:, M].min(axis=1).sum()

def build():
    M = [int(np.argmin(D.sum(axis=1)))]   # medoid pertama
    while len(M) < k:
        Dj = D[:, M].min(axis=1)
        gain = [np.maximum(Dj - D[:, h], 0).sum() if h not in M
                else -1 for h in range(n)]
        M.append(int(np.argmax(gain)))
    return M

def swap(M):
    while True:
        biaya, i, h = min((TC(M[:i] + [h] + M[i+1:]) - TC(M), i, h)
                          for i in range(k) for h in range(n)
                          if h not in M)
        if biaya >= 0:                    # tidak ada perbaikan
            return M
        M = M[:i] + [h] + M[i+1:]
        print("  tukar ->", [m + 1 for m in M], "TC =", TC(M))

M = build()
print("BUILD:", [m + 1 for m in M], "TC =", TC(M))   # [4, 6] TC = 13.0
print("SWAP :", [m + 1 for m in swap(M)])            # [4, 6]

print("Mulai dari P1 dan P8, TC =", TC([0, 7]))      # 24.0
print("Hasil:", [m + 1 for m in swap([0, 7])])
#   tukar -> [1, 6] TC = 13.0
# Hasil: [1, 6]

# Pemeriksaan: cari menyeluruh semua pasangan medoid
terbaik = min(TC(list(c)) for c in combinations(range(n), k))
print("TC minimum global =", terbaik)                # 13.0
print("Label:", np.argmin(D[:, M], axis=1))          # [0 0 0 0 1 1 1 1]
