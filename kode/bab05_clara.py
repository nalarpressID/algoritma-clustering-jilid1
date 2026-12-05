# Bab 5 - CLARA: PAM pada sampel, evaluasi pada seluruh data
import numpy as np
from scipy.spatial.distance import cdist

X = np.array([[1, 1], [1, 2], [2, 1], [2, 2], [1, 3],
              [6, 5], [6, 6], [7, 5], [7, 6], [8, 7]])
D = cdist(X, X, metric="cityblock")

def pam(idx, k=2):
    """PAM (BUILD + SWAP) pada submatriks jarak sampel idx."""
    S = D[np.ix_(idx, idx)]
    TC = lambda M: S[:, M].min(axis=1).sum()
    M = [int(np.argmin(S.sum(axis=1)))]
    while len(M) < k:
        Dj = S[:, M].min(axis=1)
        gain = [np.maximum(Dj - S[:, h], 0).sum() if h not in M
                else -1 for h in range(len(idx))]
        M.append(int(np.argmax(gain)))
    while True:
        d, i, h = min((TC(M[:i] + [h] + M[i+1:]) - TC(M), i, h)
                      for i in range(k) for h in range(len(idx))
                      if h not in M)
        if d >= 0:
            return [idx[m] for m in M]
        M = M[:i] + [h] + M[i+1:]

# Dua sampel acak berukuran s = 5 (indeks mulai 0)
sampel = [[0, 2, 4, 5, 9], [1, 3, 5, 6, 7]]
terbaik = None
for r, idx in enumerate(sampel, start=1):
    M = pam(idx)
    avg = D[:, M].min(axis=1).mean()      # dievaluasi pada SEMUA data
    print(f"Sampel {r}: medoid {sorted(m + 1 for m in M)}, "
          f"AvgDissim = {avg:.2f}")
    if terbaik is None or avg < terbaik[0]:
        terbaik = (avg, M)
# Sampel 1: medoid [1, 6], AvgDissim = 1.40
# Sampel 2: medoid [2, 6], AvgDissim = 1.30

M = sorted(terbaik[1])
print("Medoid terpilih:", [m + 1 for m in M], np.argmin(D[:, M], axis=1))
# Medoid terpilih: [2, 6] [0 0 0 0 0 1 1 1 1 1]
