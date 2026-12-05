# Bab 6 - Fuzzy C-Means (FCM)
import numpy as np

X = np.array([[1, 1], [1, 2], [2, 1], [5, 4], [6, 4], [6, 5]], float)
U = np.array([[.8, .2], [.7, .3], [.6, .4],         # keanggotaan awal
              [.3, .7], [.2, .8], [.4, .6]])
m, toleransi = 2.0, 1e-5

for t in range(1, 101):
    W = U ** m
    V = (W.T @ X) / W.sum(axis=0)[:, None]          # pusat klaster
    D = np.linalg.norm(X[:, None, :] - V[None, :, :], axis=2)
    J = np.sum(W * D ** 2)                          # J_m(U, V)
    rasio = (D[:, :, None] / D[:, None, :]) ** (2 / (m - 1))
    U_baru = 1 / rasio.sum(axis=2)                  # keanggotaan baru
    print(f"Iterasi {t}: V={np.round(V, 3).tolist()}, J={J:.4f}")
    if np.abs(U_baru - U).max() < toleransi:
        break
    U = U_baru
# Iterasi 1: V=[[1.966, 1.854], [5.0, 3.764]], J=15.0009
# Iterasi 2: V=[[1.358, 1.349], [5.623, 4.295]], J=2.9984
# ...
# Iterasi 5: V=[[1.331, 1.332], [5.672, 4.333]], J=2.6167

print(np.round(U_baru, 3))                 # keanggotaan akhir
print("Label tegas:", U_baru.argmax(axis=1))         # [0 0 0 1 1 1]
fpc = np.mean(np.sum(U_baru ** 2, axis=1))
print(f"Koefisien partisi FPC = {fpc:.3f}")          # 0.968
