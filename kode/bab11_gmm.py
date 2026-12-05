# Bab 11 - Gaussian Mixture Model dan algoritma EM
import numpy as np
from scipy.stats import norm, multivariate_normal as mvn
from sklearn.mixture import GaussianMixture

x = np.array([1, 2, 3, 6, 8, 9], float)
pi = np.array([0.5, 0.5])               # inisialisasi iterasi 0
mu = np.array([2.0, 7.0])
var = np.array([4.0, 4.0])

def log_lik(pi, mu, var):
    p = pi * norm.pdf(x[:, None], mu, np.sqrt(var))
    return np.log(p.sum(axis=1)).sum()

print(0, round(log_lik(pi, mu, var), 4))          # 0 -14.4744
for t in range(1, 6):
    # Langkah E: tanggung jawab gamma (n x k)
    w = pi * norm.pdf(x[:, None], mu, np.sqrt(var))
    g = w / w.sum(axis=1, keepdims=True)
    # Langkah M: perbarui pi, mu, var
    Nq = g.sum(axis=0)
    pi = Nq / len(x)
    mu = (g * x[:, None]).sum(axis=0) / Nq
    var = (g * (x[:, None] - mu) ** 2).sum(axis=0) / Nq
    print(t, np.round(mu, 4), np.round(var, 4),
          round(log_lik(pi, mu, var), 4))
# 1 [2.1726 7.4267] [1.5254 2.9338] -13.3766
# 2 [2.0105 7.6147] [0.7439 1.8234] -12.7525
# 3 [1.9989 7.6608] [0.6667 1.5812] -12.7258
# 4 [1.9996 7.6644] [0.6666 1.5655] -12.7257
# 5 [1.9996 7.6646] [0.6666 1.5647] -12.7257

gm = GaussianMixture(n_components=2, means_init=[[2], [7]],
                     random_state=0).fit(x.reshape(-1, 1))
print(np.round(gm.means_.ravel(), 3))             # [2.    7.665]
print(np.round(gm.covariances_.ravel(), 3))       # [0.667 1.565]

# Langkah E untuk satu objek 2D (Subbab 11.5)
p1 = 0.5 * mvn.pdf([2, 1], [0, 0], [[2, 1], [1, 2]])
p2 = 0.5 * mvn.pdf([2, 1], [4, 1], np.eye(2))
print(round(p1 / (p1 + p2), 3))                   # 0.611
