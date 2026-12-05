# Algoritma *Clustering*: Perhitungan Manual dan Implementasi Python — Jilid 1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24851013.svg)](https://doi.org/10.5281/zenodo.24851013)

Kode Python pendamping buku **Algoritma Clustering: Perhitungan Manual dan Implementasi Python, Jilid 1: Konsep Dasar, Algoritma Klasik, dan Evaluasi Klaster** (Nalar Press Indonesia, 2026).

Penulis: Febi Nur Salisah, Inggih Permana, dan Febi Yanto
Penyunting dan penelaah: Benny Sukma Negara

Setiap berkas memverifikasi contoh perhitungan manual pada bab yang bersangkutan. Keluaran yang diharapkan ditulis sebagai komentar di dalam kode, sehingga pembaca dapat mencocokkannya dengan angka di buku.

## Daftar kode

| Berkas | Bab | Isi |
|---|---|---|
| `kode/bab02_jarak.py` | 2 | Normalisasi, jarak Minkowski, kosinus, SMC/Jaccard, Gower, kutukan dimensi |
| `kode/bab03_kmeans.py` | 3 | K-Means (Lloyd) manual, K-Means++, verifikasi scikit-learn |
| `kode/bab04_pam.py` | 4 | K-Medoids (PAM): fase BUILD dan SWAP |
| `kode/bab05_clara.py` | 5 | CLARA: PAM pada sampel, evaluasi pada seluruh data |
| `kode/bab06_fcm.py` | 6 | Fuzzy C-Means dan koefisien partisi (FPC) |
| `kode/bab07_agnes.py` | 7 | AGNES: empat *linkage*, korelasi kofenetik, pemotongan dendrogram |
| `kode/bab08_diana.py` | 8 | DIANA dan Bisecting K-Means |
| `kode/bab09_dbscan.py` | 9 | DBSCAN manual, scikit-learn, dan grafik k-jarak |
| `kode/bab10_optics.py` | 10 | OPTICS: urutan, jarak keterjangkauan, ekstraksi klaster |
| `kode/bab11_gmm.py` | 11 | GMM dengan algoritma EM (1D dan 2D) |
| `kode/bab12_elbow_silhouette.py` | 12 | WCSS, metode Elbow, dan Silhouette |
| `kode/bab13_dbi_ch_dunn.py` | 13 | Indeks Davies–Bouldin, Calinski–Harabasz, dan Dunn |
| `kode/bab14_eksternal_gap.py` | 14 | Purity, RI, ARI, NMI, FMI, dan statistik Gap |
| `kode/bab15_iris.py` | 15 | Studi kasus data Iris: K-Means, Ward, GMM, DBSCAN |

## Cara menjalankan

Diperlukan Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
python kode/bab03_kmeans.py
```

Semua kode juga dapat dijalankan di Google Colab atau Kaggle dengan menyalin isi berkas ke sel notebook. Tidak ada data yang perlu diunduh: data contoh ditulis langsung di dalam kode, data sintetis dibangkitkan dengan benih acak tetap, dan data Iris tersedia di scikit-learn.

Kode diuji dengan Python 3.13, NumPy 2.5, SciPy 1.18, dan scikit-learn 1.9. Versi pustaka yang berbeda dapat menghasilkan perbedaan kecil pada digit terakhir, terutama untuk algoritma yang memakai inisialisasi acak.

## Sitasi

Salisah, F. N., Permana, I., & Yanto, F. (2026). *Algoritma Clustering Jilid 1: Kode Python Pendamping Buku*. Zenodo. https://doi.org/10.5281/zenodo.24851013
