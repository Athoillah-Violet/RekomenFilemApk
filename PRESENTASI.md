# Materi Presentasi: Sistem Rekomendasi Film

> Tugas Akhir Mata Kuliah Sistem Cerdas — Kategori **Learning**

---

## 1. Masalah dan Tujuan

### Masalah
- Katalog film sangat besar sehingga pengguna kesulitan menemukan tontonan yang sesuai selera.
- Pendekatan tunggal sering memiliki keterbatasan: kemiripan teks tidak menangkap selera personal, sedangkan pola rating pengguna tidak bekerja jika metadata konten diabaikan.

### Tujuan
- Membangun sistem rekomendasi film dengan dua pendekatan: **Content-Based Filtering** dan **Collaborative Filtering**.
- Mengukur performa model prediksi rating secara objektif menggunakan **RMSE** dan **MAE** dibandingkan dengan **baseline** sederhana.
- Menyediakan antarmuka web interaktif menggunakan **Streamlit** yang memuat model tersimpan tanpa melatih ulang.

---

## 2. Dataset dan Pembersihan Data

### Sumber Dataset
- **The Movies Dataset (Kaggle)** — 4 file CSV yang digunakan:
  - `movies_metadata.csv` (45.466 baris)
  - `keywords.csv` (46.419 baris)
  - `links_small.csv` (9.125 baris)
  - `ratings_small.csv` (100.004 baris)

### Proses Pembersihan (`train.py`)
1. Membuang ID film tidak valid (3 baris pada `movies_metadata.csv`) dan `tmdbId` kosong (13 baris pada `links_small.csv`), serta menghapus duplikat (`30` di `movies_metadata`, `987` di `keywords`).
2. Mengisi sinopsis (`overview`) yang kosong dengan string kosong `""`.
3. Mengekstrak daftar nama **genre** dan **keyword** dari kolom teks mirip JSON menggunakan `ast.literal_eval`.
4. Menggabungkan `links_small.tmdbId = movies_metadata.id = keywords.id` sehingga hanya memakai film yang ada di `links_small.csv`.
5. Menghubungkan rating melalui `ratings_small.movieId = links_small.movieId` dan membuang duplikat `(userId, movieId)`.

### Hasil Setelah Pembersihan
- **Jumlah film**: `9.082`
- **Jumlah user**: `671`
- **Jumlah rating**: `99.810`

---

## 3. Cara Kerja Kedua Model

### A. Content-Based Filtering (TF-IDF + Cosine Similarity)
1. Menggabungkan teks **sinopsis (`overview`)**, **genre**, dan **keyword** menjadi satu dokumen per film.
2. Mengubah dokumen menjadi matriks **TF-IDF** (`TfidfVectorizer(stop_words="english")`) berukuran **`(9082, 31818)`**.
3. Menghitung **cosine similarity** antara film pilihan dengan seluruh film lain untuk mengambil **10 film termirip**.

### B. Collaborative Filtering (Matrix Factorization SGD dengan NumPy)
1. Membagi data rating menjadi **80% data latih (`79.848` rating)** dan **20% data uji (`19.962` rating)** dengan random seed tetap (`42`).
2. Memodelkan prediksi rating sebagai:
   $$\hat{r}_{u,i} = \mu + b_u + b_i + P_u \cdot Q_i$$
   - $\mu$: rata-rata rating global pada data latih (`3.5403`)
   - $b_u$: bias user, $b_i$: bias film
   - $P_u, Q_i$: vektor faktor laten berdimensi $k$
3. Melatih parameter **hanya pada data latih** menggunakan **Stochastic Gradient Descent (SGD)** dengan learning rate `0.01` dan regularisasi L2 `0.05`.

---

## 4. Hasil Evaluasi

### Tuning Hyperparameter (Data Validasi = 15% dari Data Latih)
Menguji `n_factors` (`10, 20, 40`) dan `n_epochs` (`15, 25, 35`):

| Jumlah Faktor | Epoch | Validasi RMSE | Validasi MAE |
|---:|---:|---:|---:|
| 10 | 15 | 0.8800 | 0.6782 |
| 10 | 25 | 0.8802 | 0.6781 |
| 10 | 35 | 0.8898 | 0.6834 |
| **20** | **15** | **0.8790** | **0.6782** |
| 20 | 25 | 0.8797 | 0.6758 |
| 20 | 35 | 0.8886 | 0.6812 |
| 40 | 15 | 0.8809 | 0.6800 |
| 40 | 25 | 0.8820 | 0.6800 |
| 40 | 35 | 0.8881 | 0.6844 |

- Konfigurasi terbaik: **`factors = 20, epochs = 15`** (setelah epoch 15–25 error validasi mulai naik karena overfitting).

### Perbandingan pada Data Uji (20% = 19.962 Rating)

| Model | RMSE | MAE |
|---|---:|---:|
| Baseline (tebak rata-rata latih = `3.5403`) | 1.0501 | 0.8446 |
| **Matrix Factorization SGD (`factors=20, epochs=15`)** | **0.8827** | **0.6810** |

- Model Matrix Factorization berhasil menurunkan RMSE sebesar `0.1674` dan MAE sebesar `0.1636` dibanding baseline.
- Grafik error per epoch tersimpan di `model/epoch_error.png`.

---

## 5. Kelebihan, Kekurangan, dan Alur Demo

### Kelebihan & Kekurangan

| Aspek | Content-Based (TF-IDF) | Collaborative (Matrix Factorization) |
|---|---|---|
| **Kelebihan** | Tidak butuh data rating user; cocok untuk film baru yang memiliki sinopsis/genre/keyword. | Menangkap pola selera tersembunyi dari perilaku rating banyak user; prediksi personal & akurat. |
| **Kekurangan** | Rekomendasi terbatas pada kemiripan teks/tema yang sama; bergantung kualitas metadata. | **Cold-start problem**: user baru yang belum pernah memberi rating (atau film tanpa rating) tidak memiliki faktor laten terlatih dan hanya mendapat prediksi rata-rata/bias default. |

### Alur Demo Aplikasi Streamlit (`app.py`)
1. **Tab "Film Mirip"**: pilih film (mis. *Toy Story* atau *The Dark Knight*) → tampil 10 film termirip beserta genre, skor cosine similarity, dan sinopsis.
2. **Tab "Rekomendasi untuk User"**: pilih ID user (mis. User `1`) → tampil jumlah film yang sudah dirating dan 10 film dengan prediksi rating tertinggi yang belum pernah dirating user tersebut.
3. **Tab "Evaluasi Model"**: tampil metrik RMSE & MAE model vs baseline, grafik error per epoch, serta tabel tuning hyperparameter.
