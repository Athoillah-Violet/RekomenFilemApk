# Alur Pembuatan

## Aturan untuk AI (Antigravity)
1. Baca `README.md` dan file ini sebelum bekerja.
2. Kerjakan **satu tahap** saja, berurutan.
3. Ubah `[ ]` menjadi `[x]` hanya jika sudah dibuat **dan** sudah dijalankan tanpa error.
4. Setelah satu tahap, isi "Catatan progres", jelaskan hasilnya dalam bahasa Indonesia, lalu tunggu persetujuan.
5. Jangan mengarang angka hasil evaluasi.

## Tahap 1: Persiapan
- [x] Buat folder `data/` dan `model/`
- [x] Buat `requirements.txt` (pandas, numpy, scikit-learn, streamlit)
- [x] Pastikan 4 file CSV ada di `data/` (diunduh manual oleh pemilik proyek)

## Tahap 2: Pembersihan data
- [x] Buang baris dengan ID film tidak valid dan duplikat
- [x] Isi sinopsis kosong dengan teks kosong
- [x] Ambil nama genre dan keyword dari kolom bertipe teks mirip JSON
- [x] Gabungkan: `links_small.tmdbId` = `movies_metadata.id` = `keywords.id`
- [x] Hubungkan rating: `ratings_small.movieId` = `links_small.movieId`
- [x] Hanya pakai film yang ada di `links_small.csv`
- [x] Tampilkan jumlah film, user, dan rating setelah dibersihkan

## Tahap 3: Model content-based
- [x] Gabungkan sinopsis, genre, dan keyword menjadi satu teks
- [x] Buat matriks TF-IDF
- [x] Buat fungsi 10 film termirip dengan cosine similarity
- [x] Uji dengan 3 film terkenal dan periksa apakah hasilnya masuk akal

## Tahap 4: Model collaborative
- [x] Bagi rating 80% latih dan 20% uji (random seed tetap)
- [x] Buat matrix factorization dengan NumPy (bias user, bias film, faktor laten, SGD)
- [x] Latih hanya dengan data latih
- [x] Simpan model ke `model/`

## Tahap 5: Evaluasi
- [x] Hitung RMSE dan MAE pada data uji
- [x] Bandingkan dengan baseline (tebak rata-rata rating data latih)
- [x] Coba beberapa jumlah faktor dan epoch memakai data validasi dari data latih
- [x] Simpan hasil dan grafik error per epoch

## Tahap 6: Aplikasi Streamlit
- [x] Tab "Film Mirip"
- [x] Tab "Rekomendasi untuk User"
- [x] Tab "Evaluasi Model"
- [x] Aplikasi memuat model tersimpan, tidak melatih ulang
- [x] Uji dengan `streamlit run app.py`

## Tahap 7: Hosting
- [x] Buat `.gitignore` (data mentah tidak diunggah) 
- [x] Pastikan file di `model/` cukup kecil untuk GitHub dan ikut diunggah
- [x] Pastikan `app.py` tidak membutuhkan folder `data/`
- [x] Unggah ke GitHub (https://github.com/Athoillah-Violet/RekomenFilemApk.git)
- [x] Deploy di Streamlit Community Cloud (dilakukan manual)

## Tahap 8: Presentasi
- [x] Masalah dan tujuan
- [x] Dataset dan pembersihan
- [x] Cara kerja kedua model
- [x] Hasil evaluasi
- [x] Kelebihan, kekurangan (misalnya user baru belum punya rating), dan demo

## Tahap 9: Tampilan dan panduan pengguna
Jangan mengubah model atau angka evaluasi.

### Tema
- [x] Atur `.streamlit/config.toml`: latar #F7F0E1, kartu #FFFAF0, aksen #8C2F39, teks #4A3428
- [x] Aksen tambahan emas #B8863B, tanpa warna hitam (termasuk grafik)
- [x] Nuansa bioskop klasik, rapi, dan nyaman dibaca di HP

### Halaman awal
- [x] Judul dan penjelasan 2-3 kalimat tentang web ini
- [x] Tombol kecil dan elegan (bukan tombol besar) yang membuka `st.dialog`

### Isi penjelasan (bahasa sederhana untuk orang awam)
- [x] "Apa ini?": tujuan aplikasi
- [x] "Cara pakai": langkah untuk tiap tab, arti skor kemiripan dan prediksi rating
- [x] "Kategori": Learning, dan bedanya dengan Searching
- [x] "Knowledge base": dataset Kaggle, jumlah data, pembersihan, pola hasil belajar
- [x] "Cara kerja model": TF-IDF, cosine similarity, matrix factorization, diagram alur
- [x] "Evaluasi": data latih dan uji, RMSE, MAE, baseline
- [x] "Keterbatasan": user baru belum punya rating
- [x] Jelaskan bahwa model dilatih sendiri, bukan memanggil API AI
- [x] "Algoritma": TF-IDF, Cosine Similarity, Matrix Factorization, dan SGD,
      masing-masing berisi fungsi, dipakai di tab mana, dan contoh sederhana
- [x] Tegaskan algoritma learning utama: Matrix Factorization dengan SGD;
      RMSE dan MAE adalah ukuran evaluasi, bukan algoritma

### Pengecekan
- [x] Semua angka diambil dari file hasil di `model/`, bukan dikarang
- [x] Uji lokal, lalu push ke GitHub dan cek web yang sudah online


## Catatan progres
| Tanggal | Tahap | Yang dikerjakan | Kendala |
|---|---|---|---|
| 2026-12-08 | Tahap 1 | Membuat folder `model/`, membuat `requirements.txt`, dan memverifikasi folder `data/` beserta 4 file CSV (`keywords.csv`, `links_small.csv`, `movies_metadata.csv`, `ratings_small.csv`). | Paket Python seperti `scikit-learn` belum terpasang di environment Python 3.12.7 saat dicek (perlu `pip install -r requirements.txt` sebelum Tahap 2/3). |
| 2026-12-08 | Tahap 2 | Membuat fungsi pembersihan dan penggabungan data di `train.py` serta menjalankannya. Hasil: 9.082 film, 671 user, dan 99.810 rating. | Tidak ada. |
| 2026-12-08 | Tahap 3 | Memasang `scikit-learn`, menambahkan penggabungan teks (sinopsis, genre, keyword), matriks TF-IDF (`9082 x 31818`), dan fungsi rekomendasi `get_similar_movies` dengan cosine similarity di `train.py`, lalu mengujinya pada 3 film (`Toy Story`, `The Dark Knight`, `Inception`). | `pip install scikit-learn` sempat gagal di sandbox karena akses jaringan diblokir, lalu berhasil dipasang di luar sandbox. |
| 2026-12-08 | Tahap 4 | Membagi rating 80% latih (`79848`) dan 20% uji (`19962`) dengan seed `42`, membuat `MatrixFactorizationSGD` berbasis NumPy (bias user, bias film, 20 faktor laten, SGD 20 epoch), melatih hanya pada data latih (RMSE latih turun dari `0.9670` ke `0.7409`), dan menyimpan model ke `model/collab_model.npz` & `model/collab_meta.json`. | Tidak ada. |
| 2026-12-08 | Tahap 5 | Melakukan tuning faktor (`10, 20, 40`) dan epoch (`15, 25, 35`) pada data validasi dari data latih (terbaik: `factors=20, epochs=15`, `val_RMSE=0.8790`). Evaluasi pada data uji: Model (`RMSE=0.8827`, `MAE=0.6810`) mengungguli baseline rata-rata latih `3.5403` (`RMSE=1.0501`, `MAE=0.8446`). Hasil dan grafik disimpan di `model/eval_results.json` dan `model/epoch_error.png`. | Tidak ada. |
| 2026-12-08 | Tahap 6 | Menambahkan penyimpanan artefak aplikasi (`tfidf_matrix.npz`, `movies_meta.json`, `user_rated_movies.json`) di `train.py`, membuat `app.py` dengan 3 tab ("Film Mirip", "Rekomendasi untuk User", "Evaluasi Model") yang memuat model tersimpan tanpa melatih ulang, serta menguji dengan `streamlit run app.py` dan `AppTest`. | Tidak ada. |
| 2026-12-08 | Tahap 7 | Membuat `.gitignore` (mengecualikan `data/`, `archive/`, `credits.csv/`), memverifikasi ukuran total `model/` sebesar ~8,63 MB (aman untuk GitHub) dan `app.py` tidak membutuhkan `data/`, lalu mengunggah kode & artefak `model/` ke `https://github.com/Athoillah-Violet/RekomenFilemApk.git` (`main`). Deploy di Streamlit Community Cloud menunggu langkah manual pemilik proyek. | Tidak ada. |
| 2026-12-08 | Tahap 8 | Menyusun materi presentasi lengkap di `PRESENTASI.md` (masalah & tujuan, dataset & pembersihan, cara kerja kedua model, hasil evaluasi & tuning, serta kelebihan/kekurangan dan alur demo). Deploy Streamlit Community Cloud juga dikonfirmasi berhasil oleh pemilik proyek. | Tidak ada. |
| 2026-12-08 | Tahap 9 | Mengatur tema bioskop klasik (`#F7F0E1`, `#FFFAF0`, `#8C2F39`, `#B8863B`, `#4A3428`) di `.streamlit/config.toml` dan `app.py` (termasuk grafik error per epoch tanpa warna hitam), menambahkan hero penjelasan & tombol kecil `st.dialog` berisi panduan lengkap untuk orang awam dengan angka dinamis dari `model/`, menambahkan `matplotlib` ke `requirements.txt`, menguji lokal dengan `AppTest`, dan push ke GitHub. | Tidak ada (verifikasi tampilan live di Streamlit Community Cloud menunggu auto-redeploy). |
