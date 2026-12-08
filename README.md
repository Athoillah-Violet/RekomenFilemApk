# Sistem Rekomendasi Film

Tugas akhir mata kuliah Sistem Cerdas, kategori **Learning**.

## Tentang aplikasi
Aplikasi web (Streamlit) yang merekomendasikan film dengan dua cara:

| Model | Cara kerja | Data |
|---|---|---|
| Content-based | TF-IDF + cosine similarity untuk mencari film yang mirip | sinopsis, genre, keyword |
| Collaborative filtering | Matrix factorization (gaya SVD) yang belajar dari rating pengguna | rating |

Fokus presentasi adalah **modelnya**. Aplikasi hanya untuk memperagakan.

## Dataset
[The Movies Dataset (Kaggle)](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)

Unduh dan letakkan di folder `data/`:
- `movies_metadata.csv`
- `keywords.csv`
- `ratings_small.csv`
- `links_small.csv`

## Fitur
1. **Film Mirip**: pilih film, tampil 10 film serupa.
2. **Rekomendasi untuk User**: pilih ID user, tampil 10 film yang belum ia rating.
3. **Evaluasi Model**: RMSE dan MAE dibandingkan dengan baseline.

## Struktur proyek
```
├── data/               file CSV dari Kaggle
├── model/              hasil pelatihan
├── train.py            membersihkan data, melatih, dan evaluasi
├── app.py              aplikasi Streamlit
├── requirements.txt
├── README.md
└── ALUR_PEMBUATAN.md
```

## Cara menjalankan (setelah kode selesai dibuat)
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```
