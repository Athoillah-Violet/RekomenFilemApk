import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path("model")

BG_MAIN = "#FFFFFF"
CARD_SURFACE = "#F5F5F5"
HEADER_DARK = "#202020"
ACCENT_RED = "#E62429"
ACCENT_RED_DARK = "#C81D22"
BORDER_LIGHT = "#E0E0E0"
TEXT_DARK = "#151515"
TEXT_MUTED = "#666666"


def apply_cinema_theme() -> None:
    """Apply clean editorial dark-header, white-surface, and red-accent styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_MAIN};
            color: {TEXT_DARK};
        }}
        .block-container {{
            max-width: 980px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }}
        .cinema-hero {{
            background: linear-gradient(135deg, {HEADER_DARK} 0%, #2B2B2B 100%);
            border-bottom: 4px solid {ACCENT_RED};
            border-radius: 4px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 0.9rem;
        }}
        .cinema-hero h1 {{
            color: #FFFFFF !important;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin: 0 0 0.45rem 0;
        }}
        .cinema-hero p {{
            color: #E0E0E0 !important;
            font-size: 0.96rem;
            line-height: 1.55;
            margin: 0;
        }}
        .cinema-card {{
            background-color: {CARD_SURFACE};
            border: 1px solid {BORDER_LIGHT};
            border-radius: 4px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }}
        .flow-box {{
            background-color: {CARD_SURFACE};
            border: 1px solid {BORDER_LIGHT};
            border-left: 4px solid {ACCENT_RED};
            border-radius: 4px;
            padding: 0.75rem 0.9rem;
            font-size: 0.9rem;
            line-height: 1.55;
            color: {TEXT_DARK};
        }}
        div.stButton > button {{
            background-color: {HEADER_DARK};
            color: #FFFFFF;
            border: 1px solid {HEADER_DARK};
            border-radius: 4px;
            padding: 0.32rem 0.95rem;
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }}
        div.stButton > button p, div.stButton > button span {{
            color: #FFFFFF !important;
        }}
        div.stButton > button:hover {{
            background-color: {ACCENT_RED};
            color: #FFFFFF;
            border-color: {ACCENT_RED};
        }}
        div[data-testid="stMetric"] {{
            background-color: {CARD_SURFACE};
            border: 1px solid {BORDER_LIGHT};
            border-top: 3px solid {ACCENT_RED};
            border-radius: 4px;
            padding: 0.75rem 0.9rem;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {TEXT_MUTED};
            font-weight: 600;
        }}
        div[data-testid="stMetricValue"] {{
            color: {ACCENT_RED};
        }}
        div[data-testid="stExpander"] {{
            background-color: {CARD_SURFACE};
            border: 1px solid {BORDER_LIGHT};
            border-radius: 4px;
        }}
        button[data-baseweb="tab"] {{
            color: {TEXT_MUTED};
            font-weight: 700;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {ACCENT_RED};
            border-bottom-color: {ACCENT_RED};
        }}
        div[data-testid="stAlert"] {{
            background-color: {CARD_SURFACE};
            border: 1px solid {BORDER_LIGHT};
            border-left: 4px solid {ACCENT_RED};
            color: {TEXT_DARK};
        }}
        @media (max-width: 640px) {{
            .block-container {{
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-top: 1rem;
            }}
            .cinema-hero h1 {{
                font-size: 1.45rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts(model_dir: Path = MODEL_DIR) -> dict:
    """Load precomputed model weights, TF-IDF matrix, metadata, and evaluation results."""
    movies_records = json.loads((model_dir / "movies_meta.json").read_text(encoding="utf-8"))
    movies_df = pd.DataFrame(movies_records)

    tfidf_matrix = sparse.load_npz(model_dir / "tfidf_matrix.npz")

    collab_npz = np.load(model_dir / "collab_model.npz")
    collab_meta = json.loads((model_dir / "collab_meta.json").read_text(encoding="utf-8"))

    user_rated_raw = json.loads(
        (model_dir / "user_rated_movies.json").read_text(encoding="utf-8")
    )
    user_rated = {int(uid): set(mids) for uid, mids in user_rated_raw.items()}

    eval_results = json.loads((model_dir / "eval_results.json").read_text(encoding="utf-8"))

    user_to_idx = {int(k): int(v) for k, v in collab_meta["user_to_idx"].items()}
    item_to_idx = {int(k): int(v) for k, v in collab_meta["item_to_idx"].items()}
    idx_to_item = {v: k for k, v in item_to_idx.items()}

    return {
        "movies_df": movies_df,
        "tfidf_matrix": tfidf_matrix,
        "global_mean": float(collab_npz["global_mean"][0]),
        "user_bias": collab_npz["user_bias"],
        "item_bias": collab_npz["item_bias"],
        "P": collab_npz["P"],
        "Q": collab_npz["Q"],
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "idx_to_item": idx_to_item,
        "collab_meta": collab_meta,
        "user_rated": user_rated,
        "eval_results": eval_results,
    }


def get_similar_movies_by_index(
    movie_idx: int,
    movies_df: pd.DataFrame,
    tfidf_matrix,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top_n most similar movies using cosine similarity on TF-IDF matrix."""
    scores = cosine_similarity(tfidf_matrix[movie_idx], tfidf_matrix).ravel()
    scores[movie_idx] = -1.0

    top_indices = scores.argsort()[::-1][:top_n]
    result = movies_df.iloc[top_indices][["movieId", "title", "genres", "overview"]].copy()
    result["score"] = scores[top_indices]
    return result.reset_index(drop=True)


def get_user_recommendations(
    user_id: int,
    artifacts: dict,
    top_n: int = 10,
) -> pd.DataFrame:
    """Predict ratings for unrated movies and return top_n recommendations for user_id."""
    user_to_idx = artifacts["user_to_idx"]
    idx_to_item = artifacts["idx_to_item"]
    movies_df = artifacts["movies_df"]
    rated_set = artifacts["user_rated"].get(user_id, set())

    u_idx = user_to_idx.get(user_id)
    if u_idx is None:
        return pd.DataFrame(columns=["movieId", "title", "genres", "overview", "pred_rating"])

    preds = (
        artifacts["global_mean"]
        + artifacts["user_bias"][u_idx]
        + artifacts["item_bias"]
        + (artifacts["Q"] @ artifacts["P"][u_idx])
    )
    preds = np.clip(preds, 0.5, 5.0)

    candidates = [
        (idx_to_item[i_idx], float(preds[i_idx]))
        for i_idx in range(len(preds))
        if idx_to_item[i_idx] not in rated_set
    ]
    candidates.sort(key=lambda pair: pair[1], reverse=True)
    top_candidates = candidates[:top_n]

    pred_df = pd.DataFrame(top_candidates, columns=["movieId", "pred_rating"])
    merged = pred_df.merge(
        movies_df[["movieId", "title", "genres", "overview"]],
        on="movieId",
        how="left",
    )
    return merged


def build_epoch_error_figure(eval_results: dict):
    """Render epoch RMSE curves matching the dark-header, white-surface, red-accent theme."""
    val_curves: dict = eval_results.get("val_curves", {})
    train_history: list[float] = eval_results.get("train_rmse_history", [])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor=BG_MAIN)
    palette = ["#5A6270", ACCENT_RED, HEADER_DARK]

    for ax in axes:
        ax.set_facecolor(CARD_SURFACE)
        ax.tick_params(colors=TEXT_DARK, labelsize=9)
        ax.xaxis.label.set_color(TEXT_DARK)
        ax.yaxis.label.set_color(TEXT_DARK)
        ax.title.set_color(HEADER_DARK)
        for spine in ax.spines.values():
            spine.set_color(BORDER_LIGHT)
        ax.grid(True, color=BORDER_LIGHT, alpha=0.8, linestyle="--")

    for idx, (n_factors, curve) in enumerate(val_curves.items()):
        epochs = range(1, len(curve) + 1)
        color = palette[idx % len(palette)]
        axes[0].plot(
            epochs,
            curve,
            marker="o",
            markersize=3,
            linewidth=2,
            color=color,
            label=f"factors={n_factors}",
        )
    axes[0].set_title("Validasi RMSE per Epoch", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("RMSE")
    legend = axes[0].legend(facecolor=BG_MAIN, edgecolor=BORDER_LIGHT, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(TEXT_DARK)

    final_epochs = range(1, len(train_history) + 1)
    axes[1].plot(
        final_epochs,
        train_history,
        marker="o",
        markersize=4,
        linewidth=2.2,
        color=ACCENT_RED,
    )
    axes[1].set_title("RMSE Latih per Epoch (Model Final)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE")

    plt.tight_layout()
    return fig


@st.dialog("Panduan Pengguna & Cara Kerja Sistem", width="large")
def show_user_guide(artifacts: dict) -> None:
    """Display an easy-to-understand guide covering purpose, usage, models, and metrics."""
    movies_count = len(artifacts["movies_df"])
    users_count = len(artifacts["user_to_idx"])
    eval_results = artifacts["eval_results"]
    n_train = eval_results["n_train"]
    n_test = eval_results["n_test"]
    total_ratings = n_train + n_test
    baseline = eval_results["baseline"]
    model_test = eval_results["model_test"]
    best_params = eval_results["best_params"]
    mean_rating = eval_results["baseline_mean_rating"]
    tfidf_shape = artifacts["tfidf_matrix"].shape

    st.markdown(
        f"""
        #### 1. Apa ini?
        Aplikasi ini adalah **Sistem Rekomendasi Film** yang membantu Anda menemukan tontonan baru
        dengan dua cara: mencari film yang ceritanya mirip, dan memperkirakan film yang paling cocok
        dengan selera pengguna berdasarkan riwayat rating.

        > **Catatan penting:** Seluruh model di aplikasi ini **dilatih sendiri** menggunakan Python
        (`scikit-learn` dan `NumPy`) dari dataset film, lalu hasilnya disimpan di folder `model/`.
        Aplikasi ini **tidak memanggil API AI eksternal** (seperti ChatGPT/Gemini).
        """
    )

    st.markdown(
        """
        #### 2. Cara Pakai
        - **Tab "Film Mirip"**: Pilih judul film yang Anda suka, lalu sistem langsung menampilkan 10 film paling mirip.
          - **Skor Kemiripan** bernilai `0.00` sampai `1.00`. Makin mendekati `1.00`, makin mirip sinopsis, genre, dan kata kuncinya.
        - **Tab "Rekomendasi untuk User"**: Pilih ID user, lalu sistem menampilkan 10 film yang **belum pernah ia rating** dengan perkiraan skor tertinggi.
          - **Prediksi Rating** berada pada skala `0.50` sampai `5.00` (perkiraan seberapa suka user terhadap film tersebut).
        - **Tab "Evaluasi Model"**: Menampilkan perbandingan tingkat kesalahan model terhadap tebakan rata-rata (baseline) serta grafik proses belajar model.
        """
    )

    st.markdown(
        """
        #### 3. Kategori: Learning (dan Bedanya dengan Searching)
        - Proyek ini masuk kategori **Learning**, bukan sekadar **Searching**.
        - **Searching** hanya mencocokkan kata atau syarat yang sudah ditulis persis (misalnya mencari film berjudul *"Toy Story"*).
        - **Learning** belajar pola dari ribuan contoh rating agar bisa **memperkirakan** rating untuk pasangan user dan film yang belum pernah bertemu sebelumnya.
        """
    )

    st.markdown(
        f"""
        #### 4. Knowledge Base (Data yang Dipelajari)
        - Sumber data: **The Movies Dataset (Kaggle)**.
        - Setelah dibersihkan (membuang ID tidak valid & duplikat, mengisi sinopsis kosong, mengekstrak nama genre & keyword, lalu menyamakan ID film dengan daftar rating), data yang dipakai berjumlah:
          - **{movies_count:,} film**
          - **{users_count:,} user**
          - **{total_ratings:,} rating**
        - Dari data ini, sistem mempelajari dua hal: profil kata kunci tiap film dan pola selera tersembunyi tiap user.
        """
    )

    st.markdown(
        f"""
        #### 5. Cara Kerja Model & Diagram Alur
        - **Content-Based (TF-IDF + Cosine Similarity)**: menggabungkan sinopsis, genre, dan keyword menjadi teks, mengubahnya menjadi bobot kata (`{tfidf_shape[0]:,} x {tfidf_shape[1]:,}`), lalu mengukur kemiripan sudut antar film.
        - **Collaborative Filtering (Matrix Factorization)**: memecah tabel rating menjadi ciri tersembunyi (faktor laten) user dan film, ditambah bias masing-masing.
        """
    )
    st.markdown(
        """
        <div class="flow-box">
        <b>Alur Content-Based:</b><br>
        [Sinopsis + Genre + Keyword] &rarr; [Matriks TF-IDF] &rarr; [Cosine Similarity] &rarr; [10 Film Termirip]<br><br>
        <b>Alur Collaborative (Learning):</b><br>
        [Data Rating 80% Latih] &rarr; [Matrix Factorization + SGD] &rarr; [Prediksi Rating Film Belum Ditonton] &rarr; [10 Rekomendasi Terbaik]
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        #### 6. Algoritma yang Digunakan
        > **Penegasan:** Algoritma *learning* utama pada aplikasi ini adalah **Matrix Factorization dengan SGD**.
        > Sedangkan **RMSE** dan **MAE** adalah **ukuran evaluasi** (alat ukur besar kesalahan), **bukan algoritma**.

        - **TF-IDF**:
          - *Fungsi*: memberi bobot tinggi pada kata khas dan bobot rendah pada kata umum.
          - *Dipakai di*: Tab **Film Mirip**.
          - *Contoh sederhana*: kata *"mainan"* yang sering muncul di sinopsis *Toy Story* diberi bobot lebih tinggi daripada kata *"dan"*.
        - **Cosine Similarity**:
          - *Fungsi*: mengukur kemiripan arah dua daftar bobot TF-IDF film.
          - *Dipakai di*: Tab **Film Mirip**.
          - *Contoh sederhana*: jika dua film sama-sama punya bobot tinggi pada *"animasi"* dan *"mainan"*, skor kemiripannya tinggi.
        - **Matrix Factorization**:
          - *Fungsi*: mempelajari ciri tersembunyi selera user dan karakter film dari data rating.
          - *Dipakai di*: Tab **Rekomendasi untuk User**.
          - *Contoh sederhana*: tanpa diberi label manual, model menangkap bahwa User A cenderung suka film aksi berdurasi cepat dan memberi prediksi skor tinggi untuk film sejenis.
        - **SGD (Stochastic Gradient Descent)**:
          - *Fungsi*: melatih parameter Matrix Factorization langkah demi langkah setiap melihat satu rating agar kesalahannya makin kecil.
          - *Dipakai di*: Proses pelatihan untuk Tab **Rekomendasi untuk User**.
          - *Contoh sederhana*: jika model menebak rating `3.2` padahal aslinya `4.5`, SGD menggeser bobot user dan film sedikit ke atas agar tebakan berikutnya lebih tepat.
        """
    )

    st.markdown(
        f"""
        #### 7. Evaluasi Model
        - Data rating dibagi menjadi **80% data latih (`{n_train:,}` rating)** dan **20% data uji (`{n_test:,}` rating)**.
        - **RMSE** (*Root Mean Squared Error*) dan **MAE** (*Mean Absolute Error*) mengukur rata-rata selisih antara prediksi dan rating asli — **makin kecil angkanya, makin akurat**.
        - **Baseline** adalah tebakan polos yang selalu menebak rata-rata rating data latih (**`{mean_rating:.4f}`**):
          - Baseline: **RMSE = `{baseline['rmse']:.4f}`**, **MAE = `{baseline['mae']:.4f}`**
          - Matrix Factorization SGD (`factors={best_params['n_factors']}`, `epochs={best_params['n_epochs']}`): **RMSE = `{model_test['rmse']:.4f}`**, **MAE = `{model_test['mae']:.4f}`**
        """
    )

    st.markdown(
        """
        #### 8. Keterbatasan Sistem
        - **User baru yang belum punya rating (*cold-start*)**: model collaborative belum mengenal selera user baru sehingga belum bisa memberi rekomendasi personal (prediksi kembali ke nilai rata-rata umum).
        - **Film baru tanpa rating**: belum memiliki faktor laten terlatih, sehingga lebih mengandalkan tab **Film Mirip** jika sinopsis dan genrenya tersedia.
        """
    )


def render_interactive_onboarding(artifacts: dict) -> None:
    """Attach one-time-per-refresh interactive coach-mark popups when users touch features."""
    movies_count = len(artifacts["movies_df"])
    users_count = len(artifacts["user_to_idx"])
    eval_results = artifacts["eval_results"]
    n_train = eval_results["n_train"]
    n_test = eval_results["n_test"]
    total_ratings = n_train + n_test
    baseline = eval_results["baseline"]
    model_test = eval_results["model_test"]
    best_params = eval_results["best_params"]
    mean_rating = eval_results["baseline_mean_rating"]
    tfidf_shape = artifacts["tfidf_matrix"].shape

    steps_payload = {
        "select_movie": {
            "badge": "Content-Based • TF-IDF & Cosine Similarity",
            "title": "Pilih Film Favorit Anda",
            "body": (
                f"Ketik atau pilih judul film dari <b>{movies_count:,} film</b> yang tersedia. "
                "Sistem langsung mencari <b>10 film termirip</b> berdasarkan sinopsis, genre, dan keyword.<br><br>"
                "<b>Algoritma:</b> <b>TF-IDF</b> (membobot kata khas seperti <i>'mainan'</i> pada matriks "
                f"<code>{tfidf_shape[0]:,} × {tfidf_shape[1]:,}</code>) dan <b>Cosine Similarity</b> "
                "(menghitung kemiripan arah antar film).<br>"
                "<b>Skor Kemiripan:</b> bernilai <code>0.00–1.00</code> (makin mendekati 1.00 makin mirip). "
                "Semua model dilatih sendiri dengan Python, bukan memanggil API AI."
            ),
        },
        "expander_synopsis": {
            "badge": "Knowledge Base • Data Kaggle",
            "title": "Sinopsis & Data yang Dipelajari",
            "body": (
                "Di sini Anda bisa membaca sinopsis film pilihan. Data berasal dari <b>The Movies Dataset (Kaggle)</b> "
                f"yang sudah dibersihkan menjadi <b>{movies_count:,} film</b>, <b>{users_count:,} user</b>, "
                f"dan <b>{total_ratings:,} rating</b> (ID tidak valid & duplikat dibuang, sinopsis kosong diisi, "
                "genre & keyword diekstrak)."
            ),
        },
        "tab_user": {
            "badge": "Kategori: Learning (Matrix Factorization + SGD)",
            "title": "Rekomendasi Personal untuk User",
            "body": (
                "Berbeda dengan <b>Searching</b> (hanya mencocokkan kata kunci), sistem ini memakai kategori "
                "<b>Learning</b>: belajar pola selera dari data rating.<br><br>"
                "<b>Algoritma utama:</b> <b>Matrix Factorization</b> (mempelajari ciri tersembunyi user & film) "
                "yang dilatih dengan <b>SGD (Stochastic Gradient Descent)</b>—mengoreksi tebakan selangkah demi selangkah.<br>"
                "<b>Keterbatasan:</b> user baru yang belum punya rating (<i>cold-start</i>) belum bisa dipersonalisasi."
            ),
        },
        "select_user": {
            "badge": "Cara Pakai • Prediksi Rating",
            "title": "Pilih ID Pengguna",
            "body": (
                "Pilih salah satu ID user untuk melihat <b>10 film yang belum pernah ia rating</b> "
                "dengan perkiraan skor tertinggi.<br><br>"
                "<b>Prediksi Rating:</b> berada pada skala <code>0.50–5.00</code>, dihitung dari rata-rata global, "
                "bias user, bias film, dan faktor laten hasil pelatihan mandiri (tanpa API AI)."
            ),
        },
        "tab_eval": {
            "badge": "Evaluasi Model • Ringkasan",
            "title": "Mengukur Akurasi Model",
            "body": (
                f"Data rating dibagi <b>80% latih ({n_train:,})</b> dan <b>20% uji ({n_test:,})</b>. "
                "Sentuh/klik <b>kartu angka</b>, <b>grafik</b>, atau <b>tabel tuning</b> di bawah "
                "untuk melihat penjelasan masing-masing bagian (masing-masing muncul 1x per refresh)."
            ),
        },
        "eval_metrics": {
            "badge": "Evaluasi • Arti Angka RMSE & MAE",
            "title": "Cara Membaca Angka Baseline vs Model",
            "body": (
                f"<b>Baseline ({mean_rating:.4f})</b> adalah tebakan paling polos (selalu menebak rata-rata rating latih): "
                f"error-nya <b>RMSE <code>{baseline['rmse']:.4f}</code></b> & <b>MAE <code>{baseline['mae']:.4f}</code></b>.<br><br>"
                f"<b>Model Matrix Factorization SGD</b> jauh lebih akurat: <b>RMSE <code>{model_test['rmse']:.4f}</code></b> "
                f"(turun <code>-{baseline['rmse'] - model_test['rmse']:.4f}</code>) dan "
                f"<b>MAE <code>{model_test['mae']:.4f}</code></b> (turun <code>-{baseline['mae'] - model_test['mae']:.4f}</code>).<br><br>"
                "<b>Bedanya:</b> <b>MAE</b> = rata-rata selisih bintang biasa, sedangkan <b>RMSE</b> memberi hukuman "
                "lebih besar jika ada tebakan yang meleset jauh. <i>Makin kecil nilainya, makin baik!</i>"
            ),
        },
        "eval_chart": {
            "badge": "Evaluasi • Grafik Error per Epoch",
            "title": "Cara Membaca Grafik Kiri & Kanan",
            "body": (
                "<b>Grafik Kiri (Validasi RMSE):</b> membandingkan 3 ukuran faktor (<code>10, 20, 40</code>) "
                "selama latihan. Error turun cepat di awal, lalu mulai naik tipis setelah ~15–25 epoch "
                "(tanda mulai <i>overfitting</i> / terlalu menghafal data latih).<br><br>"
                f"<b>Grafik Kanan (Model Final):</b> menunjukkan penurunan error latih dari epoch 1 sampai "
                f"epoch {best_params['n_epochs']} pada konfigurasi terbaik (<code>factors={best_params['n_factors']}</code>)."
            ),
        },
        "eval_tuning": {
            "badge": "Evaluasi • Tuning Hyperparameter",
            "title": "Cara Membaca Tabel Tuning",
            "body": (
                "Tabel ini adalah hasil uji coba kombinasi <b>Jumlah Faktor</b> (banyaknya ciri selera tersembunyi) "
                "dan <b>Epoch</b> (berapa kali model membaca ulang data latih) memakai <b>data validasi</b>.<br><br>"
                f"Kombinasi dengan <b>Validasi RMSE terkecil</b> dipilih sebagai model final "
                f"(<code>factors={best_params['n_factors']}, epochs={best_params['n_epochs']}</code>) "
                "sebelum diuji sekali pada 20% data uji."
            ),
        },
    }

    steps_json = json.dumps(steps_payload, ensure_ascii=False)

    components.html(
        f"""
        <script>
        (function() {{
            let parentWin, parentDoc;
            try {{
                parentWin = window.parent;
                parentDoc = parentWin.document;
            }} catch (err) {{
                return;
            }}

            const STEPS = {steps_json};
            parentWin.__rekomenOnboardingSteps = STEPS;

            if (!parentWin.__rekomenSeenCoachmarks) {{
                parentWin.__rekomenSeenCoachmarks = new Set();
            }}

            function ensureStyle() {{
                if (parentDoc.getElementById("rekomen-coachmark-style")) return;
                const style = parentDoc.createElement("style");
                style.id = "rekomen-coachmark-style";
                style.textContent = `
                    #rekomen-coachmark-popup {{
                        position: fixed;
                        z-index: 999999;
                        width: min(360px, calc(100vw - 24px));
                        background: #FFFFFF;
                        border: 1.5px solid #202020;
                        border-top: 4px solid #E62429;
                        border-radius: 6px;
                        box-shadow: 0 12px 30px rgba(21, 21, 21, 0.22);
                        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                        color: #151515;
                        overflow: hidden;
                        animation: rekomenFadeIn 0.16s ease-out;
                    }}
                    @keyframes rekomenFadeIn {{
                        from {{ opacity: 0; transform: translateY(6px); }}
                        to {{ opacity: 1; transform: translateY(0); }}
                    }}
                    #rekomen-coachmark-popup .rc-head {{
                        background: #202020;
                        color: #FFFFFF;
                        padding: 8px 12px;
                        display: flex;
                        align-items: center;
                        justify-content: space-between;
                        gap: 8px;
                    }}
                    #rekomen-coachmark-popup .rc-badge {{
                        font-size: 11px;
                        font-weight: 700;
                        color: #FFFFFF;
                        background: #E62429;
                        padding: 2px 7px;
                        border-radius: 3px;
                        letter-spacing: 0.02em;
                    }}
                    #rekomen-coachmark-popup .rc-close {{
                        background: transparent;
                        border: none;
                        color: #E0E0E0;
                        font-size: 18px;
                        line-height: 1;
                        cursor: pointer;
                        padding: 0 4px;
                    }}
                    #rekomen-coachmark-popup .rc-close:hover {{
                        color: #FFFFFF;
                    }}
                    #rekomen-coachmark-popup .rc-body {{
                        padding: 12px 14px;
                        font-size: 13px;
                        line-height: 1.5;
                        color: #151515;
                    }}
                    #rekomen-coachmark-popup .rc-title {{
                        font-size: 15px;
                        font-weight: 800;
                        color: #151515;
                        margin: 0 0 6px 0;
                    }}
                    #rekomen-coachmark-popup .rc-body code {{
                        background: #F5F5F5;
                        color: #E62429;
                        padding: 1px 4px;
                        border-radius: 3px;
                        font-size: 12px;
                    }}
                    #rekomen-coachmark-popup .rc-foot {{
                        padding: 8px 14px 12px;
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        gap: 8px;
                    }}
                    #rekomen-coachmark-popup .rc-hint {{
                        font-size: 11px;
                        color: #666666;
                    }}
                    #rekomen-coachmark-popup .rc-btn {{
                        background: #E62429;
                        color: #FFFFFF;
                        border: none;
                        border-radius: 4px;
                        padding: 6px 14px;
                        font-size: 12.5px;
                        font-weight: 700;
                        cursor: pointer;
                    }}
                    #rekomen-coachmark-popup .rc-btn:hover {{
                        background: #C81D22;
                    }}
                `;
                parentDoc.head.appendChild(style);
            }}

            function closePopup() {{
                const existing = parentDoc.getElementById("rekomen-coachmark-popup");
                if (existing) existing.remove();
            }}

            function showCoachmark(stepKey, anchorEl) {{
                const seen = parentWin.__rekomenSeenCoachmarks;
                const steps = parentWin.__rekomenOnboardingSteps;
                if (!steps || !steps[stepKey] || seen.has(stepKey)) return;

                seen.add(stepKey);
                ensureStyle();
                closePopup();

                const data = steps[stepKey];
                const popup = parentDoc.createElement("div");
                popup.id = "rekomen-coachmark-popup";
                popup.innerHTML = `
                    <div class="rc-head">
                        <span class="rc-badge">${{data.badge}}</span>
                        <button class="rc-close" type="button" aria-label="Tutup">&times;</button>
                    </div>
                    <div class="rc-body">
                        <div class="rc-title">${{data.title}}</div>
                        <div>${{data.body}}</div>
                    </div>
                    <div class="rc-foot">
                        <span class="rc-hint">Muncul sekali per refresh</span>
                        <button class="rc-btn" type="button">Mengerti</button>
                    </div>
                `;

                parentDoc.body.appendChild(popup);

                const rect = anchorEl.getBoundingClientRect();
                const pRect = popup.getBoundingClientRect();
                const vw = parentWin.innerWidth || parentDoc.documentElement.clientWidth;
                const vh = parentWin.innerHeight || parentDoc.documentElement.clientHeight;

                let top = rect.bottom + 10;
                if (top + pRect.height > vh - 12) {{
                    top = Math.max(12, rect.top - pRect.height - 10);
                }}
                let left = rect.left;
                if (left + pRect.width > vw - 12) {{
                    left = Math.max(12, vw - pRect.width - 12);
                }}
                left = Math.max(12, left);

                popup.style.top = top + "px";
                popup.style.left = left + "px";

                popup.querySelector(".rc-close").addEventListener("click", closePopup);
                popup.querySelector(".rc-btn").addEventListener("click", closePopup);
            }}

            if (!parentWin.__rekomenOnboardingAttached) {{
                parentWin.__rekomenOnboardingAttached = true;

                const handleInteract = function(ev) {{
                    const target = ev.target;
                    if (!target || !target.closest) return;
                    if (target.closest("#rekomen-coachmark-popup")) return;

                    const selectbox = target.closest('[data-testid="stSelectbox"]');
                    if (selectbox) {{
                        const txt = selectbox.innerText || "";
                        if (txt.includes("Pilih Film")) {{
                            showCoachmark("select_movie", selectbox);
                            return;
                        }}
                        if (txt.includes("Pilih ID User")) {{
                            showCoachmark("select_user", selectbox);
                            return;
                        }}
                    }}

                    const expander = target.closest('[data-testid="stExpander"]');
                    if (expander) {{
                        const txt = expander.innerText || "";
                        if (txt.includes("Sinopsis film yang dipilih")) {{
                            showCoachmark("expander_synopsis", expander);
                            return;
                        }}
                    }}

                    const tabBtn = target.closest('button[data-baseweb="tab"]');
                    if (tabBtn) {{
                        const txt = tabBtn.innerText || "";
                        if (txt.includes("Rekomendasi untuk User")) {{
                            showCoachmark("tab_user", tabBtn);
                            return;
                        }}
                        if (txt.includes("Evaluasi Model")) {{
                            showCoachmark("tab_eval", tabBtn);
                            return;
                        }}
                    }}

                    const metricCard = target.closest('[data-testid="stMetric"]');
                    if (metricCard) {{
                        showCoachmark("eval_metrics", metricCard);
                        return;
                    }}

                    const chartImg = target.closest('[data-testid="stImage"]');
                    if (chartImg) {{
                        showCoachmark("eval_chart", chartImg);
                        return;
                    }}

                    const dataFrameEl = target.closest('[data-testid="stDataFrame"]');
                    if (dataFrameEl) {{
                        const activeTab = parentDoc.querySelector('button[data-baseweb="tab"][aria-selected="true"]');
                        if (activeTab && (activeTab.innerText || "").includes("Evaluasi Model")) {{
                            showCoachmark("eval_tuning", dataFrameEl);
                            return;
                        }}
                    }}
                }};

                parentDoc.addEventListener("pointerdown", handleInteract, true);
                parentDoc.addEventListener("keydown", function(ev) {{
                    if (ev.key === "Escape") closePopup();
                }}, true);
            }}
        }})();
        </script>
        """,
        height=0,
    )


def main() -> None:
    st.set_page_config(
        page_title="Sistem Rekomendasi Film",
        page_icon="🎬",
        layout="centered",
    )
    apply_cinema_theme()

    artifacts = load_artifacts()
    movies_df: pd.DataFrame = artifacts["movies_df"]
    eval_results: dict = artifacts["eval_results"]

    st.markdown(
        """
        <div class="cinema-hero">
            <h1 style="color: #FFFFFF !important; margin: 0 0 0.45rem 0; font-size: 1.85rem; font-weight: 800;">
                🎬 Sistem Rekomendasi Film
            </h1>
            <p style="color: #E0E0E0 !important; margin: 0; font-size: 0.96rem; line-height: 1.55;">
                Aplikasi ini membantu Anda menemukan film serupa berdasarkan sinopsis, genre,
                dan kata kunci, serta memprediksi film pilihan sesuai riwayat rating pengguna.
                Seluruh model dilatih mandiri dari dataset film dan dimuat langsung tanpa melatih ulang.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("📖 Panduan & Cara Kerja"):
        show_user_guide(artifacts)

    tab1, tab2, tab3 = st.tabs(
        ["Film Mirip", "Rekomendasi untuk User", "Evaluasi Model"]
    )

    with tab1:
        st.subheader("Cari Film Mirip (Content-Based)")
        st.write(
            "Menampilkan 10 film paling mirip berdasarkan kemiripan sinopsis, genre, "
            "dan keyword menggunakan TF-IDF serta cosine similarity."
        )

        movie_options = movies_df.index.tolist()
        default_idx = 0
        toy_matches = movies_df.index[movies_df["title"] == "Toy Story"].tolist()
        if toy_matches:
            default_idx = int(toy_matches[0])

        selected_idx = st.selectbox(
            "Pilih Film",
            options=movie_options,
            index=default_idx,
            format_func=lambda idx: (
                f"{movies_df.loc[idx, 'title']} "
                f"({', '.join(movies_df.loc[idx, 'genres']) or '-'})"
            ),
        )

        selected_movie = movies_df.loc[selected_idx]
        with st.expander("Sinopsis film yang dipilih", expanded=False):
            st.write(selected_movie["overview"] or "_Tidak ada sinopsis._")

        recs = get_similar_movies_by_index(
            selected_idx, movies_df, artifacts["tfidf_matrix"], top_n=10
        )
        display_recs = recs.copy()
        display_recs["No"] = range(1, len(display_recs) + 1)
        display_recs["Genre"] = display_recs["genres"].apply(
            lambda g: ", ".join(g) if g else "-"
        )
        display_recs["Skor Kemiripan"] = display_recs["score"].map(lambda s: f"{s:.4f}")
        display_recs = display_recs[["No", "title", "Genre", "Skor Kemiripan", "overview"]]
        display_recs.columns = ["No", "Judul Film", "Genre", "Skor Kemiripan", "Sinopsis"]
        st.dataframe(display_recs, width="stretch", hide_index=True)

    with tab2:
        st.subheader("Rekomendasi untuk User (Collaborative)")
        st.write(
            "Memperkirakan rating film yang belum pernah dirating oleh user "
            "menggunakan Matrix Factorization yang dilatih dengan SGD."
        )

        user_ids = sorted(artifacts["user_to_idx"].keys())
        selected_user = st.selectbox("Pilih ID User", options=user_ids, index=0)

        rated_count = len(artifacts["user_rated"].get(selected_user, set()))
        st.info(f"User **{selected_user}** telah memberi rating pada **{rated_count}** film.")

        user_recs = get_user_recommendations(selected_user, artifacts, top_n=10)
        display_user_recs = user_recs.copy()
        display_user_recs["No"] = range(1, len(display_user_recs) + 1)
        display_user_recs["Genre"] = display_user_recs["genres"].apply(
            lambda g: ", ".join(g) if g else "-"
        )
        display_user_recs["Prediksi Rating"] = display_user_recs["pred_rating"].map(
            lambda r: f"{r:.2f}"
        )
        display_user_recs = display_user_recs[
            ["No", "title", "Genre", "Prediksi Rating", "overview"]
        ]
        display_user_recs.columns = [
            "No",
            "Judul Film",
            "Genre",
            "Prediksi Rating",
            "Sinopsis",
        ]
        st.dataframe(display_user_recs, width="stretch", hide_index=True)

    with tab3:
        st.subheader("Evaluasi Model Collaborative Filtering")
        baseline = eval_results["baseline"]
        model_test = eval_results["model_test"]
        best_params = eval_results["best_params"]

        rmse_diff = baseline["rmse"] - model_test["rmse"]
        mae_diff = baseline["mae"] - model_test["mae"]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("RMSE Baseline", f"{baseline['rmse']:.4f}")
        col2.metric(
            "RMSE Model",
            f"{model_test['rmse']:.4f}",
            delta=f"-{rmse_diff:.4f}",
            delta_color="inverse",
        )
        col3.metric("MAE Baseline", f"{baseline['mae']:.4f}")
        col4.metric(
            "MAE Model",
            f"{model_test['mae']:.4f}",
            delta=f"-{mae_diff:.4f}",
            delta_color="inverse",
        )

        st.caption(
            f"Data latih: {eval_results['n_train']:,} rating | "
            f"Data uji: {eval_results['n_test']:,} rating | "
            f"Rata-rata rating latih (baseline): {eval_results['baseline_mean_rating']:.4f} | "
            f"Model terbaik: factors={best_params['n_factors']}, epochs={best_params['n_epochs']}"
        )

        st.markdown("#### Grafik Error per Epoch")
        fig = build_epoch_error_figure(eval_results)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown("#### Hasil Tuning Hyperparameter (Data Validasi)")
        tuning_df = pd.DataFrame(eval_results["tuning_results"])
        tuning_df.columns = ["Jumlah Faktor", "Epoch", "Validasi RMSE", "Validasi MAE"]
        st.dataframe(tuning_df, width="stretch", hide_index=True)

    render_interactive_onboarding(artifacts)


if __name__ == "__main__":
    main()
