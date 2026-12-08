import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path("model")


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


def main() -> None:
    st.set_page_config(
        page_title="Sistem Rekomendasi Film",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 Sistem Rekomendasi Film")
    st.caption(
        "Content-Based Filtering (TF-IDF + Cosine Similarity) & "
        "Collaborative Filtering (Matrix Factorization SGD)"
    )

    artifacts = load_artifacts()
    movies_df: pd.DataFrame = artifacts["movies_df"]
    eval_results: dict = artifacts["eval_results"]

    tab1, tab2, tab3 = st.tabs(
        ["Film Mirip", "Rekomendasi untuk User", "Evaluasi Model"]
    )

    with tab1:
        st.subheader("Cari Film Mirip (Content-Based Filtering)")
        st.write(
            "Memilih 10 film paling mirip berdasarkan kemiripan sinopsis, genre, "
            "dan keyword menggunakan TF-IDF dan cosine similarity."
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
        st.subheader("Rekomendasi Film untuk User (Collaborative Filtering)")
        st.write(
            "Memprediksi rating film yang belum pernah ditonton/dirating oleh user "
            "menggunakan Matrix Factorization (bias user, bias film, dan faktor laten)."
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
            f"Data latih: {eval_results['n_train']} rating | "
            f"Data uji: {eval_results['n_test']} rating | "
            f"Rata-rata rating latih (baseline): {eval_results['baseline_mean_rating']:.4f} | "
            f"Model terbaik: factors={best_params['n_factors']}, epochs={best_params['n_epochs']}"
        )

        st.markdown("#### Grafik Error per Epoch")
        epoch_img = MODEL_DIR / "epoch_error.png"
        if epoch_img.exists():
            st.image(str(epoch_img), width="stretch")

        st.markdown("#### Hasil Tuning Hyperparameter (Data Validasi)")
        tuning_df = pd.DataFrame(eval_results["tuning_results"])
        tuning_df.columns = ["Jumlah Faktor", "Epoch", "Validasi RMSE", "Validasi MAE"]
        st.dataframe(tuning_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
