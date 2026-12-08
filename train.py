import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42


def parse_names(text: object) -> list[str]:
    """Extract 'name' values from a JSON-like list-of-dicts string."""
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    return [
        str(item["name"]).strip()
        for item in items
        if isinstance(item, dict) and item.get("name")
    ]


def load_and_clean_data(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw CSVs, clean IDs/duplicates/text, and join links, movies, keywords, and ratings."""
    data_path = Path(data_dir)

    movies_raw = pd.read_csv(data_path / "movies_metadata.csv", low_memory=False)
    keywords_raw = pd.read_csv(data_path / "keywords.csv")
    links_raw = pd.read_csv(data_path / "links_small.csv")
    ratings_raw = pd.read_csv(data_path / "ratings_small.csv")

    # 1. Clean movies_metadata: keep valid numeric IDs and drop duplicates
    movies = movies_raw[["id", "title", "overview", "genres"]].copy()
    movies["id"] = pd.to_numeric(movies["id"], errors="coerce")
    movies = movies.dropna(subset=["id"]).copy()
    movies["id"] = movies["id"].astype("int64")
    movies = movies.drop_duplicates(subset=["id"]).copy()
    movies["title"] = movies["title"].fillna("").astype(str)
    movies["overview"] = movies["overview"].fillna("").astype(str)
    movies["genres"] = movies["genres"].apply(parse_names)

    # 2. Clean keywords: keep valid numeric IDs and drop duplicates
    keywords = keywords_raw[["id", "keywords"]].copy()
    keywords["id"] = pd.to_numeric(keywords["id"], errors="coerce")
    keywords = keywords.dropna(subset=["id"]).copy()
    keywords["id"] = keywords["id"].astype("int64")
    keywords = keywords.drop_duplicates(subset=["id"]).copy()
    keywords["keywords"] = keywords["keywords"].apply(parse_names)

    # 3. Clean links_small: drop missing tmdbId/movieId and duplicates
    links = links_raw[["movieId", "tmdbId"]].copy()
    links["movieId"] = pd.to_numeric(links["movieId"], errors="coerce")
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")
    links = links.dropna(subset=["movieId", "tmdbId"]).copy()
    links["movieId"] = links["movieId"].astype("int64")
    links["tmdbId"] = links["tmdbId"].astype("int64")
    links = links.drop_duplicates(subset=["movieId"]).drop_duplicates(subset=["tmdbId"]).copy()

    # 4. Merge: links_small.tmdbId = movies_metadata.id = keywords.id (only movies in links_small)
    movies_clean = links.merge(movies, left_on="tmdbId", right_on="id", how="inner")
    movies_clean = movies_clean.merge(keywords, on="id", how="inner")
    movies_clean = movies_clean.drop_duplicates(subset=["movieId"]).reset_index(drop=True)

    # 5. Connect ratings: ratings_small.movieId = links_small.movieId
    ratings_clean = ratings_raw[["userId", "movieId", "rating", "timestamp"]].copy()
    ratings_clean["userId"] = pd.to_numeric(ratings_clean["userId"], errors="coerce")
    ratings_clean["movieId"] = pd.to_numeric(ratings_clean["movieId"], errors="coerce")
    ratings_clean["rating"] = pd.to_numeric(ratings_clean["rating"], errors="coerce")
    ratings_clean = ratings_clean.dropna(subset=["userId", "movieId", "rating"]).copy()
    ratings_clean["userId"] = ratings_clean["userId"].astype("int64")
    ratings_clean["movieId"] = ratings_clean["movieId"].astype("int64")
    ratings_clean = ratings_clean[ratings_clean["movieId"].isin(movies_clean["movieId"])].copy()
    ratings_clean = ratings_clean.drop_duplicates(subset=["userId", "movieId"]).reset_index(drop=True)

    return movies_clean, ratings_clean


def build_content_soup(movies_df: pd.DataFrame) -> pd.Series:
    """Combine overview, genres, and keywords into a single text per movie."""
    genres_text = movies_df["genres"].apply(lambda items: " ".join(items))
    keywords_text = movies_df["keywords"].apply(lambda items: " ".join(items))
    return (
        movies_df["overview"].fillna("")
        + " "
        + genres_text
        + " "
        + keywords_text
    ).str.strip()


def build_tfidf_matrix(movies_df: pd.DataFrame):
    """Build TF-IDF vectorizer and feature matrix from movie content text."""
    soup = build_content_soup(movies_df)
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(soup)
    return vectorizer, tfidf_matrix


def get_similar_movies(
    title: str,
    movies_df: pd.DataFrame,
    tfidf_matrix,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top_n most similar movies based on cosine similarity of TF-IDF vectors."""
    matches = movies_df.index[movies_df["title"].str.lower() == title.strip().lower()]
    if len(matches) == 0:
        raise ValueError(f"Film '{title}' tidak ditemukan di dataset.")

    idx = int(matches[0])
    scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    scores[idx] = -1.0  # exclude the query movie itself

    top_indices = scores.argsort()[::-1][:top_n]
    result = movies_df.iloc[top_indices][["movieId", "title", "genres"]].copy()
    result["score"] = scores[top_indices]
    return result.reset_index(drop=True)


class MatrixFactorizationSGD:
    """Matrix factorization with user/item biases and latent factors trained via SGD."""

    def __init__(
        self,
        n_factors: int = 20,
        lr: float = 0.01,
        reg: float = 0.05,
        n_epochs: int = 20,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.seed = seed

        self.global_mean: float = 0.0
        self.user_to_idx: dict[int, int] = {}
        self.item_to_idx: dict[int, int] = {}
        self.idx_to_item: dict[int, int] = {}
        self.user_bias: np.ndarray = np.array([], dtype=np.float64)
        self.item_bias: np.ndarray = np.array([], dtype=np.float64)
        self.P: np.ndarray = np.empty((0, n_factors), dtype=np.float64)
        self.Q: np.ndarray = np.empty((0, n_factors), dtype=np.float64)
        self.train_rmse_history: list[float] = []
        self.val_rmse_history: list[float] = []
        self.val_mae_history: list[float] = []

    def fit(
        self,
        train_ratings: pd.DataFrame,
        val_ratings: pd.DataFrame | None = None,
    ) -> "MatrixFactorizationSGD":
        """Fit biases and latent factors using only training ratings."""
        rng = np.random.default_rng(self.seed)

        unique_users = sorted(train_ratings["userId"].unique().tolist())
        unique_items = sorted(train_ratings["movieId"].unique().tolist())

        self.user_to_idx = {int(u): idx for idx, u in enumerate(unique_users)}
        self.item_to_idx = {int(m): idx for idx, m in enumerate(unique_items)}
        self.idx_to_item = {idx: int(m) for idx, m in enumerate(unique_items)}

        n_users = len(unique_users)
        n_items = len(unique_items)

        self.global_mean = float(train_ratings["rating"].mean())
        self.user_bias = np.zeros(n_users, dtype=np.float64)
        self.item_bias = np.zeros(n_items, dtype=np.float64)
        self.P = rng.normal(0.0, 0.1, size=(n_users, self.n_factors))
        self.Q = rng.normal(0.0, 0.1, size=(n_items, self.n_factors))

        u_indices = train_ratings["userId"].map(self.user_to_idx).to_numpy(dtype=np.int64)
        i_indices = train_ratings["movieId"].map(self.item_to_idx).to_numpy(dtype=np.int64)
        ratings = train_ratings["rating"].to_numpy(dtype=np.float64)
        n_samples = len(ratings)

        self.train_rmse_history = []
        self.val_rmse_history = []
        self.val_mae_history = []
        for _ in range(self.n_epochs):
            order = rng.permutation(n_samples)
            sq_err = 0.0
            for idx in order:
                u = u_indices[idx]
                i = i_indices[idx]
                r = ratings[idx]

                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + float(np.dot(self.P[u], self.Q[i]))
                )
                err = r - pred
                sq_err += err * err

                self.user_bias[u] += self.lr * (err - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (err - self.reg * self.item_bias[i])

                p_u = self.P[u].copy()
                q_i = self.Q[i].copy()
                self.P[u] += self.lr * (err * q_i - self.reg * p_u)
                self.Q[i] += self.lr * (err * p_u - self.reg * q_i)

            self.train_rmse_history.append(float(np.sqrt(sq_err / n_samples)))

            if val_ratings is not None:
                val_preds = self.predict_batch(val_ratings, clip=True)
                y_val = val_ratings["rating"].to_numpy(dtype=np.float64)
                self.val_rmse_history.append(float(root_mean_squared_error(y_val, val_preds)))
                self.val_mae_history.append(float(mean_absolute_error(y_val, val_preds)))

        return self

    def predict_one(self, user_id: int, movie_id: int, clip: bool = True) -> float:
        """Predict rating for a single (user_id, movie_id) pair."""
        pred = self.global_mean
        u_idx = self.user_to_idx.get(int(user_id))
        i_idx = self.item_to_idx.get(int(movie_id))

        if u_idx is not None:
            pred += float(self.user_bias[u_idx])
        if i_idx is not None:
            pred += float(self.item_bias[i_idx])
        if u_idx is not None and i_idx is not None:
            pred += float(np.dot(self.P[u_idx], self.Q[i_idx]))

        if clip:
            pred = float(np.clip(pred, 0.5, 5.0))
        return pred

    def predict_batch(self, df: pd.DataFrame, clip: bool = True) -> np.ndarray:
        """Predict ratings for all rows in a DataFrame with userId and movieId."""
        preds = np.full(len(df), self.global_mean, dtype=np.float64)
        u_mapped = df["userId"].map(self.user_to_idx)
        i_mapped = df["movieId"].map(self.item_to_idx)

        valid_u = u_mapped.notna().to_numpy()
        valid_i = i_mapped.notna().to_numpy()
        both = valid_u & valid_i

        if valid_u.any():
            u_idx = u_mapped[valid_u].to_numpy(dtype=np.int64)
            preds[valid_u] += self.user_bias[u_idx]
        if valid_i.any():
            i_idx = i_mapped[valid_i].to_numpy(dtype=np.int64)
            preds[valid_i] += self.item_bias[i_idx]
        if both.any():
            u_idx_both = u_mapped[both].to_numpy(dtype=np.int64)
            i_idx_both = i_mapped[both].to_numpy(dtype=np.int64)
            preds[both] += np.sum(self.P[u_idx_both] * self.Q[i_idx_both], axis=1)

        if clip:
            preds = np.clip(preds, 0.5, 5.0)
        return preds

    def save(self, model_dir: str | Path = "model") -> None:
        """Save trained weights and ID mappings into model_dir."""
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            out_dir / "collab_model.npz",
            global_mean=np.array([self.global_mean], dtype=np.float64),
            user_bias=self.user_bias,
            item_bias=self.item_bias,
            P=self.P,
            Q=self.Q,
        )
        meta = {
            "n_factors": self.n_factors,
            "lr": self.lr,
            "reg": self.reg,
            "n_epochs": self.n_epochs,
            "seed": self.seed,
            "user_to_idx": {str(k): v for k, v in self.user_to_idx.items()},
            "item_to_idx": {str(k): v for k, v in self.item_to_idx.items()},
            "train_rmse_history": self.train_rmse_history,
        }
        (out_dir / "collab_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )


def split_ratings(
    ratings_df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train and test sets with a fixed random seed."""
    train_df, test_df = train_test_split(
        ratings_df, test_size=test_size, random_state=seed
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE and MAE for predicted ratings."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def tune_hyperparameters(
    train_ratings: pd.DataFrame,
    factor_candidates: list[int] | None = None,
    epoch_checkpoints: list[int] | None = None,
    lr: float = 0.01,
    reg: float = 0.05,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, int | float], list[dict[str, int | float]], dict[int, list[float]]]:
    """Tune n_factors and n_epochs using a validation split taken strictly from train_ratings."""
    if factor_candidates is None:
        factor_candidates = [10, 20, 40]
    if epoch_checkpoints is None:
        epoch_checkpoints = [15, 25, 35]

    max_epochs = max(epoch_checkpoints)
    sub_train, val_df = split_ratings(train_ratings, test_size=0.15, seed=seed)

    tuning_results: list[dict[str, int | float]] = []
    val_curves: dict[int, list[float]] = {}

    for n_factors in factor_candidates:
        model = MatrixFactorizationSGD(
            n_factors=n_factors, lr=lr, reg=reg, n_epochs=max_epochs, seed=seed
        )
        model.fit(sub_train, val_ratings=val_df)
        val_curves[n_factors] = model.val_rmse_history

        for ep in epoch_checkpoints:
            tuning_results.append(
                {
                    "n_factors": n_factors,
                    "n_epochs": ep,
                    "val_rmse": model.val_rmse_history[ep - 1],
                    "val_mae": model.val_mae_history[ep - 1],
                }
            )

    best_config = min(tuning_results, key=lambda row: float(row["val_rmse"]))
    return best_config, tuning_results, val_curves


def save_evaluation_artifacts(
    eval_results: dict,
    val_curves: dict[int, list[float]],
    train_rmse_history: list[float],
    model_dir: str | Path = "model",
) -> None:
    """Save evaluation JSON results and epoch error plot to model_dir."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "eval_results.json").write_text(
        json.dumps(eval_results, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for n_factors, curve in val_curves.items():
        epochs = range(1, len(curve) + 1)
        axes[0].plot(epochs, curve, marker="o", markersize=3, label=f"factors={n_factors}")
    axes[0].set_title("Validasi RMSE per Epoch (Data Validasi)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("RMSE")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    final_epochs = range(1, len(train_rmse_history) + 1)
    axes[1].plot(final_epochs, train_rmse_history, marker="o", markersize=3, color="tab:green")
    axes[1].set_title("RMSE Latih per Epoch (Model Final)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "epoch_error.png", dpi=150)
    plt.close(fig)


def save_serving_artifacts(
    movies_df: pd.DataFrame,
    tfidf_matrix,
    ratings_df: pd.DataFrame,
    model_dir: str | Path = "model",
) -> None:
    """Save movie metadata, TF-IDF matrix, and user rating history so app.py needs no raw data/."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(out_dir / "tfidf_matrix.npz", tfidf_matrix)

    movies_records = movies_df[["movieId", "title", "genres", "overview"]].to_dict(
        orient="records"
    )
    (out_dir / "movies_meta.json").write_text(
        json.dumps(movies_records, ensure_ascii=False), encoding="utf-8"
    )

    user_rated = {
        str(int(uid)): [int(mid) for mid in grp["movieId"].tolist()]
        for uid, grp in ratings_df.groupby("userId")
    }
    (out_dir / "user_rated_movies.json").write_text(
        json.dumps(user_rated), encoding="utf-8"
    )


def main() -> None:
    movies_clean, ratings_clean = load_and_clean_data("data")

    num_movies = movies_clean["movieId"].nunique()
    num_users = ratings_clean["userId"].nunique()
    num_ratings = len(ratings_clean)

    print("=== Hasil Pembersihan Data ===")
    print(f"Jumlah film   : {num_movies}")
    print(f"Jumlah user   : {num_users}")
    print(f"Jumlah rating : {num_ratings}")

    _, tfidf_matrix = build_tfidf_matrix(movies_clean)
    print(f"\n=== Model Content-Based (TF-IDF) ===")
    print(f"Ukuran matriks TF-IDF: {tfidf_matrix.shape}")

    sample_titles = ["Toy Story", "The Dark Knight", "Inception"]
    for title in sample_titles:
        print(f"\nTop 10 film mirip '{title}':")
        recs = get_similar_movies(title, movies_clean, tfidf_matrix, top_n=10)
        for rank, row in recs.iterrows():
            genres_str = ", ".join(row["genres"]) if row["genres"] else "-"
            print(f"  {rank + 1:2d}. {row['title']} ({genres_str}) - skor: {row['score']:.4f}")

    train_ratings, test_ratings = split_ratings(ratings_clean, test_size=0.2, seed=RANDOM_SEED)
    print(f"\n=== Tuning Hyperparameter (Data Validasi dari Data Latih) ===")
    print(f"Data latih: {len(train_ratings)} rating | Data uji: {len(test_ratings)} rating")

    best_config, tuning_results, val_curves = tune_hyperparameters(
        train_ratings,
        factor_candidates=[10, 20, 40],
        epoch_checkpoints=[15, 25, 35],
        lr=0.01,
        reg=0.05,
        seed=RANDOM_SEED,
    )
    for row in tuning_results:
        print(
            f"  factors={row['n_factors']:2d}, epochs={row['n_epochs']:2d} "
            f"-> val_RMSE={row['val_rmse']:.4f}, val_MAE={row['val_mae']:.4f}"
        )
    print(
        f"Konfigurasi terbaik: factors={best_config['n_factors']}, "
        f"epochs={best_config['n_epochs']} (val_RMSE={best_config['val_rmse']:.4f})"
    )

    mf_model = MatrixFactorizationSGD(
        n_factors=int(best_config["n_factors"]),
        lr=0.01,
        reg=0.05,
        n_epochs=int(best_config["n_epochs"]),
        seed=RANDOM_SEED,
    )
    mf_model.fit(train_ratings)
    mf_model.save("model")

    y_test = test_ratings["rating"].to_numpy(dtype=np.float64)
    baseline_pred = np.full(len(test_ratings), float(train_ratings["rating"].mean()), dtype=np.float64)
    model_pred = mf_model.predict_batch(test_ratings, clip=True)

    baseline_metrics = evaluate_predictions(y_test, baseline_pred)
    model_metrics = evaluate_predictions(y_test, model_pred)

    print("\n=== Evaluasi pada Data Uji (20%) ===")
    print(
        f"Baseline (Rata-rata latih = {train_ratings['rating'].mean():.4f}) "
        f"-> RMSE: {baseline_metrics['rmse']:.4f} | MAE: {baseline_metrics['mae']:.4f}"
    )
    print(
        f"Matrix Factorization SGD (factors={mf_model.n_factors}, epochs={mf_model.n_epochs}) "
        f"-> RMSE: {model_metrics['rmse']:.4f} | MAE: {model_metrics['mae']:.4f}"
    )

    eval_results = {
        "n_train": int(len(train_ratings)),
        "n_test": int(len(test_ratings)),
        "baseline_mean_rating": float(train_ratings["rating"].mean()),
        "baseline": baseline_metrics,
        "model_test": model_metrics,
        "best_params": {
            "n_factors": int(best_config["n_factors"]),
            "n_epochs": int(best_config["n_epochs"]),
            "lr": 0.01,
            "reg": 0.05,
        },
        "tuning_results": tuning_results,
        "val_curves": {str(k): v for k, v in val_curves.items()},
        "train_rmse_history": mf_model.train_rmse_history,
    }
    save_evaluation_artifacts(eval_results, val_curves, mf_model.train_rmse_history, "model")
    save_serving_artifacts(movies_clean, tfidf_matrix, ratings_clean, "model")
    print("Hasil evaluasi, grafik, dan artefak aplikasi disimpan ke folder 'model/'.")


if __name__ == "__main__":
    main()
