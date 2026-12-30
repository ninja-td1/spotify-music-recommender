# spotify-music-recommender
Hybrid Spotify Music Recommendation System using Python, Machine Learning, Audio Features, PCA, and Popularity-Aware Reranking.
# 🎧 Spotify Music Recommender System

An end-to-end **content-based music recommendation system** built on the Spotify Tracks dataset (114,000 raw rows → **89,740 unique tracks** across **114 genres**), featuring a full data science notebook, 9 diagnostic visualizations, multi-model offline evaluation, and an interactive **Streamlit web app**.

![Model Comparison Dashboard](plots/07_model_comparison.png)

## ✨ Highlights

- **Multi-Genre Preservation Fix:** `18.2%` (`16,299`) of unique tracks belong to multiple genres (e.g., *Unholy (feat. Kim Petras)* is tagged as both `dance` and `pop`). Aggregating `all_genres` before deduplicating prevents silently discarding valid labels.
- **Re-Release Deduplication:** Normalized `(track_name, primary_artist)` filtering prevents the same song from being recommended under another album's `track_id` (e.g., *River Flows In You* no longer recommends itself).
- **Audio-Led Hybrid Representation:** Combines `log1p`-compressed, domain-weighted audio features (`70%` similarity energy) with L2-normalized multi-hot genres (`30%` share), plus optional popularity re-ranking and artist diversity filtering.
- **Interactive Web App (`app.py`):**
  - **Single Track Recommender** — search by title/artist, view seed metrics, Spotify links, CSV export, and audio match chart.
  - **Playlist Builder** — multi-seed centroid recommender (2–5 tracks).
  - **Model & EDA Insights** — evaluation table and all 9 high-DPI project plots.

## 📊 Offline Evaluation (`N = 600` seeds, `K = 10`)

| Model | Multi-Genre Hit@10 | Primary Genre@10 | Audio CosSim@10 | Artist Div@10 | Genre Div@10 |
|---|---:|---:|---:|---:|---:|
| `M1_baseline_std_cosine` | 16.82% | 14.73% | **0.9744** | 87.05% | 68.80% |
| `M2_baseline_std_euclid` | 17.25% | 15.02% | 0.9707 | **87.13%** | **69.25%** |
| `M3_skew_ext_cosine` | **19.48%** | **17.25%** | 0.9611 | 85.15% | 65.77% |
| `M4_weighted_audio` | 18.93% | 16.67% | 0.9643 | 85.13% | 66.57% |
| `M5_hybrid_audio_genre`* | **99.98%** | **94.72%** | 0.8989 | 70.95% | 12.12% |

*\*`M5_hybrid_audio_genre` encodes `all_genres` directly in the vector, so high genre hit rate is expected by construction. Popularity re-ranking (`pop_weight = 0.20`) lifts mean recommendation popularity from `33.9` → `49.9` while keeping `0.874` audio cosine similarity.*

## 🖼️ Key Visualizations

| Genre Audio Fingerprints | 2D PCA Audio Space |
|---|---|
| ![Genre Fingerprints](plots/05_genre_audio_fingerprints.png) | ![PCA Audio Space](plots/06_pca_audio_space.png) |

| Feature Correlations | Popularity Re-Ranking Trade-Off |
|---|---|
| ![Correlation Heatmap](plots/03_correlation_heatmap.png) | ![Popularity Trade-Off](plots/09_popularity_reranking_tradeoff.png) |

## 📁 Project Structure

```text
spotify-music-recommender/
├── app.py                              # Interactive Streamlit web app
├── notebookproject.ipynb               # Full executed end-to-end DS notebook
├── spotify_tracks_clean.parquet        # Cleaned catalog (89,740 unique tracks)
├── models/
│   └── recommender_artifacts.joblib    # Fitted scalers, MLB, matrices & eval results
├── plots/                              # 9 saved EDA & evaluation charts
├── requirements.txt                    # Dependencies for local & cloud deploy
├── .gitignore                          # Excludes raw dataset.csv & temp files
└── README.md
```

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🌐 Deploy Free from GitHub (Streamlit Community Cloud)

> Note: GitHub Pages only hosts static HTML/CSS/JS. To host this Python/scikit-learn app live from GitHub for free:

1. Push this repository to **GitHub**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select your repository → Branch `main` → Main file path **`app.py`** → **Deploy**.

## ⚠️ Limitations & Future Work

- **Content-only:** No user listening history or collaborative filtering signals; offline metrics proxy relevance rather than real click/skip behavior.
- **Static snapshot:** `10.4%` of unique tracks (`14.1%` of raw rows) have `popularity == 0`.
- **Next steps:** Deep audio embeddings, approximate nearest neighbors (FAISS/HNSW) for multi-million-track scaling, and FastAPI backend deployment.
