# Movie Grouping (Content-Based Clustering)
Data: The Movies Dataset (Rounak Banik, Kaggle), 45,466 rows; 42,142 after cleaning.

For train.py, put movies_metadata.csv (from Kaggle) in data/.
## Run (Python 3.12.3)
    pip install -r requirements.txt
    jupyter notebook movie_clustering_colab.ipynb   # Run All; writes model.joblib
    python train.py                           # same code without Jupyter
    streamlit run app.py
Only load a model.joblib you created or trust. Keep movie_ml.py next to it.

## Method
- Invalid values: budget < 1000 and runtime 0 treated as missing. IQR clipping on observed values (log for budget, popularity, vote_count), then median imputation. Budget is missing in most rows, so it carries little information.
- No class balancing: there are no target classes, and synthetic movies would distort cluster density.
- Features: genres, TF-IDF + SVD (plot and tagline), language, numbers, block weights (design choice), PCA(10).
- Tuning: GridSearchCV, 3-fold, 6,000-movie sample. Pipeline is fitted on training folds; silhouette is measured on the held-out fold. Valid solution: 5-20 clusters, noise <= 20%, largest <= 50%.
- Agglomerative, DBSCAN, HDBSCAN have no predict(); held-out points take the nearest training point's label. This is an approximation.
- Table metrics are from a fit on the whole sample; noise is excluded and reported.

## Selection
HDBSCAN has the top CV silhouette (0.2726) against K-Means (0.2722), a negligible gap. On the whole sample HDBSCAN gives 21 clusters (breaks the limit) and 15% noise.
K-Means (k=6) is chosen: no noise, valid, predicts new movies. Full data: silhouette 0.271, Davies-Bouldin 1.51, seed ARI 0.997.
Clusters overlap; this is a weak-to-moderate structure. Details in clusters.csv.

## Bonus
HDBSCAN is a hierarchical extension of DBSCAN. Bisecting K-Means is a divisive variant of K-Means. Acceptance depends on the course's model list.
