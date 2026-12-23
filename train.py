# %% Imports
import ast, warnings, tempfile, joblib, sklearn, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, BisectingKMeans, HDBSCAN
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.base import clone
from movie_ml import *
warnings.filterwarnings("ignore")

# %% Load
df = pd.read_csv("data/movies_metadata.csv", low_memory=False)
print(df.shape); print(df.isna().sum())

# %% Cleaning: bad rows, duplicates, missing values
df["id"] = pd.to_numeric(df["id"], errors="coerce")
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
for c in ["budget", "popularity", "runtime", "vote_average", "vote_count"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
n = len(df)
df = df.dropna(subset=["id", "title"]).drop_duplicates().drop_duplicates("id").drop_duplicates(["title", "release_date"])
print("removed duplicates/bad rows:", n - len(df))
names = lambda s: [d["name"] for d in ast.literal_eval(s)] if isinstance(s, str) and s.startswith("[") else []
df["genre_list"] = df["genres"].apply(names)
df["overview"] = df["overview"].fillna("").replace({"No overview found.": "", "No overview": ""})
df = df[(df.overview.str.len() > 20) & (df.genre_list.str.len() > 0)].reset_index(drop=True)
df["text"] = df.overview + " " + df.tagline.fillna("")
df["year"] = df.release_date.dt.year
df.loc[df.budget < 1000, "budget"] = np.nan    # 0 or implausible amounts = unknown
df.loc[df.runtime <= 0, "runtime"] = np.nan
df.loc[df.popularity < 0, "popularity"] = np.nan
df["original_language"] = df["original_language"].fillna("other")
df.loc[df.vote_count.fillna(0) == 0, "vote_average"] = np.nan
num = ["runtime", "year", "budget", "popularity", "vote_count", "vote_average"]
print("clean shape:", df.shape)

# %% Outliers, encoding, scaling (fitted inside MovieFeatures)
# log + IQR clipping on observed values, then median imputation. No class balancing: there are no target classes.
feat = MovieFeatures().fit(df)
raw = feat._numbers(df)
print(pd.DataFrame({"low": feat.low_, "high": feat.high_, "clipped": ((raw < feat.low_) | (raw > feat.high_)).sum(), "missing": raw.isna().sum()}))
df.genre_list.explode().value_counts().plot.bar(figsize=(10, 4), title="Genre distribution")
plt.tight_layout(); plt.savefig("genres.png"); plt.show()

# %% GridSearchCV: fit on 2 folds, score silhouette on the held-out fold
# Preprocessing is inside the Pipeline, so it is fitted on the training folds only.
sample = df.sample(6000, random_state=42).reset_index(drop=True)
cv = KFold(3, shuffle=True, random_state=42)
K = [6, 8, 10, 12, 15]
grids = {
 "K-Means": (KMeans(random_state=42), {"n_clusters": K, "n_init": [5, 10]}),
 "K-Medoids": (KMedoids(), {"n_clusters": K}),
 "Agglomerative": (Inductive(AgglomerativeClustering()), {"model__n_clusters": K, "model__linkage": ["ward", "average", "complete"]}),
 "DBSCAN": (Inductive(DBSCAN()), {"model__eps": [.25, .3, .35, .4, .5], "model__min_samples": [5, 10, 20]}),
 "GMM": (GMM(), {"n_components": K, "covariance_type": ["full", "diag"]}),
 "Bisecting K-Means": (BisectingKMeans(random_state=42), {"n_clusters": K, "bisecting_strategy": ["biggest_inertia", "largest_cluster"]}),
 "HDBSCAN": (Inductive(HDBSCAN()), {"model__min_cluster_size": [15, 30, 60], "model__min_samples": [1, 5, 15]})}
rows, params, cache = [], {}, tempfile.mkdtemp()
for name, (est, grid) in grids.items():
    pipe = Pipeline([("features", MovieFeatures()), ("model", est)], memory=cache)
    gs = GridSearchCV(pipe, {"model__" + k: v for k, v in grid.items()}, scoring=held_out_silhouette, cv=cv, refit=False).fit(sample)
    r, i = gs.cv_results_, gs.best_index_
    params[name] = {k.replace("model__", "", 1): v for k, v in gs.best_params_.items()}
    # descriptive metrics: tuned model fitted on the whole sample
    Z = MovieFeatures().fit_transform(sample)
    l = clone(est).set_params(**params[name]).fit(Z).labels_; m = l >= 0
    rows.append({"model": name, "cv_silhouette": r["mean_test_score"][i], "cv_std": r["std_test_score"][i],
        "valid": valid(l), "clusters": len(set(l[m])), "noise": 1 - m.mean(),
        "silhouette": silhouette_score(Z[m], l[m]), "davies_bouldin": davies_bouldin_score(Z[m], l[m]),
        "calinski": calinski_harabasz_score(Z[m], l[m]), "params": params[name]})
    pd.DataFrame(gs.cv_results_).to_csv(f"grid_{name.replace(' ', '_')}.csv", index=False)
    print(rows[-1], flush=True)
res = pd.DataFrame(rows).sort_values("cv_silhouette", ascending=False)
res.to_csv("results.csv", index=False); print(res.round(3).to_string(index=False))

# %% Final model: tuned K-Means refitted on all movies
final = Pipeline([("features", MovieFeatures()), ("model", KMeans(random_state=42, **params["K-Means"]))]).fit(df)
Z = final[0].transform(df); df["cluster"] = final[1].labels_
full = {"silhouette": float(silhouette_score(Z, df.cluster, sample_size=10000, random_state=42)),
        "davies_bouldin": float(davies_bouldin_score(Z, df.cluster)),
        "seed_stability_ARI": float(np.mean([adjusted_rand_score(df.cluster, KMeans(random_state=s, **params["K-Means"]).fit_predict(Z)) for s in (1, 2, 3)]))}
print("Best CV model:", res.iloc[0]["model"], "| final K-Means:", params["K-Means"], full)

# %% Cluster interpretation
terms = final[0].tfidf_.get_feature_names_out(); T = final[0].tfidf_.transform(df.text); overall = np.asarray(T.mean(0)).ravel()
base = df.genre_list.explode().value_counts() / len(df)
info = {}
for k, g in df.groupby("cluster"):
    share = g.genre_list.explode().value_counts() / len(g)
    top = share.head(3)
    words = list(terms[(np.asarray(T[g.index].mean(0)).ravel() - overall).argsort()[::-1][:8]])
    movies = list(g.nlargest(5, "vote_count").title)
    desc = ", ".join(f"{n} {v:.0%} (all movies {base[n]:.0%})" for n, v in top.items())
    label = f"Mostly {' / '.join(top.index[:2])}, median year {int(g.year.median())}"
    info[k] = dict(size=len(g), label=label, genres=desc, keywords=words, movies=movies)
    print(k, info[k])
pd.DataFrame(info).T.to_csv("clusters.csv")
i = np.random.RandomState(42).choice(len(Z), 6000, replace=False)
plt.scatter(*Z[i, :2].T, c=df.cluster.values[i], s=3, cmap="tab10"); plt.title("Clusters (PCA 1-2)"); plt.savefig("clusters.png"); plt.show()

# %% Save the fitted pipeline and metadata
joblib.dump(dict(pipeline=final, info=info, Z=Z.astype("float32"), sklearn_version=sklearn.__version__,
    movies=df[["title", "year", "cluster", "genre_list", "overview", "original_language"] + [c for c in NUM if c != "year"]]),
    "model.joblib", compress=3)
