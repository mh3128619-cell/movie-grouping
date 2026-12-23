"""Fitted preprocessing and clustering estimators shared by the notebook and the app."""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClusterMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.mixture import GaussianMixture
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler, normalize

NUM = ["runtime", "year", "budget", "popularity", "vote_count", "vote_average"]
LOGS = ["budget", "popularity", "vote_count"]
W = {"genre": 1.0, "text": 0.5, "num": 0.5, "lang": 0.3}

class MovieFeatures(TransformerMixin, BaseEstimator):
    """Input columns: genre_list, text, original_language + NUM (NaN = unknown)."""
    def _numbers(self, df):
        x = df[NUM].astype(float)
        x[LOGS] = np.log1p(x[LOGS])
        return x
    def fit(self, df, y=None):
        x = self._numbers(df)
        q1, q3 = x.quantile(.25), x.quantile(.75)   # observed values only (NaN ignored)
        self.low_, self.high_ = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
        x = x.clip(self.low_, self.high_, axis=1)
        self.medians_ = x.median()
        self.scaler_ = StandardScaler().fit(x.fillna(self.medians_))
        self.mlb_ = MultiLabelBinarizer().fit(df.genre_list)
        self.tfidf_ = TfidfVectorizer(stop_words="english", max_features=10000, min_df=5)
        self.svd_ = TruncatedSVD(30, random_state=42).fit(self.tfidf_.fit_transform(df.text))
        self.top_lang_ = list(df.original_language.value_counts().index[:8])
        self.ohe_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(self._lang(df))
        self.pca_ = PCA(10, random_state=42).fit(self._stack(df))
        return self
    def _lang(self, df):
        return df.original_language.where(df.original_language.isin(self.top_lang_), "other").to_frame()
    def _stack(self, df):
        x = self._numbers(df).clip(self.low_, self.high_, axis=1).fillna(self.medians_)
        return np.hstack([
            W["genre"] * normalize(self.mlb_.transform(df.genre_list)),
            W["text"] * normalize(self.svd_.transform(self.tfidf_.transform(df.text))),
            W["num"] * self.scaler_.transform(x) / np.sqrt(len(NUM)),
            W["lang"] * self.ohe_.transform(self._lang(df))])
    def transform(self, df):
        return self.pca_.transform(self._stack(df))

class KMedoids(ClusterMixin, BaseEstimator):
    """Alternating k-medoids, Euclidean distance, k-means++-style seeding."""
    def __init__(self, n_clusters=8, max_iter=100): self.n_clusters, self.max_iter = n_clusters, max_iter
    def fit(self, X, y=None):
        rng, D = np.random.RandomState(42), pairwise_distances(X)
        med = [int(D.sum(1).argmin())]
        while len(med) < self.n_clusters:
            p = D[:, med].min(1) ** 2
            med.append(int(rng.choice(len(X), p=p/p.sum())))
        med, self.converged_ = np.array(med), False
        for _ in range(self.max_iter):
            labels, new = D[:, med].argmin(1), med.copy()
            for k in range(self.n_clusters):
                i = np.where(labels == k)[0]
                if len(i): new[k] = i[D[np.ix_(i, i)].sum(1).argmin()]   # empty: keep old medoid
            if np.array_equal(new, med): self.converged_ = True; break
            med = new
        self.cluster_centers_, self.labels_ = X[med], D[:, med].argmin(1)
        return self
    def predict(self, X): return pairwise_distances(X, self.cluster_centers_).argmin(1)

class GMM(ClusterMixin, BaseEstimator):
    def __init__(self, n_components=8, covariance_type="full"):
        self.n_components, self.covariance_type = n_components, covariance_type
    def fit(self, X, y=None):
        self.model_ = GaussianMixture(self.n_components, covariance_type=self.covariance_type, random_state=42).fit(X)
        self.labels_ = self.model_.predict(X); return self
    def predict(self, X): return self.model_.predict(X)

class Inductive(ClusterMixin, BaseEstimator):
    """Adds predict() to Agglomerative/DBSCAN/HDBSCAN: copy the label of the nearest training point."""
    def __init__(self, model=None): self.model = model
    def fit(self, X, y=None):
        self.labels_ = clone(self.model).fit(X).labels_
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(X); return self
    def predict(self, X): return self.labels_[self.nn_.kneighbors(X)[1][:, 0]]

def valid(l):
    s = np.bincount(l[l >= 0]); s = s[s > 0]
    return 5 <= len(s) <= 20 and (l >= 0).mean() >= .8 and s.max() <= .5*len(l)

def held_out_silhouette(pipe, df, y=None):
    Z = pipe[0].transform(df); l = pipe[1].predict(Z)
    return silhouette_score(Z[l >= 0], l[l >= 0]) if valid(l) else -1.0
