"""Clustering of the segments, as in the article (notebook 03_clustering).

The pipeline, step by step or all at once with `cluster_segments`:

1. `detect_outliers`: segments far from the others (robust z-scores above 35),
   which may prevent the Gaussian mixture from converging, and the neighbours
   of putative wet-dog shakes.
2. `fit_scaler` and `fit_pca`: z-scores and PCA (30 components), fitted on the
   other segments.
3. `fit_gmm`: Gaussian mixture with 48 components and full covariance
   matrices, fitted on their PCA scores.
4. `umap_embedding`: 2D UMAP embedding of the z-scored features, supervised by
   the clusters with a tiny weight, to look at them.

A mixture of 48 Gaussians in 30 dimensions has many solutions: two fits with
different seeds, or with different versions of scikit-learn, agree with an
adjusted Rand index of about 0.5-0.6. To use the clusters of the article,
rebuild its mixture from the probabilities of its summary table with
`gmm_from_probabilities` (or `article_gmm`), then assign segments to it, new
ones included: `ArticleModel` and `assign_to_article` do it for the segments
of new recordings.

The R implementation (DISSeCT-imu-R) has the same functions.
"""
import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler

__all__ = [
    "N_CLUSTERS",
    "N_COMPONENTS",
    "OUTLIER_THRESHOLD",
    "ArticleModel",
    "article_gmm",
    "assign_to_article",
    "cluster_columns",
    "cluster_segments",
    "detect_outliers",
    "fit_gmm",
    "fit_pca",
    "fit_scaler",
    "gmm_from_probabilities",
    "mean_head_angles",
    "predict_clusters",
    "umap_embedding",
]

N_COMPONENTS = 30       # dimension of the PCA (FactoMineR's estim_ncp)
N_CLUSTERS = 48         # number of clusters (BIC)
OUTLIER_THRESHOLD = 35  # in interquartile ranges from the median
PCA_SEED = 42
GMM_SEED = 48
UMAP_SEED = 45


def _numeric(features):
    """The numeric columns of a feature table (e.g. without window_id)."""
    if isinstance(features, pd.DataFrame):
        return features.select_dtypes("number")
    return pd.DataFrame(np.asarray(features, dtype=float))


def detect_outliers(features, threshold=OUTLIER_THRESHOLD, wet_dog_shakes=True):
    """Flag the segments that may prevent the mixture from converging.

    A segment is an outlier if at least one of its features is further than
    `threshold` interquartile ranges from the median (scikit-learn's
    RobustScaler). With `wet_dog_shakes`, the putative wet-dog shakes
    (outliers with gyr_norm_mean > 600, gyr_energy > 20000 and duration < 1)
    also exclude the segments just before and after them.

    Inputs
    ------
    features: DataFrame, shape=(n_segments, n_features)
        The features of the segments; non-numeric columns are ignored.

    Returns
    -------
    is_outlier: boolean array, shape=(n_segments,)
    """
    X = _numeric(features)
    is_outlier = np.any(np.abs(RobustScaler().fit_transform(X.values)) > threshold, axis=1)
    if wet_dog_shakes:
        missing = {"gyr_norm_mean", "gyr_energy", "duration"} - set(X.columns)
        if missing:
            raise ValueError(f"Missing columns for the wet-dog shakes: {sorted(missing)}")
        wds = (is_outlier & (X.gyr_norm_mean.values > 600) & (X.gyr_energy.values > 20000)
               & (X.duration.values < 1))
        is_outlier = is_outlier | np.append(False, wds[:-1]) | np.append(wds[1:], False)
    return is_outlier


def fit_scaler(features, subset=None):
    """StandardScaler (z-scores) fitted on a subset of the segments."""
    X = _numeric(features)
    return StandardScaler().fit(X if subset is None else X[np.asarray(subset)])


def fit_pca(Z, n_components=N_COMPONENTS, subset=None, random_state=PCA_SEED):
    """PCA fitted on a subset of the rows (e.g. the z-scores of the non-outliers)."""
    Z = np.asarray(Z)
    return PCA(n_components=n_components, random_state=random_state).fit(
        Z if subset is None else Z[np.asarray(subset)])


def fit_gmm(scores, n_clusters=N_CLUSTERS, random_state=GMM_SEED):
    """Gaussian mixture with full covariance matrices, as in the article.

    Different seeds (or versions of scikit-learn) give different partitions:
    see the module's docstring.
    """
    return GaussianMixture(n_components=n_clusters, covariance_type="full",
                           random_state=random_state).fit(scores)


def gmm_from_probabilities(scores, P, reg_covar=1e-6):
    """The Gaussian mixture whose responsibilities are `P` (one M-step).

    For example the probabilities of the article's summary table (columns
    "00" to "47"), with the PCA scores of the same segments: this rebuilds
    the mixture of the article, to assign segments to its clusters.

    Inputs
    ------
    scores: array, shape=(n_segments, n_dims)
        PCA scores of the segments (non-outliers).
    P: array or DataFrame, shape=(n_segments, n_clusters)
        Probability that each segment belongs to each cluster.
    reg_covar: float (default: 1e-6)
        Added to the diagonal of the covariances, as in GaussianMixture.

    Returns
    -------
    gmm: sklearn.mixture.GaussianMixture, with the rebuilt parameters
        (predict, predict_proba, ... work as after a fit).
    """
    X = np.asarray(scores, dtype=float)
    resp = np.asarray(P, dtype=float)
    if resp.shape[0] != X.shape[0]:
        raise ValueError("P must have one row per row of scores.")
    n, d = X.shape
    k = resp.shape[1]
    nk = resp.sum(axis=0) + 10 * np.finfo(float).eps
    means = resp.T @ X / nk[:, None]
    covariances = np.empty((k, d, d))
    precisions_cholesky = np.empty((k, d, d))
    for j in range(k):
        diff = X - means[j]
        covariances[j] = (resp[:, j] * diff.T) @ diff / nk[j]
        covariances[j].flat[:: d + 1] += reg_covar
        cov_chol = linalg.cholesky(covariances[j], lower=True)
        precisions_cholesky[j] = linalg.solve_triangular(cov_chol, np.eye(d), lower=True).T
    gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=reg_covar)
    gmm.weights_ = nk / n
    gmm.means_ = means
    gmm.covariances_ = covariances
    gmm.precisions_cholesky_ = precisions_cholesky
    gmm.precisions_ = np.einsum("kij,klj->kil", precisions_cholesky, precisions_cholesky)
    gmm.converged_ = True
    gmm.n_iter_ = 0
    gmm.lower_bound_ = np.nan
    gmm.n_features_in_ = d
    return gmm


def cluster_columns(n_clusters=N_CLUSTERS):
    """Names of the probability columns of a summary table: "00", "01", ..."""
    return [f"{c:02d}" for c in range(n_clusters)]


def article_gmm(scores, summary_table):
    """The mixture of the article, rebuilt from its summary table.

    Inputs
    ------
    scores: array, shape=(n_segments, n_dims)
        PCA scores of the segments of the summary table, in the same order
        (outliers included; they are left out here).
    summary_table: DataFrame
        data/summary_table.parquet: probabilities "00" to "47" and is_outlier.
    """
    ok = ~summary_table.is_outlier.values
    columns = [c for c in summary_table.columns if c.isdigit()]
    return gmm_from_probabilities(np.asarray(scores)[ok], summary_table.loc[ok, columns].values)


def predict_clusters(gmm, scores, is_outlier=None):
    """Probabilities (DataFrame "00", "01", ...) and clusters (-1 for outliers)."""
    P = gmm.predict_proba(scores)
    cluster = P.argmax(axis=1)
    if is_outlier is not None:
        cluster = np.where(is_outlier, -1, cluster)
    return pd.DataFrame(P, columns=cluster_columns(P.shape[1])), cluster


def umap_embedding(Z, cluster=None, n_neighbors=8, min_dist=1e-3, target_weight=1e-9,
                   random_state=UMAP_SEED, **kwargs):
    """2D UMAP embedding, supervised by the clusters with a tiny weight.

    As in the article (umap-learn, with the layout of version 0.5). Outliers
    (cluster -1) are unlabelled. The layout is random: different versions of
    umap-learn give different layouts with the same neighbourhoods.

    Returns
    -------
    DataFrame with columns umap1 and umap2.
    """
    import umap  # slow to import: only when needed

    u = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, target_weight=target_weight,
                  random_state=random_state, n_components=2, n_jobs=1,
                  compatibility_layout=True, **kwargs)
    embedding = u.fit_transform(np.asarray(Z), y=None if cluster is None else np.asarray(cluster))
    return pd.DataFrame(embedding, columns=["umap1", "umap2"])


def cluster_segments(features, n_components=N_COMPONENTS, n_clusters=N_CLUSTERS,
                     threshold=OUTLIER_THRESHOLD, random_state=GMM_SEED, gmm=None,
                     compute_umap=True):
    """The clustering pipeline of the article (notebook 03_clustering).

    Outliers, z-scores and PCA fitted on the other segments, Gaussian mixture
    fitted on their PCA scores (or `gmm`, e.g. from `article_gmm`), and
    optionally the UMAP embedding. About 1.5 minutes for the 44,322 segments
    of the article, plus about 1 minute for the UMAP.

    Inputs
    ------
    features: DataFrame, shape=(n_segments, n_features)
        The features of the segments (e.g. data/features.parquet); its index
        is kept.

    Returns
    -------
    dict with
        summary: DataFrame laid out as the article's summary table: the
            probability of each cluster ("00", "01", ...), is_outlier, cluster
            (from 0, -1 for outliers) and, with compute_umap, umap1 and umap2.
        scaler, pca, gmm: the fitted steps.
        scores: PCA scores of all the segments, shape=(n_segments, n_components).
    """
    X = _numeric(features)
    is_outlier = detect_outliers(X, threshold=threshold)
    scaler = fit_scaler(X, subset=~is_outlier)
    Z = scaler.transform(X)
    pca = fit_pca(Z, n_components=n_components, subset=~is_outlier)
    scores = pca.transform(Z)
    if gmm is None:
        gmm = fit_gmm(scores[~is_outlier], n_clusters=n_clusters, random_state=random_state)
    P, cluster = predict_clusters(gmm, scores, is_outlier)
    summary = P.assign(is_outlier=is_outlier, cluster=cluster)
    if compute_umap:
        summary = summary.join(umap_embedding(Z, cluster))
    summary.index = features.index
    return {"summary": summary, "scaler": scaler, "pca": pca, "gmm": gmm, "scores": scores}


def mean_head_angles(features):
    """Roll and pitch (degrees) of the mean gravitational acceleration of each segment.

    From the features attitude_mux, attitude_muy and attitude_muz.

    Returns
    -------
    DataFrame with columns mu_roll and mu_pitch.
    """
    x, y, z = features.attitude_mux, features.attitude_muy, features.attitude_muz
    return pd.DataFrame({"mu_roll": -np.degrees(np.arctan2(y, z)),
                         "mu_pitch": -np.degrees(np.arctan2(-x, np.sqrt(y**2 + z**2)))},
                        index=features.index)


class ArticleModel:
    """The clustering of the article, to put new segments in its clusters.

    The scaler and the PCA are fitted on the article's features (without its
    outliers), as in notebook 03, and its mixture is rebuilt from the
    probabilities of its summary table (`article_gmm`). With `columns`, only
    these features are used (for instance without the 6 heading features,
    for recordings without quaternions): the scaler, the PCA and the mixture
    are then rebuilt in that space. On the article's own segments, the
    rebuilt mixture gives back 99.2% of the clusters with the 240 features,
    98.3% without the heading.

    Parameters
    ----------
    features, summary_table: DataFrames of the example data
        (data/features.parquet and data/summary_table.parquet).
    columns: list of str or None
        The features to use; None for all.
    """

    def __init__(self, features, summary_table, columns=None):
        features = _numeric(features)
        if columns is not None:
            wanted = set(columns)
            features = features[[c for c in features.columns if c in wanted]]
        self.features = features
        ok = ~summary_table.is_outlier.values
        self.scaler = fit_scaler(features, subset=ok)
        Z = self.scaler.transform(features)
        self.pca = fit_pca(Z, n_components=N_COMPONENTS, subset=ok)
        self.gmm = article_gmm(self.pca.transform(Z), summary_table)

    @property
    def columns(self):
        return list(self.features.columns)


def assign_to_article(features, model):
    """Put new segments in the clusters of the article.

    Outliers are judged against the article's segments: `detect_outliers`
    runs on the article's features followed by the new ones. The others are
    placed by the article's scaler, PCA and mixture (an `ArticleModel`).

    Returns
    -------
    summary: DataFrame laid out as the article's summary table (probabilities
        "00" to "47", is_outlier, cluster), indexed as `features`.
    Z: the z-scores of the features (for umap_embedding).
    """
    columns = model.columns
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise ValueError(f"The clusters of the article need {len(columns)} features: "
                         f"{len(missing)} missing ({', '.join(missing[:5])}...).")
    X = features[columns]
    combined = pd.concat([model.features, X], ignore_index=True)
    is_outlier = detect_outliers(combined)[-len(X):]
    Z = model.scaler.transform(X)
    P, cluster = predict_clusters(model.gmm, model.pca.transform(Z), is_outlier)
    summary = P.assign(is_outlier=is_outlier, cluster=cluster)
    summary.index = features.index
    return summary, Z
