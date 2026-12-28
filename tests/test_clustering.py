"""Tests of dissect.clustering, on small synthetic data (the example data is not needed)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

from dissect import clustering as cl


def blobs(n=150, seed=1):
    """Three well-separated Gaussian clusters in 3D."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0]])
    truth = np.repeat(np.arange(3), n)
    return centers[truth] + rng.normal(size=(3 * n, 3)) * [1, 0.5, 1.5], truth


def feature_table(n=400, seed=1):
    """Features with planted outliers and a putative wet-dog shake (row 120)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)) @ rng.normal(size=(3, 9)) + 0.3 * rng.normal(size=(n, 9))
    f = pd.DataFrame(X, columns=[f"f{i}" for i in range(9)],
                     index=[f"rec-{i:07d}-{i + 1:07d}" for i in range(n)])
    f["gyr_norm_mean"] = rng.uniform(50, 300, n)
    f["gyr_energy"] = rng.uniform(1000, 10000, n)
    f["duration"] = rng.uniform(0.05, 2, n)
    f.loc[f.index[17], "f3"] = 500.0
    f.loc[f.index[[120, 250]], ["gyr_norm_mean", "gyr_energy", "duration"]] = [
        [20000.0, 900000.0, 0.5], [20000.0, 900000.0, 1.5]]
    return f


def test_detect_outliers():
    f = feature_table()
    is_outlier = cl.detect_outliers(f)
    np.testing.assert_array_equal(np.flatnonzero(is_outlier), [17, 119, 120, 121, 250])
    np.testing.assert_array_equal(np.flatnonzero(cl.detect_outliers(f, wet_dog_shakes=False)),
                                  [17, 120, 250])
    expected = np.any(np.abs(RobustScaler().fit_transform(f.values)) > 35, axis=1)
    np.testing.assert_array_equal(cl.detect_outliers(f, wet_dog_shakes=False), expected)
    # non-numeric columns are ignored
    np.testing.assert_array_equal(cl.detect_outliers(f.assign(window_id="x")), is_outlier)
    with pytest.raises(ValueError, match="wet-dog"):
        cl.detect_outliers(f.drop(columns="duration"))


def test_gmm_from_probabilities_rebuilds_a_fitted_mixture():
    X, truth = blobs()
    gmm = GaussianMixture(3, covariance_type="full", random_state=0).fit(X)
    rebuilt = cl.gmm_from_probabilities(X, gmm.predict_proba(X))
    np.testing.assert_array_equal(rebuilt.predict(X), gmm.predict(X))
    np.testing.assert_allclose(rebuilt.predict_proba(X), gmm.predict_proba(X), atol=1e-4)
    np.testing.assert_allclose(rebuilt.means_, gmm.means_, atol=1e-3)
    assert adjusted_rand_score(rebuilt.predict(X), truth) == 1
    with pytest.raises(ValueError, match="one row"):
        cl.gmm_from_probabilities(X, gmm.predict_proba(X)[1:])


def test_article_gmm_uses_the_summary_table():
    X, _ = blobs()
    gmm = GaussianMixture(3, covariance_type="full", random_state=0).fit(X)
    P, cluster = cl.predict_clusters(gmm, X)
    table = P.assign(is_outlier=False, cluster=cluster, umap1=0.0, umap2=0.0)
    table.loc[[0, 5], "is_outlier"] = True  # left out of the M-step
    rebuilt = cl.article_gmm(X, table)
    np.testing.assert_array_equal(rebuilt.predict(X), gmm.predict(X))
    assert list(P.columns) == ["00", "01", "02"] == cl.cluster_columns(3)


def test_cluster_segments():
    f = feature_table()
    res = cl.cluster_segments(f, n_components=3, n_clusters=2, random_state=1, compute_umap=False)
    s = res["summary"]
    assert list(s.columns) == ["00", "01", "is_outlier", "cluster"]
    assert (s.index == f.index).all()
    np.testing.assert_array_equal(s.is_outlier.values, cl.detect_outliers(f))
    assert (s.cluster[s.is_outlier] == -1).all()
    assert set(s.cluster[~s.is_outlier]) <= {0, 1}
    assert res["scores"].shape == (len(f), 3)
    np.testing.assert_allclose(s[["00", "01"]].sum(axis=1), 1)
    # with a given mixture, the same summary
    again = cl.cluster_segments(f, n_components=3, gmm=res["gmm"], compute_umap=False)
    pd.testing.assert_frame_equal(again["summary"], s)


def test_cluster_segments_with_umap():
    f = feature_table(n=300)
    s = cl.cluster_segments(f, n_components=3, n_clusters=2, random_state=1)["summary"]
    assert list(s.columns[-2:]) == ["umap1", "umap2"]
    assert np.isfinite(s[["umap1", "umap2"]].values).all()


def test_mean_head_angles():
    f = pd.DataFrame({"attitude_mux": [0, 0.5, 0], "attitude_muy": [0, 0, 1],
                      "attitude_muz": [1, np.sqrt(0.75), 0]})
    a = cl.mean_head_angles(f)
    np.testing.assert_allclose(a.mu_pitch, [0, 30, 0], atol=1e-12)
    np.testing.assert_allclose(a.mu_roll, [0, 0, -90], atol=1e-12)
