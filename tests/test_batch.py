"""Tests of dissect.batch and of the features without quaternions, on synthetic recordings."""
import numpy as np
import pandas as pd
import pytest
from helpers import recording

from dissect import batch
from dissect import changepoint_detection as cpd
from dissect import clustering as cl
from dissect import recordings as rec
from dissect.imu_feature_extraction import (
    HEADING_FEATURES,
    compute_feature_all,
    compute_feature_without_quaternions,
)

SEG = {"pen": 14.0, "min_size": 10, "n_points_chunk": 3000}


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """Three recordings of different lengths, one without quaternions."""
    folder = tmp_path_factory.mktemp("batch")
    tables = [recording(30, seed=0), recording(20, seed=1), recording(12, seed=2, quaternions=False)]
    paths = []
    for i, table in enumerate(tables):
        path = folder / f"rec{i}.parquet"
        table.to_parquet(path)
        paths.append(path)
    return paths, [f"rec{i}" for i in range(3)], tables


def test_shared_model_pools_the_recordings(recordings):
    paths, _, tables = recordings
    model = batch.fit_shared_model(paths)
    X = pd.concat(tables)[batch.SIGNALS].to_numpy()
    np.testing.assert_allclose(model["mean"], X.mean(axis=0))
    np.testing.assert_allclose(model["std"], X.std(axis=0))
    assert model["samples"] == len(X) and model["recordings"] == 3
    # gamma: the median heuristic of the pooled z-scores; with n_gamma above the
    # number of samples, all of them
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    exact = cpd.approximate_gamma(Z, n_max=len(Z))
    assert batch.fit_shared_model(paths, n_gamma=len(Z))["gamma"] == pytest.approx(exact)
    assert model["gamma"] == pytest.approx(exact, rel=0.02)  # 10000 samples drawn
    assert batch.fit_shared_model(paths)["gamma"] == model["gamma"]  # seeded


def test_segment_recordings_is_kernelcpd_parallel_on_each(recordings):
    paths, names, tables = recordings
    model = batch.fit_shared_model(paths)
    seen = []
    chpts = batch.segment_recordings(paths, model, n_jobs=2, sizes=[len(t) for t in tables],
                                     progress=lambda d, n: seen.append((d, n)), **SEG)
    assert seen[-1] == (7, 7)  # 3 + 2 + 2 chunks of 3000 samples
    for chpt, table in zip(chpts, tables):
        Z = batch.zscore(table[batch.SIGNALS].to_numpy(), model)
        expected = cpd.kernelcpd_parallel(Z, pen=14.0, n_points_chunk=3000, kernel="rbf",
                                          min_size=10, params={"gamma": model["gamma"]}, n_jobs=1)
        np.testing.assert_array_equal(chpt, expected)
    segments = batch.segments_table(names, chpts, 300)
    assert list(segments.columns) == ["recording", "iloc_start", "iloc_end", "duration", "edge"]
    assert segments.edge.sum() == 6 and len(segments) == sum(len(c) for c in chpts)
    one = segments[segments.recording == "rec1"]
    assert one.edge.iloc[0] and one.edge.iloc[-1] and not one.edge.iloc[1:-1].any()
    assert one.index[0] == f"rec1-0000000-{chpts[1][0]:07d}"


def test_a_short_last_chunk_is_joined_to_the_previous_one():
    assert batch.chunk_bounds(9000, 3000, 10) == [(0, 3000), (3000, 6000), (6000, 9000)]
    assert batch.chunk_bounds(9015, 3000, 10) == [(0, 3000), (3000, 6000), (6000, 9015)]
    assert batch.chunk_bounds(9020, 3000, 10) == [(0, 3000), (3000, 6000), (6000, 9000),
                                                  (9000, 9020)]
    assert batch.chunk_bounds(15, 3000, 10) == [(0, 15)]


def test_features_without_quaternions_match_compute_feature_all(recordings):
    imu = rec.standardize_recording(recordings[2][0])
    chpt = np.arange(300, len(imu) + 1, 300)
    full = compute_feature_all(imu, chpt).reset_index(drop=True)
    without = compute_feature_without_quaternions(imu, chpt)
    assert without.shape == (len(chpt), 192)
    assert set(full.columns) - set(without.columns) == set(HEADING_FEATURES)
    np.testing.assert_allclose(without, full[without.columns], rtol=1e-8, atol=1e-9)


def test_features_leave_out_the_edges(recordings):
    paths, names, _ = recordings
    model = batch.fit_shared_model(paths)
    chpts = batch.segment_recordings(paths, model, n_jobs=1, **SEG)
    segments = batch.segments_table(names, chpts, 300)
    features = batch.compute_features_recordings(paths, chpts, names, 300, quaternions=False,
                                                 n_jobs=2)
    assert features.shape == ((~segments.edge).sum(), 234)
    assert list(features.index) == list(segments.index[~segments.edge])
    assert not features.isna().any().any()
    with_q = batch.compute_features_recordings(paths[:2], chpts[:2], names[:2], 300, n_jobs=1)
    assert with_q.shape[1] == 240
    with pytest.raises(ValueError, match="at least one"):
        batch.compute_segment_features(rec.standardize_recording(recordings[2][0]), chpts[0], 300,
                                       False, False)


def test_process_folder(tmp_path):
    recording(20, seed=0).to_csv(tmp_path / "a.csv", index=False)
    (tmp_path / "sub").mkdir()
    recording(15, seed=1, quaternions=False).rename(columns={"gx": "wx", "ax_G": "aGx"}).to_csv(
        tmp_path / "sub" / "b.csv", index=False)
    recording(5).drop(columns="time").to_csv(tmp_path / "bad.csv", index=False)
    result = batch.process_folder(tmp_path, "csv", n_points_chunk=3000, time_frequency=False,
                                  n_jobs=1, verbose=False)
    assert result["recordings"].ok.tolist() == [True, False, True]
    assert result["sr"] == pytest.approx(300) and result["model"]["recordings"] == 2
    assert set(result["segments"].recording) == {"a", "sub/b"}
    assert result["features"].shape[1] == 192  # b has no quaternions: no heading


def fake_article(n=600, seed=0):
    """Features of a small 'article': three groups of segments."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 5, (3, 6))
    X = centers[rng.integers(0, 3, n)] + rng.normal(size=(n, 6))
    features = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    features["gyr_norm_mean"], features["gyr_energy"], features["duration"] = 100.0, 5000.0, 1.0
    features.iloc[:, 6:] += rng.normal(0, 1, (n, 3))
    return features


def test_assign_to_article(monkeypatch):
    features = fake_article()
    monkeypatch.setattr(cl, "N_COMPONENTS", 4)
    scaler = cl.fit_scaler(features)
    pca = cl.fit_pca(scaler.transform(features), n_components=4)
    gmm = cl.fit_gmm(pca.transform(scaler.transform(features)), n_clusters=3)
    P, cluster = cl.predict_clusters(gmm, pca.transform(scaler.transform(features)))
    table = P.assign(is_outlier=False, cluster=cluster)
    model = cl.ArticleModel(features, table)
    new = features.iloc[:50].copy()
    new.index = [f"new-{i}" for i in range(50)]
    summary, Z = cl.assign_to_article(new, model)
    assert list(summary.columns) == ["00", "01", "02", "is_outlier", "cluster"]
    assert list(summary.index) == list(new.index) and Z.shape == (50, 9)
    np.testing.assert_array_equal(summary.cluster.values, cluster[:50])
    with pytest.raises(ValueError, match="need 9 features"):
        cl.assign_to_article(new.drop(columns="f0"), model)
    # On a subset of the features
    fewer = cl.ArticleModel(features, table, columns=features.columns.drop("f5"))
    assert "f5" not in fewer.columns and len(fewer.columns) == 8
    summary, _ = cl.assign_to_article(new.drop(columns="f5"), fewer)
    assert (summary.cluster.values == cluster[:50]).mean() > 0.9


def test_process_folder_with_a_sampling_rate(tmp_path):
    for seed in (0, 1):
        table = recording(15, seed=seed, tilt=30)
        table.drop(columns=["time", "ax_G", "ay_G", "az_G"]).assign(
            counter=np.arange(len(table))).drop(index=[1000, 1001, 2500]).to_csv(
            tmp_path / f"r{seed}.csv", index=False)
    result = batch.process_folder(tmp_path, "csv", sr=300, n_points_chunk=3000,
                                  time_frequency=False, n_jobs=1, verbose=False)
    assert result["recordings"].ok.all() and result["recordings"].filled.tolist() == [3, 3]
    assert result["read_options"] == {"sr": 300, "max_fill": 5}
    assert result["segments"].groupby("recording").iloc_end.max().tolist() == [4500, 4500]
    assert result["features"].shape[1] == 198
