"""DISSeCT on a batch of recordings: one model for all of them.

The steps, for the recordings of a folder (see `dissect.recordings` for
their columns and checks), or all at once with `process_folder`:

1. `fit_shared_model`: the z-scores of the gravitational acceleration and
   angular velocity, and the bandwidth of the Gaussian kernel (gamma), computed
   once over all the recordings, as the article computed them once and used
   them for all its data. On the example recording alone, this gives the
   article's gamma exactly.
2. `segment_recordings`: kernel change point detection (notebook 01) of each
   recording with this model. As `kernelcpd_parallel`, each recording is cut
   into chunks (the end of a chunk is not a change point); here the chunks of
   all the recordings share one pool of processes, so that the cores are busy
   whether the batch has one long recording or many short ones. Running
   several recordings at once, each with its own parallel chunks, would only
   make them compete for the same cores. The result is the same as
   `kernelcpd_parallel` on each recording.
3. `segments_table`: one row per segment. The first and last segments of a
   recording are cut by its limits, not by a change of behavior: they are
   marked `edge`.
4. `compute_features_recordings`: features of the segments (notebook 02), one
   recording per process, the edge segments left out. The 6 heading features
   need quaternions: with `quaternions=False` (or a recording without them),
   the 192 other kinematic features are computed
   (`compute_feature_without_quaternions`).

The clusters then come from `dissect.clustering`: `ArticleModel` and
`assign_to_article` for the clusters of the article, `cluster_segments` for
a new mixture.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dissect import recordings as rec
from dissect.changepoint_detection import approximate_gamma, kernelcpd
from dissect.data_loading import COL_ACC_G, COL_GYR
from dissect.imu_feature_extraction import (
    compute_feature_all,
    compute_feature_without_quaternions,
)
from dissect.time_frequency import compute_feature_cwt

__all__ = [
    "SEGMENTATION",
    "SIGNALS",
    "chunk_bounds",
    "compute_features_recordings",
    "compute_segment_features",
    "fit_shared_model",
    "process_folder",
    "segment_recordings",
    "segments_table",
    "window_ids",
    "zscore",
]

SEGMENTATION = {"pen": 14.0, "min_size": 10, "n_points_chunk": 18000}  # notebook 01
SIGNALS = COL_ACC_G + COL_GYR  # the signals of the change point detection


def _parallel(n_jobs):
    """A pool of processes giving the results as they come."""
    return Parallel(n_jobs=n_jobs, return_as="generator_unordered")


def _call(callback, *args):
    if callback is not None:
        callback(*args)


def _read(path, read_options):
    return rec.read_recording(path, **(read_options or {}))


def fit_shared_model(paths, n_gamma=10000, random_state=0, progress=None, read_options=None):
    """Means, standard deviations and gamma of the signals, over all the recordings.

    The means and standard deviations (population, as StandardScaler) of the
    gravitational acceleration and angular velocity are computed over all
    the samples. Gamma is the median heuristic of `approximate_gamma`, on
    `n_gamma` samples of the z-scored signals drawn at random over all the
    recordings, each recording in proportion to its length (seeded by
    `random_state`).

    `progress(done, total)` is called after each recording is read.
    `read_options`: arguments of `read_recording` (`sr` for recordings
    without a time column, `max_fill`), the same as for `check_recordings`.

    Returns a dict: mean, std, gamma, columns, samples, recordings.
    """
    rng = np.random.default_rng(random_state)
    n, total, total_sq = 0, 0.0, 0.0
    draws, weights = [], []
    for i, path in enumerate(paths):
        X = _read(path, read_options)[SIGNALS].to_numpy()
        n += len(X)
        total = total + X.sum(axis=0)
        total_sq = total_sq + (X ** 2).sum(axis=0)
        k = min(len(X), n_gamma)
        draws.append(X[rng.choice(len(X), size=k, replace=False)])
        weights.append(np.full(k, len(X) / k))  # each sample stands for len/k samples
        _call(progress, i + 1, len(paths))
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0))
    std[std == 0] = 1.0
    pool, p = np.concatenate(draws), np.concatenate(weights)
    pick = rng.choice(len(pool), size=min(n_gamma, len(pool)), replace=False, p=p / p.sum())
    gamma = approximate_gamma((pool[pick] - mean) / std, n_max=n_gamma)
    return {"mean": mean.tolist(), "std": std.tolist(), "gamma": float(gamma),
            "columns": list(SIGNALS), "samples": int(n), "recordings": len(paths)}


def zscore(X, model):
    """The signals (n_samples, 6) z-scored with the shared model."""
    return (X - np.asarray(model["mean"])) / np.asarray(model["std"])


def chunk_bounds(n, n_points_chunk, min_size):
    """(start, end) of the chunks of a recording of n samples.

    Chunks of `n_points_chunk` samples, as `kernelcpd_parallel`, except that
    a last chunk too short for two segments of `min_size` samples (where the
    detection would fail) is joined to the one before it.
    """
    starts = list(range(0, n, n_points_chunk))
    if len(starts) > 1 and n - starts[-1] < 2 * min_size:
        starts.pop()
    return [(s, e) for s, e in zip(starts, starts[1:] + [n])]


def _detect(chunk, start, pen, min_size, gamma):
    chpt = kernelcpd(chunk, pen=pen, kernel="rbf", min_size=min_size, params={"gamma": gamma})
    return np.asarray(chpt[:-1], dtype=int) + start


def segment_recordings(paths, model, pen=SEGMENTATION["pen"], min_size=SEGMENTATION["min_size"],
                       n_points_chunk=SEGMENTATION["n_points_chunk"], n_jobs=-1, sizes=None,
                       progress=None, read_options=None):
    """Change points of each recording, with the shared model.

    Returns one array per recording, ending with its length, as
    `kernelcpd_parallel` (see `chunk_bounds` for the one difference). The chunks of all the recordings go to one pool of
    `n_jobs` processes; the recordings are read one at a time, as the pool
    needs them. `progress(done, total)` is called as chunks end; total is
    None unless `sizes`, the numbers of samples of the recordings (the
    `samples` column of `check_recordings`), is given. `read_options`: see
    `fit_shared_model`. The change points count the rows of the recordings
    as read, missing samples filled.
    """
    lengths = [None] * len(paths)

    def chunks():
        for i, path in enumerate(paths):
            Z = zscore(_read(path, read_options)[SIGNALS].to_numpy(), model)
            lengths[i] = len(Z)
            for j, (start, end) in enumerate(chunk_bounds(len(Z), n_points_chunk, min_size)):
                yield i, j, start, Z[start:end]

    def task(i, j, start, chunk):
        return i, j, _detect(chunk, start, pen, min_size, model["gamma"])

    total = (None if sizes is None else
             sum(len(chunk_bounds(int(n), n_points_chunk, min_size)) for n in sizes))
    results = [{} for _ in paths]
    tasks = _parallel(n_jobs)(delayed(task)(*c) for c in chunks())
    for done, (i, j, chpt) in enumerate(tasks, 1):
        results[i][j] = chpt
        _call(progress, done, total)
    return [np.append(np.concatenate([r[j] for j in sorted(r)]), n).astype(int)
            for r, n in zip(results, lengths)]


def window_ids(name, chpt):
    """Segment names as in the article: <recording>-<start>-<end>."""
    start = np.concatenate([[0], chpt[:-1]])
    return [f"{name}-{s:07d}-{e:07d}" for s, e in zip(start, chpt)]


def segments_table(names, chpts, sr):
    """One row per segment: recording, iloc_start, iloc_end, duration (s), edge.

    Indexed by the names of the segments (`window_ids`). The first and last
    segments of each recording are at its edges (`edge` True).
    """
    tables = []
    for name, chpt in zip(names, chpts):
        chpt = np.asarray(chpt, dtype=int)
        start = np.concatenate([[0], chpt[:-1]])
        edge = np.zeros(len(chpt), dtype=bool)
        edge[[0, -1]] = True
        tables.append(pd.DataFrame(
            {"recording": name, "iloc_start": start, "iloc_end": chpt,
             "duration": (chpt - start) / sr, "edge": edge},
            index=pd.Index(window_ids(name, chpt), name="window_id")))
    return pd.concat(tables)


def compute_segment_features(imu, chpt, sr, kinematic=True, time_frequency=True,
                             quaternions=True):
    """Features of all the segments of a recording (notebook 02).

    With `quaternions` and quaternion columns, the 198 kinematic features of
    the article (`compute_feature_all`); otherwise the 192 without the heading.
    With `time_frequency`, the 42 time-frequency features.
    """
    parts = []
    if kinematic:
        if quaternions and rec.has_quaternions(imu):
            parts.append(compute_feature_all(imu, chpt, sr=sr).reset_index(drop=True))
        else:
            parts.append(compute_feature_without_quaternions(imu, chpt, sr=sr))
    if time_frequency:
        parts.append(compute_feature_cwt(imu, chpt, sr=sr).reset_index(drop=True))
    if not parts:
        raise ValueError("Choose at least one group of features.")
    return pd.concat(parts, axis=1)


def _features_one(k, path, chpt, ids, sr, kinematic, time_frequency, quaternions, read_options):
    imu = _read(path, read_options)
    features = compute_segment_features(imu, chpt, sr, kinematic, time_frequency, quaternions)
    features.index = pd.Index(ids, name="window_id")
    return k, features.iloc[1:-1]  # not the edge segments


def compute_features_recordings(paths, chpts, names, sr, kinematic=True, time_frequency=True,
                                quaternions=True, n_jobs=-1, progress=None, read_options=None):
    """Features of the segments of all the recordings, but the edge ones.

    One recording per process. With `quaternions`, the heading features are
    computed for the recordings that have quaternions: for all the segments
    to have the same features, pass False unless every recording has them.
    Recordings with fewer than 3 segments have none to describe.
    `progress(done, total)` is called as recordings end. `read_options`: see
    `fit_shared_model`.

    Returns a DataFrame indexed by the names of the segments, or None.
    """
    jobs = [(k, p, np.asarray(c, dtype=int), window_ids(n, c))
            for k, (p, c, n) in enumerate(zip(paths, chpts, names)) if len(c) >= 3]
    parts = {}
    for k, part in _parallel(n_jobs)(
            delayed(_features_one)(k, p, c, ids, sr, kinematic, time_frequency, quaternions,
                                   read_options)
            for k, p, c, ids in jobs):
        parts[k] = part
        _call(progress, len(parts), len(jobs))
    return pd.concat([parts[k] for k in sorted(parts)]) if parts else None


def process_folder(folder, file_type, sr=None, max_fill=rec.MAX_FILL, pen=SEGMENTATION["pen"],
                   min_size=SEGMENTATION["min_size"],
                   n_points_chunk=SEGMENTATION["n_points_chunk"], kinematic=True,
                   time_frequency=True, n_jobs=-1, verbose=True):
    """Find, check, segment and describe all the recordings of a folder.

    The files of `file_type` ("csv", "txt", "parquet" or "pickle") in the
    folder and its subfolders are checked (`check_recordings`); the accepted
    ones are segmented with one model, and their segments described. The
    heading features are computed if every accepted recording has quaternions.
    `sr`: the sampling rate (Hz) of the files without a time column;
    `max_fill`: the most missing samples filled in a row.

    Returns a dict: recordings (the checks of the files), sr, model,
    segments, features, read_options.
    """
    say = print if verbose else (lambda *a: None)
    paths = rec.find_files(folder, file_type)
    read_options = {"sr": sr, "max_fill": max_fill}
    table = rec.check_recordings(paths, folder, min_samples=3 * min_size, **read_options)
    ok = table[table.ok]
    say(f"{len(ok)} of {len(table)} files accepted.")
    for row in table[~table.ok].itertuples():
        say(f"  Rejected {row.recording}: {row.problem}")
    if ok.empty:
        raise ValueError("No recording accepted.")
    rate = rec.common_rate(table)
    paths, names = ok.path.tolist(), ok.recording.tolist()
    filled = int(ok.filled.sum())
    if filled:
        say(f"{filled} missing samples filled ({filled / ok.samples.sum():.2%}).")
    model = fit_shared_model(paths, read_options=read_options)
    say(f"Shared model: gamma = {model['gamma']:.6g}.")
    chpts = segment_recordings(paths, model, pen, min_size, n_points_chunk, n_jobs,
                               read_options=read_options)
    segments = segments_table(names, chpts, rate)
    say(f"{int((~segments.edge).sum())} segments ({int(segments.edge.sum())} at the edges, "
        "left out).")
    features = None
    if kinematic or time_frequency:
        features = compute_features_recordings(paths, chpts, names, rate, kinematic,
                                               time_frequency, bool(ok.quaternions.all()),
                                               n_jobs, read_options=read_options)
        say(f"{features.shape[1]} features per segment.")
    return {"recordings": table, "sr": rate, "model": model, "segments": segments,
            "features": features, "read_options": read_options}

