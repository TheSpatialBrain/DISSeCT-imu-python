"""Finding, reading and checking the recordings of a folder.

A recording is a table with one row per sample and at least these columns:

- a time column, in seconds: `time`, `t` or `timestamp`;
- the acceleration, in g: `ax`, `ay`, `az`;
- the angular velocity, in degrees/s: `gx`, `gy`, `gz` (or `wx`, `wy`, `wz`);
- the gravitational acceleration, in g: `aGx`, `aGy`, `aGz` (or `ax_G`, ...);
- optionally, the quaternions of the attitude: `qw`, `qx`, `qy`, `qz` (or
  `quat_w`..., `quaternion_w`...), rotating the frame of the head into the
  Earth frame (z up): the gravitational acceleration, normalized, is the
  vertical (0, 0, 1) rotated back by each quaternion. Numbered names (`q0`...)
  are not accepted: some tools put the scalar first, others last.

Names are matched loosely: upper or lower case, with or without `_`, `-`,
`.` or spaces anywhere (`aG_x`, `AG-X`, `a_g_x`, `ax_G` are all the
gravitational acceleration along x). The attitude must be estimated before
(it needs calibration data specific to the sensor and the experiment).

`read_recording` returns the table with DISSeCT's column names (see
`STANDARD`), the residual acceleration `ax_R`... = acceleration - gravitational
acceleration added. `check_recordings` checks a list of files for the
columns, missing values, the time and the sampling rate, and returns one row
per file, with `ok` and the `problem` of each rejected file.

Example
-------
>>> paths = find_files("my_recordings", "csv")
>>> table = check_recordings(paths, "my_recordings")
>>> table[~table.ok]  # the rejected files, and why
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from dissect.data_loading import COL_ACC, COL_ACC_G, COL_ACC_R, COL_GYR, COL_QUAT

# File types, and their extensions
FILE_TYPES = {
    "csv": (".csv",),
    "txt": (".txt", ".tsv", ".dat"),
    "parquet": (".parquet",),
    "pickle": (".pkl", ".pickle"),
}

TIME = "time"
REQUIRED = [TIME] + COL_ACC + COL_GYR + COL_ACC_G
STANDARD = REQUIRED + COL_ACC_R + COL_QUAT

# Accepted names, once normalized (see normalize), for each standard column
ALIASES = {TIME: {"time", "t", "timestamp"}}
for axis in "xyz":
    ALIASES[f"a{axis}"] = {f"a{axis}"}
    ALIASES[f"g{axis}"] = {f"g{axis}", f"w{axis}"}
    ALIASES[f"a{axis}_G"] = {f"ag{axis}", f"a{axis}g"}
for axis in "wxyz":
    ALIASES[f"q{axis}"] = {f"q{axis}", f"quat{axis}", f"quaternion{axis}"}

MAX_GAP = 1.5          # a time step longer than this many sampling periods is a gap
MAX_RATE_SPREAD = 0.01  # sampling rates may differ by 1% from the median rate
MAX_QUAT_NORM_ERROR = 1e-3  # quaternions must have a norm of 1 +- this
MAX_GRAVITY_ANGLE = 5.0  # degrees: median angle allowed between aG and the quaternions' vertical


class RecordingError(ValueError):
    """A file cannot be used; the message says why."""


def normalize(name):
    """Lower case, without _, -, . and spaces: 'aG_x' -> 'agx'."""
    return re.sub(r"[\s_.\-]+", "", str(name)).lower()


def match_columns(columns):
    """{standard name: column of the file}, for the columns found.

    Raises RecordingError if two columns of the file match the same name.
    """
    found = {}
    for column in columns:
        key = normalize(column)
        for standard, aliases in ALIASES.items():
            if key in aliases:
                if standard in found:
                    raise RecordingError(f"two columns match {standard!r}: "
                                         f"{found[standard]!r} and {column!r}")
                found[standard] = column
    return found


def find_files(folder, file_type):
    """The files of this type in a folder and its subfolders.

    Sorted by their paths, as strings (the same order in the R implementation).
    """
    extensions = FILE_TYPES[file_type]
    return sorted((p for p in Path(folder).rglob("*")
                   if p.is_file() and p.suffix.lower() in extensions), key=lambda p: p.as_posix())


def _read_text(path):
    """A CSV or text table, its separator detected from its first line."""
    with open(path, encoding="utf-8", errors="replace") as file:
        header = file.readline()
    for sep in (",", ";", "\t"):
        if sep in header:
            return pd.read_csv(path, sep=sep)
    return pd.read_csv(path, sep=r"\s+")


def _read_pickle(path):
    """A pickled DataFrame, dict of columns or structured array.

    Reading a pickle can run code stored in it: open only your own files.
    """
    obj = pd.read_pickle(path)
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        return pd.DataFrame(obj)
    if isinstance(obj, np.ndarray) and obj.dtype.names:
        return pd.DataFrame.from_records(obj)
    raise RecordingError(f"the pickle holds a {type(obj).__name__}, not a table with named "
                         "columns (DataFrame, dict of columns or structured array)")


def read_table(path):
    """The table of a file, as it is."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in FILE_TYPES["pickle"]:
        return _read_pickle(path)
    if suffix in FILE_TYPES["csv"] + FILE_TYPES["txt"]:
        return _read_text(path)
    raise RecordingError(f"unknown file type: {path.suffix}")


def standardize_recording(table):
    """The table with DISSeCT's column names, and the residual acceleration.

    Raises RecordingError if a required column is missing or not numeric.
    """
    found = match_columns(table.columns)
    missing = [c for c in REQUIRED if c not in found]
    if missing:
        raise RecordingError("missing columns: " + ", ".join(missing))
    quaternions = all(q in found for q in COL_QUAT)
    some = [q for q in COL_QUAT if q in found]
    if some and not quaternions:
        absent = [q for q in ["qw", "qx", "qy", "qz"] if q not in found]
        raise RecordingError(f"incomplete quaternions: {', '.join(absent)} missing "
                             f"(found {', '.join(found[q] for q in some)})")
    names = REQUIRED + (COL_QUAT if quaternions else [])
    out = pd.DataFrame({name: pd.to_numeric(table[found[name]], errors="coerce").to_numpy(float)
                        for name in names})
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise RecordingError("missing or non-numeric values in: " + ", ".join(bad))
    out[COL_ACC_R] = out[COL_ACC].to_numpy() - out[COL_ACC_G].to_numpy()
    return out[[c for c in STANDARD if c in out.columns]]


def read_recording(path):
    """A recording with DISSeCT's column names (see `standardize_recording`)."""
    return standardize_recording(read_table(path))


def has_quaternions(imu):
    return all(q in imu.columns for q in COL_QUAT)


def gravity_angle(imu, n_max=100_000):
    """Angles (degrees) between the gravitational acceleration and the
    vertical given by the quaternions, on at most `n_max` samples."""
    step = max(1, len(imu) // n_max)
    q = imu[COL_QUAT].to_numpy()[::step]
    g = imu[COL_ACC_G].to_numpy()[::step]
    vertical = Rotation.from_quat(q).inv().apply([0.0, 0.0, 1.0])
    cos = np.einsum("ij,ij->i", vertical, g / np.linalg.norm(g, axis=1, keepdims=True))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def check_quaternions(imu):
    """RecordingError if the quaternions are not unit quaternions, or do not
    agree with the gravitational acceleration."""
    norm = np.linalg.norm(imu[COL_QUAT].to_numpy(), axis=1)
    error = np.abs(norm - 1).max()
    if error > MAX_QUAT_NORM_ERROR:
        raise RecordingError(f"the quaternions are not unit quaternions (norm up to "
                             f"{norm[np.argmax(np.abs(norm - 1))]:.4g})")
    angle = np.median(gravity_angle(imu))
    if angle > MAX_GRAVITY_ANGLE:
        raise RecordingError(
            f"the quaternions disagree with the gravitational acceleration (median "
            f"{angle:.1f} degrees): they must rotate the head frame into the Earth frame "
            f"(z up), with qw the scalar part, and come from the same attitude estimate")
    return angle


def sampling_rate(time):
    """Sampling rate (Hz) from the time column; RecordingError if irregular."""
    time = np.asarray(time, dtype=float)
    if len(time) < 2:
        raise RecordingError("fewer than 2 samples")
    step = np.diff(time)
    if np.any(step <= 0):
        raise RecordingError("the time does not always increase")
    period = np.median(step)
    longest = step.max()
    if longest > MAX_GAP * period:
        where = time[np.argmax(step)]
        raise RecordingError(f"gap in the time: {longest:.4g} s at t = {where:.4g} s "
                             f"(sampling period {period:.4g} s)")
    return 1.0 / period


def describe(path, folder):
    """The checks of one file: a dict for the table of recordings."""
    path = Path(path)
    row = {"recording": str(path.relative_to(folder).with_suffix("")).replace("\\", "/"),
           "path": str(path), "ok": False, "samples": 0, "duration_s": np.nan,
           "sr": np.nan, "quaternions": False, "problem": ""}
    try:
        imu = read_recording(path)
        row["samples"] = len(imu)  # known even if the time is then rejected
        row.update(sr=sampling_rate(imu[TIME]), quaternions=has_quaternions(imu))
        row["duration_s"] = len(imu) / row["sr"]
        norm = np.median(np.linalg.norm(imu[COL_ACC_G].to_numpy(), axis=1))
        if not 0.9 < norm < 1.1:
            raise RecordingError(f"the gravitational acceleration is not about 1 (median "
                                 f"norm {norm:.3g}): is it in g?")
        if row["quaternions"]:
            check_quaternions(imu)
        row["ok"] = True
    except (RecordingError, OSError, ValueError, KeyError) as exc:
        row["problem"] = str(exc)
    return row


def check_recordings(paths, folder, min_samples=100, progress=None):
    """The table of the recordings: one row per file, with `ok` and `problem`.

    A file is rejected if it cannot be read, lacks a required column, has
    missing values, a time that does not increase regularly, a gravitational
    acceleration far from 1 g, fewer than `min_samples` samples, or a
    sampling rate more than 1% away from the median rate of the others.
    """
    rows = []
    for i, path in enumerate(paths):
        rows.append(describe(path, folder))
        if progress:
            progress(i + 1, len(paths))
    table = pd.DataFrame(rows, columns=["recording", "path", "ok", "samples", "duration_s",
                                        "sr", "quaternions", "problem"])
    short = table.ok & (table.samples < min_samples)
    table.loc[short, "problem"] = f"fewer than {min_samples} samples"
    table.loc[short, "ok"] = False
    if table.ok.any():
        rate = table.loc[table.ok, "sr"].median()
        off = table.ok & ((table.sr - rate).abs() > MAX_RATE_SPREAD * rate)
        table.loc[off, "problem"] = table.loc[off, "sr"].map(
            lambda r: f"sampling rate {r:.4g} Hz, the others {rate:.4g} Hz")
        table.loc[off, "ok"] = False
    return table


def common_rate(table):
    """The sampling rate of the accepted recordings (their median)."""
    return float(table.loc[table.ok, "sr"].median())
