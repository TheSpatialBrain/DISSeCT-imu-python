"""Finding, reading and checking the recordings of a folder.

A recording is a table with one row per sample and these columns:

- the time, in seconds: `time`, `t` or `timestamp`. Without it, the sampling
  rate must be given (`sr`): the time is then built from a sample counter
  (`counter`, `count`, `sample_index`...), which shows the samples lost, or
  else from the row number;
- the acceleration, in g: `ax`, `ay`, `az`;
- the angular velocity, in degrees/s: `gx`, `gy`, `gz` (or `wx`, `wy`, `wz`);
- the gravitational acceleration, in g: `aGx`, `aGy`, `aGz` (or `ax_G`, ...),
  or the quaternions of the attitude;
- optionally, the quaternions of the attitude: `qw`, `qx`, `qy`, `qz` (or
  `quat_w`..., `quaternion_w`...), rotating the frame of the head into the
  Earth frame (z up): the gravitational acceleration, normalized, is the
  vertical (0, 0, 1) rotated back by each quaternion. Without gravitational
  acceleration columns, it is computed so, as in the example data. Numbered
  names (`q0`...) are not accepted: some tools put the scalar first, others
  last.

Missing samples (a time step of k sampling periods, k > 1) are filled, up to
`max_fill` in a row (5 by default): the signals are interpolated linearly and
the quaternions along the shortest rotation (slerp). At a longer gap, the
recording is split into parts (column `part`, from 1), which are segmented
separately: nothing is invented across the gap (with `split=False`, the file
is rejected instead). The column `row` keeps the row of each sample in the
file (-1 for the samples filled), and `counter` the sample counter, if any,
so that segments can be traced back to the file (`file_positions`).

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
>>> # files without a time column, recorded at 300 Hz
>>> table = check_recordings(paths, "my_recordings", sr=300)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from dissect.data_loading import COL_ACC, COL_ACC_G, COL_ACC_R, COL_GYR, COL_QUAT

# File types, and their extensions
FILE_TYPES = {
    "csv": (".csv",),
    "txt": (".txt", ".tsv", ".dat"),
    "parquet": (".parquet",),
    "pickle": (".pkl", ".pickle"),
}

TIME = "time"
COUNTER = "counter"
ROW = "row"
PART = "part"
REQUIRED = [TIME] + COL_ACC + COL_GYR + COL_ACC_G  # the columns of a recording as read
STANDARD = REQUIRED + COL_ACC_R + COL_QUAT + [ROW, COUNTER, PART]

# Accepted names, once normalized (see normalize), for each standard column
ALIASES = {TIME: {"time", "t", "timestamp"},
           COUNTER: {"counter", "count", "samplecounter", "sampleindex", "samplenumber",
                     "imucounter", "framecounter"}}
for axis in "xyz":
    ALIASES[f"a{axis}"] = {f"a{axis}"}
    ALIASES[f"g{axis}"] = {f"g{axis}", f"w{axis}"}
    ALIASES[f"a{axis}_G"] = {f"ag{axis}", f"a{axis}g"}
for axis in "wxyz":
    ALIASES[f"q{axis}"] = {f"q{axis}", f"quat{axis}", f"quaternion{axis}"}

MAX_GAP = 1.5          # a time step longer than this many sampling periods is a gap
MAX_FILL = 5           # missing samples filled in a row, by default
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


def standardize_recording(table, sr=None, max_fill=MAX_FILL, split=True):
    """The table with DISSeCT's column names, missing samples filled.

    `sr`: the sampling rate (Hz), needed only when the table has no time
    column. `max_fill`: the most missing samples filled in a row. `split`:
    split the recording into parts at longer gaps (otherwise, a longer gap
    is an error).

    The time, the acceleration, the angular velocity, the gravitational
    acceleration (from the quaternions if it has no columns), the residual
    acceleration, the quaternions if any, `row` (the row in the file, -1 for
    a sample filled), `counter` (if the table has one) and `part` (from 1).
    `attrs` tells where the time came from (`time_from`: "time", "counter"
    or "rows"), how many samples were filled (`filled`), the number of
    parts (`parts`), and whether the gravitational acceleration came from
    the quaternions (`gravity_from_quaternions`).

    Raises RecordingError if a column is missing, not numeric, or the time
    does not increase (or has a longer gap, without `split`).
    """
    found = match_columns(table.columns)
    some = [q for q in COL_QUAT if q in found]
    quaternions = len(some) == 4
    if some and not quaternions:
        absent = [q for q in ["qw", "qx", "qy", "qz"] if q not in found]
        raise RecordingError(f"incomplete quaternions: {', '.join(absent)} missing "
                             f"(found {', '.join(found[q] for q in some)})")
    missing = []
    if TIME in found:
        time_from = "time"
    elif sr is None:
        missing.append("time (or give the sampling rate)")
    else:
        time_from = "counter" if COUNTER in found else "rows"
    missing += [c for c in COL_ACC + COL_GYR if c not in found]
    gravity = all(c in found for c in COL_ACC_G)
    if not gravity and not quaternions:
        missing.append(", ".join(c for c in COL_ACC_G if c not in found) + " (or the quaternions)")
    if missing:
        raise RecordingError("missing columns: " + ", ".join(missing))
    names = ([TIME] if time_from == "time" else [COUNTER] if time_from == "counter" else []) + \
        COL_ACC + COL_GYR + (COL_ACC_G if gravity else []) + (COL_QUAT if quaternions else [])
    out = pd.DataFrame({name: pd.to_numeric(table[found[name]], errors="coerce").to_numpy(float)
                        for name in names})
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise RecordingError("missing or non-numeric values in: " + ", ".join(bad))
    if time_from == "time":
        time = out.pop(TIME).to_numpy()
    elif time_from == "counter":
        counter = out[COUNTER].to_numpy()
        time = (counter - counter[0]) / sr
    else:
        time = np.arange(len(out)) / sr
    out.insert(0, TIME, time)
    out[ROW] = np.arange(len(out))
    out, filled = fill_gaps(out, None if time_from == "time" else 1.0 / sr, max_fill, split=split)
    if not gravity:
        out[COL_ACC_G] = Rotation.from_quat(out[COL_QUAT].to_numpy()).inv().apply([0.0, 0.0, 1.0])
    out[COL_ACC_R] = out[COL_ACC].to_numpy() - out[COL_ACC_G].to_numpy()
    out = out[[c for c in STANDARD if c in out.columns]]
    out.attrs = {"time_from": time_from, "filled": filled, "parts": int(out[PART].max()),
                 "gravity_from_quaternions": not gravity}
    return out


def read_recording(path, sr=None, max_fill=MAX_FILL, split=True, part=None):
    """A recording with DISSeCT's column names (see `standardize_recording`).

    With `part`, only that part of the recording (from 1), its index reset.
    """
    imu = standardize_recording(read_table(path), sr=sr, max_fill=max_fill, split=split)
    if part is None:
        return imu
    attrs = imu.attrs
    imu = imu[imu[PART].to_numpy() == part].reset_index(drop=True)
    imu.attrs = attrs
    return imu


def fill_gaps(imu, period=None, max_fill=MAX_FILL, split=False):
    """Fill the missing samples of a recording; return (recording, number filled).

    `imu` has a `time` column (s); `period` is the sampling period (s), by
    default the median time step. A step of k periods (rounded) means k - 1
    missing samples: up to `max_fill` in a row, they are interpolated,
    linearly for the time and the signals, along the shortest rotation for
    the quaternions (`qx`, `qy`, `qz`, `qw`, if any); the samples read are
    kept as they are. A `row` column gets -1 for the samples filled. At a
    longer gap, with `split`, a new part starts (column `part`, from 1);
    without, RecordingError. RecordingError too if the time does not always
    increase.
    """
    time = imu[TIME].to_numpy(dtype=float)
    if len(time) < 2:
        raise RecordingError("fewer than 2 samples")
    step = np.diff(time)
    if np.any(step <= 0):
        raise RecordingError("the time does not always increase")
    if period is None:
        period = float(np.median(step))
    k = np.maximum(np.rint(step / period).astype(int), 1)
    long = k - 1 > max_fill
    if long.any() and not split:
        i = int(np.argmax(k))
        raise RecordingError(f"gap in the time: {step[i]:.4g} s at t = {time[i]:.4g} s "
                             f"(sampling period {period:.4g} s, {k[i] - 1} missing samples, "
                             f"at most {max_fill} filled)")
    part = np.concatenate([[1], 1 + np.cumsum(long)])
    pieces, filled = [], 0
    for p in range(1, part[-1] + 1):
        rows = np.flatnonzero(part == p)
        piece, n = _fill(imu.iloc[rows].reset_index(drop=True), k[rows[:-1]])
        piece[PART] = p
        pieces.append(piece)
        filled += n
    out = pd.concat(pieces, ignore_index=True) if len(pieces) > 1 else pieces[0]
    return out[list(imu.columns) + ([PART] if PART not in imu.columns else [])], filled


def _fill(imu, k):
    """Fill one part: k[i] periods between samples i and i + 1."""
    filled = int((k - 1).sum())
    if filled == 0:
        return imu.copy(), 0
    known = np.concatenate([[0], np.cumsum(k)])
    grid = np.arange(known[-1] + 1)
    out = pd.DataFrame({c: np.interp(grid, known, imu[c].to_numpy(dtype=float))
                        for c in imu.columns if c not in COL_QUAT})
    if has_quaternions(imu):
        q = imu[COL_QUAT].to_numpy(dtype=float)
        Q = Slerp(known, Rotation.from_quat(q))(grid).as_quat()
        Q[known] = q
        out[COL_QUAT] = Q
    if ROW in out.columns:
        row = np.full(len(grid), -1)
        row[known] = imu[ROW].to_numpy()
        out[ROW] = row
    if COUNTER in out.columns:
        out[COUNTER] = np.rint(out[COUNTER].to_numpy()).astype(np.int64)
    return out[list(imu.columns)], filled


def file_positions(imu, chpt):
    """Positions in the file of the segments of a recording (or of one part).

    `imu`: a recording from `read_recording`, with its `row` column (and
    `counter`, if any); `chpt`: its change points. Returns a DataFrame with
    one row per segment: `row_start` and `row_end`, the rows of the file
    (0-based, end excluded; a segment starting or ending on a sample filled
    takes the next sample read), and `counter_start` and `counter_end` (the
    counter of its first sample, and of its last sample plus 1), if the
    recording has a counter.
    """
    chpt = np.asarray(chpt, dtype=int)
    start = np.concatenate([[0], chpt[:-1]])
    row = imu[ROW].to_numpy()
    # the row of the next sample read, at or after each sample (the last one is read)
    next_row = pd.Series(np.where(row >= 0, row, np.nan)).bfill().to_numpy()
    next_row = np.append(next_row, row[-1] + 1).astype(np.int64)
    out = pd.DataFrame({"row_start": next_row[start], "row_end": next_row[chpt]})
    if COUNTER in imu.columns:
        counter = imu[COUNTER].to_numpy().astype(np.int64)
        out["counter_start"] = counter[start]
        out["counter_end"] = counter[chpt - 1] + 1
    return out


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


COLUMNS = ["recording", "path", "part", "ok", "samples", "duration_s", "sr", "time_from",
           "filled", "quaternions", "gravity_from_quaternions", "problem"]


def describe(path, folder, sr=None, max_fill=MAX_FILL, split=True):
    """The checks of one file: a list of dicts for the table of recordings,
    one per part of the recording."""
    path = Path(path)
    name = str(path.relative_to(folder).with_suffix("")).replace("\\", "/")
    row = {"recording": name, "path": str(path), "part": 1, "ok": False, "samples": 0,
           "duration_s": np.nan, "sr": np.nan, "time_from": "", "filled": 0,
           "quaternions": False, "gravity_from_quaternions": False, "problem": ""}
    try:
        imu = read_recording(path, sr=sr, max_fill=max_fill, split=split)
    except (RecordingError, OSError, ValueError, KeyError) as exc:
        row["problem"] = str(exc)
        return [row]
    parts = imu.attrs["parts"]
    row.update(time_from=imu.attrs["time_from"],
               gravity_from_quaternions=imu.attrs["gravity_from_quaternions"])
    rows = []
    for p in range(1, parts + 1):
        piece = imu[imu[PART].to_numpy() == p]
        r = dict(row, part=p, samples=len(piece), filled=int((piece[ROW].to_numpy() < 0).sum()))
        if parts > 1:
            r["recording"] = f"{name}-part{p}"
        try:
            r.update(sr=sampling_rate(piece[TIME]), quaternions=has_quaternions(piece))
            r["duration_s"] = len(piece) / r["sr"]
            norm = np.median(np.linalg.norm(piece[COL_ACC_G].to_numpy(), axis=1))
            if not 0.9 < norm < 1.1:
                raise RecordingError(f"the gravitational acceleration is not about 1 (median "
                                     f"norm {norm:.3g}): is it in g?")
            if r["quaternions"]:
                check_quaternions(piece)
            r["ok"] = True
        except (RecordingError, ValueError) as exc:
            r["problem"] = str(exc)
        rows.append(r)
    return rows


def check_recordings(paths, folder, min_samples=100, progress=None, sr=None, max_fill=MAX_FILL,
                     split=True):
    """The table of the recordings: one row per file, with `ok` and `problem`.

    A file is rejected if it cannot be read, lacks a required column, has
    missing values, a time that does not increase regularly (gaps of more
    than `max_fill` missing samples), a gravitational acceleration far from
    1 g, quaternions that are incomplete, not of unit norm or disagree with
    the gravitational acceleration, fewer than `min_samples` samples, or a
    sampling rate more than 1% away from the median rate of the others.
    `sr`: the sampling rate (Hz) of the files without a time column. With
    `split`, a recording with a longer gap is split into parts, one row each
    (`<recording>-part1`, ...), checked separately.

    Columns: recording (its path in the folder, without extension, and its
    part if there are several), path, part (from 1), ok, samples (filled
    ones included), duration_s, sr (Hz), time_from ("time", "counter" or
    "rows"), filled (samples filled), quaternions, gravity_from_quaternions,
    problem.
    """
    rows = []
    for i, path in enumerate(paths):
        rows.extend(describe(path, folder, sr=sr, max_fill=max_fill, split=split))
        if progress:
            progress(i + 1, len(paths))
    table = pd.DataFrame(rows, columns=COLUMNS)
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
