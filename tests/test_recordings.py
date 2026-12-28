"""Tests of finding, reading and checking the recordings."""
import numpy as np
import pandas as pd
import pytest
from helpers import recording

from dissect import recordings as rec


@pytest.mark.parametrize("names", [
    ["time", "ax", "ay", "az", "gx", "gy", "gz", "aGx", "aGy", "aGz"],
    ["Time", "AX", "a_y", "a-z", "w_x", "WY", "w-z", "aG_x", "AG-Y", "a_G_z"],
    ["t", "ax", "ay", "az", "g_x", "g_y", "g_z", "ax_G", "ay-G", "AZG"],
    ["Timestamp", "a x", "a.y", "az", "gx", "gy", "gz", "ag_x", "agy", "agz"],
])
def test_column_names_are_matched_loosely(names):
    found = rec.match_columns(names)
    assert set(found) == set(rec.REQUIRED)
    assert found["ax_G"] == names[7] and found["gx"] == names[4] and found["time"] == names[0]


def test_two_columns_for_one_name():
    with pytest.raises(rec.RecordingError, match="two columns match 'gx'"):
        rec.match_columns(["gx", "wx"])


def test_standardize_recording_renames_and_adds_the_residual_acceleration():
    table = recording(seconds=2, quaternions=False)
    renamed = table.rename(columns={"gx": "w_x", "ax_G": "aGx", "time": "T"})
    imu = rec.standardize_recording(renamed.assign(extra=1))
    assert list(imu.columns) == rec.REQUIRED + ["ax_R", "ay_R", "az_R"]
    np.testing.assert_allclose(imu.ax_R, table.ax - table.ax_G)
    assert not rec.has_quaternions(imu)
    assert rec.has_quaternions(rec.standardize_recording(recording(seconds=2)))


def write(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix
    if suffix == ".csv":
        table.to_csv(path, index=False)
    elif suffix == ".txt":
        table.to_csv(path, index=False, sep="\t")
    elif suffix == ".dat":
        table.to_string(path, index=False)
    elif suffix == ".parquet":
        table.to_parquet(path)
    else:
        pd.to_pickle(table, path)
    return path


@pytest.mark.parametrize("name", ["a.csv", "a.txt", "a.dat", "a.parquet", "a.pkl"])
def test_read_each_file_type(tmp_path, name):
    table = recording(seconds=2)
    imu = rec.read_recording(write(table, tmp_path / name))
    np.testing.assert_allclose(imu[["time", "gx", "az_G", "qw"]], table[["time", "gx", "az_G", "qw"]],
                               rtol=1e-6, atol=1e-5)  # .dat: 6 digits


def test_pickles_of_dicts_and_structured_arrays(tmp_path):
    table = recording(seconds=2, quaternions=False)
    pd.to_pickle(table.to_dict("list"), tmp_path / "d.pkl")
    pd.to_pickle(table.to_records(index=False), tmp_path / "s.pkl")
    pd.to_pickle(table.to_numpy(), tmp_path / "bare.pkl")
    for name in ("d.pkl", "s.pkl"):
        assert len(rec.read_recording(tmp_path / name)) == len(table)
    with pytest.raises(rec.RecordingError, match="not a table with named columns"):
        rec.read_recording(tmp_path / "bare.pkl")


def test_find_files_searches_subfolders(tmp_path):
    for name in ("a.csv", "sub/b.CSV", "sub/deeper/c.csv", "d.txt", "sub/e.parquet"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    found = [p.relative_to(tmp_path).as_posix() for p in rec.find_files(tmp_path, "csv")]
    assert found == ["a.csv", "sub/b.CSV", "sub/deeper/c.csv"]
    assert [p.name for p in rec.find_files(tmp_path, "parquet")] == ["e.parquet"]


def test_check_recordings(tmp_path):
    good = recording(seconds=4, quaternions=False)
    gap = good.drop(index=range(300, 400))
    backwards = good.copy()
    backwards.loc[10, "time"] = 0
    other_rate = recording(seconds=4, sr=200, quaternions=False)
    nan = good.copy()
    nan.loc[5, "gy"] = np.nan
    not_g = good.copy()
    not_g[["ax_G", "ay_G", "az_G"]] *= 9.81
    files = {"good": good, "sub/good2": recording(seconds=4, seed=1), "gap": gap,
             "backwards": backwards, "rate": other_rate, "nan": nan, "not_g": not_g,
             "short": good.iloc[:20], "columns": good.drop(columns="ay_G")}
    paths = [write(t, tmp_path / f"{name}.csv") for name, t in files.items()]
    table = rec.check_recordings(paths, tmp_path).set_index("recording")
    assert table.ok.to_dict() == {"good": True, "sub/good2": True, "gap": False,
                                  "backwards": False, "rate": False, "nan": False,
                                  "not_g": False, "short": False, "columns": False}
    problems = table.problem
    assert "gap in the time" in problems.gap
    assert "does not always increase" in problems.backwards
    assert "sampling rate 200 Hz, the others 300 Hz" == problems.rate
    assert "gy" in problems.nan and "is it in g" in problems.not_g
    assert "fewer than 100 samples" == problems.short and "ay_G" in problems.columns
    assert table.loc["sub/good2", "quaternions"] and not table.loc["good", "quaternions"]
    assert table.loc["good", "sr"] == pytest.approx(300) and table.loc["good", "samples"] == 1200
    assert rec.common_rate(table) == pytest.approx(300)


@pytest.mark.parametrize("names", [["qw", "qx", "qy", "qz"], ["QW", "q_x", "q-y", "Q.z"],
                                   ["quat_w", "quat_x", "quat_y", "quat_z"],
                                   ["Quaternion_W", "quaternion-x", "quaternionY", "quaternion_z"]])
def test_quaternion_names(names):
    found = rec.match_columns(names)
    assert [found[q] for q in ["qw", "qx", "qy", "qz"]] == names


def test_numbered_quaternions_are_not_accepted():
    assert rec.match_columns(["q0", "q1", "q2", "q3", "w"]) == {}


def test_incomplete_quaternions():
    table = recording(seconds=1).rename(columns={"qw": "q_scalar"})
    with pytest.raises(rec.RecordingError, match="incomplete quaternions: qw missing"):
        rec.standardize_recording(table)


def test_quaternions_must_agree_with_gravity():
    imu = rec.standardize_recording(recording(seconds=4, tilt=60))
    assert rec.check_quaternions(imu) < 1e-6
    wrong = imu.copy()
    wrong[["qx", "qy", "qz"]] *= -1  # the inverse rotation: Earth into head
    with pytest.raises(rec.RecordingError, match="disagree with the gravitational"):
        rec.check_quaternions(wrong)
    scalar_first = imu.copy()  # (w, x, y, z) written under the names (x, y, z, w)
    scalar_first[["qx", "qy", "qz", "qw"]] = imu[["qw", "qx", "qy", "qz"]].to_numpy()
    with pytest.raises(rec.RecordingError, match="disagree"):
        rec.check_quaternions(scalar_first)
    scaled = imu.copy()
    scaled[["qx", "qy", "qz", "qw"]] *= 1.01
    with pytest.raises(rec.RecordingError, match="not unit quaternions"):
        rec.check_quaternions(scaled)


def test_bad_quaternions_reject_the_file(tmp_path):
    good = recording(seconds=4, tilt=60)
    nan = good.copy()
    nan.loc[3, "qx"] = np.nan
    flipped = good.copy()
    flipped[["qx", "qy", "qz"]] *= -1
    partial = good.drop(columns="qz")
    paths = [write(t, tmp_path / f"{name}.csv") for name, t in
             {"good": good, "nan": nan, "flipped": flipped, "partial": partial}.items()]
    table = rec.check_recordings(paths, tmp_path).set_index("recording")
    assert table.ok.to_dict() == {"good": True, "nan": False, "flipped": False, "partial": False}
    assert "qx" in table.problem.nan and "disagree" in table.problem.flipped
    assert "incomplete quaternions: qz missing" in table.problem.partial
