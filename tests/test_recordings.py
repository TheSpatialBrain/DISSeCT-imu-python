"""Tests of finding, reading and checking the recordings."""
import numpy as np
import pandas as pd
import pytest
from helpers import recording
from scipy.spatial.transform import Rotation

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
    assert list(imu.columns) == rec.REQUIRED + ["ax_R", "ay_R", "az_R", "row", "part"]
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
    table = rec.check_recordings(paths, tmp_path, split=False).set_index("recording")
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
    # split at the gap instead: two parts, both accepted
    split = rec.check_recordings(paths, tmp_path).set_index("recording")
    assert split.loc[["gap-part1", "gap-part2"], "ok"].all()
    assert split.loc[["gap-part1", "gap-part2"], "part"].tolist() == [1, 2]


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


def test_time_from_a_counter_with_lost_samples_filled():
    table = recording(seconds=4, tilt=40)
    counter = np.arange(len(table)) + 831811
    lost = [100, 101, 500, 900, 901, 902]  # 2, 1 and 3 samples in a row
    kept = table.drop(index=lost).drop(columns="time").assign(counter=np.delete(counter, lost))
    with pytest.raises(rec.RecordingError, match="give the sampling rate"):
        rec.standardize_recording(kept)
    imu = rec.standardize_recording(kept, sr=300)
    assert imu.attrs == {"time_from": "counter", "filled": 6, "parts": 1,
                         "gravity_from_quaternions": False}
    assert (imu.row[lost] == -1).all() and imu.counter.tolist() == counter.tolist()
    assert len(imu) == len(table)
    np.testing.assert_allclose(imu.time, np.arange(len(table)) / 300, atol=1e-12)
    np.testing.assert_allclose(imu.drop(index=lost)[["gx", "az_G", "qw"]].to_numpy(),
                               table.drop(index=lost)[["gx", "az_G", "qw"]].to_numpy())
    # filled: linear for the signals, slerp for the quaternions (close to the truth)
    assert imu.gx[100] == pytest.approx(table.gx[99] + (table.gx[102] - table.gx[99]) / 3)
    np.testing.assert_allclose(np.linalg.norm(imu[["qx", "qy", "qz", "qw"]], axis=1), 1)
    angle = (Rotation.from_quat(imu.loc[lost, ["qx", "qy", "qz", "qw"]].to_numpy())
             * Rotation.from_quat(table.loc[lost, ["qx", "qy", "qz", "qw"]].to_numpy()).inv())
    assert np.degrees(angle.magnitude()).max() < 1


def test_longer_gaps_split_or_reject():
    table = recording(seconds=2, quaternions=False).drop(index=range(100, 106))
    with pytest.raises(rec.RecordingError, match="6 missing samples, at most 5 filled"):
        rec.standardize_recording(table, split=False)
    split = rec.standardize_recording(table)
    assert split.attrs["parts"] == 2 and split.attrs["filled"] == 0
    assert (split.part == 1).sum() == 100 and len(split) == len(table)
    assert rec.standardize_recording(table, max_fill=6).attrs["filled"] == 6
    one = recording(seconds=2, quaternions=False).drop(index=[300])
    with pytest.raises(rec.RecordingError, match="1 missing samples, at most 0 filled"):
        rec.standardize_recording(one, max_fill=0, split=False)


def test_time_from_the_rows():
    table = recording(seconds=2, quaternions=False).drop(columns="time")
    imu = rec.standardize_recording(table, sr=200)
    assert imu.attrs["time_from"] == "rows" and imu.attrs["filled"] == 0
    np.testing.assert_allclose(imu.time, np.arange(len(table)) / 200)
    # a time column wins over the given rate
    assert rec.standardize_recording(recording(seconds=2), sr=200).attrs["time_from"] == "time"


def test_gravity_from_the_quaternions():
    table = recording(seconds=2, tilt=50)
    imu = rec.standardize_recording(table.drop(columns=["ax_G", "ay_G", "az_G"]))
    assert imu.attrs["gravity_from_quaternions"]
    np.testing.assert_allclose(imu[["ax_G", "ay_G", "az_G"]], table[["ax_G", "ay_G", "az_G"]],
                               atol=1e-12)
    np.testing.assert_allclose(imu.ax_R, table.ax - table.ax_G, atol=1e-12)
    with pytest.raises(rec.RecordingError,
                       match=r"missing columns: ax_G, ay_G, az_G \(or the quaternions\)"):
        rec.standardize_recording(table.drop(columns=["ax_G", "ay_G", "az_G", "qw", "qx", "qy", "qz"]))


def test_check_recordings_with_a_sampling_rate(tmp_path):
    table = recording(seconds=4, tilt=40)
    like_ebrains = table.drop(columns=["time", "ax_G", "ay_G", "az_G"]).assign(
        counter=np.arange(len(table))).drop(index=[10, 11, 700])
    like_ebrains[["counter", "ax", "ay", "az", "gx", "gy", "gz", "qx", "qy", "qz", "qw"]].to_csv(
        tmp_path / "ebrains.csv", index=False)
    recording(seconds=4, seed=1).to_csv(tmp_path / "with_time.csv", index=False)
    paths = rec.find_files(tmp_path, "csv")
    assert not rec.check_recordings(paths, tmp_path).ok.iloc[0]
    checks = rec.check_recordings(paths, tmp_path, sr=300).set_index("recording")
    assert checks.ok.all()
    assert checks.time_from.to_dict() == {"ebrains": "counter", "with_time": "time"}
    assert checks.filled.to_dict() == {"ebrains": 3, "with_time": 0}
    assert checks.gravity_from_quaternions.to_dict() == {"ebrains": True, "with_time": False}
    assert checks.loc["ebrains", "samples"] == len(table)
