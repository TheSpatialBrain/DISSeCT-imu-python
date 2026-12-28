"""Small synthetic recordings for the tests."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def recording(seconds=40, sr=300, seed=0, quaternions=True, start=0.0, tilt=0.0):
    """A head that alternates between still and moving periods (2 s each).

    Columns: time (s), ax, ay, az (g), gx, gy, gz (degrees/s), ax_G, ay_G,
    az_G (g) and, with `quaternions`, qx, qy, qz, qw: the attitude obtained
    by integrating the angular velocity, the gravitational acceleration being
    the vertical in the frame of the head. The head starts tilted by `tilt`
    degrees about its x and y axes.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    moving = (np.floor(t / 2) % 2 == 1)[:, None]
    gyr = rng.normal(0, 2, (n, 3)) + moving * 60 * np.sin(2 * np.pi * np.array([1.5, 3, 5]) * t[:, None])
    steps = R.from_rotvec(np.radians(gyr) / sr)
    attitude = [R.from_euler("xy", [tilt, tilt], degrees=True)]
    for step in steps[:-1]:
        attitude.append(attitude[-1] * step)
    attitude = R.concatenate(attitude)
    acc_G = attitude.inv().apply([0, 0, 1.0])
    acc = acc_G + rng.normal(0, 0.01, (n, 3)) + moving * 0.2 * np.sin(2 * np.pi * 4 * t)[:, None]
    table = pd.DataFrame(np.hstack([acc, gyr, acc_G]),
                         columns=["ax", "ay", "az", "gx", "gy", "gz", "ax_G", "ay_G", "az_G"])
    table.insert(0, "time", start + t)
    if quaternions:
        table[["qx", "qy", "qz", "qw"]] = attitude.as_quat()
    return table
