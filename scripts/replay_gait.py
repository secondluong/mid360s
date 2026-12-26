#!/usr/bin/env python3
"""Compare old and guarded stride learning using retained raw pose and IMU
logs. Requires the ROS image for the same attitude conversion as MapFrame.
These logs lack live freshness/visibility guards and labelled actions.
"""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from map_frame import STRIDE_HELD, q_matrix
from pace import GaitProfile, Pace, Shake, Stride
from replay_fusion import HISTORY
from sight import Paces
from tunnel import Tunnel


def replay(path):
    raw = np.loadtxt(path.with_name("raw.csv"), delimiter=",", usecols=range(1, 9))
    imu, scans = [], []
    with path.open() as f:
        t0 = float(next(f).split("=")[1])
        for line in f:
            if line.startswith(("i,", "t,")):
                target = imu if line.startswith("i,") else scans
                target.append(tuple(map(float, line.split(",")[1:5])))
    if not imu or not scans or not np.isfinite(raw).all():
        raise ValueError("missing or invalid recording")
    profile, steps, shake, pace = GaitProfile(), Paces(), Shake(), Pace()
    old, guarded, tunnel = Stride(), Stride(), Tunnel()
    counts = Counter()
    a = j = 0
    stamp, inside = -math.inf, False
    for row in raw:
        t = row[0]-t0
        while a < len(imu) and imu[a][0] <= t:
            ti, x, y, z = imu[a]
            a += 1
            acc = math.sqrt(x*x+y*y+z*z)
            shake.add(acc)
            n = steps.n
            steps.add(ti, acc)
            if n != steps.n:
                pace.step(ti, shake.now)
        while j < len(scans) and scans[j][0] <= t:
            stamp, ratio, _, inside = scans[j]
            j += 1
            tunnel.add(None if ratio < 0 else ratio)
        # Same geometry gate for both arms; no wall-based calibration.
        held = not inside and t-stamp < 1.2 and tunnel.sure and tunnel.median > STRIDE_HELD
        old.add(t, row[1], row[2], steps.n, held)
        result = profile.train(guarded, t, tuple(row[1:4]), q_matrix(row[4:]), steps.n,
                               shake.now, pace.possible_run(t), held)
        if result:
            counts[result[0]] += 1
    return old, guarded, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    for name in HISTORY:
        path = args.history/name
        if path.suffix != ".csv":
            continue
        old, guarded, counts = replay(path)
        print(path.parent.name, "stride %.3f -> %.3f m; retained windows %d -> %d" %
              (old.m, guarded.m, len(old.found), len(guarded.found)), dict(counts))
        if path.parent.name == "work3":
            if old.found or guarded.found:
                raise ValueError("trained on the stationary work log")
        elif min(len(old.found), len(guarded.found)) < Stride.FIRST or abs(guarded.m-old.m) > 0.05:
            raise ValueError("lost calibration or changed learned stride by >5 cm")


if __name__ == "__main__":
    main()
