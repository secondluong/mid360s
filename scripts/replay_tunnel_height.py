#!/usr/bin/env python3
"""Controlled ReturnHeight replay from ROS1 odometry (requires rosbags).

Only the path shape is recorded. The return, timing, local up, sidewalk
offset and height bias are synthetic, not a survey of real tunnel accuracy.
"""

import argparse
from pathlib import Path

import numpy as np

from tunnel import ReturnHeight


def segment(path, store):
    """Pick one long, nearly straight 201-pose stretch per bag."""
    from rosbags.rosbag1 import Reader

    poses = []
    with Reader(path) as bag:
        odom = [c for c in bag.connections if c.topic == "/pointlio/raw/odom"]
        if not odom:
            return None
        for conn, _, raw in bag.messages(connections=odom):
            msg = store.deserialize_ros1(raw, conn.msgtype)
            stamp = msg.header.stamp
            p = msg.pose.pose.position
            poses.append((stamp.sec + stamp.nanosec*1e-9, p.x, p.y, p.z))

    return select_segment(np.asarray(poses))


def select_segment(poses):
    """Normalize the actual time span, including both recorded endpoints."""
    best, selected = 10., None
    for start in range(0, len(poses)-200, 10):
        s = poses[start:start+201]
        length = np.linalg.norm(s[-1, 1:3]-s[0, 1:3])
        if length <= best or not np.isfinite(s).all():
            continue
        dt = np.diff(s[:, 0])
        steps = np.linalg.norm(np.diff(s[:, 1:], axis=0), axis=1)
        if min(dt) <= 0 or max(dt) > .3 or max(steps) > .7 or length < .85*steps.sum():
            continue
        best, selected = length, s
    if selected is None:
        return None
    times = selected[:, 0]-selected[0, 0]
    samples = np.linspace(0., times[-1], len(times))
    xyz = np.column_stack([np.interp(samples, times, z) for z in selected[:, 1:].T])
    return xyz-xyz[0]


def resample(xyz, speed):
    """Change nominal end-to-end speed while keeping local speed variation."""
    duration = np.linalg.norm(xyz[-1, :2]-xyz[0, :2]) / speed
    # Round the duration to a whole number of 10 Hz intervals, not the
    # endpoint. Reversing the path must sample the same physical points.
    samples = np.linspace(0., len(xyz)-1, max(1, round(10*duration))+1)
    indices = np.arange(len(xyz))
    return np.column_stack([np.interp(samples, indices, z) for z in xyz.T])


def replay(walk, back, bias):
    h = ReturnHeight()
    up = (0., 0., 1.)
    for i, p in enumerate(walk):
        h.add(i/10, p, up, p[2])
    total = peak = 0.
    start = max(60., (len(walk)-1)/10 + 31.)
    for i, p in enumerate(back):
        dz = h.add(start+i/10, p, up, p[2]+bias+total)
        if not np.isfinite(dz) or abs(dz) > .00401 or (h.link and len({vote[1] for vote in h.matches}) < 5):
            raise ValueError("rate or independent vote limit violated")
        total += dz
        peak = max(peak, abs(total))
    return total, peak


def check_pass(walk, rev, side):
    """Keep signed cases separate so opposite errors cannot cancel out."""
    offset = 2*side + [0., 0., .3]
    errors = {}
    failures = []
    for lane in (1, -1):
        back = rev + lane*offset
        for bias in (-.8, .8):
            correction, _ = replay(walk, back, bias)
            errors[lane, bias] = abs(bias+correction)
            if errors[lane, bias] > abs(bias)+1e-9:
                failures.append(f"worsened bias {bias:+} lane {lane:+}")
        for name, other, bias in (
                ("no bias", back, 0.),
                ("different level", rev+[0., 0., lane*2.5], -.8*lane),
                ("too far", rev+lane*8*side, -.8*lane),
                ("same direction", back[::-1], -.8*lane)):
            _, peak = replay(walk, other, bias)
            if peak > 1e-9:
                failures.append(f"{name} lane {lane:+}")
    return errors, failures


def main():
    from rosbags.typesys import Stores, get_typestore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bags", type=Path, help="directory of completed ROS1 .bag files")
    args = parser.parse_args()
    store = get_typestore(Stores.ROS1_NOETIC)
    paths = {}
    for bag in sorted(args.bags.glob("*.bag")):
        path = segment(bag, store)
        if path is not None:
            paths[bag.name] = path
    if not paths:
        parser.error("no suitable /pointlio/raw/odom segments")
    print(f"{len(paths)} recorded paths; simulated returns on both sides with +/-0.8 m bias")
    fast_slow = {(lane, bias): [] for lane in (1, -1) for bias in (-.8, .8)}
    failures = controls = 0
    for out, back in ((1., 1.), (1.4, .65), (1.6, .6), (1.8, .6), (2., .55)):
        residuals = []
        for name, p in paths.items():
            v = p[-1, :2]/np.linalg.norm(p[-1, :2])
            side = np.array([-v[1], v[0], 0.])
            walk, rev = resample(p, out), resample(p[::-1], back)
            errors, failed = check_pass(walk, rev, side)
            controls += 8
            failures += len(failed)
            if failed:
                print(f"{name} {out}/{back} m/s: {', '.join(failed)}")
            residuals.extend(errors.values())
            if out > back:
                for case, error in errors.items():
                    fast_slow[case].append(error)
        print(f"{out}/{back} m/s: improved {sum(r < .8 for r in residuals)}/{len(residuals)}, "
              f"mean absolute residual {np.mean(residuals):.4f} m")
    for (lane, bias), errors in fast_slow.items():
        print(f"Fast/slow lane {lane:+}, bias {bias:+} m: improved "
              f"{sum(r < .8 for r in errors)}/{len(errors)}, mean absolute residual {np.mean(errors):.4f} m")
    print(f"{controls} negative controls; {failures} unwanted corrections or worsened cases")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
