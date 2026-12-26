#!/usr/bin/env python3
"""Offline XY check on two visits to a known floor, in the ROS image.

    python3 replay_floor.py /history/test1213

The retained wall bands are already in map coordinates. This evaluates
remaining alignment drift, not a fresh run of Point-LIO or floor detection.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from map_frame import LoopCheck, find_floor, wall_cells


def keys(xy):
    return wall_cells(np.column_stack((xy, np.ones(len(xy)))), 0.)


def transform(points, pivot, fit):
    yaw, dx, dy, _ = fit
    c, s = math.cos(yaw), math.sin(yaw)
    return (points-pivot) @ np.array([[c, s], [-s, c]]) + pivot + (dx, dy)


def compare(reference, visit):
    """Estimate a small residual rigid motion on the early points, then
    check it on later points not used to choose the motion. Never add
    the visit to the reference. No fallback to the training fit alone.
    """
    train, test = np.split(visit.astype(float), [2*len(visit)//3])
    if not len(train) or not len(test):
        raise ValueError("missing floor observations")
    pivot = np.median(train, axis=0)
    check = LoopCheck()
    fit = find_floor(reference, train, pivot, 3., 2.5, 0.25, 6., check=check)
    yaw, dx, dy, overlap = fit
    # Exact and one-cell neighbours count the same for validation,
    # without wrapping around the edges of an FFT grid.
    known = np.fromiter(reference, np.int64)
    near = np.unique(np.concatenate([known+d for d in (0, 1, -1, 1 << 32, -(1 << 32))]))
    before, after = keys(test), keys(transform(test, pivot, fit))
    scores = [float(np.isin(k, near).mean()) for k in (before, after)]
    status = check.status
    if status == "unique":
        if min(len(before), len(after)) < check.MIN_CELLS or overlap < 0.8:
            status = "insufficient"
        elif math.hypot(dx, dy) > 0.75 or abs(math.degrees(yaw)) > 4:
            status = "limit"
        elif scores[1] < 0.8 or scores[1]-scores[0] < 0.05:
            status = "no_gain"
        else:
            status = "candidate"
    return status, pivot, fit, scores


def replay(folder):
    with np.load(folder/"plan.npz", allow_pickle=False) as plan:
        if tuple(plan["names"][[0, 7]]) != ("11F out", "11F back"):
            raise ValueError("expected the retained 11F outward and return wall bands")
        reference = set(keys(plan["f0"]))
        visit = plan["f7"]
    # The cache retains point order, not the individual scan times.
    # Use disjoint groups of points, not invented time intervals.
    checks = [compare(reference, group) for group in np.array_split(visit, 5)]
    for index, (status, _, fit, scores) in enumerate(checks):
        yaw, dx, dy, _ = fit
        print("group %d: %s  dx/dy %+.2f %+.2f m  yaw %+.2f deg  later overlap %.3f -> %.3f"
              % (index+1, status, dx, dy, math.degrees(yaw), *scores))

    # The returning band ends at 715 s. The 800-870 s stationary scans
    # were registered against startup separately. Neither their estimated
    # location nor a presumed return to (0,0) is an input to fitting.
    status, pivot, fit, _ = checks[-1]
    with np.load(folder/"track.npz", allow_pickle=False) as poses:
        end = poses["o"][-1, 1:3]
    with np.load(folder/"rest.npz", allow_pickle=False) as rest:
        independent = rest["true"]
    corrected = end
    if status == "candidate" and np.linalg.norm(end-pivot) <= 5:
        corrected = transform(end, pivot, fit)
    gaps = [float(np.linalg.norm(p-independent)) for p in (end, corrected)]
    print("distance to separately matched resting position (not survey truth): %.3f -> %.3f m" % tuple(gaps))
    return checks, gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true", help="require the frozen 12-13 results")
    args = parser.parse_args()
    windows, gaps = replay(args.folder)
    if args.check:
        if [row[0] for row in windows] != ["insufficient"] + ["candidate"]*4:
            raise SystemExit("11F candidate coverage changed")
        if not (0.57 < gaps[0] < 0.61 and gaps[1] < 0.25):
            raise SystemExit("unexpected 11F end position")
