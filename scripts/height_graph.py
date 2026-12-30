#!/usr/bin/env python3
"""Offline vertical loop adjustment. No ROS, no edits to recorded poses.

    python3 scripts/height_graph.py ride-123.csv --output comparison.csv

Only use links already confirmed by ReturnHeight in one raw map. Neither
proximity alone nor the end of a recording implies a return to the start.
"""

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Keyframe(NamedTuple):
    t: float
    x: float
    y: float
    z: float
    ref: float   # earlier keyframe time, or t when there is no link
    dz: float    # measured local vertical separation, including real grade


class Result(NamedTuple):
    offset: np.ndarray
    reason: str
    links: int
    before: tuple = ()
    after: tuple = ()

    def summary(self):
        return dict(status=self.reason, links=self.links,
                    max_m=round(float(np.max(np.abs(self.offset))), 4),
                    held_out_before_m=self.before, held_out_after_m=self.after)


def _link_weights(s, i, j, knots):
    """Each offset[i] - offset[j] touches at most four knots."""
    positions = np.column_stack((s[i], s[j]))
    left = np.searchsorted(knots, positions, side="right").clip(1, len(knots)-1) - 1
    fraction = (positions-knots[left]) / (knots[left+1]-knots[left])
    a, b = left.T
    u, v = fraction.T
    return (np.column_stack((a, a+1, b, b+1)),
            np.column_stack((1-u, u, v-1, -v)))


def _prior(n, spacing):
    # Squared differences between adjacent knots, with knot zero fixed,
    # plus a penalty for moving away from the online estimate.
    scale = (0.08 / (0.004 * spacing))**2
    prior = np.zeros((n, n))
    np.fill_diagonal(prior, 2*scale + (0.08 / 0.25)**2)
    prior[-1, -1] -= scale
    np.fill_diagonal(prior[1:], -scale)
    np.fill_diagonal(prior[:, 1:], -scale)
    return prior


def _solve(cols, coeff, target, prior):
    """Huber reweighting with a compact normal matrix for each iteration."""
    size = len(prior)+1
    # Accumulate all 4x4 products, including repeated indices when both
    # endpoints share a knot. Drop the fixed row/column only at solve time.
    pairs = (cols[:, :, None]*size + cols[:, None, :]).ravel()
    products = coeff[:, :, None]*coeff[:, None, :]
    bias = np.zeros(size)
    for _ in range(4):
        residual = np.sum(coeff*bias[cols], axis=1) - target
        weight = 0.10 / np.maximum(0.10, np.abs(residual))
        normal = np.bincount(pairs, (products*weight[:, None, None]).ravel(),
                             minlength=size*size).reshape(size, size)
        rhs = np.bincount(cols.ravel(), (coeff*(weight*target)[:, None]).ravel(),
                          minlength=size)
        bias[1:] = np.linalg.solve(normal[1:, 1:] + prior, rhs[1:])
    return bias


def _folds(t, i, j):
    """Hold out 20 s blocks with 13 s on either side and disjoint endpoints."""
    blocks = (t[i]-t[i[0]]) / 20
    held = np.zeros(len(t), dtype=bool)
    for fold in range(3):
        phase = (blocks-fold) % 3
        test = phase < 1
        # A later visit can reuse an earlier reference, or even refer to
        # a prior return. Filtering by the current timestamp alone leaks
        # the same recorded height into both the fit and its evaluation.
        held.fill(False)
        held[i[test]] = True
        held[j[test]] = True
        train = (phase >= 1.65) & (phase < 2.35) & ~held[i] & ~held[j]
        yield train, test


def adjust(keys):
    """One uninterrupted map segment. Return the original track on
    insufficient support, poor held-out performance or excessive motion.
    """
    if not keys:
        raise ValueError("empty segment")
    a = np.asarray(keys, dtype=float)
    t, x, y, z, ref, dz = a.T
    if not np.isfinite(a).all() or np.any(np.diff(t) <= 0):
        raise ValueError("invalid keyframe or timeline")
    # Four decimals in the ride log. A reference before logging started
    # (or on the far side of a reset) is unavailable, not a nearby pose.
    index = np.searchsorted(t, ref-0.0002).clip(max=len(t)-1)
    i = np.flatnonzero((np.abs(t[index]-ref) <= 0.0002) & (t-ref >= 30)
                       & (t-ref <= 1800) & (np.abs(dz) <= 0.7))
    unchanged = Result(np.zeros(len(keys)), "insufficient", len(i))
    if len(i) < 30:
        return unchanged
    j = index[i]
    if len(np.unique(j)) < 30 or t[i[-1]]-t[i[0]] < 60 or np.ptp(t[j]) < 60:
        return unchanged
    # The correction is constant at a halt, outside the supported span
    # and across missing intervals. Do not invent travel through the gap.
    travel = np.hypot(np.diff(x), np.diff(y))
    travel[(travel < 0.25) | (np.diff(t) > 2.5) | (travel > 4*np.diff(t))] = 0
    s = np.r_[0., np.cumsum(travel)]
    s = np.clip(s-s[j.min()], 0., s[i[-1]]-s[j.min()])
    if s[-1] < 60:
        return unchanged
    # Interpolate knot corrections by distance. Bound memory even for a
    # long recording. Each row constrains offset[i] - offset[j].
    n = min(192, int(np.ceil(s[-1]/10)))
    spacing = s[-1]/n
    knots = np.linspace(0, s[-1], n+1)
    cols, coeff = _link_weights(s, i, j, knots)
    prior = _prior(n, spacing)
    target = z[j]+dz[i]-z[i]
    # Count distinct historical observations, not repeated pairings.
    # Scores compare against the online baseline, not ground truth.
    error = np.empty(len(i))
    for train, test in _folds(t, i, j):
        if len(np.unique(j[test])) < 5 or len(np.unique(j[train])) < 10:
            return unchanged
        fit = _solve(cols[train], coeff[train], target[train], prior)
        error[test] = target[test] - np.sum(coeff[test]*fit[cols[test]], axis=1)
    before = np.percentile(np.abs(target), [50, 90])
    after = np.percentile(np.abs(error), [50, 90])
    report = unchanged._replace(before=tuple(before.round(4)), after=tuple(after.round(4)))
    if after[0] > before[0]-0.005 or after[1] > before[1]:
        return report._replace(reason="no_gain")
    bias = _solve(cols, coeff, target, prior)
    if (not np.isfinite(bias).all() or np.max(np.abs(bias)) > 0.5
            or np.max(np.abs(np.diff(bias))) > 0.01*spacing):
        return report._replace(reason="limit")
    # On opposite sidewalks projected separation and simple height
    # agreement may move in opposite directions. Flag the comparison
    # rather than assuming either path was at the other one's height.
    gap = np.percentile(np.abs(z[i]-z[j]), [50, 90])
    proposed_gap = np.percentile(np.abs(dz[i]-error), [50, 90])
    review = np.any(proposed_gap > gap+0.05)
    return report._replace(offset=np.interp(s, knots, bias), reason="review" if review else "candidate")


def segments(lines):
    """Break on a new map, restart, detector reset or clock discontinuity."""
    keys, current = [], None
    for row in csv.reader(lines):
        if not row or row[0] != "g1":
            continue
        _, stamp, frame, instance, reset, *fields = row
        t = float(stamp)
        x, y, z, age, dz = map(float, fields)
        if keys and (current != (frame, instance) or int(reset)
                     or not 0 < t-keys[-1].t <= 90 or len(keys) >= 3600):
            yield current, keys
            keys = []
        current = frame, instance
        keys.append(Keyframe(t, x, y, z, t-age, dz))
    if not keys:
        raise ValueError("no g1 keyframes in this log")
    yield current, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, help="new comparison CSV, never overwrite")
    args = parser.parse_args()
    with args.log.open() as f:
        runs = [(name, keys, adjust(keys)) for name, keys in segments(f)]
    for name, _, result in runs:
        print(*name, result.summary())
    if args.output:
        with args.output.open("x", newline="") as f:
            out = csv.writer(f)
            out.writerow(("segment", "frame", "instance", "time", "x", "y", "online_z", "candidate_z", "status"))
            for k, (name, keys, result) in enumerate(runs):
                for point, correction in zip(keys, result.offset):
                    out.writerow((k, *name, *point[:4], point.z+correction, result.reason))


if __name__ == "__main__":
    main()
