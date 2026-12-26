#!/usr/bin/env python3
"""Offline policy regression. No ROS, live topics, or changes to input files.

  python3 scripts/replay_fusion.py ride-*.csv
  python3 scripts/replay_fusion.py --history /path/to/retained/recordings

New q1 rows replay every decision. Older recordings can check only the
observations they kept, never absolute accuracy or full tracking quality.
"""

import argparse
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np

from fusion import Decision, Evidence, Fusion, ImuClock, WallPace, decide, horizontal
from height_graph import Keyframe, adjust
from pace import Pace, Shake
from replay_ride import replay
from sight import BLIND_M, DISTANT_M, Paces, Sight, ViewGuard
from tunnel import LAG_S, ReturnHeight, Tunnel


def snapshots(lines):
    counts = Counter()
    for n, line in enumerate(lines, 1):
        if not line.startswith("q1,"):
            continue
        _, stamp, *row = line.strip().split(",")
        if len(row) != len(Evidence._fields) + len(Decision._fields):
            raise ValueError("incomplete q1 row %d" % n)
        e = Evidence(*[x if key in ("sight", "phase", "geometry") else int(x)
                       for key, x in zip(Evidence._fields, row)])
        expected = Decision(*row[len(e):])
        actual = decide(e)
        if actual != expected:
            raise ValueError("line %d, t=%s: %s != recorded %s" % (n, stamp, actual, expected))
        counts[actual.level] += 1
    if not counts:
        raise ValueError("no q1 snapshots; older logs need a partial history test")
    return dict(counts)


def geometry(scans, feedback, matches, first_pose):
    """Replay the tunnel detector and XY policy, NOT the missing Z/age checks."""
    model, tunnel = Fusion(), Tunnel()
    stats = Counter()
    frames = iter(feedback)
    h = next(frames, None)
    walls = {m[0]: m[1] for m in matches if m[1] >= 0}
    for t, ratio, _, recorded, *_ in scans:
        while h is not None and h[0] <= t:
            model.feedback(h[0], h[1], h[5] > -5, math.hypot(h[2], h[3]))
            h = next(frames, None)
        ratio = None if ratio < 0 else ratio
        model.surfaces(t, ratio, 0, walls.get(t))
        # Before the first pose there is no orientation to level a scan.
        # _look_for_tunnel logs -1 but does not advance the median window.
        inside = tunnel.inside if ratio is None and t < first_pose else tunnel.add(ratio)
        e = model.sample("unknown", "unknown", -1, -1, -1, None, t, inside)
        source = horizontal(e)
        stats[source] += 1
        stats["scans"] += 1
        stats["inside"] += int(inside)
        stats["conflict"] += e.conflict
        stats["changed"] += int(inside != bool(recorded))
    return stats


def pace_comparison(scans, feedback, matches, imu):
    """Partial, fixed-input comparison, not a rerun of the filter.

    Rebuild the same 10 Hz requests from the recorded stride, IMU and
    texture shifts. Old logs lack receipt ages, far counts and Z support,
    so report candidates BEFORE those vetoes, not actual applied changes.
    Score only against later wall shifts, never those used in the proposal.
    """
    walk, steps, shake, pace = WallPace(), Paces(), Shake(), Pace()
    walls = {t: (v, stop) for t, v, stop in matches}
    stats, errors = Counter(), []
    recent = deque(maxlen=40)
    events, frames = iter(scans), iter(feedback)
    scan, frame = next(events, None), next(frames, None)
    last_score = stamp = paced = -math.inf
    inside = stopped = False
    # These files have no monotonic receipt time. Replay only sensor
    # intervals; equal stamps may be a consequence of CSV rounding.
    clock, accepted = ImuClock(), 0
    for t, x, y, z, *gyro in imu:
        if not all(map(math.isfinite, (t, x, y, z, *gyro))):
            raise ValueError("non-finite IMU in history")
        if clock.stamp is not None and t < clock.stamp:
            raise ValueError("IMU clock reversal needs receipt times")
        event = clock.accept(t, t)
        if not event:
            stats["same_stamp"] += 1
            continue
        if event == "gap":
            stats["imu_gaps"] += 1
            shake, pace, walk = Shake(), Pace(pace.stride), WallPace()
            recent.clear()
            stopped, paced = False, -math.inf
            stamp = -math.inf
        accepted += 1
        while scan is not None and scan[0] <= t:
            stamp, ratio, _, inside, pace.stride, _ = scan
            v, stopped = walls.get(stamp, (-1, False))
            weak = inside and 0 <= ratio < Tunnel.OUT and stamp in walls
            if not weak:
                recent.clear()
            # These shifts span ~2 s. Leave an extra 0.3 s for sampling
            # jitter and use each future reference window at most once.
            horizon = LAG_S + 0.3
            if v >= 0 and stamp-last_score >= horizon:
                prior = next((r for r in reversed(recent) if stamp-r[0] >= horizon), None)
                if prior and stamp-prior[0] < horizon+0.15 and prior[3] == "blend":
                    errors.append((abs(prior[1]-v), abs(prior[2]-v)))
                    last_score = stamp
            walk.observe(stamp, weak, v)
            scan = next(events, None)
        while frame is not None and frame[0] <= t:
            paced = frame[0] if frame[1] == 2 and frame[5] > -5 else -math.inf
            frame = next(frames, None)
        a = math.sqrt(x*x + y*y + z*z)
        shake.add(a)
        n = steps.n
        steps.add(t, a)
        if steps.n != n:
            pace.step(t, shake.now if inside else 0.0)
        if (accepted-1) % 20:
            continue
        speed, sigma, _ = pace.say(t, shake.now)
        if not inside or t-stamp >= 2:
            continue
        gait = pace.gait(t, shake.now, speed)
        if stopped and t-stamp < 1:
            stats["wall_stop"] += 1
            recent.clear()
            continue
        stats[gait] += 1
        if t-paced >= 0.6:
            recent.clear()
            continue
        update = walk.propose(t, speed, sigma, gait)
        if (abs(update.speed-speed) > 0.100001 or update.sigma < sigma
                or (update.speed != speed and (speed <= 0 or update.speed <= 0))):
            raise ValueError("unsafe pace change at %.3f" % t)
        stats[update.reason] += 1
        recent.append((t, speed, update.speed, update.reason))
    result = dict(stats, imu_accepted=accepted, wall_readings=sum(v >= 0 for v, _ in walls.values()),
                  future_samples=len(errors))
    if errors:
        result["future_wall_mae_mps"] = np.mean(errors, axis=0).round(4).tolist()
    return result


def smoke(data):
    # Distance histogram edges are in metres. A bin straddling 0.5 m
    # cannot tell us the number of usable returns.
    idx, = np.flatnonzero(data["edges"] == BLIND_M)
    outer, = np.flatnonzero(data["edges"] == DISTANT_M)
    times, bins = data["t"], data["rh"]
    counts, distant = bins[:, idx:].sum(axis=1), bins[:, outer:].sum(axis=1)
    if len(times) != len(counts) or not np.all(np.diff(times) > 0):
        raise ValueError("bad scan timeline")
    sight, periods, guard = Sight(), [], ViewGuard()
    extra = Counter()
    start = None
    for t, far, beyond in zip(times, counts, distant):
        event = sight.add(t, far)
        state = guard.add(t, int(far), int(beyond))
        if not sight.blind and state != "clear":
            extra[state] += 1
        if event == "blind":
            start = t
        elif event == "sees":
            periods.append(round(t-start, 1))
            start = None
        if sight.blind:
            e = Evidence("blind", "unknown", -1, -1, -1, far, state, 0, 0, -1, 0)
            if decide(e) != Decision("lost", "blind"):
                raise ValueError("blind scan was trusted at %.3f" % t)
    if start is not None:
        raise ValueError("never recovered visibility")
    return {"blind_seconds": periods, "scans": len(times), "outside_blind": dict(extra)}


def height_comparison(data, cache, long_route):
    """Fixed raw odometry and local verticals, not a closed-loop LIO test.
    Interpolation aligns recorded output to the 0.15 s callback delay used
    to build the saved levelling cache. Never supply a target end height.
    """
    raw, output, scans = data["p"], data["o"], data["t"]
    level = np.load(cache, allow_pickle=False)
    times, xyz = raw[:, 0], raw[:, 1:4]
    if not np.array_equal(level[:, 0], times) or not np.isfinite(level[:, 4:7]).all():
        raise ValueError("wrong or invalid levelling cache")
    old = np.interp(times+0.15, output[:, 0], output[:, 4])
    xy = np.column_stack([np.interp(times+0.15, output[:, 0], output[:, c]) for c in (1, 2)])
    inside = scans[np.maximum(0, np.searchsorted(scans[:, 0], times)-1), 3] > 0
    model, total, new = ReturnHeight(), 0., old.copy()
    segments, warnings = [], []
    checked, warning = 0, False
    for i, active in enumerate(inside):
        if active:
            total += model.add(times[i], xyz[i], level[i, 4:7], old[i]+total)
            if model.keyframe:
                if len(model.track) == 1:
                    segments.append([])
                checked += int(model.check.observation is not None)
                if model.check.conflict and not warning:
                    warnings.append(round(float(times[i]), 2))
                warning = model.check.conflict
                ref, dz = model.link or (times[i], 0.)
                segments[-1].append(Keyframe(times[i], *xy[i], old[i]+total, ref, dz))
        # Carry the translation across intervals outside tunnel mode too.
        new[i] = old[i]+total
    delta = new[-1]-new[0]
    if not np.isfinite(delta) or abs(delta-(-0.096 if long_route else 2.763)) > 0.05:
        raise ValueError("height changed versus the frozen output: %.3f" % delta)
    result = {"end_minus_start_m": round(float(delta), 3),
              "nearby_checks": checked, "height_conflict_start_s": warnings}
    # Frozen 0.15 s alignment only. The long route must actually be
    # checked (not just produce zero warnings by rejecting every pair).
    if (checked, warnings) != ((373, []) if long_route else (86, [291.24])):
        raise ValueError("changed vertical consistency evidence: %s" % result)
    graphs = [adjust(keys) for keys in segments]
    result["graph"] = [g.summary() for g in graphs]
    if long_route:
        if len(graphs) != 1:
            raise ValueError("changed long tunnel graph coverage")
        comparison = new + np.interp(times, [p.t for p in segments[0]], graphs[0].offset)
        # Fixed cut from the baseline. Changing the controller must not
        # choose a more favourable set of pairs to score itself on.
        outbound = np.flatnonzero(times < 714.54)
        differences = []
        for i in np.flatnonzero(inside & (times >= 744.54))[::6]:
            distance = np.linalg.norm(xyz[outbound]-xyz[i], axis=1)
            j = distance.argmin()
            if distance[j] < 6:
                differences.append([abs(z[outbound[j]]-z[i]) for z in (new, comparison)])
        if len(differences) != 574 or not np.isfinite(differences).all():
            raise ValueError("changed return coverage")
        (med, p90), trial = np.percentile(differences, [50, 90], axis=0).T
        if med > 0.30 or p90 > 0.42:
            raise ValueError("worse return alignment: %.3f / %.3f" % (med, p90))
        result["pair_median_p90_m"] = [round(float(v), 3) for v in (med, p90)]
        result["graph_pair_median_p90_m"] = trial.round(3).tolist()
        graph = graphs[0]
        if (graph.links != 372 or graph.reason != "review" or graph.after[0] > 0.06
                or graph.after[1] > 0.13 or trial[0] > 0.38 or trial[1] > 0.49):
            raise ValueError("long tunnel graph or review gate changed: %s" % result)
    elif (len(graphs) != 1 or graphs[0].links != 22 or graphs[0].reason != "insufficient"
          or np.any(graphs[0].offset)):
        raise ValueError("short tunnel coverage or fallback changed: %s" % result)
    return result


def legacy(path, height=False):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "rh" in data:
                return smoke(data)
            result = geometry(data["t"], data["h"], data["m"], data["o"][0, 0])
            result["pace"] = pace_comparison(data["t"], data["h"], data["m"], data["i"])
            if height:
                cache = path.with_name("run%s-0.15.npy" % path.stem[-2:])
                result["height"] = height_comparison(data, cache, path.stem == "rec07")
            return result
    streams = {"t": [], "h": [], "m": [], "i": []}
    first_pose = None
    with path.open() as f:
        for line in f:
            kind, _, row = line.partition(",")
            if kind == "o" and first_pose is None:
                first_pose = float(row.partition(",")[0])
            if kind in streams:
                streams[kind].append(tuple(map(float, row.split(","))))
    if first_pose is None or not streams["h"]:
        raise ValueError("missing pose or velocity stream")
    result = geometry(streams["t"], streams["h"], streams["m"], first_pose)
    if streams["i"]:
        result["pace"] = pace_comparison(streams["t"], streams["h"], streams["m"], streams["i"])
    _, events, logged = replay(path)
    stops = [(t, z) for t, k, z in events if k == "stop"]
    baseline = [(t, float(z)) for t, k, z in logged if k == "stop"]
    if len(stops) != len(baseline) or any(abs(t-s) > 0.2 or abs(z-h) > 0.05
                                          for (t, z), (s, h) in zip(stops, baseline)):
        raise ValueError("lift arrival time or rise changed: %s vs %s" % (stops, baseline))
    result["lifts"] = len(stops)
    return result


# Frozen test inputs, not deployment thresholds. Paths relative to --history.
HISTORY = {
    "test1220c/runs/tn1213/ride-1797873380.csv": {"scans": 1745, "lifts": 4, "lio": 1103},
    "test1220c/runs/tn1216/ride-1797872197.csv": {"scans": 1445, "lifts": 4, "lio": 1229},
    "test1220c/runs/tn1220c/ride-1797873380.csv": {"scans": 2156, "lifts": 6, "lio": 1451},
    "test1221/runs/work3/ride-1797902709.csv": {"scans": 1200, "lifts": 0, "inside": 1195, "zero_speed": 1035},
    "rec07.npz": {"scans": 2421, "inside": 1922, "lio": 468, "steps": 1909, "conflict": 3},
    "rec08.npz": {"scans": 915, "inside": 765, "lio": 135, "steps": 544, "conflict": 6},
    "smoke1220/scans.npz": {"blind_seconds": [85.1, 64.3, 499.3], "scans": 10516,
                            "outside_blind": {"obstructed": 13}},
}


def check_pace(path, result):
    """Regression gates for these recordings only, never operating limits."""
    if "pace" not in result:
        return
    p = result["pace"]
    if p.get("imu_gaps", 0) != int(path.name == "rec08.npz"):
        raise ValueError("unexpected IMU gap count: %s" % p)
    if path.name == "rec07.npz":
        if p["future_samples"] < 40:
            raise ValueError("lost future wall coverage")
        old, new = p["future_wall_mae_mps"]
        if new > old or new > 0.09:
            raise ValueError("worse future wall agreement: %s" % p)
    elif path.name == "rec08.npz":
        if p.get("blend") or not p.get("fast") or not p.get("disputed"):
            raise ValueError("unexpected short tunnel behaviour: %s" % p)
    elif p.get("blend") or p.get("disputed"):
        raise ValueError("unexpected pace change on building/work log: %s" % p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="*")
    ap.add_argument("--history", type=Path)
    ap.add_argument("--height", action="store_true", help="also require the cached tunnel verticals")
    args = ap.parse_args()
    if args.height and not args.history:
        ap.error("--height needs --history")
    if not args.files and not args.history:
        ap.error("provide q1 logs or --history")
    failures = 0
    cases = [(path, None) for path in args.files]
    if args.history:
        cases.extend((args.history / name, limits) for name, limits in HISTORY.items())
    for path, expected in cases:
        try:
            if expected is None:
                with path.open() as f:
                    result = snapshots(f)
            else:
                result = legacy(path, args.height)
                check_pace(path, result)
                if any(result.get(k, 0) != v for k, v in expected.items()) or result.get("changed", 0):
                    raise ValueError("observed %s; expected %s and no tunnel changes" % (dict(result), expected))
            print("PASS", path, dict(result))
        except (ValueError, KeyError, OSError, IndexError) as exc:
            print("FAIL", path, exc)
            failures += 1
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
