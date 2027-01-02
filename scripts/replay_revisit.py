"""Read-only same-instance loop replay on sealed Livox bags.

Uses the recorded LIO poses, not a new LIO run. Interpolates the two poses
bracketing a sweep; does not reproduce ROS scheduling or lift/restart fits.
"""

import argparse
import math
from pathlib import Path

import numpy as np

import map_frame as mf
from replay_level import Level, messages, splits
from review_openings import scans, save_review
from revisit import History


def poses(first):
    gyro = mf.Gyro()
    level = None
    track = []
    for topic, t, msg in messages(first):
        if topic == "/livox/imu":
            if gyro.t == t:
                continue
            if gyro.t is not None and not 0 < t-gyro.t <= .2:
                raise ValueError("Split the recording at the IMU break")
            a, w = msg.linear_acceleration, msg.angular_velocity
            gyro.add(t, w.x, w.y, w.z)
            if level and t >= last:
                acc = a.x*mf.G, a.y*mf.G, a.z*mf.G
                if t-last < mf.Plumb.POSE_AGE_S:
                    level.up.add(t, mf.q_mul(offset, gyro.q), *acc)
                else:
                    level.up.defer(t, gyro.q, *acc)
            continue
        if level is None:
            level = Level(t, True)
        elif t <= last or msg.header.seq < seq:
            raise ValueError("Only a single continuous Point-LIO instance is supported")
        last, seq = t, msg.header.seq
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        pos, quat = (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
        offset = mf.q_mul(quat, mf.q_inv(gyro.learn(t, quat)))
        level.pose(t, pos, offset, gyro.t)
        track.append((t, *mf.move_point(level.T, *pos), *mf.q_mul(level.T[0], quat)))
    if len(track) < 2:
        raise ValueError("No usable raw trajectory")
    return np.asarray(track)


def registered(paths, track):
    times, at = track[:, 0], track[:, 1:4]
    rotations = np.asarray([mf.q_matrix(q) for q in track[:, 4:]])
    for start, offsets, xyz in scans(paths, 5):
        t = start+.05
        j = times.searchsorted(t)
        if not 0 < j < len(at) or times[j]-times[j-1] > .16:
            continue
        dt = times[j]-times[j-1]
        xyz += np.array([-.011, -.02329, .04412], np.float32)
        weight = ((start+offsets-times[j-1])/dt).clip(0, 1)[:, None]
        a = xyz @ rotations[j-1].T + at[j-1]
        b = xyz @ rotations[j].T + at[j]
        pos = at[j-1]+(at[j]-at[j-1])*((t-times[j-1])/dt)
        yield t, pos, a + weight*(b-a)


def replay(first, track):
    history = History()
    loops = []
    counts = {}
    for i, (t, pos, xyz) in enumerate(registered(list(splits(first)), track)):
        if i % 2:
            continue
        for loop in loops:
            pos, xyz = loop.apply(pos), loop.apply(xyz)
        job = history.add(t, pos, xyz)
        if not job:
            continue
        status, loop = mf.match_revisit(*job)
        counts[status] = counts.get(status, 0)+1
        if loop:
            print("at %.1fs ref %.1fs dx/dy/dz %+.2f %+.2f %+.2f yaw %+.2f "
                  "cross overlap %.3f -> %.3f" % (t-track[0, 0], loop.ref-track[0, 0],
                                                 *loop.delta, math.degrees(loop.yaw),
                                                 loop.before, loop.after), flush=True)
            loops.append(loop)
            history.placed(t, loop)
    print("searches:", counts)
    return loops


def adjust(track, loops):
    """Distribute each loop residual along the still-unanchored odometry.

    For a chain with fixed endpoints, minimizing sum(|step correction|² /
    step length) distributes the residual in proportion to distance. First
    distribute heading, then integrate the rotated steps and close XYZ.
    Keep both matched windows rigid. No endpoint constraint without a fit.
    """
    result = track.copy()
    times = track[:, 0]
    previous = 0
    for loop in loops:
        left = max(previous, times.searchsorted(loop.ref))
        right = times.searchsorted(loop.t-12.)
        if right <= left or right >= len(times):
            raise ValueError("No independent path between loop anchors")
        section = result[left:right+1, 1:4]
        steps = np.diff(section, axis=0)
        length = np.linalg.norm(steps, axis=1)
        length[length < .015] = 0.  # don't accumulate placement while standing
        if length.sum() < 10.:
            raise ValueError("Too little motion between loop anchors")
        u = np.r_[0., length.cumsum()/length.sum()]
        angle = loop.yaw*(u[:-1]+u[1:])*.5
        c, s = np.cos(angle), np.sin(angle)
        x, y = steps[:, 0].copy(), steps[:, 1].copy()
        steps[:, 0], steps[:, 1] = c*x-s*y, s*x+c*y
        target = loop.apply(section[-1])
        path = section[0]+np.cumsum(steps, axis=0)
        section[1:] = path+u[1:, None]*(target-path[-1])
        result[right+1:, 1:4] = loop.apply(result[right+1:, 1:4])
        for row, fraction in zip(result[left:], np.r_[u, np.ones(len(times)-right-1)]):
            row[4:] = mf.q_mul(mf.q_turn((0., 0., loop.yaw*fraction)), row[4:])
        previous = times.searchsorted(loop.t, side="right")
    return result


def check_returns(first, track, corrected, loops):
    """Frozen December 29 walk. Score later scans, not the fitted windows."""
    visits = [loop for loop in loops if loop.after-loop.before >= .1]
    times = [loop.t-track[0, 0] for loop in visits]
    if (len(times) != 2 or not 550 < times[0] < 590 or not 1280 < times[1] < 1313
            or len(loops) > 3 or not np.isfinite(corrected).all()):
        raise SystemExit("Unexpected 12-29 return coverage")
    bags = list(splits(first))
    subset = [bags[i] for i in (0, 1, 9, 10, 21, 22)]
    windows = [(0, 75)] + [(t, t+5) for t in (590, 595, 600, 1313, 1318, 1323)]

    def scores(poses):
        frames = [[] for _ in windows]
        for t, pos, xyz in registered(subset, poses):
            for parts, (lo, hi) in zip(frames, windows):
                if lo <= t-poses[0, 0] < hi:
                    relative = xyz-pos
                    inside = np.einsum("ij,ij->i", relative, relative) < 12.**2
                    parts.append(mf.wall_cells(xyz[inside], pos[2], .85))
        cells = [np.unique(np.concatenate(parts)) for parts in frames]
        if min(map(len, cells)) < 300:
            raise SystemExit("Insufficient 12-29 validation scans")
        near = np.unique(np.concatenate([cells[0]+d for d in (0, 1, -1, 1 << 32, -(1 << 32))]))
        return np.array([np.isin(c, near).mean() for c in cells[1:]]).reshape(2, 3)

    before, after = scores(track), scores(corrected)
    for t, x, y in zip((590, 1313), before, after):
        print(f"{t}-{t+15}s later wall overlap, median: {np.median(x):.3f} -> {np.median(y):.3f}")
    if np.min(after) < .8 or np.min(after-before) < .5:
        raise SystemExit("Later scans no longer align with the first pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("--output", type=Path, help="new CSV of original and adjusted XYZ and quaternion")
    parser.add_argument("--review", type=Path, help="new corrected wall and track JSON for serve_review.py")
    parser.add_argument("--check-1229", action="store_true", help="require both returns on the 10-13-59 walk")
    args = parser.parse_args()
    if args.review and args.review.suffix != ".json":
        parser.error("--review requires a new .json file")
    for path in (args.output, args.review):
        if path and path.exists():
            parser.error(f"Output already exists: {path}")
    track = poses(args.first)
    loops = replay(args.first, track)
    corrected = adjust(track, loops)
    if args.check_1229:
        check_returns(args.first, track, corrected, loops)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as f:
            np.savetxt(f, np.column_stack((track, corrected[:, 1:])), delimiter=",", fmt="%.9f",
                       header="t,x,y,z,qx,qy,qz,qw,new_x,new_y,new_z,new_qx,new_qy,new_qz,new_qw", comments="")
    if args.review:
        save_review(list(splits(args.first)), None, 5, args.review, corrected)
