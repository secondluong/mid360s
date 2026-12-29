"""Read-only reconstruction of the 6F -> courtyard -> B1 -> 6F recording.

The bags retain raw scans and raw odometry, not registered clouds. Reconstruct
approximate bands in each visit's own logged frame. Never align the two visits
by their endpoints. This is not a full Point-LIO replay.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import rosbag
import rospy
from nav_msgs.msg import Odometry

import map_frame as mf
from fusion import OpenHeight


def read_log(path):
    with path.open() as f:
        t0 = float(next(f).split("=")[1])
        poses = np.array([list(map(float, row.split(",")[1:])) for row in f if row.startswith("o,")])
    return t0, poses[:, [0, 1, 2, 4]]


def visit(bags, t0, poses, start, stop):
    """Use the recorded track to orient the raw instance around vertical.
    Work within one visit only. Don't use the later resting pose for yaw."""
    raw, scans = [], []
    begin = rospy.Time.from_sec(t0+start-.3)
    end = rospy.Time.from_sec(t0+stop+.3)
    for path in bags:
        with rosbag.Bag(str(path)) as bag:
            if bag.get_end_time() < begin.to_sec() or bag.get_start_time() > end.to_sec():
                continue
            for topic, record, _ in bag.read_messages(topics=["/pointlio/raw/odom", "/livox/lidar"],
                                                       start_time=begin, end_time=end, raw=True):
                if topic == "/pointlio/raw/odom":
                    msg = Odometry().deserialize(record[1])
                    p, q = msg.pose.pose.position, msg.pose.pose.orientation
                    raw.append((msg.header.stamp.to_sec()-t0, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
                else:
                    stamp, xyz = mf.livox_xyz(record[1])
                    t = stamp-t0+.05
                    if start <= t < stop:
                        scans.append((t, xyz[::5].copy()))
    if not raw or not scans:
        raise ValueError("missing raw odometry or scans for %s-%s" % (start, stop))
    raw = np.asarray(raw)
    at = np.column_stack([np.interp(raw[:, 0], poses[:, 0], col) for col in poses[:, 1:].T])
    a, b = raw[:, 1:3], at[:, :2]
    a, b = a-a.mean(axis=0), b-b.mean(axis=0)
    yaw = math.atan2((a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]).sum(), (a*b).sum())
    level = np.asarray(mf.q_matrix(mf.q_turn((0., 0., yaw))))
    for t, xyz in scans:
        j = np.argmin(abs(raw[:, 0]-t))
        if abs(raw[j, 0]-t) > .11:
            continue
        R = level @ np.asarray(mf.q_matrix(raw[j, 4:]))
        r2 = np.einsum("ij,ij->i", xyz, xyz)
        points = xyz[(r2 > .5**2) & (r2 < 16**2)] @ R.astype(np.float32).T + at[j].astype(np.float32)
        yield t, at[j], mf.thin(points)


def warning(path):
    """CSV proxy: pose receipt order, scan reach, tunnel and recorded phase.
    Raw pose stamps and callback ages aren't in the old o rows."""
    model = OpenHeight()
    pose = None
    inside, normal = False, False
    with path.open() as f:
        for row in f:
            if row.startswith("o,"):
                pose = list(map(float, row.split(",")[1:]))
            elif row.startswith("t,"):
                inside = bool(float(row.split(",")[4]))
            elif row.startswith("q1,"):
                normal = row.split(",")[2:4] == ["clear", "normal"]
            elif row.startswith("imu_break,"):
                model.break_walk()
            elif row.startswith("s,") and pose:
                t, reach = map(float, row.split(",")[1:])
                if inside or not normal or not 0 <= t-pose[0] < .5:
                    model.break_walk()
                    continue
                model.observe(t, pose[1], pose[2], pose[3], reach)
                if model.risk:
                    return t


def prior_map(path, poses):
    """Replay floor membership including the stairs, not just the known answer.
    w1 gives the update times, not wall points. Rebuild geometry separately."""
    m = mf.MapFrame.__new__(mf.MapFrame)
    m.floors = []
    empty = np.empty((0, 3))
    with path.open() as f:
        for row in f:
            if not row.startswith("w1,"):
                continue
            m.imu_t = float(row.split(",")[1])
            if m.imu_t >= 594:
                break
            x, y, z = poses[np.searchsorted(poses[:, 0], m.imu_t), 1:]
            m._floor_at(z).add(empty, z, 0, (x, y))
    return m


def windows(path, t0, poses):
    bags = sorted((path.parent.parent/"bags").glob("*.bag"))
    m = prior_map(path, poses)
    # Only the first visit's geometry is reconstructed. Competing storeys
    # still veto the check even when their clouds aren't reconstructed.
    for i, (_, at, pts) in enumerate(visit(bags, t0, poses, 30., 131.)):
        floor = m._floor_at(at[2], new=False)
        if floor is not None and i % 2 == 0:
            floor.band.update(mf.wall_cells(pts, at[2], .85).tolist())
            keys, top = mf.top_cells(pts, at[2])
            for k, h in zip(keys.tolist(), top.tolist()):
                floor.top[k] = max(h, floor.top.get(k, -math.inf))
    back = list(visit(bags, t0, poses, 628., 655.))
    views = []
    for start in (640.5, 645.5):
        rows = [r for r in back if start <= r[0] < start+5]
        if len(rows) < 40:
            raise ValueError("incomplete return view")
        views.append((rows[-1][1], mf.thin(np.concatenate([r[2][::4] for r in rows]))))
    return m.floors, views


def resting(poses, start, stop):
    rows = poses[(poses[:, 0] >= start) & (poses[:, 0] < stop), 1:]
    if not len(rows):
        raise ValueError("no resting poses")
    return np.median(rows, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.folder/"elevator-log/ride-1798354306.csv"
    t0, poses = read_log(path)
    alert = warning(path)
    control = warning(path.with_name("ride-1798352836.csv"))
    print("height risk (s): courtyard", alert, "B2 control", control)
    floors, views = windows(path, t0, poses)
    exit_z = poses[np.searchsorted(poses[:, 0], 640.5), 3]
    target = mf.distant_floor(floors, exit_z)
    result = mf.distant_fit(target, views) if target else ("excluded",)
    print("exit z, old levels (m), support:", round(exit_z, 2),
          [(round(f.level, 2), f.seen) for f in floors if abs(f.level-exit_z) < 4.5])
    print("diagnostic only:", result)
    # Neither resting pose is used to solve the transform. Apply the estimate
    # to a held-out pose, not to the original log or to any running node.
    origin = resting(poses, 40, 85)
    end = resting(poses, 665, 680)
    delta = end-origin
    print("logged closure xy, z (m)", np.hypot(*delta[:2]), delta[2])
    ok = False
    if result[0] == "candidate":
        _, yaw, dx, dy, dz, _ = result
        move = mf.shift_frame(mf.IDENTITY, math.radians(yaw), views[-1][0], (dx, dy, dz))
        residual = mf.move_point(move, *end)-origin
        print("hypothetical closure xy, z (m)", np.hypot(*residual[:2]), residual[2])
        ok = np.hypot(*residual[:2]) < .4 and abs(residual[2]) < .4
    if args.check and not (alert and 195 < alert < 389 and control is None and ok):
        raise SystemExit("return regression failed")


if __name__ == "__main__":
    main()
