"""Compare continuous levelling with and without turn calibration (NumPy, rosbags).

Pass the first sealed split of each Mid-360 walk. Replay in receipt order,
using sensor stamps for the estimator. No floor fits, ties or tunnel updates;
each raw instance starts at identity. End minus start is not a target.
"""

import argparse
import math
from pathlib import Path

from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

from map_frame import G, IDENTITY, Gyro, MapFrame, Plumb, move_point, q_inv, q_mul


def splits(first):
    if not first.name.endswith("_0.bag") or not first.is_file():
        raise ValueError("Expected a sealed walk_..._0.bag")
    index = 0
    for path in sorted(first.parent.glob("walk_*.bag")):
        if path.name < first.name:
            continue
        part = int(path.stem.rsplit("_", 1)[1])
        if index and part == 0:
            break
        if part != index:
            raise ValueError("Missing split before %s" % path)
        yield path
        index += 1


class Level(MapFrame):
    """Only the state used by _maybe_keep_level. Do not start ROS."""

    def __init__(self, stamp, enabled):
        self.up = Plumb(stamp, turn_bias=enabled)
        self.T, self.level_t = IDENTITY, stamp
        self.leaned = [0.] * 4
        self._up_projection = None
        self.active = 0
        self.errors = []

    def pose(self, stamp, xyz, offset, imu_t):
        self.up.add_pose(stamp, *xyz)
        if self.up.pending:
            self.up.catch_up((stamp, offset), imu_t)
        model = self.up.turn_bias
        prior = model.bias if model else None
        previous = model.turns[-1] if model and model.turns else None
        self._maybe_keep_level(stamp)
        if model and model.bias is not None:
            self.active += 1
        if prior is not None and model.turns and model.turns[-1] is not previous:
            # Predict this observation with the offset from BEFORE this turn.
            _, rotation, change = model.turns[-1]
            residual = change - rotation @ prior
            self.errors.append((change @ change, residual @ residual))
        self.z = move_point(self.T, *xyz)[2]


def messages(first):
    store = get_typestore(Stores.ROS1_NOETIC)
    topics = {"/livox/imu", "/pointlio/raw/odom"}
    for path in splits(first):
        with Reader(path) as bag:
            streams = [c for c in bag.connections if c.topic in topics]
            if {c.topic for c in streams} != topics:
                raise ValueError("Missing IMU or raw odometry in %s" % path)
            for c, _, raw in bag.messages(connections=streams):
                msg = store.deserialize_ros1(raw, c.msgtype)
                stamp = msg.header.stamp
                yield c.topic, stamp.sec + stamp.nanosec * 1e-9, msg


def replay(first):
    def result():
        old, new = levels
        report = (f"poses={count} calibrated={new.active} dz_m={old.z-z0:+.3f} -> {new.z-z0:+.3f} "
                  f"max_change_m={peak:.3f}")
        if new.errors:
            before, after = (math.sqrt(sum(col)/len(col)) for col in zip(*new.errors))
            report += f" next_turns={len(new.errors)} rms_m_s2={before:.4f} -> {after:.4f}"
        return report

    gyro = Gyro()
    levels = None
    for topic, t, msg in messages(first):
        imu = topic == "/livox/imu"
        if imu and gyro.t == t:
            continue
        if ((imu and gyro.t is not None and not 0 < t-gyro.t <= .2)
                or (not imu and levels and (msg.header.seq < seq or t <= last))):
            if levels:
                yield result()
            levels, gyro = None, Gyro()
        if imu:
            w, a = msg.angular_velocity, msg.linear_acceleration
            gyro.add(t, w.x, w.y, w.z)
            if levels and t >= last:
                acc = a.x*G, a.y*G, a.z*G  # Livox publishes g
                for level in levels:
                    if t-last < Plumb.POSE_AGE_S:
                        level.up.add(t, q_mul(offset, gyro.q), *acc)
                    else:
                        level.up.defer(t, gyro.q, *acc)
            continue
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        if not levels:
            levels = Level(t, False), Level(t, True)
            count, z0, peak = 0, p.z, 0.
        last, seq = t, msg.header.seq
        quat = q.x, q.y, q.z, q.w
        offset = q_mul(quat, q_inv(gyro.learn(t, quat)))
        for level in levels:
            level.pose(t, (p.x, p.y, p.z), offset, gyro.t)
        peak = max(peak, abs(levels[0].z - levels[1].z))
        count += 1
    if levels:
        yield result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="+", type=Path)
    for walk in parser.parse_args().first:
        for i, report in enumerate(replay(walk)):
            print(f"{walk.name} segment={i} {report}", flush=True)
