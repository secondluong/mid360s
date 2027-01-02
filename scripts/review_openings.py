"""Reconstruct one walk for manual door/window review (numpy, rosbags, Pillow).

    python scripts/review_openings.py PATH/ride-....csv PATH/walk_..._0.bag \
        --out data/review/walk1.json

Only consecutive sealed bags from the specified start are read. This is a
proxy for registered clouds, not the original MyView output. Keep the same
input and sampling when comparing different versions of walls.py.
"""

import argparse
import base64
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

import walls


def walk_bags(start):
    paths = sorted(start.parent.glob("walk_*.bag"))
    if not start.name.endswith("_0.bag"):
        raise ValueError("Select the first sealed bag (_0.bag)")
    result = []
    for path in paths[paths.index(start):]:
        index = int(path.stem.rsplit("_", 1)[1])
        if result and index == 0:
            break
        if index != len(result):
            raise ValueError(f"Missing split {len(result)} before {path.name}")
        result.append(path)
    return result


def poses(paths, log):
    with log.open(encoding="utf8") as f:
        t0 = float(next(f).split("=")[1])
        track = np.array([line.split(",")[1:] for line in f if line.startswith("o,")], float)
    store = get_typestore(Stores.ROS1_NOETIC)
    raw = []
    for path in paths:
        with Reader(path) as bag:
            conns = [c for c in bag.connections if c.topic == "/pointlio/raw/odom"]
            for c, received, data in bag.messages(connections=conns):
                m = store.deserialize_ros1(data, c.msgtype)
                p, q, stamp = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
                raw.append([stamp.sec + stamp.nanosec * 1e-9, received * 1e-9 - t0,
                            p.x, p.y, p.z, q.x, q.y, q.z, q.w, m.header.seq])
    if not raw or not len(track) or np.any(np.diff(track[:, 0]) < 0):
        raise ValueError("Need time-ordered o records and raw odometry")
    raw = np.array(raw)
    # The logged time is the last IMU callback, not the odometry header.
    # Match by receipt, then use header times for scan interpolation.
    i = np.searchsorted(track[:, 0], raw[:, 1]).clip(1, len(track) - 1)
    i -= abs(track[i - 1, 0] - raw[:, 1]) <= abs(track[i, 0] - raw[:, 1])
    if np.quantile(abs(track[i, 0] - raw[:, 1]), .95) > .08:
        raise ValueError("Log and bags do not match closely enough")
    if np.any(np.diff(raw[:, 0]) <= 0):
        raise ValueError("Non-monotonic lidar clock; split the recording first")
    xy = track[i, 1:3]
    turns = np.zeros(len(raw))
    # A Point-LIO restart can change the heading. Estimate yaw independently
    # in each instance; never use vertical jumps to infer a rotation.
    for part in np.split(np.arange(len(raw)), np.flatnonzero(np.diff(raw[:, -1]) < 0) + 1):
        a, b = raw[part, 2:4], xy[part]
        a, b = a - a.mean(0), b - b.mean(0)
        turns[part] = math.atan2((a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]).sum(), (a*b).sum())
    return raw[:, 0], track[i][:, [1, 2, 4]], raw[:, 5:9], turns


def rotation(q, yaw):
    x, y, z, w = q
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def scans(paths, stride):
    # ROS1 livox_ros_driver2/CustomPoint: offset_ns, xyz, reflectivity, tag, line.
    point = np.dtype([("ns", "<u4"), ("xyz", "<f4", 3), ("other", "u1", 3)])
    for path in paths:
        print(path.name, flush=True)
        with Reader(path) as bag:
            conns = [c for c in bag.connections if c.topic == "/livox/lidar"
                     and c.msgtype == "livox_ros_driver2/msg/CustomMsg"]
            if not conns:
                raise ValueError(f"No Livox CustomMsg in {path}")
            for _, _, buf in bag.messages(connections=conns):
                sec, nsec, name = struct.unpack_from("<III", buf, 4)
                count, = struct.unpack_from("<I", buf, 32 + name)
                pts = np.frombuffer(buf, point, count, 36 + name)[::stride]
                xyz = pts["xyz"].copy()
                r2 = np.einsum("ij,ij->i", xyz, xyz)
                keep = (r2 > .5**2) & (r2 < (walls.FAR + 1)**2)
                yield sec + nsec * 1e-9, pts["ns"][keep] * 1e-9, xyz[keep]


def reconstruct(paths, log, stride, corrected=None):
    if corrected is None:
        times, at, quat, turns = poses(paths, log)
    else:
        times, at, quat = corrected[:, 0], corrected[:, 1:4], corrected[:, 4:]
        turns = np.zeros(len(times))  # corrected quaternions already include the map rotation
    matrices = np.array([rotation(q, a) for q, a in zip(quat, turns)])
    model = walls.WallMap()
    tracks = {}
    used = skipped = 0
    previous = None
    for start, offset, xyz in scans(paths, stride):
        t = start + .05
        j = int(np.searchsorted(times, t))
        if (not 0 < j < len(times) or times[j] - times[j-1] > .16
                or np.linalg.norm(at[j] - at[j-1]) > .6 or turns[j] != turns[j-1]):
            skipped += 1
            previous = None
            continue
        # Approximate motion within a sweep by interpolating its endpoints.
        # Translation from config/mid360.yaml; no full IMU deskew here.
        xyz += np.array([-.011, -.02329, .04412], np.float32)
        dt = times[j] - times[j-1]
        weight = ((start - times[j-1] + offset) / dt).clip(0, 1)[:, None]
        a = xyz @ matrices[j-1].T + at[j-1]
        b = xyz @ matrices[j].T + at[j]
        pos = at[j-1] + (at[j] - at[j-1]) * ((t - times[j-1]) / dt)
        model.walk(t, *pos)
        model.add(t, pos, a + (b-a)*weight)
        used += 1
        if used % 10 == 0:
            model.take()
        lv = model.on
        if lv is not None:
            paths_here = tracks.setdefault(lv.id, [])
            if previous != lv.id:
                paths_here.append([])
            line = paths_here[-1]
            if not line or math.dist(line[-1], pos[:2]) >= .15:
                line.append(pos[:2].round(2).tolist())
        previous = lv.id if lv is not None else None
    model.take(most=10**6)
    model.take(most=10**6)
    if not model.floors():
        raise ValueError("No stable level recovered")
    print(f"used {used}, skipped {skipped}")
    return model, tracks, used, skipped


def background(level):
    """Alpha mask of repeated returns in the wall detector's height band."""
    if not level.tiles:
        return None
    keys = np.array(list(level.tiles))
    left, bottom = keys.min(0)
    right, top = keys.max(0) + 1
    n = walls.TILE_CELLS
    img = Image.new("L", ((right-left)*n, (top-bottom)*n))
    for (x, y), tile in level.tiles.items():
        counts = tile.scans.reshape(n, n).T[::-1]
        pixels = np.select([counts >= 20, counts >= 6, counts >= 2], [255, 165, 80], 0)
        img.paste(Image.fromarray(pixels.astype("uint8")), ((x-left)*n, (top-y-1)*n))
    rgba = Image.new("LA", img.size)
    rgba.putalpha(img)
    buf = io.BytesIO()
    rgba.save(buf, format="PNG", optimize=True)
    return dict(x=left*walls.TILE, y=-top*walls.TILE, w=img.width*walls.CELL, h=img.height*walls.CELL,
                png=base64.b64encode(buf.getvalue()).decode("ascii"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("start", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    if args.stride < 1 or args.out.suffix != ".json":
        parser.error("Use a positive stride and a .json output")
    save_review(walk_bags(args.start), args.log, args.stride, args.out)


def save_review(paths, log, stride, out, corrected=None):
    model, tracks, used, skipped = reconstruct(paths, log, stride, corrected)
    tiles = walls.message("", 0, [], model.everything())["tiles"]
    floors = []
    for level in model.floors():
        key = level["id"]
        segments = {kind: [seg for tile in tiles if tile["f"] == key for seg in tile.get(kind, [])]
                    for kind in ("s", "d", "w")}
        print(level, {k: len(v) for k, v in segments.items()})
        floors.append(dict(**level, **segments, track=tracks[key], bg=background(model.levels[key])))
    result = dict(bags=[p.name for p in paths], log=log.name if log else None, stride=stride,
                  used=used, skipped=skipped, floors=floors)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
