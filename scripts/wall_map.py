#!/usr/bin/env python3
"""The walls of the map, kept up as the device is carried through it.

Reads what the relay and the viewer read (the cloud and the pose in the
map's frame, from map_frame.py), finds the walls (walls.py) and publishes
them as JSON text, a tile of plan at a time:

  /pointlio/walls      the tiles whose walls changed, about once a second
  /pointlio/walls/all  every tile so far, latched, for whoever starts later

Both say the same thing, "the walls of these tiles are now these"
(docs/myview-walls.md), so whoever listens only ever replaces tiles. A new
map (map_frame.py names its frame anew) starts the walls anew.
"""

import json
import os
import threading
from collections import deque

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

import walls

CLOUD_TOPIC = os.environ.get("RELAY_CLOUD_TOPIC", "/pointlio/cloud_registered")
ODOM_TOPIC = os.environ.get("RELAY_ODOM_TOPIC", "/pointlio/odom")
OUT = os.environ.get("WALL_TOPIC", "/pointlio/walls")
EVERY_S = float(os.environ.get("WALL_EVERY_S", "1.0"))      # how often what changed is published
ALL_EVERY_S = float(os.environ.get("WALL_ALL_EVERY_S", "10.0"))
CARRIED = float(os.environ.get("WALL_DEVICE_HEIGHT_M", str(walls.CARRIED)))
FAR = float(os.environ.get("WALL_RANGE_M", str(walls.FAR)))
# With the ceiling seen over it, a wall has to reach up to it: a cupboard or a shelf is then no wall.
REACH = os.environ.get("WALL_CEILING", "true").strip().lower() not in ("0", "false", "no", "off")
# A doorway is given out as one (the wall goes on over it), not as a gap in the wall.
DOORWAYS = os.environ.get("WALL_DOORWAYS", "true").strip().lower() not in ("0", "false", "no", "off")
# An opening with a sill in it is given out as a window, not as a doorway (or a gap).
WINDOWS = os.environ.get("WALL_WINDOWS", "true").strip().lower() not in ("0", "false", "no", "off")
# A wall has to have floor by it (a ceiling was seen there), or the device has to have come by.
FLOORED = os.environ.get("WALL_FLOORED", "true").strip().lower() not in ("0", "false", "no", "off")
# Floor is laid only where two walls are about it, each within WALL_FLOOR_WALLS_M: under an eave or a canopy there is none.
WALLED = os.environ.get("WALL_FLOOR_WALLS", "true").strip().lower() not in ("0", "false", "no", "off")
BETWEEN = float(os.environ.get("WALL_FLOOR_WALLS_M", str(walls.BETWEEN)))
POSE_OFF_S = 0.25   # a scan with no pose this near its time is left out
FIT_S = 0.25        # s of fitting walls at a time: the scans wait meanwhile, and only four of them are kept


def cloud_xyz(msg):
    """x, y, z of a PointCloud2 as an (n, 3) array, NaN points left out."""
    off = {f.name: f.offset for f in msg.fields}
    f4 = ">f4" if msg.is_bigendian else "<f4"
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": [f4] * 3,
                      "offsets": [off["x"], off["y"], off["z"]], "itemsize": msg.point_step})
    pts = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def new_map():
    return walls.WallMap(carried=CARRIED, far=FAR, reach=REACH, doorways=DOORWAYS, windows=WINDOWS, floored=FLOORED,
                         walled=WALLED, between=BETWEEN)


class WallNode:
    def __init__(self):
        self.lock = threading.Lock()
        self.map = new_map()
        self.frame = None
        self.poses = deque(maxlen=50)     # (stamp, x, y, z)
        self.walked = None                # the stamp of the last pose the map was given as path
        self.stamp = 0.0
        self.changed = False              # since everything was last published
        self.floors_said = None
        self.pub = rospy.Publisher(OUT, String, queue_size=20)
        self.pub_all = rospy.Publisher(OUT + "/all", String, queue_size=1, latch=True)
        rospy.Subscriber(ODOM_TOPIC, Odometry, self.on_odom, queue_size=50)
        rospy.Subscriber(CLOUD_TOPIC, PointCloud2, self.on_cloud, queue_size=4)
        rospy.Timer(rospy.Duration(EVERY_S), self.tick)
        rospy.Timer(rospy.Duration(ALL_EVERY_S), self.tick_all)

    def _say(self, pub, tiles):
        pub.publish(String(json.dumps(
            walls.message(self.frame or "", self.stamp, self.map.floors(), tiles), separators=(",", ":"))))

    def on_odom(self, msg):
        frame = msg.header.frame_id
        p = msg.pose.pose.position
        with self.lock:
            if frame != self.frame:
                if self.frame is not None:
                    rospy.loginfo("[walls] new map %s — the walls start anew", frame)
                self.frame = frame
                self.map = new_map()
                self.poses.clear()
                self.walked = None
                self.floors_said = None
                self.changed = False
                self._say(self.pub_all, [])
            self.poses.append((msg.header.stamp.to_sec(), p.x, p.y, p.z))

    def on_cloud(self, msg):
        stamp = msg.header.stamp.to_sec()
        xyz = cloud_xyz(msg)
        with self.lock:
            if msg.header.frame_id != self.frame or not self.poses:
                return
            at = min(self.poses, key=lambda e: abs(e[0] - stamp))
            if abs(at[0] - stamp) > POSE_OFF_S:
                return
            self.stamp = stamp
            # The path as far as this scan: where the device went there is no wall (walls.WALKED).
            # Given with the scans and not as the poses come: a pose is on the floor the scans of
            # its time found it on, and while map_frame.py holds the scans back (out of a lift,
            # until its map is laid on the floor) the poses are not yet where the map is.
            for e in self.poses:
                if e[0] <= at[0] and (self.walked is None or e[0] > self.walked):
                    self.map.walk(*e)
                    self.walked = e[0]
            self.map.add(stamp, at[1:], xyz)

    def tick(self, _event):
        with self.lock:
            if self.frame is None:
                return
            tiles = self.map.take(within=FIT_S)
            floors = self.map.floors()
            if not tiles and floors == self.floors_said:
                return
            self.floors_said = floors
            self.changed = True
            self._say(self.pub, tiles)

    def tick_all(self, _event):
        with self.lock:
            if self.frame is None or not self.changed:
                return
            self.changed = False
            self._say(self.pub_all, self.map.everything())


def main():
    rospy.init_node("wall_map")
    WallNode()
    rospy.loginfo("[walls] %s + %s → %s (and %s/all)", CLOUD_TOPIC, ODOM_TOPIC, OUT, OUT)
    rospy.loginfo("[walls] what stops short of the ceiling seen over it is %s", "no wall" if REACH else "a wall too (WALL_CEILING=false)")
    rospy.loginfo("[walls] a doorway is %s", "a doorway, the wall over it drawn" if DOORWAYS else "a gap (WALL_DOORWAYS=false)")
    rospy.loginfo("[walls] an opening with a sill is %s", "a window" if DOORWAYS and WINDOWS else "a doorway or a gap (WALL_WINDOWS=false)")
    rospy.loginfo("[walls] a wall with no floor by it, that the device has not come by, is %s",
                  "not given out" if FLOORED else "given out too (WALL_FLOORED=false)")
    rospy.loginfo("[walls] floor is laid under a ceiling %s",
                  "where two walls are about it, each within %.0f m" % BETWEEN if WALLED else "with walls or none (WALL_FLOOR_WALLS=false)")
    rospy.spin()


if __name__ == "__main__":
    main()
