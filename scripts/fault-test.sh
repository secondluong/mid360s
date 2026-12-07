#!/bin/bash
# Make happen, on a walk, what would otherwise take a map away in mid-mission,
# and say whether the map was kept. Run inside the container, then walk:
#
#   docker exec myview-lidar-bridge-ros /opt/myview-relay/scripts/fault-test.sh 60 150
#       kills the live Point-LIO (kill -9, as a crash or the memory guard
#       would) 60 s and 150 s from now; roslaunch has it back 2 s later.
#   … fault-test.sh relay 60
#       kills relay.py instead: MyView must be given the same mapSession by
#       the one started in its place.
#
# For each: the map's name before and after (the same name = MyView is not
# told to clear), how long no pose went out, and how far the pose is, 10 s
# later, from where it was. Walk a loop back to the start and stand still for
# the last line: what the faults cost in position is the gap it reports.
#
# Not to be used on a mission: the pose is an estimate for a second or two and
# 1–2 m off after it (README: Point-LIO 中途重启).
source "/opt/ros/${ROS_DISTRO:-noetic}/setup.bash"
WHAT=lio
case "${1:-}" in lio|relay) WHAT="$1"; shift ;; esac
[ $# -gt 0 ] || { sed -n '2,19p' "$0"; exit 2; }

FAULT="${WHAT}" SCRIPTS="$(cd "$(dirname "$0")" && pwd)" LIO_NODE="${LIO_NODE:-/laserMapping}" ODOM="${RELAY_ODOM_TOPIC:-/pointlio/odom}" python3 -u - "$@" <<'PY'
import math, os, subprocess, sys, time
import rospy
from nav_msgs.msg import Odometry

sys.path.insert(0, os.environ["SCRIPTS"])
import myview_settings

what, node = os.environ["FAULT"], os.environ["LIO_NODE"].lstrip("/")
rospy.init_node("fault_test", anonymous=True, disable_signals=True)
last = {}


def on_odom(m):
    p = m.pose.pose.position
    now = time.monotonic()
    last["gap"] = max(last.get("gap", 0.0), now - last.get("at", now))
    last.update(at=now, xyz=(p.x, p.y, p.z), map=m.header.frame_id)


rospy.Subscriber(os.environ["ODOM"], Odometry, on_odom, queue_size=50)


def session():
    return myview_settings.read_json("relay-session.json").get("session")   # None while MyView push is off


for _ in range(100):
    if last:
        break
    time.sleep(0.1)
if not last:
    sys.exit("no pose on %s — is the device up?" % os.environ["ODOM"])
start, t0, kept = last["xyz"], time.monotonic(), True
print("start: map %s, at %.2f, %.2f, %.2f — walk now" % (last["map"], *start), flush=True)
for due in sorted(float(a) for a in sys.argv[1:]):
    time.sleep(max(0.0, t0 + due - time.monotonic()))
    before, was, last["gap"] = last["xyz"], (last["map"], session()), 0.0
    if what == "lio":
        subprocess.run(["pkill", "-9", "-f", "pointlio_mapping .*__name:=%s( |$)" % node])
    else:
        subprocess.run(["pkill", "-TERM", "-f", "python3 relay.py"])
    print("%4.0f s: killed %s at %.2f, %.2f, %.2f" % (due, "Point-LIO" if what == "lio" else "relay.py", *before),
          flush=True)
    time.sleep(10)
    same = (last["map"], session()) == was
    kept = kept and same
    print("        10 s on: %s; longest without a pose %.1f s; now at %.2f, %.2f, %.2f, %.1f m on"
          % ("MAP KEPT (%s)" % last["map"] if same else "MAP CHANGED: %s, session %s → %s, session %s"
             % (*was, last["map"], session()),
             last["gap"], *last["xyz"], math.dist(before, last["xyz"])), flush=True)
print("walk back to where you started and stand still — Ctrl-C when there", flush=True)
try:
    while True:
        time.sleep(2)
        print("\r        %.2f m from the start in plan, %+.2f m in height   "
              % (math.dist(start[:2], last["xyz"][:2]), last["xyz"][2] - start[2]), end="", flush=True)
except KeyboardInterrupt:
    print()
print("map kept through every fault" if kept else "THE MAP WAS NOT KEPT", flush=True)
PY
