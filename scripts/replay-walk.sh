#!/bin/bash
# Run a recorded walk (LIDAR_BAG_DIR) through a second Point-LIO and a second
# map_frame.py, next to the live ones. Run inside the container:
#
#   docker exec myview-lidar-bridge-ros /opt/myview-relay/scripts/replay-walk.sh \
#       filter_size_surf=0.2 filter_size_map=0.2 /var/lib/myview-relay/bags/walk_*.bag
#
# Give it a run's bags from the first one (_0): Point-LIO has to start while
# the device stands still. name=value are Point-LIO parameters
# (mapping/lidar_meas_cov=0.001, …); the rest start from the live instance's.
# REPLAY_GUARD=watch runs map_frame.py without acting on lift rides (default:
# true, whatever the live one does).
#
# Prints what map_frame.py said, the path length, the fastest second (a walker
# stays under 2 m/s; more is the estimate slipping) and how far the end is
# from the start. The poses are left in /tmp/replay-walk.csv (t, x, y, z, map).
source "/opt/ros/${ROS_DISTRO:-noetic}/setup.bash"
source "${CATKIN_WS:-/opt/catkin_ws}/devel/setup.bash"
set -u
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"

NODE=/replay/lio
rosparam dump /tmp/replay-walk.yaml "${LIO_NODE:-/laserMapping}" && rosparam load /tmp/replay-walk.yaml "${NODE}"
rosparam set "${NODE}/common/lid_topic" /replay/lidar
rosparam set "${NODE}/common/imu_topic" /replay/imu
BAGS=()
for arg in "$@"; do
  case "${arg}" in
    *=*) rosparam set "${NODE}/${arg%%=*}" "${arg#*=}" ;;
    *) BAGS+=("${arg}") ;;
  esac
done

# Respawned like roslaunch does it: map_frame.py restarts it for a lift ride.
while :; do
  ROS_NAMESPACE=/replay taskset -c "${LIO_CPUS:-4-7}" rosrun point_lio pointlio_mapping __name:=lio \
    /aft_mapped_to_init:=/replay/raw/odom /Odometry:=/replay/raw/odom /cloud_registered:=/replay/raw/cloud \
    /cloud_registered_body:=/replay/cloud_body /Laser_map:=/replay/map /path:=/replay/path /tf:=/replay/tf \
    >/dev/null 2>&1
  sleep 2
done &
LIO_LOOP=$!

LIO_NODE="${NODE}" LIO_ODOM_OUT=/replay/raw/odom LIO_CLOUD_OUT=/replay/raw/cloud \
  RELAY_ODOM_TOPIC=/replay/odom RELAY_CLOUD_TOPIC=/replay/cloud RELAY_IMU_TOPIC=/replay/imu \
  ELEVATOR_GUARD="${REPLAY_GUARD:-true}" ELEVATOR_LOG_DIR="${REPLAY_LOG_DIR:-}" \
  python3 -u "${SCRIPTS}/map_frame.py" __name:=replay_map_frame 2>&1 | grep --line-buffered -a "map-frame" &

python3 - <<'PY' &
import math, time
import rospy
from nav_msgs.msg import Odometry

rospy.init_node("replay_walk", anonymous=True, disable_signals=True)
rows = []
rospy.Subscriber("/replay/odom", Odometry, lambda m: rows.append(
    (m.header.stamp.to_sec(), m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z,
     m.header.frame_id)), queue_size=500)
seen = -1
while len(rows) != seen or not rows:   # until the bag has run out
    seen = len(rows)
    time.sleep(5)
xyz = [r[1:4] for r in rows]
path = sum(math.dist(a, b) for a, b in zip(xyz, xyz[1:]))
fastest = max((math.dist(a[1:4], b[1:4]) / (b[0] - a[0]) for a, b in zip(rows, rows[10:]) if b[0] > a[0]), default=0.0)
print("%d poses, %.0f s, %d map(s), path %.1f m, fastest second %.2f m/s, end %.2f m from start (%.2f, %.2f, %.2f)"
      % (len(rows), rows[-1][0] - rows[0][0], len({r[4] for r in rows}), path, fastest,
         math.dist(xyz[0], xyz[-1]), *xyz[-1]))
with open("/tmp/replay-walk.csv", "w") as f:
    f.writelines("%.3f,%.4f,%.4f,%.4f,%s\n" % (r[0] - rows[0][0], r[1], r[2], r[3], r[4]) for r in rows)
PY
LOGGER=$!

sleep 4
rosbag play --quiet "${BAGS[@]}" /livox/lidar:=/replay/lidar /livox/imu:=/replay/imu \
  /pointlio/raw/odom:=/replay/live_odom /pointlio/odom:=/replay/live_odom >/dev/null 2>&1
wait "${LOGGER}"
kill "${LIO_LOOP}" 2>/dev/null
rosnode kill "${NODE}" /replay_map_frame >/dev/null 2>&1
wait
