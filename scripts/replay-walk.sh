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
# true, whatever the live one does). Point-LIO is fed through lio_imu.py if
# the live one is (REPLAY_SEED=true / false to say otherwise).
#
# REPLAY_KILL_AT="55 130" kills the replayed Point-LIO (kill -9, as a crash or
# the memory guard would) so many seconds into the walk: what a restart in
# mid-walk does to the map, without waiting for one to happen. Run the same
# bags once without and once with, and compare the two with compare_walks.py.
#
# REPLAY_WATCHDOG=true runs lio_watchdog.py on the replayed Point-LIO as the
# live one has it: a walk through smoke, where Point-LIO runs away and is
# killed for it. What map_frame.py says of the lidar's sight (/replay/sight)
# is printed as it changes.
#
# REPLAY_LIO_BIN=/path/to/pointlio_mapping runs that build of Point-LIO
# instead of the installed one (a patch being tried).
#
# Prints what map_frame.py said, the path length, the fastest second (a walker
# stays under 2 m/s; more is the estimate slipping), how far the end is from
# the start, and for each Point-LIO that ran how far off level its own frame
# lay (the accelerometer turned into it by its poses: 0.2-1.6° for one started
# lying still). The poses are left in REPLAY_OUT (/tmp/replay-walk.csv):
# t, x, y, z, map.
source "/opt/ros/${ROS_DISTRO:-noetic}/setup.bash"
source "${CATKIN_WS:-/opt/catkin_ws}/devel/setup.bash"
set -u
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"

NODE=/replay/lio
rosparam dump /tmp/replay-walk.yaml "${LIO_NODE:-/laserMapping}" && rosparam load /tmp/replay-walk.yaml "${NODE}"
rosparam set "${NODE}/common/lid_topic" /replay/lidar
rosparam set "${NODE}/common/imu_topic" /replay/imu
SEED="${REPLAY_SEED:-}"
if [ -z "${SEED}" ]; then
  [ "$(rosparam get "${LIO_NODE:-/laserMapping}/common/imu_topic" 2>/dev/null)" = "/livox/imu" ] && SEED=false || SEED=true
fi
if [ "${SEED}" = "true" ]; then
  rosparam set "${NODE}/common/imu_topic" /replay/lio_imu
  RELAY_IMU_TOPIC=/replay/imu LIO_IMU_IN=/replay/lio_imu LIO_ODOM_OUT=/replay/raw/odom \
    python3 -u "${SCRIPTS}/lio_imu.py" __name:=replay_lio_imu 2>&1 | grep --line-buffered -a "lio-imu" &
fi
BAGS=()
for arg in "$@"; do
  case "${arg}" in
    *=*) rosparam set "${NODE}/${arg%%=*}" "${arg#*=}" ;;
    *) BAGS+=("${arg}") ;;
  esac
done

# Respawned like roslaunch does it: map_frame.py restarts it for a lift ride.
while :; do
  ROS_NAMESPACE=/replay taskset -c "${LIO_CPUS:-4-7}" ${REPLAY_LIO_BIN:-rosrun point_lio pointlio_mapping} __name:=lio \
    /aft_mapped_to_init:=/replay/raw/odom /Odometry:=/replay/raw/odom /cloud_registered:=/replay/raw/cloud \
    /cloud_registered_body:=/replay/cloud_body /Laser_map:=/replay/map /path:=/replay/path /tf:=/replay/tf \
    /pointlio/pace:=/replay/pace /pointlio/paced:=/replay/paced \
    >/dev/null 2>&1
  sleep "${LIO_RESPAWN_S:-0.3}"
done &
LIO_LOOP=$!

LIO_NODE="${NODE}" LIO_ODOM_OUT=/replay/raw/odom LIO_CLOUD_OUT=/replay/raw/cloud \
  RELAY_ODOM_TOPIC=/replay/odom RELAY_CLOUD_TOPIC=/replay/cloud RELAY_IMU_TOPIC=/replay/imu \
  DRIVER_CLOUD_TOPIC=/replay/lidar SIGHT_TOPIC=/replay/sight LIO_PACE_TOPIC=/replay/pace LIO_PACED_TOPIC=/replay/paced \
  ELEVATOR_GUARD="${REPLAY_GUARD:-true}" ELEVATOR_LOG_DIR="${REPLAY_LOG_DIR:-}" \
  python3 -u "${SCRIPTS}/map_frame.py" __name:=replay_map_frame 2>&1 | grep --line-buffered -a "map-frame" &

if [ "${REPLAY_WATCHDOG:-false}" = "true" ]; then
  LIO_NODE="${NODE}" LIO_ODOM_OUT=/replay/raw/odom python3 -u "${SCRIPTS}/lio_watchdog.py" __name:=replay_lio_watchdog \
    2>&1 | grep --line-buffered -a "lio-watchdog" &
fi

python3 - <<'PY' &
import bisect, json, math, os, subprocess, time
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import String

rospy.init_node("replay_walk", anonymous=True, disable_signals=True)
rows = []
raw, imu = [], []   # Point-LIO's own poses, and the accelerometer


def on_raw(m):
    q, p = m.pose.pose.orientation, m.pose.pose.position
    raw.append((m.header.stamp.to_sec(), q.x, q.y, q.z, q.w, p.x, p.y, p.z))


def turned(q, v):
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


def tilts(window=8.0):
    """For each Point-LIO that ran: when it started, and how far off level
    its frame lay over each `window` s. Gravity is what the accelerometer
    reads, turned into the frame, less the change of speed over the window."""
    imu.sort()
    stamps = [r[0] for r in imu]
    unit = 9.81 if sum(math.sqrt(r[1] ** 2 + r[2] ** 2 + r[3] ** 2) for r in imu[:200]) / max(1, len(imu[:200])) < 3 else 1.0
    out, i = [], 0
    while i < len(raw):
        j = i
        while j + 1 < len(raw) and raw[j + 1][0] - raw[i][0] < window and 0 < raw[j + 1][0] - raw[j][0] < 0.5:
            j += 1
        if not out or (i > 0 and not 0 < raw[i][0] - raw[i - 1][0] < 0.5):
            out.append((raw[i][0], []))
        if j - i > 40:
            g, n = [0.0, 0.0, 0.0], 0
            for k in range(i, j):
                for r in imu[bisect.bisect_left(stamps, raw[k][0]):bisect.bisect_left(stamps, raw[k + 1][0])]:
                    a = turned(raw[k][1:5], r[1:4])
                    g, n = [g[c] + a[c] for c in range(3)], n + 1
            if n:
                span = raw[j][0] - raw[i][0]
                speed = lambda a, b: [(b[5 + c] - a[5 + c]) / (b[0] - a[0]) for c in range(3)]
                v0, v1 = speed(raw[i], raw[i + 5]), speed(raw[j - 5], raw[j])
                g = [g[c] / n * unit - (v1[c] - v0[c]) / span for c in range(3)]
                out[-1][1].append(math.degrees(math.atan2(math.hypot(g[0], g[1]), g[2])))
        i = j + 1
    return out


sight = [None]


def on_sight(m):
    said = json.loads(m.data)
    if said["state"] != sight[0] and (sight[0] or said["state"] != "clear"):
        more = {k: said[k] for k in ("seconds", "steps", "walked", "out", "last") if k in said}
        print("%.1f s into the walk the lidar is %s %s" % (rows[-1][0] - rows[0][0] if rows else 0.0, said["state"],
                                                        json.dumps(more) if more else ""), flush=True)
    sight[0] = said["state"]


rospy.Subscriber("/replay/sight", String, on_sight, queue_size=20)
rospy.Subscriber("/replay/raw/odom", Odometry, on_raw, queue_size=500)
rospy.Subscriber("/replay/imu", Imu, lambda m: imu.append(
    (m.header.stamp.to_sec(), m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)), queue_size=2000)
kill_at = sorted(float(s) for s in os.environ.get("REPLAY_KILL_AT", "").split())


def killer():
    while kill_at:
        if rows and rows[-1][0] - rows[0][0] >= kill_at[0]:
            subprocess.run(["pkill", "-9", "-f", "pointlio_mapping __name:=lio"])
            print("killed the replayed Point-LIO %.1f s into the walk" % kill_at.pop(0), flush=True)
        time.sleep(0.05)


if kill_at:
    import threading
    threading.Thread(target=killer, daemon=True).start()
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
for began, off in tilts():
    if off:
        print("the Point-LIO started %.0f s in lay %s° off level (every 8 s; median %.1f°)"
              % (began - rows[0][0], " ".join("%.1f" % o for o in off), sorted(off)[len(off) // 2]))
with open(os.environ.get("REPLAY_OUT") or "/tmp/replay-walk.csv", "w") as f:
    f.writelines("%.3f,%.4f,%.4f,%.4f,%s\n" % (r[0] - rows[0][0], r[1], r[2], r[3], r[4]) for r in rows)
PY
LOGGER=$!

sleep 4
rosbag play --quiet "${BAGS[@]}" /livox/lidar:=/replay/lidar /livox/imu:=/replay/imu \
  /pointlio/raw/odom:=/replay/live_odom /pointlio/odom:=/replay/live_odom >/dev/null 2>&1
wait "${LOGGER}"
kill "${LIO_LOOP}" 2>/dev/null
for n in "${NODE}" /replay_map_frame /replay_lio_imu /replay_lio_watchdog; do   # one at a time: given one it does not know, it kills none
  rosnode kill "${n}" >/dev/null 2>&1
done
wait
