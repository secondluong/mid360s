#!/usr/bin/env python3
"""Restart Point-LIO when its pose runs away.

Once the lidar constraint is lost Point-LIO integrates the IMU alone and the
pose leaves at hundreds to thousands of m/s; it never comes back on its own.
Killing laserMapping lets roslaunch respawn it from a clean state.
"""

import collections
import math
import os
import subprocess
import threading
import time

import rospy
from nav_msgs.msg import Odometry

# Point-LIO's own output: map_frame.py holds and reshapes what the relay sees.
ODOM_TOPIC = os.environ.get("LIO_ODOM_OUT") or os.environ.get("RELAY_ODOM_TOPIC", "/pointlio/odom")
LIO_NODE = os.environ.get("LIO_NODE", "/laserMapping")
MAX_SPEED = float(os.environ.get("LIO_MAX_SPEED_MPS", "10"))
DIVERGE_S = int(os.environ.get("LIO_DIVERGE_S", "3"))
MAX_RANGE = float(os.environ.get("LIO_MAX_RANGE_M", "5000"))
COOLDOWN_S = float(os.environ.get("LIO_RESTART_COOLDOWN_S", "30"))
STALE_S = 1.5   # poses older than this say nothing of the Point-LIO that runs now

samples = collections.deque()
lock = threading.Lock()


def on_odom(msg):
    p = msg.pose.pose.position
    with lock:
        samples.append((time.monotonic(), p.x, p.y, p.z))
        while samples and samples[0][0] < samples[-1][0] - 2.0:
            samples.popleft()


def speed_and_range(at=None):
    """Point-LIO's speed over its last second and how far from its origin it
    is, or (None, None) when it has said too little — or nothing of late.

    Its last poses stay here when it falls silent: in smoke it says a few and
    stops (2026-12-20), and when it is killed for another reason (map_frame.py,
    the memory guard) the ones it said while it ran away are the last. Read
    again every second they were three "hits" in three seconds, and the
    Point-LIO killed was the one just started in its place."""
    # Under the lock: iterating while on_odom appended ended the watchdog
    # ("deque mutated during iteration"), and nothing restarts it.
    with lock:
        recent = list(samples)
    if len(recent) < 2 or (time.monotonic() if at is None else at) - recent[-1][0] > STALE_S:
        return None, None
    now, *pos = recent[-1]
    old = next((s for s in recent if s[0] >= now - 1.0), recent[0])
    dt = now - old[0]
    if dt < 0.5:
        return None, None
    return math.dist(old[1:], pos) / dt, math.sqrt(sum(v * v for v in pos))


def restart(reason):
    rospy.logwarn(f"[lio-watchdog] Point-LIO diverged ({reason}) — restarting {LIO_NODE}")
    subprocess.run(["rosnode", "kill", LIO_NODE], capture_output=True, timeout=15)
    with lock:
        samples.clear()


def main():
    rospy.init_node("lio_watchdog", anonymous=False, disable_signals=True)
    rospy.Subscriber(ODOM_TOPIC, Odometry, on_odom, queue_size=50)
    rospy.loginfo(f"[lio-watchdog] restart Point-LIO above {MAX_SPEED} m/s for {DIVERGE_S}s "
                  f"or beyond {MAX_RANGE} m")
    hits = 0
    quiet_until = time.monotonic() + COOLDOWN_S
    while not rospy.is_shutdown():
        time.sleep(1.0)
        if time.monotonic() < quiet_until:
            hits = 0
            continue
        speed, rng = speed_and_range()
        if speed is None:
            hits = 0
            continue
        if rng > MAX_RANGE:
            reason = f"{rng:.0f} m from origin"
        elif speed > MAX_SPEED:
            hits += 1
            if hits < DIVERGE_S:
                continue
            reason = f"{speed:.0f} m/s for {hits}s"
        else:
            hits = 0
            continue
        restart(reason)
        hits = 0
        quiet_until = time.monotonic() + COOLDOWN_S


if __name__ == "__main__":
    main()
