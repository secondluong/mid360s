#!/usr/bin/env python3
"""Restart Point-LIO when its pose runs away.

Once the lidar constraint is lost Point-LIO integrates the IMU alone and the
pose leaves at hundreds to thousands of m/s; it never comes back on its own.
Killing laserMapping lets roslaunch respawn it from a clean state.
"""

import collections
import math
import os
import threading
import time

import rospy
from nav_msgs.msg import Odometry

from node_kill import node_uri, shut_down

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


class Watch:
    """Which Point-LIO the poses kept are of, and for how long it has run away.

    It is known by where the master has it (node_kill.node_uri): a node of
    the same name started since is at another address. What is judged is
    what the one at that address said, and that one is asked to shut down.
    Asked by name (`rosnode kill`, 0.7 s before it asks anything) it was the
    next one that went: a Point-LIO that ran away in a lift car with glass
    walls was restarted by map_frame.py as the car slowed, the third second
    of its running away was read here off the poses it had left, and the one
    started in its place, 0.3 s after it had gone, was killed as it came up
    (replays of 2026-12-20; while roslaunch waited 2 s the call came to
    nothing instead, nobody being there).
    """

    def __init__(self, now):
        self.uri = None
        self.hits = 0
        self.quiet_until = now + COOLDOWN_S

    def tick(self, now, uri):
        """Once a second; uri: where Point-LIO is now, None if it is not
        running. Returns why the one there is to be restarted, or None."""
        if uri != self.uri:
            self.uri, self.hits = uri, 0
            with lock:
                samples.clear()   # those were another's
            return None
        if uri is None or now < self.quiet_until:
            self.hits = 0
            return None
        speed, rng = speed_and_range(now)
        if speed is None:
            self.hits = 0
            return None
        if rng > MAX_RANGE:
            reason = f"{rng:.0f} m from origin"
        elif speed > MAX_SPEED:
            self.hits += 1
            if self.hits < DIVERGE_S:
                return None
            reason = f"{speed:.0f} m/s for {self.hits}s"
        else:
            self.hits = 0
            return None
        self.hits = 0
        self.quiet_until = now + COOLDOWN_S
        with lock:
            samples.clear()
        return reason


def main():
    rospy.init_node("lio_watchdog", anonymous=False, disable_signals=True)
    rospy.Subscriber(ODOM_TOPIC, Odometry, on_odom, queue_size=50)
    rospy.loginfo(f"[lio-watchdog] restart Point-LIO above {MAX_SPEED} m/s for {DIVERGE_S}s "
                  f"or beyond {MAX_RANGE} m")
    watch = Watch(time.monotonic())
    while not rospy.is_shutdown():
        time.sleep(1.0)
        try:
            uri = node_uri(LIO_NODE)
        except Exception:   # the master is away, or answers what is no answer: nothing is judged meanwhile,
            uri = None      # and the watchdog goes on (nothing restarts it)
        reason = watch.tick(time.monotonic(), uri)
        if reason:
            rospy.logwarn(f"[lio-watchdog] Point-LIO diverged ({reason}) — restarting {LIO_NODE}")
            shut_down(uri)


if __name__ == "__main__":
    main()
