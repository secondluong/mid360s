#!/usr/bin/env python3
"""Hand Point-LIO the IMU, and while it starts, which way is down.

    /livox/imu  →  LIO_IMU_IN (/pointlio/imu), which Point-LIO reads instead

Point-LIO takes the mean of its first 100 accelerometer samples, half a
second, for straight down. Started with the device lying still that is right.
Restarted in mid-walk (map_frame.py does it when the pose runs away or goes
silent; the watchdogs do) it is half a second of a walker's accelerations.

So from the moment a Point-LIO connects until its first pose, the
accelerometer it is given reads gravity alone, along the "down" kept here: the
gyro carries it, less its bias, and the accelerometer pulls it in over TAU_S,
long enough for the strides to average out. Every other sample is passed on
untouched.

Not when the device is held still (STILL_ACC, STILL_GYRO), as it is when the
stack starts and when map_frame.py restarts Point-LIO in a lift car: half a
second of a still accelerometer is better than the "down" kept here (1–2° from
the attitude of a Point-LIO started still, which is itself 0.2–1.6° off
level), and that is how every lift ride so far was tested. With the first
version of this, which did it there too and knew nothing of the gyro's bias,
a recorded walk with two rides came back 1.7–3.1 m out on the floor between
them, twice of twice; as it is now, within what two runs differ by anyway.
Nor when this node itself was started on a wearer: see Down.sure.

This is one half of it. Even of gravity alone, Point-LIO's plain mean is
where "down" was 0.2 s before the scan it lays its map with, and a wearer's
trunk turns 0.5-1 rad/s: 3.4° off at the median on a recorded walk, 10° in
one start of ten (6.7° and 15° on the IMU as it reads). The other half is in
Point-LIO (patch-point-lio.py, patch_start_in_motion, built into the image):
it carries each sample by the gyro to the last. That alone, on the IMU as it
reads, is still 5.5° off; the two together 0.2°, 0.8° at worst.

What it is worth, killing the replayed Point-LIO at moments of a recorded
walk (9→8→5 floors, 199 s) and comparing the end with the same walk left
alone. Before the change in Point-LIO: 2.6 m out in plan at the median of 18
runs with this, against 8.8 m of 13 without; a lift ride later in the walk
missed in 3 of 18, against 10 of 13; the restarted map 3-10° off level. With
this and upstream's Point-LIO again, at twelve moments: 1.5 m, three of
thirteen 7-20 m out, one ride missed, the map a median 2.3° off and 11.6° at
worst. With this and the patched Point-LIO at the same moments: 0.7 m, 28 of 29
within 2.1 m, no ride missed, 1.3° and 3.1° (0.5-1.0° for one started still,
by the same measure). Most of what is left is the metre or two the pose was
walked on by while Point-LIO was away (map_frame.py). Not all: one of the 29
lay 2.6° off, slid 3.5 m in a corridor and ended 4.6 m out.

The "down" kept here is not exact on a walker. Against the accelerometer
turned into Point-LIO's frame by its poses over 16 s about the moment, less
the change of speed (itself good to 0.5-1°), along two recorded walks:
1.0-1.3° off at the median, 2.0-2.7° one time in ten and 3.6° at worst on
one; 0.5°, 1.0° and 1.8° on the other. Where it was 2-3° off (47 and 55 s
into the first) the Point-LIO started there lay 2-3° off. The one that slid
is not explained by it: it started 1° off and leant to 2.6° within ten
seconds.

Tried instead, on the same two walks, every half second of them: the
attitude of the Point-LIO that was running, a second before its last pose,
carried on by the gyro for the 3.5 s a restart takes; and the same with its
frame levelled by the accelerometer over its last 6-20 s. Neither is better
by more than the reference is good for (0.9°, 2.0°, 2.9° for 1.3°, 2.7°,
3.6° on the first walk; 0.6°, 1.1°, 2.1° for 0.6°, 0.9°, 1.4° on the
second), and both hang "down" on a Point-LIO that may be the one that ran
away. So it is left as it is.

LIO_SEED_GRAVITY=false in .env leaves this out (the entrypoint then does not
start it, and Point-LIO reads /livox/imu itself).
"""

import collections
import math
import os
import time

TAU_S = 8.0       # how fast "down" follows the accelerometer: 16 strides
BIAS_S = 2 * TAU_S   # and how fast the gyro's bias is learnt, while the device is held still
BIAS_MAX = 0.06   # rad/s; more is not a Mid-360's bias
G = 9.81
GATE = 1.0        # a sample this far from 1 g is a knock, and is not followed
QUIET_S = 0.35    # no pose from Point-LIO for this long: it is not running
# Held still over the last half second: no axis of the accelerometer spread by
# more than STILL_ACC g, the gyro STILL_GYRO rad/s on average. A wearer
# standing in a lift car: 0.01–0.03 (0.04 once) and 0.05–0.25; walking:
# 0.05–0.25 and 0.3–1.6.
STILL_ACC = 0.04
STILL_GYRO = 0.3
STILL_N = 100


class Down:
    """Which way gravity pulls, in the IMU's own frame and units, from its samples."""

    def __init__(self):
        self.up = None      # unit vector
        self.unit = None    # what 1 g reads as: Livox reports g, most others m/s²
        self.bias = (0.0, 0.0, 0.0)   # the gyro's, rad/s
        self.sure = False   # of the bias: this node was started on a device lying still
        self.t = None
        self._first = []
        self._last = collections.deque(maxlen=STILL_N)   # ax, ay, az, |ω| of the last half second
        self._sums = [0.0] * 7                           # of those, and of the squares of the first three

    def moving(self):
        """Over the last half second. None: not known yet (this node has just started)."""
        if len(self._last) < STILL_N or self.unit is None:
            return None
        s = self._sums
        if s[3] / STILL_N >= STILL_GYRO:
            return True
        limit = (STILL_ACC * self.unit) ** 2
        return any(s[4 + k] / STILL_N - (s[k] / STILL_N) ** 2 >= limit for k in (0, 1, 2))

    def add(self, t, ax, ay, az, wx, wy, wz):
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if n <= 0.0:
            return
        row = (ax, ay, az, math.sqrt(wx * wx + wy * wy + wz * wz), ax * ax, ay * ay, az * az)
        if len(self._last) == STILL_N:
            old = self._last[0]
            self._sums = [a - b for a, b in zip(self._sums, old)]
        self._last.append(row)
        self._sums = [a + b for a, b in zip(self._sums, row)]
        if self.unit is None:
            self._first.append((n, wx, wy, wz))
            if len(self._first) < 100:
                return
            self.unit = 1.0 if sum(f[0] for f in self._first) / 100 < 3.0 else G
            # Lying still, as the device is when the stack starts, what the
            # gyro reads is its bias. Started on a wearer instead (this node
            # restarted in mid-mission) the bias is not known, "down" was
            # 4–9° out for minutes on a recorded walk, and Point-LIO is left
            # to start on the IMU as it reads (Seeder.sample).
            mean = [sum(f[k] for f in self._first) / 100 for k in (1, 2, 3)]
            if self.moving() is False and all(abs(f[k] - mean[k - 1]) < 0.03 for f in self._first for k in (1, 2, 3)):
                self.bias, self.sure = tuple(mean), True
            self._first = None
        if self.up is None:
            self.up, self.t = (ax / n, ay / n, az / n), t
            return
        dt = min(max(t - self.t, 0.0), 0.05)
        self.t = t
        ux, uy, uz = self.up
        bx, by, bz = self.bias
        wx, wy, wz = wx - bx, wy - by, wz - bz
        # A world-fixed direction seen from the turning body: du/dt = u × ω.
        nx = ux + (uy * wz - uz * wy) * dt
        ny = uy + (uz * wx - ux * wz) * dt
        nz = uz + (ux * wy - uy * wx) * dt
        if abs(n / self.unit - 1.0) < GATE:
            ax, ay, az = ax / n, ay / n, az / n
            k = dt / TAU_S
            nx += (ax - nx) * k
            ny += (ay - ny) * k
            nz += (az - nz) * k
            # A bias turns "down" away at its own rate, and the accelerometer
            # pulls it back: left alone it settles TAU_S × bias off, 9° for
            # the 0.024 rad/s this gyro had on one recorded walk (0.005 on
            # another). So the way the pull keeps pointing is the bias: but
            # only while the device is held still. Learnt from a walker's
            # accelerations it put "down" 3–5° out within two minutes.
            if self.moving() is False:
                k = dt / (BIAS_S * BIAS_S)
                bx = min(max(bx + (uy * az - uz * ay) * k, -BIAS_MAX), BIAS_MAX)
                by = min(max(by + (uz * ax - ux * az) * k, -BIAS_MAX), BIAS_MAX)
                bz = min(max(bz + (ux * ay - uy * ax) * k, -BIAS_MAX), BIAS_MAX)
                self.bias = (bx, by, bz)
        l = math.sqrt(nx * nx + ny * ny + nz * nz)
        self.up = (nx / l, ny / l, nz / l)

    def still(self):
        """What the accelerometer would read with the device held still as it now is."""
        return tuple(u * self.unit for u in self.up)


class Seeder:
    """Which samples Point-LIO gets as they are, and which with gravity alone."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.down = Down()
        self.heard = clock()   # when Point-LIO last gave a pose; or since when it could have
        self.new = False       # somebody has connected since
        self.seeding = False
        self.seeded = 0

    def connected(self):
        """Somebody has begun to read the IMU from here: Point-LIO starting,
        if none is heard (it may as well be this node that was restarted, or
        somebody looking at the topic)."""
        self.new = True

    def pose(self):
        """Point-LIO gave a pose: it is up. Returns, once for each start, how
        many samples of gravity alone it was started on (None: no start)."""
        self.heard = self.clock()
        n = self.seeded if self.new else None
        self.seeded, self.seeding, self.new = 0, False, False
        return n

    def sample(self, t, a, w):
        """a, w: the sample's acceleration and turn rate. Returns the acceleration to pass on."""
        self.down.add(t, a[0], a[1], a[2], w[0], w[1], w[2])
        # Once begun it goes on to the first pose: half of it as the IMU reads
        # would be a step in what Point-LIO takes the mean of.
        if (self.new and not self.seeding and self.clock() - self.heard > QUIET_S
                and self.down.sure and self.down.moving()):
            self.seeding = True
        if not self.seeding or self.down.up is None:
            return a
        self.seeded += 1
        return self.down.still()


def main():
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu

    src = os.environ.get("RELAY_IMU_TOPIC", "/livox/imu")
    dst = os.environ.get("LIO_IMU_IN", "/pointlio/imu")
    odom = os.environ.get("LIO_ODOM_OUT") or os.environ.get("RELAY_ODOM_TOPIC", "/pointlio/odom")
    rospy.init_node("lio_imu")
    seeder = Seeder()

    class Listener(rospy.SubscribeListener):
        def peer_subscribe(self, topic_name, topic_publish, peer_publish):
            seeder.connected()

    pub = rospy.Publisher(dst, Imu, queue_size=400, tcp_nodelay=True, subscriber_listener=Listener())

    def on_odom(msg):
        n = seeder.pose()
        if n:
            rospy.loginfo("[lio-imu] Point-LIO is up: it was started on %d samples of gravity alone", n)
        elif n == 0:
            rospy.loginfo("[lio-imu] Point-LIO is up: the device was held still, it was started on the IMU as it reads")

    def on_imu(msg):
        a, w = msg.linear_acceleration, msg.angular_velocity
        a.x, a.y, a.z = seeder.sample(msg.header.stamp.to_sec(), (a.x, a.y, a.z), (w.x, w.y, w.z))
        pub.publish(msg)

    rospy.Subscriber(odom, Odometry, on_odom, queue_size=50, tcp_nodelay=True)
    rospy.Subscriber(src, Imu, on_imu, queue_size=400, tcp_nodelay=True)
    rospy.loginfo("[lio-imu] %s → %s, gravity alone while Point-LIO (%s) starts", src, dst, odom)
    rospy.spin()


if __name__ == "__main__":
    main()
