#!/usr/bin/env python3
"""lio_imu.py: python3 scripts/test_lio_imu.py (no ROS needed)."""
import math

from lio_imu import QUIET_S, Down, Seeder

G = 9.81


def walked(down, seconds, tilt=0.0, t0=0.0, units=1.0, turn=0.0):
    """Feed `down` a walk: the device pitched by `tilt` rad, 3 m/s² of stride
    at 2 Hz fore and aft and up and down, turning at `turn` rad/s. Returns the
    angle between its "up" and the real one at the end, degrees."""
    yaw = 0.0
    for i in range(int(seconds * 200)):
        t = t0 + i / 200
        yaw += turn / 200
        fore = 3.0 * math.sin(2 * math.pi * 2.0 * t)
        bob = 3.0 * math.cos(2 * math.pi * 2.0 * t)
        # World: z up. Body: pitched by tilt about y; the stride along body x.
        ax = fore * math.cos(tilt) - (G + bob) * math.sin(tilt)
        az = fore * math.sin(tilt) + (G + bob) * math.cos(tilt)
        down.add(t, ax * units, 0.0, az * units, 0.0, 0.0, turn)
    true_up = (-math.sin(tilt), 0.0, math.cos(tilt))
    dot = sum(a * b for a, b in zip(down.up, true_up))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def test_down_is_kept_through_a_walk_to_half_a_degree():
    for tilt in (0.0, 0.3, -0.5):
        down = Down()
        assert walked(down, 30.0, tilt, units=1 / G) < 0.5
        # In the accelerometer's own units: Livox reports g.
        assert abs(math.sqrt(sum(v * v for v in down.still())) - 1.0) < 1e-9, down.still()
    down = Down()
    walked(down, 5.0)
    assert abs(math.sqrt(sum(v * v for v in down.still())) - G) < 1e-9
    # What Point-LIO takes on its own, half a second of it, is degrees out.
    worst = 0.0
    for start in range(20):
        n, mean = 0, [0.0, 0.0, 0.0]
        for i in range(100):
            t = start * 0.025 + i / 200
            n += 1
            mean[0] += 3.0 * math.sin(2 * math.pi * 2.0 * t) * (1.0 if i < 60 else 0.2)   # no two strides alike
            mean[2] += G + 3.0 * math.cos(2 * math.pi * 2.0 * t)
        worst = max(worst, math.degrees(math.atan2(abs(mean[0]), mean[2])))
    assert worst > 2.0, worst


def test_down_turns_with_the_device():
    down = Down()
    walked(down, 20.0, 0.0)
    # Tipped forward 40° in a second, by the gyro: followed at once, not over TAU_S.
    for i in range(200):
        t = 20.0 + i / 200
        th = math.radians(40) * (i + 1) / 200
        down.add(t, -G * math.sin(th), 0.0, G * math.cos(th), 0.0, math.radians(40), 0.0)
    th = math.radians(40)
    dot = down.up[0] * -math.sin(th) + down.up[2] * math.cos(th)
    assert math.degrees(math.acos(min(1.0, dot))) < 0.5
    # A knock of 3 g is not gravity.
    before = down.up
    for i in range(20):
        down.add(21.0 + i / 200, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert math.dist(before, down.up) < 1e-4, math.dist(before, down.up)   # 20 samples of it followed: 0.004


def test_the_gyro_s_bias_does_not_turn_down_away():
    def fed(down, seconds, t0, bias, walking=True):
        for i in range(int(seconds * 200)):
            t = t0 + i / 200
            stride = 0.3 if walking else 0.005
            down.add(t, stride * math.sin(4 * math.pi * t), 0.0, 1.0 + stride * math.cos(4 * math.pi * t), *bias)
        return math.degrees(math.acos(min(1.0, down.up[2])))

    # Started lying still, as the stack is: what the gyro reads then is its bias.
    bias = (0.02, -0.01, 0.0)
    down = Down()
    fed(down, 2.0, 0.0, bias, walking=False)
    assert down.sure and math.dist(down.bias, bias) < 1e-3, down.bias
    learnt = down.bias
    assert fed(down, 120.0, 2.0, bias) < 0.5 and math.dist(down.bias, learnt) < 1e-6   # a walk teaches it nothing
    # The device warms up and the bias moves: learnt again while the wearer stands still.
    warm = (0.026, -0.006, 0.0)
    assert fed(down, 60.0, 122.0, warm) > 1.5                  # 0.007 rad/s × TAU_S = 3°, left at that
    fed(down, 60.0, 182.0, warm, walking=False)
    assert math.dist(down.bias, warm) < 0.002, down.bias
    assert fed(down, 60.0, 242.0, warm) < 0.7
    # Started on somebody walking (this node restarted in mid-mission): the bias is not known,
    # "down" is out by degrees, and Point-LIO is not given it.
    down = Down()
    assert fed(down, 60.0, 0.0, bias) > 5.0 and not down.sure
    clock = Clock()
    s = Seeder(clock)
    s.down = down
    s.connected()
    clock.t += 1.0
    assert s.sample(60.0, (0.3, 0.0, 1.0), bias) == (0.3, 0.0, 1.0) and not s.seeding


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def fed(s, clock, seconds, walking=True, poses=True):
    """Samples at 200 Hz for so long, of a wearer walking or standing still; a
    pose every 0.1 s if Point-LIO is speaking. Returns (given, passed on) pairs."""
    out = []
    for i in range(int(round(seconds * 200))):
        clock.t += 0.005
        p = 4 * math.pi * clock.t
        a = (0.3 * math.sin(p), 0.1, 0.9 + 0.3 * math.cos(p)) if walking else (0.01 * math.sin(p), 0.1, 0.9)
        w = (0.0, 0.0, 0.0)   # no turning: "down" stays where it is in the device
        if walking:           # a wearer's trunk rocks at each stride; here about "down" itself, which leaves it be
            w = tuple(v * 0.8 * math.sin(p) / math.sqrt(0.82) for v in (0.0, 0.1, 0.9))
        out.append((a, s.sample(clock.t, a, w)))
        if poses and i % 20 == 19:
            s.pose()
    return out


def as_it_reads(pairs):
    return all(a == b for a, b in pairs)


def gravity_alone(pairs):
    down = tuple(v / math.sqrt(0.82) for v in (0.0, 0.1, 0.9))
    return all(math.dist(b, down) < 0.03 for _, b in pairs)


def test_only_a_point_lio_starting_on_a_wearer_who_is_moving_is_given_gravity_alone():
    clock = Clock()
    s = Seeder(clock)
    # It comes up with the stack, the device lying still: the IMU as it reads, as without this node.
    s.connected()
    assert as_it_reads(fed(s, clock, 3.0, walking=False, poses=False)) and not s.seeding
    assert s.pose() == 0 and s.pose() is None
    fed(s, clock, 30.0)
    # Running: every sample as it is, whoever else comes to read them.
    assert as_it_reads(fed(s, clock, 5.0))
    s.connected()
    assert as_it_reads(fed(s, clock, 1.0)) and not s.seeding
    # Silent for a while, but the same instance (the lidar's scans held up): as it is.
    assert as_it_reads(fed(s, clock, 2.0, poses=False)) and not s.seeding
    assert as_it_reads(fed(s, clock, 1.0)) and s.pose() is None
    # Killed in mid-walk. Nothing to seed until the new one connects; then gravity alone until its first pose.
    assert as_it_reads(fed(s, clock, 2.5, poses=False))
    s.connected()
    got = fed(s, clock, 1.0, poses=False)
    assert s.seeding and gravity_alone(got), got[0]
    assert s.pose() == 200 and s.pose() is None
    assert as_it_reads(fed(s, clock, 1.0))
    # Restarted by map_frame.py in a lift car, the wearer standing: as it reads, as every ride so far.
    fed(s, clock, 3.0, walking=False)
    assert as_it_reads(fed(s, clock, 4.0, walking=False, poses=False))
    s.connected()
    assert as_it_reads(fed(s, clock, 0.5, walking=False, poses=False)) and s.pose() == 0
    # Standing as it connects, walking off before it is up: gravity alone from the first steps on.
    fed(s, clock, 3.0, walking=False)
    fed(s, clock, 3.0, walking=False, poses=False)
    s.connected()
    assert as_it_reads(fed(s, clock, 0.2, walking=False, poses=False))
    got = fed(s, clock, 0.5, poses=False)
    assert as_it_reads(got[:2]) and gravity_alone(got[5:]) and 95 <= s.pose() <= 99
    # This node restarted under a running Point-LIO: it connects again, and is heard within QUIET_S.
    s = Seeder(clock)
    s.connected()
    assert as_it_reads(fed(s, clock, 1.0)) and QUIET_S > 0.1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
