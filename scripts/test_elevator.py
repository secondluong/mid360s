"""Lift detection on synthetic IMU + Point-LIO data.

Plain asserts: `python3 test_elevator.py` runs them, and so does pytest.
"""

import math
import random

from elevator import G, RideDetector

HZ = 200


def pushes(*segments):
    """[(seconds, m/s²), ...] → vertical acceleration as a function of time."""
    def acc(t):
        for dur, a in segments:
            if t < dur:
                return a
            t -= dur
        return 0.0
    return acc


def run(acc, seconds, lio_follows=False, shake=0.03, bias=(0.0, 0.0, 0.0),
        pitch=lambda t: 0.3, walk=None, lio=True, reach=lambda t: 1.3, seed=1, log=None,
        spin=lambda t: 0.0, shake_walk=1.5, det=None):
    """Hold the device `pitch` rad nose-up and move it vertically by `acc`.

    spin: rad/s the holder turns on the spot.

    lio_follows: Point-LIO reports the true height (stairs) instead of none (lift);
    a number, that much of it (a lift car with glass walls).
    walk: (t_from, t_to, m/s) horizontal walking, with a walker's shake
    (shake_walk m/s² of noise; the 1.5 is far rougher than the walks recorded).
    reach: how far the lidar sees sideways, m (a lift car: about 1.3).
    det: the detector to feed, if not a new one.
    log: a file to write what the detector is fed, in map_frame's format.
    """
    rng = random.Random(seed)
    det = det or RideDetector()
    events = []
    v = h = x = 0.0
    dt = 1.0 / HZ
    for i in range(int(seconds * HZ)):
        t = i * dt
        a = acc(t)
        v += a * dt
        h += v * dt
        walking = walk and walk[0] <= t < walk[1]
        if walking:
            x += walk[2] * dt
            a += 3.0 * math.sin(2 * math.pi * 1.9 * t)
        th = pitch(t)
        rate = (pitch(t + dt) - th) / dt
        f = G + a
        n = shake_walk if walking else shake
        sample = (
            -math.sin(th) * f + bias[0] + rng.gauss(0, n),
            bias[1] + rng.gauss(0, n),
            math.cos(th) * f + bias[2] + rng.gauss(0, n),
            -math.sin(th) * spin(t), rate, math.cos(th) * spin(t),
        )
        if i % (HZ // 10) == 0:
            det.add_scan(t, reach(t))
            if lio:
                det.add_pose(t, x, 0.0, h * lio_follows)
            if log:
                log.write("s,%.4f,%.6g\n" % (t, reach(t)))
                log.write("o,%.4f,%.6g,0,%.6g,0\n" % (t, x, h * lio_follows))
        if log:
            log.write("i,%.4f,%s\n" % (t, ",".join("%.6g" % v for v in sample)))
        events += [(kind, val, t) for kind, val in det.add_imu(t, *sample)]
    return events, h


def kinds(events):
    return [e[0] for e in events]


def rejected(events, word):
    """Nothing happened, and the log says why."""
    return bool(events) and all(e[0] == "reject" for e in events) and word in events[0][1]


LIFT_UP = pushes((5, 0), (1.5, 0.8), (6, 0), (1.5, -0.8))


def test_lift_up_three_floors():
    events, h = run(pushes((5, 0), (1.5, 0.8), (6, 0), (1.5, -0.8)), 20)
    assert kinds(events) == ["start", "stop"]
    assert abs(h - 9.0) < 0.01
    assert abs(events[1][1] - h) < 0.3
    # Known by the end of the first push, long before the car stops.
    assert events[0][2] < 5 + 1.5 + 1.0
    assert abs(events[0][1] - 5.0) < 0.5


def test_lift_down_with_accelerometer_bias():
    events, h = run(pushes((6, 0), (2, -0.6), (10, 0), (2, 0.6)), 26, bias=(0.05, 0.0, -0.06))
    assert kinds(events) == ["start", "stop"]
    assert abs(events[1][1] - h) < 0.5 and h < -14


def test_one_floor_hop():
    events, h = run(pushes((5, 0), (1.2, 0.8), (1.5, 0), (1.2, -0.8)), 14)
    assert kinds(events) == ["start", "stop"]
    assert abs(events[1][1] - h) < 0.2


def test_two_stage_stop_is_one_ride():
    events, h = run(pushes((5, 0), (2, 0.8), (5, 0), (1.2, -0.8), (1.5, 0), (0.8, -0.8)), 22)
    assert kinds(events) == ["start", "stop"]
    assert abs(events[1][1] - h) < 0.4


def test_two_rides_in_a_row():
    events, _ = run(pushes((5, 0), (1.5, 0.8), (4, 0), (1.5, -0.8), (6, 0),
                           (1.5, -0.8), (4, 0), (1.5, 0.8)), 32)
    assert kinds(events) == ["start", "stop", "start", "stop"]
    assert abs(events[1][1] + events[3][1]) < 0.4


def test_height_point_lio_can_see_is_not_a_lift():
    # A platform lift with open sides, a ramp, being picked up.
    assert rejected(run(LIFT_UP, 20, lio_follows=True)[0], "height change")
    assert run(pushes((5, 0), (0.7, 1.5), (0.7, -1.5)), 12, lio_follows=True)[0] == []


GLASS_UP = pushes((5, 0), (2.5, 0.42), (10, 0), (2.5, -0.42))   # as recorded: 1.06 m/s, 13 m


def test_a_car_the_lidar_sees_out_of_is_a_lift():
    # Recorded: a sightseeing lift. Behind its glass the lidar saw the shaft
    # go by, and Point-LIO's height went up with the car: 1.05 m of the first
    # 1.33 m, then 0.57 m/s of the 1.06 m/s. The push was turned down for it
    # ("saw the height change +1.05 m"), the 13 m up came out as 5.3 m, and
    # nine seconds on Point-LIO ran away at 11 m/s. The lidar reached 2.2 to
    # 3.2 m in there, and the wearer stood still.
    det = RideDetector()
    events, h = run(GLASS_UP, 24, lio_follows=0.57, reach=lambda t: 2.7, det=det)
    assert kinds(events) == ["reject", "start", "stop"] and "height change" in events[0][1], events
    # Known within three seconds of the push, with most of the ride still to come,
    assert events[1][2] < 5 + 2.5 + 3.0 and abs(events[1][1] - 5.0) < 0.5, events
    assert abs(events[2][1] - h) < 0.4 and h > 13, (events, h)
    assert det.car_reach == 2.7
    # The wearer turning about as the car starts (0.56 rad/s of tipping on that ride) changes nothing,
    sway = lambda t: 0.3 + (0.56 * math.sqrt(2) / (2 * math.pi) * math.sin(2 * math.pi * t) if t < 8 else 0.0)
    events, h = run(GLASS_UP, 24, lio_follows=0.57, reach=lambda t: 2.7, pitch=sway)
    assert kinds(events) == ["reject", "start", "stop"] and abs(events[2][1] - h) < 0.5, events
    # nor does which way the car goes.
    down = pushes((5, 0), (2.5, -0.42), (10, 0), (2.5, 0.42))
    events, h = run(down, 24, lio_follows=0.4, reach=lambda t: 2.7)
    assert kinds(events) == ["reject", "start", "stop"] and abs(events[2][1] - h) < 0.4 and h < -13, events
    # The same recording replayed, Point-LIO went further with the car: 0.77 of the way for seconds on end.
    events, h = run(GLASS_UP, 24, lio_follows=0.77, reach=lambda t: 2.7)
    assert kinds(events) == ["reject", "start", "stop"] and events[1][2] < 5 + 2.5 + 5.0, events
    assert abs(events[2][1] - h) < 0.4, (events, h)


def test_a_car_behind_glass_that_gains_speed_twice_is_one_ride():
    # Too soon after the first push for Point-LIO to be far enough behind; the second is the same ride.
    twice = pushes((5, 0), (1.3, 0.4), (1.2, 0), (1.3, 0.4), (9, 0), (2.6, -0.4))
    events, h = run(twice, 26, lio_follows=0.6, reach=lambda t: 2.7)
    assert kinds(events) == ["reject", "reject", "start", "stop"], events
    assert abs(events[2][1] - 5.0) < 0.5 and abs(events[3][1] - h) < 0.4 and h > 12, (events, h)


def test_what_point_lio_saw_of_a_ride_behind_glass_is_told():
    det = RideDetector()
    events, _ = run(GLASS_UP, 10.6, lio_follows=0.57, reach=lambda t: 2.7, det=det)
    assert kinds(events) == ["reject", "start"], events
    # 0.57 of the height when the ride was known; the rest is what the map was out by, and growing.
    h = 0.5 * 0.42 * 2.5 ** 2 + 0.42 * 2.5 * (events[1][2] - 7.5)
    assert det.riding and abs(det.seen - 0.57 * h) < 0.15 and 1.0 < h - det.seen < 1.5, (det.seen, h)
    # A ride in a car with walls has none of it.
    det = RideDetector()
    run(LIFT_UP, 8, det=det)
    assert det.riding and det.seen == 0.0


def test_height_point_lio_sees_all_of_is_still_not_a_lift():
    # A platform with no walls, an escalator: the same speed, the wearer
    # standing as still, and Point-LIO right about all of it. Left alone.
    assert kinds(run(GLASS_UP, 24, lio_follows=1.0, reach=lambda t: 2.7)[0]) == ["reject", "reject"]
    assert kinds(run(GLASS_UP, 24, lio_follows=0.92, reach=lambda t: 2.7)[0]) == ["reject", "reject"]
    # Picked up and held: the speed does not stay, however little of it Point-LIO saw.
    lifted = pushes((5, 0), (1.5, 0.6), (1.5, -0.6))
    for part in (1.0, 0.5, 0.3):
        assert "start" not in kinds(run(lifted, 20, lio_follows=part, reach=lambda t: 2.7)[0]), part
    # Stairs in a narrow well: the speed stays, but nobody stands still on them.
    stairs = pushes((5, 0), (1.5, 0.4))
    events, _ = run(stairs, 20, lio_follows=0.5, reach=lambda t: 2.7, walk=(4, 20, 0.6))
    assert "start" not in kinds(events), events
    # And where the lidar then sees a room, it was no car.
    events, _ = run(GLASS_UP, 24, lio_follows=0.57, reach=lambda t: 2.7 if t < 7.6 else 5.0)
    assert "start" not in kinds(events) and "late" not in kinds(events), events


def test_pickup_is_not_glass_even_if_inertial_height_keeps_growing():
    # Only these two readings survived in the service log, not the IMU
    # stream. Exercise both recognition paths with the conflicting pair.
    for sign in (1., -1.):
        det = RideDetector()
        det._t_rough = 0.
        sh = dict(t0=0., t1=2., pose=(0., 0., 0., 0.), v=sign, h=sign*13.17, out=1.)
        det.add_scan(3., 2.5)
        det.add_pose(3., 0., 0., sign*.42)
        det.add_scan(4., 2.5)
        det.add_pose(4., 0., 0., sign*.42)
        assert not det._sees_out(4., sh)
        assert det._rode_unseen(4., sh) is None
        assert not det._sees_out(4., dict(sh, h=sign*2.1))  # held, not rising
        assert not det._glass_motion(5., sign*2., sign*4.)  # no recent scans
        assert not det._glass_motion(4., -sign*2., sign*4.)

    class PickedUp(RideDetector):
        def add_pose(self, t, x, y, z):
            super().add_pose(t, x, y, min(z, .42))

    # A synthetic residual speed after the handle stopped moving. The
    # original lag-only rule declared a ride once the integral got ahead.
    det = PickedUp()
    events, _ = run(pushes((5, 0), (1.5, .45)), 23, lio_follows=1., det=det)
    assert rejected(events, "height change") and det._shadow is None, events


def test_a_short_ride_behind_glass_is_caught_when_it_stops():
    # One storey: the car slows before Point-LIO is far enough behind to tell.
    # When it has stopped, 0.9 m of the 3 m are missing from Point-LIO's height.
    hop = pushes((5, 0), (2, 0.5), (1, 0), (2, -0.5))
    det = RideDetector()
    events, h = run(hop, 16, lio_follows=0.7, reach=lambda t: 2.7, det=det)
    assert kinds(events) == ["reject", "late"], events
    assert abs(events[1][1] - h) < 0.3 and abs(det.seen - 0.7 * h) < 0.2, (events, h, det.seen)
    assert abs(det.began - 5.0) < 0.5, det.began
    # Seen all but whole, it is left as Point-LIO has it.
    events, _ = run(hop, 16, lio_follows=0.9, reach=lambda t: 2.7)
    assert kinds(events) == ["reject", "reject"], events
    # In a car with walls the ride seen late has nothing of Point-LIO's in it.
    pitch = lambda t: 0.1 + 0.5 * min(max((t - 5) / 1.5, 0.0), 1.0)
    det = RideDetector()
    events, _ = run(LIFT_UP, 20, pitch=pitch, det=det)
    assert kinds(events) == ["reject", "late"] and det.seen == 0.0, events


def test_the_same_push_in_a_room_is_not_a_lift():
    # What went wrong in the field: lift-like pushes from a hand, in an open room.
    assert rejected(run(LIFT_UP, 20, reach=lambda t: 4.2)[0], "wider than a lift car")


def test_a_car_with_a_wall_that_mirrors_is_still_a_car():
    # Recorded: a car 1.5 m by 1.56 m, one wall a mirror, and behind it the
    # lidar saw the wall across once more: 2.4 to 2.57 m going down, 2.2 to
    # 2.55 m coming up, where other cars read 1.1 to 1.7 m. With 2.5 m for the
    # widest car the two rides down, a stop with the doors open between them,
    # were turned down, each a push "wider than a lift car" and then "the stop
    # of a ride that was not followed"; the floor below was drawn on the one
    # left, and the rides back up put that one 15.8 m over itself.
    rng = random.Random(5)
    car = [2.4 + 0.17 * rng.random() for _ in range(400)]
    reach = lambda t: 6.6 if 16 < t < 24 else car[int(t * 10)]   # the doors open at the stop
    down = pushes((5, 0), (4, -0.37), (1.5, 0), (4, 0.37), (11, 0), (4, -0.37), (1.5, 0), (4, 0.37))
    events, h = run(down, 40, reach=reach)
    assert kinds(events) == ["start", "stop", "start", "stop"], events
    assert abs(events[1][1] - h / 2) < 0.3 and abs(events[1][1] + events[3][1] - h) < 0.4, (events, h)
    # The same car as wide as it was allowed to be before:
    events, _ = run(down, 40, reach=reach, det=RideDetector(car_max_m=2.5))
    assert kinds(events) == ["reject"] * 4, events


def test_a_short_jerk_is_not_a_lift():
    assert run(pushes((5, 0), (0.5, 2.0), (3, 0), (0.5, -2.0)), 15)[0] == []


def test_a_push_while_the_hand_tilts_is_not_a_lift():
    pitch = lambda t: 0.1 + 0.5 * min(max((t - 5) / 1.5, 0.0), 1.0)
    assert rejected(run(pushes((5, 0), (1.5, 0.8)), 20, pitch=pitch)[0], "tilted")


def tilt_in_car(t):
    # t6-203 walk1: about 35 degrees, 0.45 rad/s RMS over the push.
    return 0.1 + 0.61 * min(max((t - 6) / 0.6, 0.0), 1.0)


def test_long_push_in_a_steady_closed_car_can_tolerate_tilt():
    for sign in (1, -1):
        acc = pushes((5, 0), (2.5, sign * 0.6), (6, 0), (2.5, -sign * 0.6))
        det = RideDetector()
        events, h = run(acc, 20, pitch=tilt_in_car, reach=lambda t: 1.5 + 0.04 * math.sin(t), det=det)
        assert kinds(events) == ["start", "stop"] and det.seen == 0.0, events
        assert events[0][2] < 8.5 and abs(events[0][1] - 5) < 0.5, events
        assert abs(events[1][1] - h) < 0.3, (events, h)


def test_tilt_can_bridge_only_one_short_hole_with_independent_coverage():
    class DropFrames(RideDetector):
        def __init__(self, scans=(), poses=()):
            super().__init__()
            self.scans, self.poses = scans, poses

        def add_scan(self, t, reach):
            if round(t * 10) not in self.scans:
                super().add_scan(t, reach)

        def add_pose(self, t, *xyz):
            if round(t * 10) not in self.poses:
                super().add_pose(t, *xyz)

    acc = pushes((5, 0), (2.5, 0.6), (6, 0), (2.5, -0.6))
    expected, _ = run(acc, 20, pitch=tilt_in_car)
    pair = (60, 61)
    for det in (DropFrames(scans=pair), DropFrames(poses=pair)):
        events, _ = run(acc, 20, pitch=tilt_in_car, det=det)
        assert events == expected and kinds(events) == ["start", "stop"], events
    for det in (DropFrames(pair, pair), DropFrames(pair, (61,)),
                DropFrames(scans=(60, 61, 62)), DropFrames(poses=(60, 61, 70, 71)),
                DropFrames(scans=(40, 41, 42)), DropFrames(poses=(80, 81, 82))):
        events, _ = run(acc, 20, pitch=tilt_in_car, det=det)
        assert kinds(events) == ["reject", "late"], events
    # Still in a compact car, but a 12 cm range step across the outage.
    events, _ = run(acc, 20, pitch=tilt_in_car, det=DropFrames(scans=pair),
                    reach=lambda t: 1.5 if t < 6 else 1.62)
    assert kinds(events) == ["reject", "late"], events


def test_tilt_requires_continuous_evidence_not_just_matching_endpoints():
    class Interrupted(RideDetector):
        def __init__(self, fault):
            super().__init__()
            self.fault = fault

        def add_pose(self, t, x, y, z):
            if 6 < t < 7:
                if self.fault == "pose gap":
                    return
                x += 0.4 if self.fault == "step" else 0.0
                z += 0.3 if self.fault == "pickup" else 0.0
            super().add_pose(t, x, y, z)

        def add_scan(self, t, reach):
            if self.fault == "scan gap" and 6 < t < 7:
                return
            if self.fault == "stale" and t > 7.5:
                return
            super().add_scan(t, reach)

    acc = pushes((5, 0), (2.5, 0.6), (6, 0), (2.5, -0.6))
    for fault in ("pose gap", "scan gap", "stale", "step", "pickup"):
        events, _ = run(acc, 20, pitch=tilt_in_car, det=Interrupted(fault))
        assert kinds(events) == ["reject", "late"], (fault, events)
    for reach in (lambda t: 2.7, lambda t: 4.5 if t < 4.8 else 1.5, lambda t: 1.5 + 0.2 * math.sin(5*t)):
        events, _ = run(acc, 20, pitch=tilt_in_car, reach=reach)
        assert kinds(events) == ["reject", "late"], events


def test_long_tilted_push_alone_cannot_override_other_vetoes():
    acc = pushes((5, 0), (2.5, 0.6))
    for pitch in (lambda t: 1.5 * tilt_in_car(t), lambda t: 0.3 + 0.14 * math.sin(2 * math.pi * t)):
        assert rejected(run(acc, 12, pitch=pitch)[0], "tipping")
    assert rejected(run(acc, 12, pitch=tilt_in_car, lio_follows=True)[0], "height change")
    reverse = pushes((5, 0), (2.5, 0.6), (2.5, -0.6))
    assert "start" not in kinds(run(reverse, 14, pitch=tilt_in_car)[0])


def test_a_wearer_swaying_as_the_car_starts_is_still_a_lift():
    # Worn on a person who shifts their weight: 0.35 rad/s of tipping on the
    # ride recorded. Half as much again is not trusted until the car stops.
    sway = lambda rms: lambda t: 0.3 + rms * math.sqrt(2) / (2 * math.pi) * math.sin(2 * math.pi * t)
    events, h = run(LIFT_UP, 20, pitch=sway(0.35))
    assert kinds(events) == ["start", "stop"], events
    assert abs(events[1][1] - h) < 0.3
    events, h = run(LIFT_UP, 20, pitch=sway(0.55))
    assert kinds(events) == ["reject", "late"] and "tipping" in events[0][1], events


def test_a_ride_the_hand_was_too_busy_for_is_caught_when_it_stops():
    # The start is turned down as above, but then the car stops: two pushes
    # that cancel, 9 m between them, and the lidar saw a standing car throughout.
    pitch = lambda t: 0.1 + 0.5 * min(max((t - 5) / 1.5, 0.0), 1.0)
    events, h = run(LIFT_UP, 20, pitch=pitch)
    assert kinds(events) == ["reject", "late"]
    assert abs(events[1][1] - h) < 0.5 and events[1][2] < 5 + 1.5 + 6 + 1.5 + 1.0, events
    # Not when the lidar saw the car open up on the way,
    events, _ = run(LIFT_UP, 20, pitch=pitch, reach=lambda t: 1.3 if t < 9 else 5.0)
    assert kinds(events) == ["reject", "reject"]
    # nor when Point-LIO saw the height change with it (picked up, put down).
    events, _ = run(LIFT_UP, 20, pitch=pitch, lio_follows=True)
    assert kinds(events) == ["reject", "reject"]
    # nor when we walked further than a car is wide before the second push.
    events, _ = run(LIFT_UP, 20, pitch=pitch, walk=(7, 12, 0.8))
    assert "late" not in kinds(events)
    # And the ride after it is followed as usual.
    twice = pushes((5, 0), (1.5, 0.8), (6, 0), (1.5, -0.8), (8, 0), (1.5, -0.8), (6, 0), (1.5, 0.8))
    events, _ = run(twice, 40, pitch=pitch)
    assert kinds(events) == ["reject", "late", "start", "stop"]
    assert abs(events[1][1] + events[3][1]) < 0.6


def test_turning_to_the_door_as_the_car_starts_is_still_a_lift():
    events, h = run(LIFT_UP, 20, spin=lambda t: 0.6 if 4 < t < 8 else 0.0)
    assert kinds(events) == ["start", "stop"]
    assert abs(events[1][1] - h) < 0.3


def test_a_push_while_walking_is_not_a_lift():
    events = run(LIFT_UP, 20, walk=(3, 9, 0.6))[0]
    assert "start" not in kinds(events)


def test_the_stop_of_a_ride_that_was_not_followed_is_not_a_new_ride():
    # Its start was turned down (the lidar saw a room), so the car stopping
    # must not read as a ride the other way. The ride after it is followed again.
    twice = pushes((5, 0), (1.5, 0.8), (6, 0), (1.5, -0.8), (8, 0), (1.5, 0.8), (6, 0), (1.5, -0.8))
    events, _ = run(twice, 40, reach=lambda t: 4.2 if t < 8 else 1.3)
    assert kinds(events) == ["reject", "reject", "start", "stop"]
    assert "not followed" in events[1][1]
    assert abs(events[3][1] - 9.0) < 0.4


def test_stepping_about_as_the_car_starts_does_not_lose_the_ride():
    # Still taking steps in the car as it starts: not to be trusted there and
    # then, but the car stopping settles it.
    events, h = run(LIFT_UP, 20, walk=(3, 6.5, 0.6))
    assert kinds(events) == ["reject", "late"]
    assert abs(events[1][1] - h) < 0.6, (events, h)


def test_moving_about_in_the_car_does_not_end_the_ride():
    # 1.8 m to and fro between the pushes; a car is that wide.
    events, h = run(LIFT_UP, 20, walk=(7, 10, 0.6), shake_walk=0.2)
    assert kinds(events) == ["start", "stop"]
    assert abs(events[1][1] - h) < 0.5, (events, h)


def test_a_stop_is_seen_though_the_wearer_keeps_moving():
    # The accelerometer never goes quiet, so no push is seen to end.
    events, h = run(LIFT_UP, 24, walk=(11, 24, 0.05), shake_walk=0.3)
    assert kinds(events) == ["start", "stop"]
    assert abs(events[1][1] - h) < 1.0, (events, h)
    assert events[1][2] < 14 + 4.5


def test_walking_and_stopping_is_not_a_lift():
    assert "start" not in kinds(run(pushes(), 30, walk=(4, 18, 1.2))[0])


def test_tilting_a_biased_accelerometer_is_not_a_lift():
    pitch = lambda t: 0.1 + 0.8 * min(max((t - 6) / 1.5, 0.0), 1.0)
    assert "start" not in kinds(run(pushes(), 25, pitch=pitch, bias=(0.15, 0.0, -0.1))[0])


def strides(t0, t1, level, then):
    """A run from t0 to t1, as the accelerometer has it: `level` m/s² off what
    it reads at rest, heaving, and after it the pushes of `then`."""
    def acc(t):
        if t0 <= t < t1:
            return level + 0.3 * math.sin(2 * math.pi * 0.15 * t)
        return then(t - t1) if t >= t1 else 0.0
    return acc


def test_a_run_does_not_move_the_level_at_rest():
    # Recorded: 40 s at 3.5 m/s read 0.2 to 0.6 m/s² under the level at rest
    # (1.0 in a stride), strides running into one push of 8 s and more — "a
    # step of the bias", and the middle of a stride became the level. In the
    # lift 30 s later the car's start then read as a stop, its stop as a start
    # the other way, and 25 m of height were lost. The level is what it was
    # before the run.
    acc = strides(6, 46, -0.8, pushes((4, 0), (2.5, 0.6), (10, 0), (2.5, -0.6)))
    det = RideDetector()
    run(acc, 46, walk=(6, 46, 3.3), shake_walk=2.0, reach=lambda t: 15.0, det=det)
    assert abs(det._base) < 0.05, det._base
    events, _ = run(acc, 72, walk=(6, 46, 3.3), shake_walk=2.0, reach=lambda t: 15.0 if t < 48 else 1.3)
    rides = [e for e in events if e[0] != "reject"]
    assert kinds(rides) == ["start", "stop"], events
    assert abs(rides[0][1] - 50.0) < 0.5 and abs(rides[1][1] - 0.6 * 2.5 * 12.5) < 0.5, events


def test_a_push_turned_down_where_there_is_no_car_is_not_a_ride_to_be_stopped():
    # The device let down a little while waiting for the lift, in the lobby:
    # turned down, the lidar sees a room. The lift that is then taken starts
    # with a push the other way, which is no "stop of a ride not followed":
    # the lidar went on seeing a room after that push,
    wait = pushes((5, 0), (2, -0.5), (0.4, 2.5), (12.6, 0), (1.5, 0.8), (6, 0), (1.5, -0.8))
    events, _ = run(wait, 36, reach=lambda t: 6.0 if t < 15 else 1.3)
    assert kinds(events) == ["reject", "start", "stop"] and "wider than a lift car" in events[0][1], events
    assert abs(events[2][1] - 9.0) < 0.4, events
    # or, where it is all as narrow as a car, the device went further than one is wide.
    events, _ = run(wait, 36, reach=lambda t: 3.6 if t < 8 else 1.3, walk=(8, 13, 0.8))
    rides = [e for e in events if e[0] != "reject"]
    assert kinds(rides) == ["start", "stop"] and abs(rides[1][1] - 9.0) < 0.4, events


def test_the_level_at_rest_is_not_taken_from_a_walk():
    # Switched on while walking: what is read then is a stride. The first
    # second held still gives the level, in time for the lift 3 s later.
    acc = strides(0, 8, -0.3, pushes((3, 0), (1.5, 0.8), (6, 0), (1.5, -0.8)))
    events, _ = run(acc, 26, walk=(0, 8, 1.2), reach=lambda t: 6.0 if t < 9 else 1.3)
    rides = [e for e in events if e[0] != "reject"]
    assert kinds(rides) == ["start", "stop"] and abs(rides[1][1] - 9.0) < 0.4, events


def test_the_level_at_rest_outlives_a_reset():
    # A new map is asked for on the move: the detector starts again, the
    # sensor is the same one.
    det = RideDetector()
    run(pushes(), 6, bias=(0.0, 0.0, -0.09), det=det)
    level = det._base
    det.reset()
    acc = strides(0, 8, -0.3, pushes((3, 0), (1.5, 0.8), (6, 0), (1.5, -0.8)))
    run(acc, 7, bias=(0.0, 0.0, -0.09), walk=(0, 8, 1.2), det=det)
    assert abs(det._base - level) < 0.01, (det._base, level)


def test_no_point_lio_no_verdict():
    assert rejected(run(LIFT_UP, 20, lio=False)[0], "no Point-LIO pose")


def test_short_imu_loss_does_not_cut_braking_short():
    class DropImu(RideDetector):
        def __init__(self, start, duration):
            super().__init__()
            self.start, self.end = start, start + duration

        def add_imu(self, t, *sample):
            if self.start <= t < self.end:
                return []
            return super().add_imu(t, *sample)

    for sign in (1, -1):
        acc = pushes((5, 0), (2.5, sign * 0.6), (11, 0), (2.5, -sign * 0.6))
        full, h = run(acc, 25, shake=0)
        for start in (7.35, 18.55, 20.85):
            events, _ = run(acc, 25, shake=0, det=DropImu(start, 0.05))
            assert kinds(events) == ["start", "stop"], events
            assert abs(events[-1][1] - full[-1][1]) < 0.02, events
            assert abs(events[-1][1] - h) < 0.05, events
    # A large outage still invalidates the ride, even in a closed car.
    events, _ = run(acc, 15, shake=0, det=DropImu(10, 0.25))
    assert kinds(events) == ["start", "abort"] and events[-1][1] == "imu gap", events


def test_idle_samples_still_update_the_rest_level_without_starting_a_push():
    det = RideDetector()
    for i in range(801):
        assert det.add_imu(i / 200., 0., 0., G, 0., 0., 0.) == []
    level = det._base
    for i in range(801, 1001):
        assert det.add_imu(i / 200., 0., 0., G + .04, 0., 0., 0.) == []
    assert level < det._base < level + .04
    assert det.state == "idle" and det.v == det.h == 0.


def test_smoothing_keeps_real_and_interpolated_samples_at_the_cutoff():
    det = RideDetector()
    det._smooth(0., G + 1.)
    det._fill.append((0., 2.))
    mean, variance = det._smooth(det.BOX_S, G)
    assert mean == 1. and variance == .25
    assert det._smooth(det.BOX_S + 1e-9, G) == (0., 0.)
    assert not det._fill and len(det._win) == 2


def test_smoothing_clamps_roundoff_without_losing_small_positive_variances():
    # Isolate the residual left by the running sum when the last large sample expires.
    for residual in (-1e-16, 0.0, float("nan"), 1e-16, RideDetector.QUIET_MAX ** 2):
        det = RideDetector()
        det._sumsq = residual
        mean, variance = det._smooth(0.0, G)
        assert mean == 0.0 and variance == max(0.0, residual)


def test_gap_fill_does_not_supply_quiet_samples_or_bridge_long_outages():
    def window(gap):
        det = RideDetector()
        run(LIFT_UP, 9, shake=0, det=det)
        assert det.riding
        mean, variance = det._smooth(det._t + gap, G + 1.0)
        n = len(det._win)
        assert abs(variance - (1 - 1/n)/n) < 1e-8  # real observations only
        return det, mean

    det, mean = window(0.055)
    assert len(det._fill) == 10 and abs(mean - 6/(len(det._win)+10)) < 1e-8
    det.reset()
    assert not det._fill
    det, mean = window(0.105)
    assert not det._fill and abs(mean - 1/len(det._win)) < 1e-8


def test_ride_without_a_stop_ends_when_we_walk_off():
    events, _ = run(pushes((5, 0), (1.5, 0.8)), 30, walk=(12, 20, 1.0))
    assert kinds(events) == ["start", "abort"]
    assert events[1][2] < 12 + 3.5 / 1.0 + 1.0


def test_ride_without_a_stop_ends_when_the_space_opens_up():
    events, _ = run(pushes((5, 0), (1.5, 0.8)), 30, reach=lambda t: 1.3 if t < 12 else 6.0)
    assert kinds(events) == ["start", "abort"]
    assert events[1][2] < 12 + 1.5


def test_open_space_needs_the_last_ten_post_start_scans():
    det = RideDetector(car_max_m=4.0)
    det._t_ride = 10.0
    det.add_scan(10.0, 8.0)  # exactly at the start does not count
    for i in range(det.OPEN_SCANS - 1):
        det.add_scan(10.1 + i / 10, 7.0)
    assert det._left_the_car(11.0) is None
    det.add_scan(11.0, 6.0)  # must strictly exceed the threshold
    for i in range(det.OPEN_SCANS - 1):
        det.add_scan(11.1 + i / 10, 6.4 if i == 0 else 8.0)
    assert det._left_the_car(12.0) is None
    det.add_scan(9.9, 1.0)  # late pre-ride reading neither counts nor breaks the streak
    det.add_scan(12.0, 7.0)
    assert det._left_the_car(12.0) == "lidar reaches 6.4 m"
    det.add_scan(12.1, 7.5)
    assert det._left_the_car(12.1) == "lidar reaches 7.0 m"
    det.add_scan(12.2, 1.2)
    assert det._left_the_car(12.2) is None


def test_a_recording_replays_to_the_same_verdict():
    import os
    import tempfile
    from replay_ride import replay
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("# t0=0\n")
        events, _ = run(LIFT_UP, 20, log=f)
        f.write("i,20.0,1,2")  # cut short by a power cut
    try:
        seconds, now, then = replay(f.name)
    finally:
        os.remove(f.name)
    assert [e[1] for e in now] == kinds(events) == ["start", "stop"]
    assert abs(now[1][2] - events[1][1]) < 0.05


def test_replay_keeps_field_order_and_skips_incomplete_samples():
    from io import StringIO
    from unittest.mock import call, patch
    import replay_ride

    rows = StringIO("# t0=100\n\ni,0.1,1,2,3,4,5,6\no,0.2,7,8,9,10\n"
                    "s,0.3,1.5\ne,0.4,start,0.100\ni,0.5,1,2,3,4,5\n"
                    "s,bad,2\ni,0.6,1,2,3,4,5,6e-")
    with patch("builtins.open", return_value=rows), patch.object(replay_ride, "RideDetector") as detector:
        detector.return_value.add_imu.return_value = [("start", 0.1)]
        seconds, now, then = replay_ride.replay("ride.csv")
    assert detector.return_value.method_calls == [
        call.add_imu(0.1, 1, 2, 3, 4, 5, 6), call.add_pose(0.2, 7, 8, 9), call.add_scan(0.3, 1.5)]
    assert seconds == 0.6  # last readable timestamp, even when the sample was cut short
    assert now == [(0.1, "start", 0.1)] and then == [(0.4, "start", "0.100")]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
