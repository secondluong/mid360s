"""What the wearer's steps say of his speed, and how long they are.

    docker exec myview-lidar-bridge-ros bash -c 'cd /opt/myview-relay/scripts && python3 test_pace.py'
"""

import math

from pace import STRIDE_M, GaitProfile, Pace, Shake, Stride


def walk(p, t, steps, gap):
    for _ in range(steps):
        t += gap
        p.step(t)
    return t


def test_shake_reads_the_latest_window_even_after_skipping_samples():
    shake = Shake()
    assert shake.now == 0.0
    shake.add(12.)
    assert shake.now == 0.0
    shake.add(8.)
    assert shake.now == 2.0
    for _ in range(Shake.N // 2):
        shake.add(9.)
        shake.add(11.)
    assert shake.now == 1.0
    assert shake.now == 1.0  # Repeated reads must not advance the window.
    for _ in range(Shake.N):
        shake.add(10.)
    assert shake.now == 0.0


def test_one_who_takes_no_step_stands():
    p = Pace()
    assert p.say(100.0, 0.2)[0] == -1.0            # just switched on: not known yet
    assert p.say(101.9, 0.2)[0] == -1.0
    assert p.say(102.1, 0.2) == (0.0, Pace.STILL_SIGMA[0], Pace.MOST)
    # Handled where he stands, at his work: still no step, but the device is not at rest.
    assert p.say(110.0, 1.4) == (0.0, Pace.STILL_SIGMA[1], Pace.MOST)
    assert Pace.STILL_SIGMA[1] > Pace.STILL_SIGMA[0]


def test_one_walking_goes_a_stride_a_step():
    p = Pace(0.70)
    t = walk(p, 10.0, 6, 0.53)      # 1.9 steps a second, as on the walk through the tunnel
    speed, sigma, most = p.say(t + 0.1, 2.0)
    assert abs(speed - 0.70 / 0.53) < 1e-9 and sigma == Pace.WALK_SIGMA and most == Pace.MOST
    p.stride = 0.60                 # learned meanwhile
    assert abs(p.say(t + 0.2, 2.0)[0] - 0.60 / 0.53) < 1e-9


def test_period_rechecks_age_and_stride_between_steps_and_refreshes_on_new_steps():
    p = Pace(.7)
    t = walk(p, 10., p.KEPT_STEPS, .5)
    assert p.period(t) == .5
    p.stride = .6
    assert p.say(t + .1, 2.)[0] == 1.2
    assert p.period(t + 1.25) == .5
    assert p.period(t + 1.251) is None
    t = walk(p, t, p.KEPT_STEPS, .75)
    assert p.period(t) == .75
    assert p.say(1., 0.)[0] == -1.
    assert p.period(1.) is None
    t = walk(p, 1., p.WALK_STEPS, .625)
    assert p.period(t) == .625


def test_the_first_steps_and_the_last_say_no_more_than_that_he_is_on_foot():
    p = Pace()
    p.say(0.0, 0.2)
    t = 10.0
    for k in range(Pace.WALK_STEPS - 1):
        t += 0.55
        p.step(t)
        speed, sigma, most = p.say(t + 0.05, 2.0)
        assert speed == -1.0 and sigma == Pace.LOOSE_SIGMA, k
        # And no faster than that many long steps in two seconds, with something to spare.
        assert abs(most - (Pace.MOST_STRIDE * (k + 1) / 2.0 + Pace.MOST_SPARE)) < 1e-9, (k, most)
    p.step(t + 0.55)
    assert p.say(t + 0.6, 2.0)[0] > 1.0
    t += 0.55
    # He stops: two and a half steps' time after the last it is no longer a walk, two seconds after he stands.
    assert p.say(t + 1.3, 1.0)[0] > 1.0
    speed, _, most = p.say(t + 1.5, 1.0)
    assert speed == -1.0 and most < 1.3, most
    assert p.say(t + 1.9, 0.3)[0] == -1.0
    assert p.say(t + 2.1, 0.3)[0] == 0.0


def test_a_left_step_and_a_right_are_not_alike():
    # The device on one side of him: 0.43 and 0.63 s turn about, as recorded. 1.06 s for two.
    p = Pace(0.70)
    t = 10.0
    for k in range(12):
        t += 0.43 if k % 2 else 0.63
        p.step(t)
        if k >= Pace.WALK_STEPS - 1:
            assert abs(p.say(t + 0.05, 2.0)[0] - 0.70 / 0.53) < 1e-6, k


def test_a_step_not_counted_does_not_end_the_walk():
    p = Pace(0.70)
    t = walk(p, 10.0, 8, 0.53)
    t += 1.06                       # one missed: one in forty on that walk
    assert p.say(t - 0.1, 2.0)[0] > 1.0            # while it is awaited
    p.step(t)
    for k in range(10):
        assert abs(p.say(t + 0.05, 2.0)[0] - 0.70 / 0.53) < 0.02, k
        t += 0.53
        p.step(t)


def test_a_pause_begins_another_walk():
    p = Pace()
    t = walk(p, 10.0, 8, 0.5)
    t += 1.8                        # he stopped to look, under the two seconds that are standing
    p.step(t)
    assert p.say(t + 0.05, 1.0)[0] == -1.0
    t = walk(p, t, Pace.WALK_STEPS - 2, 0.5)
    assert p.say(t + 0.05, 2.0)[0] == -1.0
    t = walk(p, t, 1, 0.5)
    assert abs(p.say(t + 0.05, 2.0)[0] - STRIDE_M / 0.5) < 1e-9


def test_a_run_and_a_shuffle_are_not_taken_for_a_walk():
    p = Pace()
    t = walk(p, 10.0, 8, 0.33)      # three steps a second: a run, its stride not a walk's
    speed, _, most = p.say(t + 0.1, 4.0)
    assert speed == -1.0 and most == Pace.MOST
    p = Pace()
    t = walk(p, 10.0, 8, 1.0)       # a step a second: feeling his way
    speed, _, most = p.say(t + 0.1, 1.0)
    assert speed == -1.0 and most < 1.3, most


def test_run_impact_is_logged_without_changing_the_speed():
    p = Pace()
    t = walk(p, 0, 9, 0.53)
    p.step(t + 0.53, 3.0)   # impact without rapid steps
    assert not p.possible_run(t + 0.53)
    t += 0.53
    for _ in range(3):
        t += 0.35
        p.step(t, 3.0)
    # Most samples in the median are still from the walk.
    assert p.possible_run(t) and p.period(t) is not None and p.say(t, 3.0)[0] > 0
    t = walk(p, t, 6, 0.53)
    assert not p.possible_run(t)
    assert abs(p.say(t, 1.5)[0] - p.stride/0.53) < 1e-6
    p.step(0)
    assert p.run_at is None


def test_a_clock_that_goes_back_starts_it_over():
    p = Pace()
    t = walk(p, 500.0, 6, 0.5)
    assert p.say(t + 0.1, 2.0)[0] > 1.0
    assert p.say(20.0, 0.2)[0] == -1.0        # a recording played again
    assert p.say(21.0, 0.2)[0] == -1.0
    assert p.say(22.5, 0.2)[0] == 0.0
    p.step(23.0)
    assert len(p.at) == 1


def stretch(s, t, x, y, n, seconds, speed, heading, rate, held=True, dt=0.1):
    """Walks s on for `seconds` at `speed` m/s, `rate` steps a second."""
    for _ in range(int(round(seconds / dt))):
        t += dt
        x += speed * dt * math.cos(heading)
        y += speed * dt * math.sin(heading)
        n += rate * dt
        s.add(t, x, y, int(n), held)
    return t, x, y, n


def test_the_stride_is_learned_where_the_lidar_holds_the_pose():
    s = Stride()
    assert s.m == STRIDE_M
    t, x, y, n = stretch(s, 0.0, 0.0, 0.0, 0.0, 25.0, 1.33, 0.3, 1.9)     # 0.70 m a step
    assert s.m == STRIDE_M and len(s.found) == 2                           # two windows are not yet enough
    t, x, y, n = stretch(s, t, x, y, n, 10.0, 1.33, 0.3, 1.9)
    assert abs(s.m - 0.70) < 0.03, s.m


def test_no_stride_is_learned_in_a_tunnel_nor_from_a_pose_that_slides():
    s = Stride()
    t, x, y, n = stretch(s, 0.0, 0.0, 0.0, 0.0, 60.0, 1.33, 0.0, 1.9, held=False)
    assert not s.found
    # Held, but the pose went at 4.8 m/s under him, or hardly moved: no wearer's stride.
    t, x, y, n = stretch(s, t, x, y, n, 40.0, 4.8, 0.0, 1.9)
    t, x, y, n = stretch(s, t, x, y, n, 40.0, 0.3, 0.0, 1.9)
    assert not s.found and s.m == STRIDE_M
    # Held for part of a window only: that window is not counted.
    t, x, y, n = stretch(s, t, x, y, n, 6.0, 1.33, 0.0, 1.9)
    t, x, y, n = stretch(s, t, x, y, n, 1.0, 1.33, 0.0, 1.9, held=False)
    t, x, y, n = stretch(s, t, x, y, n, 6.0, 1.33, 0.0, 1.9)
    assert not s.found


def test_standing_about_and_turning_teach_nothing():
    s = Stride()
    t, x, y, n = 0.0, 0.0, 0.0, 0.0
    for k in range(6):
        t, x, y, n = stretch(s, t, x, y, n, 4.0, 1.3, k * 2.0, 1.9)   # to and fro in a room
        t, x, y, n = stretch(s, t, x, y, n, 3.0, 0.0, 0.0, 0.0)        # and standing
    assert not s.found


def test_it_goes_by_the_median_of_the_last_stretches():
    s = Stride()
    t, x, y, n = 0.0, 0.0, 0.0, 0.0
    for speed in (1.33, 1.33, 1.33, 1.6, 1.33):         # one stretch that was long strides, or a step not counted
        t, x, y, n = stretch(s, t, x, y, n, 10.05, speed, 0.0, 1.9)
    assert abs(s.m - 0.70) < 0.03, s.m
    for _ in range(Stride.KEPT):                         # he walks on with shorter steps: followed
        t, x, y, n = stretch(s, t, x, y, n, 10.05, 1.0, 0.0, 1.9)
    assert abs(s.m - 1.0 / 1.9) < 0.03, s.m


def test_a_gap_in_the_poses_ends_the_stretch():
    s = Stride()
    t, x, y, n = stretch(s, 0.0, 0.0, 0.0, 0.0, 8.0, 1.33, 0.0, 1.9)
    t, x, y, n = stretch(s, t + 5.0, x + 30.0, y, n, 8.0, 1.33, 0.0, 1.9)   # Point-LIO away, and back elsewhere
    assert not s.found


def test_wall_matches_calibrate_different_walkers_not_the_assumed_speed():
    for length in (0.50, 0.62, 0.80):
        s, p = Stride(), Pace()
        for k in range(15):
            t = walk(p, k * 3.0, 6, 0.5)
            s.match(t, (length if k != 3 else 0.71) / 0.5, p.period(t))
            if k < 14:
                assert s.m == STRIDE_M
        assert s.calibrated and abs(s.m - length) < 1e-6
        for k in range(20):
            s.match(80 + k * 2, 1.2, 0.5)
        assert abs(s.m - length) < 1e-6       # no second calibration after a pause
        stretch(s, 130., 0., 0., 0., 35., 1.3, 0., 2.)
        assert abs(s.m - 0.65) < 0.03        # ordinary geometry still takes precedence


def test_small_or_noisy_changes_do_not_change_the_scale_mid_walk():
    for samples in [(0.66,), (0.58, 0.62, 0.66)]:
        s = Stride()
        for k in range(15):
            s.match(k * 2, samples[k % len(samples)] * 2, 0.5)
        assert s.m == STRIDE_M


def test_do_not_learn_from_still_ambiguous_overlapping_or_inconsistent_pairs():
    s = Stride()
    for k in range(20):
        s.match(k * 2, 0, 0.5)
        s.match(k * 2, None, 0.5)
        s.match(k * 2, 1.2, None)
    assert not s.matches
    for k in range(8):
        s.match(40 + k * 0.5, 1.0, 0.5)
    assert len(s.matches) == 2
    for k in range(12):
        s.match(120 + k * 2, (1.0, 1.25, 1.6)[k % 3], 0.5)
    assert len(s.matches) == 12 and s.m == STRIDE_M
    s.match(2, 1.0, 0.5)
    assert len(s.matches) == 1


def test_profile_keeps_relative_motion_out_of_personal_stride():
    g, s = GaitProfile(), Stride()
    # Mounted facing sideways. No assumption that sensor X is forward.
    mount = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    t, x, y, z, steps = 0, 0., 0., 0., 0

    def carry(seconds, vx=0., vy=0., vz=0., rot=mount, cadence=2, fast=False, trusted=True):
        nonlocal t, x, y, z, steps
        for _ in range(seconds*10):
            t += 1
            x, y, z = x+vx/10, y+vy/10, z+vz/10
            steps += cadence
            g.train(s, t/10, (x, y, z), rot, steps//10, 1.5 if cadence else 0.1, fast, trusted)
        return g.state

    assert carry(45, vx=1.3) == "walk" and abs(s.m-0.65) < 0.03
    learned = list(s.found)
    assert carry(35, vx=-1.) == "reverse"
    assert carry(20, vy=1.) == "sideways"
    tilt = ((0, -0.6, 0.8), (1, 0, 0), (0, 0.8, 0.6))
    assert carry(20, vx=1., rot=tilt) == "tilted"
    assert carry(6, vx=1., vz=0.4) == "vertical"
    assert carry(6, vx=1.5, fast=True) == "fast"
    assert carry(6) == "steps_no_travel"
    assert s.w is None
    assert carry(6, cadence=0) == "quiet"
    assert list(s.found) == learned
    # Walking forward again after a 90 degree body turn is not a side-step.
    turned = ((-1, 0, 0), (0, -1, 0), (0, 0, 1))
    assert carry(8, vy=1.2, rot=turned) == "walk"
    assert carry(1, vy=1.2, rot=turned, trusted=False) == "unknown"
    assert not g.pending and s.w is None
    assert carry(50, vy=1., rot=turned) == "walk"
    # Four new 10 s windows tie the four previous ones. Only after the
    # fifth complete window do the shorter steps form a majority.
    assert len(s.found) == 8 and abs(s.m-0.575) < 0.01
    assert carry(6, vy=1., rot=turned) == "walk"
    assert abs(s.m-0.50) < 0.03  # a durable change of stride can still be learned


def test_profile_does_not_carry_a_calibration_across_clock_reset_or_expiry():
    r = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for new_t in (0., 200.):
        g = GaitProfile()
        for i in range(81):
            g.observe(i/10, (i/10, 0, 0), r, i//5, 1.5, False, True)
        assert g.reference is not None
        g.observe(new_t, (0., 0., 0.), r, 0, 0., False, True)
        assert g.state == "unknown" and g.reference is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
