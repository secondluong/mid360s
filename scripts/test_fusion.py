"""python3 scripts/test_fusion.py (numpy, no ROS or recordings needed)."""

import unittest

from fusion import (HEIGHT_CONFLICT, HEIGHT_DRIFT, SPEED_CONFLICT, Decision, Evidence, Fusion, ImuClock,
                    OpenHeight, WallPace, age_ms, decide, quality_for_frame)
from pace import Pace
from replay_fusion import geometry, snapshots


OK = Evidence("clear", "normal", 5, 120, 100, 6000, "strong", 1, 0, 0, 0)
WALK = OK._replace(geometry="weak", tunnel=1, paced=2, direction=1)


class AdaptivePaceTest(unittest.TestCase):
    def setUp(self):
        self.walk = WallPace()
        for i in range(13):
            self.walk.observe(i/2, True, 1.1)

    def test_only_a_supported_walk_is_blended(self):
        w = self.walk
        v = w.measure(6, 1.4, 0.3, "walk", WALK)
        self.assertAlmostEqual(v.speed, 1.3)
        self.assertGreater(v.sigma, 0.3)
        self.assertEqual(v.reason, "blend")
        self.assertEqual(v, w.measure(6, 1.4, 0.3, "walk", WALK._replace(conflict=1)))
        for patch in (dict(phase="bridge"), dict(phase="align"), dict(phase="lift"),
                      dict(scan_ms=600), dict(sight="finding"), dict(imu_ms=301),
                      dict(vertical=0), dict(tunnel=0), dict(geometry="strong"),
                      dict(direction=0), dict(paced=3), dict(far=500)):
            self.assertEqual(w.measure(6, 1.4, 0.3, "walk", WALK._replace(**patch)),
                             (1.4, 0.3, "guard"))
        for t, speed, gait in [(6, 1.4, "fast"), (6, 1.4, "irregular"), (6, -1, "walk"),
                               (6, 0, "walk"), (6, 1.8, "walk"), (6.9, 1.4, "walk")]:
            self.assertEqual(w.propose(t, speed, 0.3, gait), (speed, 0.3, "base"))

    def test_wall_conflict_cannot_stop_or_start_a_walk(self):
        w = self.walk
        w.observe(6.5, True, 0)
        self.assertEqual(w.propose(6.5, 1.4, 0.3, "walk").reason, "base")
        w.observe(7, True, 0.1)
        self.assertEqual(w.propose(7, 1.4, 0.3, "walk"), (1.4, 0.45, "disputed"))
        self.assertEqual(w.propose(7, 0, 0.1, "quiet"), (0, 0.1, "base"))
        w.observe(7.5, True, 1.2)
        self.assertEqual(w.propose(7.5, 1.4, 0.3, "walk").reason, "base")

    def test_gap_clock_reset_missing_and_contradictory_scans(self):
        w = self.walk
        w.observe(6.5, True, 1.45)
        self.assertEqual(w.propose(6.5, 1.4, 0.3, "walk").reason, "base")
        for t, weak in [(8, True), (7, True), (7.5, False)]:
            w.observe(t, weak, 1.1)
            self.assertLessEqual(len(w.wall), int(weak))
            self.assertEqual(w.propose(t, 1.4, 0.3, "walk").reason, "base")
        for i in range(20):
            w.observe(8+i/2, True, float("nan"))
        self.assertFalse(w.wall)

    def test_alternating_steps_and_high_impact_are_not_equivalent(self):
        p, t = Pace(), 0
        for i in range(8):
            t += 0.63 if i % 2 else 0.43
            p.step(t, 2.6)
        self.assertEqual(p.gait(t, 2.6, p.say(t, 2.6)[0]), "walk")
        self.assertEqual(p.gait(t+1, 1.2, p.say(t+1, 1.2)[0]), "irregular")
        for _ in range(3):
            t += 0.35
            p.step(t, 2.6)
        self.assertEqual(p.gait(t, 2.6, p.say(t, 2.6)[0]), "fast")
        self.assertEqual(p.gait(t+3, 0.8, 0), "handling")
        self.assertEqual(p.gait(t+3, 0.2, 0), "quiet")


class ImuClockTest(unittest.TestCase):
    def test_repeated_or_late_packets_never_extend_freshness(self):
        c = ImuClock()
        self.assertEqual(c.accept(100, 1), "ok")
        for i, t in enumerate((100, 99.9, 100, 99.9, float("nan"), 100)):
            self.assertIsNone(c.accept(t, 1.1 + i/10))
        self.assertEqual(c.progress, 1)
        self.assertFalse(c.continuous(1.7, 1))
        # A buffered packet after the stall is not a recovery.
        self.assertEqual(c.accept(100.005, 1.7), "gap")
        self.assertEqual(c.age(1.71), -1)
        for i in range(1, 23):
            c.accept(100.005+i/200, 1.7+i/200)
        self.assertFalse(c.continuous(1.82, 1))
        self.assertTrue(c.continuous(1.82, 1.81))

    def test_sensor_gap_and_confirmed_epoch_change(self):
        c = ImuClock()
        c.accept(100, 1)
        self.assertEqual(c.accept(101, 1.01), "gap")
        self.assertIsNone(c.accept(80, 1.1))
        self.assertIsNone(c.accept(80.01, 1.2))
        self.assertIsNone(c.accept(80.02, 1.21))
        self.assertEqual(c.accept(101.005, 1.22), "ok")
        for t in (2.0, 2.005, 2.005):
            self.assertIsNone(c.accept(t, 2))
        self.assertEqual(c.accept(2.01, 2), "reset")
        self.assertEqual(c.age(2), -1)
        for i in range(1, 24):
            c.accept(2.01+i/200, 2+i/200)
        self.assertTrue(c.continuous(2.12, 2.11))
        self.assertFalse(c.continuous(2.12, 1.99))


class OpenHeightTest(unittest.TestCase):
    @staticmethod
    def walk(grade, turn=True, reach=16., gap=False):
        h = OpenHeight()
        for i in range(1201):
            t = i/10
            x = min(t, 60.) if turn else t
            h.observe(t + (2 if gap and i > 600 else 0), x, t-x, t*grade, reach)
        return h

    def test_shallow_change_across_directions_is_a_warning_only(self):
        for grade in (-.012, .012):
            h = self.walk(grade)
            self.assertTrue(h.risk)
            h.break_walk()
            self.assertTrue(h.risk)
        self.assertFalse(self.walk(.012, turn=False).risk)
        self.assertFalse(self.walk(.012, gap=True).risk)
        self.assertFalse(self.walk(.012, reach=5.).risk)
        for grade in (0., -.14, .35):
            self.assertFalse(self.walk(grade).risk)

    def test_corner_in_middle_of_a_leg_is_not_a_stop(self):
        # At .95 m/s a right angle splits a 9.12 m leg into a chord
        # shorter than 7 m. The same walk starting a few seconds later
        # should not lose its warning just because the corner moved.
        for turn in (50., 52.8, 55., 57.5):
            h = OpenHeight()
            for i in range(1151):
                t = i/10
                h.observe(t, .95*min(t, turn), .95*max(0., t-turn), -.012*t, 16.)
                if .95*t < 90:
                    self.assertFalse(h.risk)
            self.assertTrue(h.risk, turn)

    def test_staggered_windows_never_combine_across_a_break(self):
        for event in ('explicit', 'invalid', 'clock'):
            h = OpenHeight()
            for i in range(1201):
                t = i/10
                if i == 600:
                    if event == 'explicit':
                        h.break_walk()
                    elif event == 'invalid':
                        h.observe(t, 0., 0., float('nan'), 16.)
                stamp = t-60 if event == 'clock' and i >= 600 else t
                h.observe(stamp, min(t, 60.), max(0., t-60), -.012*t, 16.)
            self.assertFalse(h.risk, event)

    def test_warning_does_not_change_xy_or_mask_sensor_loss_or_lift(self):
        e = OK._replace(conflict=HEIGHT_DRIFT)
        self.assertEqual(decide(e), Decision("limited", "height_drift", "lio", "unknown", "relative"))
        self.assertEqual(decide(e._replace(phase="lift")).reason, "lift")
        self.assertEqual(decide(e._replace(phase="align")).reason, "align")
        self.assertEqual(decide(e._replace(sight="blind")).reason, "blind")
        self.assertEqual(decide(e._replace(imu_ms=300)).reason, "imu")
        self.assertEqual(decide(WALK._replace(conflict=HEIGHT_DRIFT)).horizontal, "steps")


class FusionTest(unittest.TestCase):
    def test_height_disagreement_is_separate_from_speed_and_cannot_mask_loss(self):
        e = WALK._replace(conflict=HEIGHT_CONFLICT)
        self.assertEqual(decide(e), Decision("limited", "height_conflict", "steps", "unknown", "relative"))
        self.assertEqual(decide(e._replace(paced=1)).horizontal, "zero_speed")
        self.assertEqual(decide(e._replace(conflict=HEIGHT_CONFLICT | SPEED_CONFLICT)).horizontal, "partial")
        self.assertEqual(decide(e._replace(imu_ms=300)).reason, "imu")
        self.assertEqual(decide(e._replace(sight="blind")).reason, "blind")
        self.assertEqual(decide(e._replace(phase="lift")).reason, "lift")
        self.assertEqual(decide(OK._replace(conflict=HEIGHT_CONFLICT)), decide(OK))

    def test_obstruction_needs_new_geometry_and_cannot_mask_failure(self):
        for active in (False, True):
            model = Fusion()
            def quality(t):
                return decide(model.sample("clear", "normal", 0, 50, 50, 6000, t, False))
            for i in range(20):
                model.visibility(i/10, 6000, 4500, active)
                if not i % 5:
                    model.surfaces(i/10, 0.6, 18)
            self.assertEqual(quality(1.9).level, "tracking")
            model.walk.observe(1.9, True, 1.2)
            for i in range(20, 23):
                state = model.visibility(i/10, 6000, 200, active)
            self.assertEqual(state, "obstructed")
            if not active:
                self.assertEqual(quality(2.2).level, "tracking")
                self.assertTrue(model.walk.wall)
                continue
            self.assertEqual(quality(2.2), Decision("limited", "obstructed"))
            self.assertFalse(model.walk.wall)
            for i in range(23, 32):
                model.visibility(i/10, 6000, 4500, active)
                model.surfaces(i/10, 0.6, 18)
                self.assertEqual(quality(i/10), Decision("recovering", "settling"))
            model.visibility(3.2, 6000, 4500, active)
            for i, level in enumerate(("limited", "limited", "tracking")):
                model.surfaces(3.2+i/2, 0.6, 18)
                self.assertEqual(quality(3.2+i/2).level, level)
        e = OK._replace(geometry="obstructed")
        self.assertEqual(decide(e._replace(sight="blind")).reason, "blind")
        self.assertEqual(decide(e._replace(imu_ms=400)).reason, "imu")
        self.assertEqual(decide(e._replace(phase="lift")).reason, "lift")

    def test_freshness_and_separate_axes(self):
        self.assertEqual(decide(OK), Decision("tracking", "local", "lio", "lio", "relative"))
        for change in [dict(imu_ms=300), dict(scan_ms=600), dict(pose_ms=600),
                       dict(imu_ms=-1), dict(far=0), dict(phase="lost")]:
            self.assertEqual(decide(OK._replace(**change)).level, "lost")
        self.assertEqual(age_ms(10, 9.9, -0.8), 800)
        self.assertEqual(age_ms(10, None), -1)
        self.assertEqual(age_ms(10, 11), -1)
        self.assertEqual(age_ms(10, 10, float("nan")), -1)
        weak_z = decide(OK._replace(vertical=0))
        self.assertEqual((weak_z.level, weak_z.horizontal, weak_z.vertical), ("limited", "lio", "unknown"))
        self.assertEqual(decide(OK._replace(far=500)).level, "limited")

    def test_special_phases_dominate_cadence(self):
        e = OK._replace(tunnel=1, paced=2, direction=1)
        self.assertEqual(decide(e).horizontal, "steps")
        self.assertEqual(decide(e._replace(sight="blind", phase="lift")), Decision("lost", "blind"))
        self.assertEqual(decide(e._replace(sight="finding")).level, "recovering")
        lift = decide(e._replace(phase="lift", pose_ms=-1))
        self.assertEqual(lift, Decision("assisted", "lift", "held", "inertial", "gyro"))
        self.assertEqual(decide(e._replace(phase="bridge", pose_ms=3000)).level, "recovering")
        self.assertEqual(decide(e._replace(phase="align")).level, "recovering")
        for change in [dict(direction=0), dict(paced=3), dict(paced=-1), dict(paced=0)]:
            self.assertEqual(decide(e._replace(**change)).level, "limited")

    def test_demotion_and_recovery_need_fresh_observations(self):
        model = Fusion()
        def level(t, tunnel=False):
            return decide(model.sample("clear", "normal", 0, 100, 90, 8000, t, tunnel)).level
        for i, status in enumerate(("limited", "limited", "tracking")):
            model.surfaces(i/2, 0.6, 18)
            self.assertEqual(level(i/2), status)
        self.assertEqual(level(2.4), "limited")
        model.surfaces(3, 0.5, 18)
        self.assertEqual(level(3), "limited")
        model.surfaces(3.5, 0.03, 18)
        model.feedback(3.5, 1, False)
        self.assertEqual(level(3.6, True), "assisted")
        self.assertEqual(level(4.3, True), "limited")
        model.surfaces(4.5, None, 10)
        self.assertEqual(level(4.5, True), "limited")

    def test_wall_disagreement_only_demotes_with_repeated_evidence(self):
        model = Fusion()
        for i in range(26):
            t = i/10
            model.feedback(t, 2, True, 1.3)
            if i % 5 == 0:
                model.surfaces(t, 0.04, 12, 0 if i >= 20 else None)
                q = decide(model.sample("clear", "normal", 0, 80, 50, 8000, t, True))
                self.assertEqual(q.level, "limited" if i == 25 else "assisted")
        self.assertEqual(q.reason, "conflict")
        model.feedback(2.6, 1, False, 0)
        self.assertEqual(model.disagreement, 0)

    def test_latched_and_cross_map_data_cannot_be_tracking(self):
        msg = dict(quality=decide(OK)._asdict(), frame="a", t=100.0)
        for frame, now in [("a", 103.5), ("a", 90), ("b", 100), (None, 100)]:
            self.assertEqual(quality_for_frame(msg, frame, now)["level"], "lost")
        self.assertIsNone(quality_for_frame({}, "a", 100))

    def test_regression_detects_changes_and_missing_evidence(self):
        line = "q1,0," + ",".join(map(str, (*OK, *decide(OK)))) + "\n"
        self.assertEqual(snapshots(["# t0=0", line]), {"tracking": 1})
        for bad in [line.replace("tracking", "limited"), line[:24], "# t0=0\n"]:
            with self.assertRaises(ValueError):
                snapshots([bad])
        scans = [(0, -1, 0, 0)] + [(i/2, .02, 0, int(i >= 5)) for i in range(1, 7)]
        self.assertEqual(geometry(scans, [], [], .25)["changed"], 0)


if __name__ == "__main__":
    unittest.main()
