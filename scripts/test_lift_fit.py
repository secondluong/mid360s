"""Lift-loop concurrency tests with ROS messages, no ROS master or hardware."""

import io
import math
import threading
import unittest
from unittest.mock import patch

import numpy as np
from std_msgs.msg import Header

import map_frame as mf
from test_map_frame import a_node, room, seen_again, wire


class LiftFitTest(unittest.TestCase):
    def setUp(self):
        node = a_node(keep_level=True)
        self.m, self.dev = node.__enter__()
        self.addCleanup(node.__exit__, None, None, None)
        m = self.m
        m.in_thread = True
        self.dev.go(2)
        self.scan = np.random.default_rng(5).uniform(-5., 5., (4000, 3))
        m.on_scan(wire(self.dev.t, self.scan))
        self.floor = mf.Floor(1.2)
        self.floor.add(room(np.random.default_rng(7)).astype(np.float32), 1.2)
        self.xyz = np.asarray([[1., 0., 1.9], [2., 0., 1.9]], np.float32)
        m.log = mf.RideLog.__new__(mf.RideLog)
        m.log.f, m.log.t0, m.log_synced = io.StringIO(), None, self.dev.clock.t

    def during_fit(self, action, second=False):
        """Force the search to overlap callbacks, without depending on CPU speed."""
        m = self.m
        started, release = threading.Event(), threading.Event()
        def slow(*args, **kw):
            started.set()
            if not release.wait(6):
                raise RuntimeError("callbacks stalled behind matching")
            return 0., .2, 0., 1.

        with patch.object(mf, "find_floor", slow):
            with m.lock:
                if second:
                    m._fit_again(Header(frame_id=m.frame))
                else:
                    m._back_on_floor([self.floor], self.xyz, self.dev.at)
                job = m.refit
            try:
                self.assertTrue(started.wait(2))
                self.assertFalse(m.lock.locked())
                action()
            finally:
                release.set()
                job["worker"].join(8)
                self.assertFalse(job["worker"].is_alive())

    def test_both_searches_keep_imu_lidar_and_pose_fresh_and_transform_buffer_once(self):
        m, dev = self.m, self.dev
        def feed(ticks):
            for _ in range(ticks):
                dev.go(.1)
                m.on_scan(wire(dev.t, self.scan))
                m.on_cloud(mf.xyz_cloud(Header(frame_id=m.frame), self.xyz))
                self.assertEqual(mf.decide(m._evidence(dev.clock.t, "clear")).reason, "align")

        before = len(m.pub_odom.msgs)
        # Comparable to the pauses at 551.25 s and 561.56 s on the 6F/B2 walk.
        self.during_fit(lambda: feed(8))
        self.assertEqual(len(m.refit["clouds"]), 8)
        np.testing.assert_allclose(m.refit["clouds"][0][:, 0], [1.2, 2.2])
        m.log_synced = dev.clock.t
        self.during_fit(lambda: feed(19), second=True)
        self.assertIsNone(m.refit)
        self.assertEqual(len(m.pub_odom.msgs) - before, 27)
        self.assertIsNone(m.imu_clock.broken_at)
        self.assertFalse(m.kills)
        self.assertEqual(len(m.pub_cloud.msgs), 1)
        pts = mf.cloud_xyz(m.pub_cloud.msgs[0])
        np.testing.assert_allclose(pts[:, 0], [1.4, 2.4])
        self.assertAlmostEqual(m.T[1][0], .4)
        self.assertEqual(m.log.f.getvalue().count("fit1,"), 2)
        self.assertNotIn("imu_break,", m.log.f.getvalue())

    def test_old_search_cannot_overwrite_recalibration_or_another_fit(self):
        m = self.m
        replacement = {"clouds": [], "walked": 2}
        def reset():
            with m.lock:
                m._new_map("recalibration")
                m.refit = replacement
        self.during_fit(reset)
        self.assertIs(m.refit, replacement)
        self.assertEqual(m.T, mf.IDENTITY)
        self.assertEqual(m.pub_cloud.msgs, [])

    def test_real_sensor_gap_still_breaks_continuity(self):
        m, dev = self.m, self.dev
        def gap():
            dev.go(.4, imu=False)
            dev.go(.2)
            m.on_scan(wire(dev.t, self.scan))
        self.during_fit(gap)
        self.assertIn("imu_break,", m.log.f.getvalue())
        self.assertIsNotNone(m.imu_clock.broken_at)
        self.assertIsNone(m.refit)
        self.assertEqual(m.T, mf.IDENTITY)

    def test_stale_lidar_does_not_authorize_a_correction(self):
        self.during_fit(lambda: self.dev.go(.8))
        self.assertEqual(self.m.T, mf.IDENTITY)
        self.assertIsNone(self.m.refit)
        self.assertIn("fit_skip1,", self.m.log.f.getvalue())
        self.assertIn(",lidar\n", self.m.log.f.getvalue())

    def test_distant_floor_never_resolves_competing_storeys(self):
        f = self.floor
        f.band.add(1)
        f.seen = mf.WALKED_SEEN
        self.assertIs(mf.distant_floor([f], -2.), f)
        self.assertIsNone(mf.distant_floor([f], 1.))
        self.assertIsNone(mf.distant_floor([f], -4.))
        rival = mf.Floor(-1.9)
        rival.seen = mf.WALKED_SEEN
        rival.cells.add(1)
        self.assertIsNone(mf.distant_floor([f, rival], -2.))

    def test_returning_shaft_requires_one_previous_landing_and_close_raw_height(self):
        f = self.floor
        f.seen = mf.WALKED_SEEN
        f.band.add(1)
        old = (4., 0., 1.2)
        start = (0., 0.)
        self.assertEqual(mf.returning_shaft([old], start, 1.2, [f]), (start, old[:2]))
        self.assertIsNone(mf.returning_shaft([old, (6., 0., 1.)], start, 1.2, [f]))
        self.assertIsNone(mf.returning_shaft([old], start, 2.1, [f]))
        self.assertIsNone(mf.returning_shaft([old], start, 1.2, [f, mf.Floor(0.)]))
        self.assertIsNone(mf.returning_shaft([old], (3., 0.), 1.2, [f]))

    def test_shaft_may_reject_but_cannot_supply_the_alignment(self):
        rng = np.random.default_rng(13)
        band = set(mf.wall_cells(room(rng), 1.2, .85).tolist())
        shift = np.array([3.6, -.4, 0.])
        xyz = room(rng)-shift
        car = ((0., 0.), (4., -.6))
        a, b = (0., 3., 1.2), (2., 3., 1.2)
        status, fit, _ = mf.shaft_fit(band, xyz, a, car)
        self.assertEqual(status, "pending")
        status, second, _ = mf.shaft_fit(band, room(rng)-shift, b, car, (a, fit))
        self.assertEqual(status, "confirmed")
        np.testing.assert_allclose(second[1:3], shift[:2], atol=.11)
        self.assertEqual(mf.shaft_fit(band, xyz, a, car, (a, fit))[0], "disagree")
        self.assertEqual(mf.shaft_fit(band, xyz, b, (car[0], (1., 3.)), (a, fit))[0], "shaft_mismatch")
        self.assertNotEqual(mf.shaft_fit(band, xyz[:30], b, car, (a, fit))[0], "confirmed")

    def test_clipped_first_fit_is_held_then_only_one_horizontal_correction(self):
        m = self.m
        m.in_thread = False
        f = self.floor
        car = ((0., 0.), (4., 0.))
        views = [("pending", (0., 3.8, .1, .93), (600, .9, .6, .22)),
                 ("confirmed", (0., 3.8, .1, .95), (900, .9, .6, .22))]

        def clipped(*args, check):
            check.status, check.score, check.rival = "boundary", .71, .96
            return 0., 1.5, 0., .80

        with patch.object(m, "_measure_floor", clipped), patch.object(mf, "shaft_fit", side_effect=views):
            m._back_on_floor([f], self.xyz, (0., 1., 1.1), shaft=car)
            self.assertEqual(m.T, mf.IDENTITY)
            m.refit["clouds"] = [self.xyz]
            m.imu_t += 10.
            m.last.update(x=1., y=1., z=1.1)
            msg = m._fit_again(Header(frame_id=m.frame))
            self.assertEqual(m.T[1], (3.8, .1, 0.))
            np.testing.assert_allclose(mf.cloud_xyz(msg)[:, 0], [4.8, 5.8])
            self.assertEqual(m.log.f.getvalue().count("shaft1,"), 2)

    def test_shaft_history_cannot_cross_an_imu_break_or_a_height_warning(self):
        m, f = self.m, self.floor
        f.seen = mf.WALKED_SEEN
        f.band.add(1)
        m.floors = [f]
        m.landings = [[4., 0., 1.2]]
        m.last.update(x=0., y=0., z=1.2)
        for risk in (False, True):
            m.open_height.risk = risk
            m.boarding = (0., 0.)
            m.ride_z0 = -12.8
            m._ride_ended(14.)
            self.assertEqual(m.shaft is None, risk)
        m.refit = {"shaft": ((0., 0.), (4., 0.)), "pivot": (0., 0., 1.2), "previous": (1, 2),
                   "clouds": [self.xyz], "owner": m.fusion, "observed": m.imu_t-10.}
        m._imu_break(m.imu_t, "gap")
        with patch.object(mf, "shaft_fit") as fit:
            m._fit_again(Header(frame_id=m.frame))
            fit.assert_not_called()

    def test_history_adjustment_does_not_spread_drift_into_a_stop_or_a_ride(self):
        from replay_shaft import history
        t = np.arange(140.)
        poses = np.column_stack((t, np.interp(t, [5, 30, 45, 100], [0, 25, 25, 80]), t*0, t*.25))
        out = history(poses, 5, 100, (80., 0., 0.), (.05, 3., 1., .93))
        np.testing.assert_array_equal(out[:6], poses[:6])
        np.testing.assert_array_equal(out[:, 3], poses[:, 3])
        np.testing.assert_allclose(out[30:46, 1:3].std(axis=0), 0., atol=1e-9)
        np.testing.assert_allclose(out[100:, 1:3].mean(axis=0), [83., 1.])

    def test_distant_fit_needs_motion_and_ceiling_not_stored_carry_height(self):
        rng = np.random.default_rng(95)
        f = self.floor
        f.band.update(mf.wall_cells(room(rng), 1.2, .85).tolist())
        shift = np.array([3., -.4, 3.2])
        views = []
        for x in (4., 7.):
            xyz = room(rng)
            xyz = xyz[np.hypot(xyz[:, 0]-x, xyz[:, 1]-3) < 7]
            views.append((np.array([x, 3., 1.2])-shift, xyz-shift))
        result = mf.distant_fit(f, views)
        self.assertEqual(result[0], "candidate")
        np.testing.assert_allclose(result[2:5], shift, atol=.11)
        self.assertEqual(mf.distant_fit(f, [views[0]]*2), ("stationary",))
        f.top.clear()
        self.assertEqual(mf.distant_fit(f, views), ("no_ceiling",))

    def test_background_candidate_is_logged_without_changing_pose(self):
        m = self.m
        log = m.log
        m.open_height.risk = True
        self.assertIn('"reason":"height_drift"', m._sight_said(self.dev.clock.t).data)
        m.distant = (m.fusion, log, self.floor, m.imu_t, [])
        transform = m.T
        msg = mf.xyz_cloud(Header(frame_id=m.frame), self.xyz)
        with patch.object(mf, "distant_fit", return_value=("candidate", 0., 3., -.2, 3.5, .95)) as fit:
            with patch.object(mf.threading, "Thread") as worker:
                for i in range(100):
                    m.imu_t += .1
                    m._watch_distant(msg, transform, m.fusion)
                worker.return_value.start.assert_called_once()
                worker.call_args[1]["target"]()
            fit.assert_called_once()
        self.assertIn("distant1,", log.f.getvalue())
        self.assertIsNone(m.distant)
        self.assertIs(m.T, transform)
        m._new_map("reset")
        self.assertFalse(m.open_height.risk)

    def test_async_geometry_agrees_with_synchronous_floor_fit(self):
        m = self.m
        _, off, _, was = seen_again(np.random.default_rng(11), math.radians(2.5),
                                    np.array([.4, -.3, .1]))
        m.in_thread = False
        m._back_on_floor([self.floor], off, was)
        expected = m.T
        self.assertNotEqual(expected, mf.IDENTITY)
        m.T, m.in_thread = mf.IDENTITY, True
        with m.lock:
            m._back_on_floor([self.floor], off, was)
            worker = m.refit["worker"]
        worker.join(12)
        self.assertFalse(worker.is_alive())
        self.assertEqual(m.T, expected)
        self.assertIs(m.refit["floor"], self.floor)


if __name__ == "__main__":
    unittest.main()
